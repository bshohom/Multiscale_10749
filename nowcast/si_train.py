"""Stochastic-interpolant (SI) nowcaster on top of the frozen hybrid U-Net: the same task as the hybrid
(13 observed VIL frames + the cached optical-flow forecast -> 12 frames at 384 x 384, same windows), with a
generative stage in place of a single deterministic forecast. CorrDiff's two-stage structure, with the
hybrid as the regression stage and the interpolant of corrdiff/si (Chen et al. 2024) as the generative one.

    python -m nowcast.si_train --epochs 56                      # -> runs/nowcast/si-hybrid_full/
    python -m nowcast.si_train --epochs 1 --max-steps 50 --tag _smoke

Method (all on the hybrid's 2 km grid, in units of VIL / 255 / SCALE):
    mu   = hybrid(inputs)                       frozen seed-0 hybrid, 384 x 384
    x0   = pool2(mu),  x1 = pool2(truth),  c = pool2(inputs)
    I_t  = (1 - t) x0 + t^2 x1 + eps (1 - t) sqrt(t) z         eps = 1, t ~ U(0, 1)
    loss = || b(I_t, x0, c, t) - (-x0 + 2 t x1 - eps sqrt(t) z) ||^2
    sample: Euler-Maruyama dX = b dt + eps (1 - t) dW from X_0 = x0 to X_1
    forecast = mu + upsample(X_1 - x0), clipped to [0, 255]
so the generative stage replaces the hybrid's 2 km content and keeps its 1 km detail (optical flow's
texture), as the hybrid itself adds a 2 km correction to the 1 km optical-flow forecast.

Held equal to the hybrid (nowcast/train.py): data split and windows, loader, backbone (plain U-Net, widths
32-256, on the 2 km grid), AdamW lr 1e-3 / weight decay 1e-4, OneCycle (5% warm-up), batch 8, grad clip 1,
bf16 autocast, training seed 0. Different: the loss above; the drift's input is 50 channels (I_t, x0, the 25
input channels, t); an EMA of the weights (0.999) is kept and used for sampling, as generative models usually
are; the checkpoint is the final one, since validation MSE of a single sample does not measure a sampler.
SCALE (the std of pool2(truth) / 255 on training windows) makes the target field unit-variance, as CorrDiff's
normalisation does, so eps = 1 means what it meant there.

Validation every --val-every epochs: --val-windows validation windows, 2 members, 35 EM steps, scored with
nowcast.metrics.Scores (members pooled), logged only.
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from nowcast import data, evaluate
from nowcast.metrics import Scores
from nowcast.models import UNet, n_params

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "corrdiff" / "si"))
from interpolant import Interpolant  # noqa: E402  same coefficients as the downscaling SI

RUNS = ROOT / "runs" / "nowcast"
HYBRID = RUNS / "unet-hybrid_full" / "best.pt"


class SINowcaster(torch.nn.Module):
    """Frozen hybrid + SI drift. predict(x, steps, generator) gives one sample per window, in pixel units."""

    def __init__(self, hybrid, drift, scale, eps=1.0):
        super().__init__()
        self.hybrid, self.drift, self.scale, self.si = hybrid, drift, scale, Interpolant(eps)

    def prepare(self, x):
        """x (N, 25, 384, 384) pixel values -> mu (384), x0 and c on the 2 km grid, in SI units."""
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            mu = self.hybrid(x / 255.0).float()
        x0 = F.avg_pool2d(mu, 2) / self.scale
        c = F.avg_pool2d(x / 255.0, 2) / self.scale
        return mu, x0, c

    def b(self, xt, t, x0, c, net=None):
        inp = torch.cat([xt, x0, c, t.expand(-1, 1, *xt.shape[-2:])], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return (net or self.drift)(inp).float()

    @torch.no_grad()
    def predict(self, x, steps=35, generator=None, net=None):
        mu, x0, c = self.prepare(x.float())
        noise = lambda shape: torch.randn(shape, device=x0.device, generator=generator)
        x1 = self.si.integrate(lambda xt, t: self.b(xt, t, x0, c, net), x0, steps, noise)
        up = F.interpolate((x1 - x0) * self.scale, size=mu.shape[-2:], mode="bilinear", align_corners=False)
        return ((mu + up).clamp(0, 1) * 255.0)


def target_scale(rows, n=256, seed=0):
    ds = data.VILWindows(rows, optflow=True)
    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:n]
    y = torch.stack([ds[int(i)][1] for i in idx]).float() / 255.0
    return float(F.avg_pool2d(y, 2).std())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=56)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--eps", type=float, default=1.0)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--widths", type=int, nargs="+", default=[32, 64, 128, 256])
    p.add_argument("--train-events", type=int, default=100000)
    p.add_argument("--val-events", type=int, default=400)
    p.add_argument("--val-windows", type=int, default=96)
    p.add_argument("--val-every", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--tag", default="_full")
    p.add_argument("--max-steps", type=int, default=None, help="stop each epoch after this many steps (smoke test)")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    name = f"si-hybrid{args.tag}" + (f"-s{args.seed}" if args.seed else "")
    run_dir = RUNS / name
    run_dir.mkdir(parents=True, exist_ok=True)
    resume = run_dir / "last.pt"
    logf = open(run_dir / "log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    hybrid, hck = evaluate.load_model(HYBRID, dev)
    hybrid.requires_grad_(False)
    train_rows = data.events("train", args.train_events, 0)
    val_rows = data.events("val", args.val_events, 0)
    scale = target_scale(train_rows)
    drift = UNet("plain", in_len=12 + 12 + 25 + 1, out_len=12, widths=tuple(args.widths), down=1).to(dev)
    ema = copy.deepcopy(drift).requires_grad_(False)
    model = SINowcaster(hybrid, drift, scale, args.eps)

    g = torch.Generator().manual_seed(args.seed)
    dl = torch.utils.data.DataLoader(data.VILWindows(train_rows, optflow=True), batch_size=args.batch, shuffle=True,
                                     generator=g, num_workers=args.workers, pin_memory=True, persistent_workers=True,
                                     drop_last=True)
    steps_per_epoch = min(len(dl), args.max_steps or len(dl))
    opt = torch.optim.AdamW(drift.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
                                                pct_start=0.05)
    start = 1
    if resume.exists():
        ck = torch.load(resume, map_location=dev, weights_only=False)
        drift.load_state_dict(ck["drift"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        g.set_state(ck["loader_rng"]); torch.set_rng_state(ck["torch_rng"]); torch.cuda.set_rng_state(ck["cuda_rng"])
        start = ck["epoch"] + 1
        log(f"resumed after epoch {ck['epoch']}")
    else:
        meta = dict(name=name, hybrid=str(HYBRID), hybrid_val=hck.get("val"), scale=scale, drift_params=n_params(drift),
                    windows=len(dl.dataset), **vars(args))
        (run_dir / "args.json").write_text(json.dumps(meta, indent=1, default=str))
        log(f"{name}: drift {n_params(drift):,} params | hybrid {HYBRID.name} frozen | train {len(train_rows)} events "
            f"({len(dl.dataset)} windows) | scale {scale:.4f} | {json.dumps(vars(args))}")

    si = model.si
    t_start = time.time()
    for epoch in range(start, args.epochs + 1):
        drift.train()
        t0, total, n = time.time(), 0.0, 0
        for step, (x, y) in enumerate(dl):
            if step >= steps_per_epoch:
                break
            x = x.to(dev, non_blocking=True).float()
            y = y.to(dev, non_blocking=True).float()
            _, x0, c = model.prepare(x)
            x1 = F.avg_pool2d(y / 255.0, 2) / scale
            t = torch.rand(len(x), 1, 1, 1, device=dev)
            xt, rt = si.sample(x0, x1, t, torch.randn_like(x1))
            loss = (model.b(xt, t, x0, c) - rt).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(drift.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pd in zip(ema.parameters(), drift.parameters()):
                    pe.lerp_(pd, 1 - args.ema)
            total, n = total + loss.item() * len(x), n + len(x)
        msg = f"epoch {epoch:>3}/{args.epochs}  train loss {total / n:.4f}  {time.time() - t0:.0f} s"
        if epoch % args.val_every == 0 or epoch == args.epochs:
            drift.eval()
            vs, gen = Scores(data.OUT_LEN, device=dev), torch.Generator(dev).manual_seed(0)
            vdl = torch.utils.data.DataLoader(torch.utils.data.Subset(data.VILWindows(val_rows, optflow=True),
                                                                      range(args.val_windows)), batch_size=8, num_workers=4)
            for xv, yv in vdl:
                xv, yv = xv.to(dev).float(), yv.to(dev).float()
                for _ in range(2):
                    vs.update(model.predict(xv, 35, gen, net=ema), yv)
            s = vs.summary()
            msg += f"  val (EMA, 2 members, 35 steps) CSI-M {s['CSI-M']:.4f}  CSI-181 {s['CSI-181']:.4f}  " \
                   f"CSI-219 {s['CSI-219']:.4f}  MSE x1e3 {s['MSE x1e3']:.3f}"
        log(msg)
        torch.save(dict(drift=drift.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        loader_rng=g.get_state(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                        epoch=epoch, scale=scale, widths=args.widths, eps=args.eps), resume)
    torch.save(dict(ema=ema.state_dict(), scale=scale, widths=args.widths, eps=args.eps, hybrid=str(HYBRID),
                    args=vars(args)), run_dir / "final.pt")
    log(f"training time {(time.time() - t_start) / 60:.1f} min")
    logf.close()


if __name__ == "__main__":
    main()
