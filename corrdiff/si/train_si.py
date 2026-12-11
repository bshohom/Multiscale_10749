"""Train the stochastic-interpolant drift that replaces CorrDiff's residual diffusion model.

Everything except the generative method is CorrDiff's, read from the PhysicsNeMo example:
  - data: conf/base/dataset/hrrr_mini.yaml through the example's own loader and InfiniteSampler
    (seed 0), so batches arrive in the same order as in CorrDiff's diffusion training
  - conditioning: the frozen regression UNet's mean mu(c) and the 28 coarse/invariant channels,
    as CorrDiff's diffusion model (hr_mean_conditioning: True)
  - backbone: SongUNetPosEmbd with conf/base/model/diffusion.yaml + model_size/mini.yaml
    (10.86 M parameters), plus one input channel carrying t
  - optimisation: Adam(lr 2e-4, betas 0.9/0.999, eps 1e-8), constant lr, no clipping, no EMA,
    bf16 autocast, effective batch 256 (64 x 4 accumulation), 8M samples; loss summed over
    pixels and channels and divided by the batch, as train.py does

What changes: the network predicts the drift b_t(I_t | mu, c) of the interpolant from mu(c) to
the HRRR field (interpolant.py), trained by square loss on R_t, with t ~ U(0, 1).

    python corrdiff/si/train_si.py --reg-ckpt REG.mdlus --data DIR --out DIR [--samples 8000000]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

EX = Path(os.environ.get("CORRDIFF_EXAMPLE", Path.home() / "src/physicsnemo/examples/weather/corrdiff"))
sys.path.insert(0, str(EX))
sys.path.insert(0, str(Path(__file__).parent))

from datasets.dataset import init_train_valid_datasets_from_config, register_dataset  # noqa: E402
from physicsnemo import Module  # noqa: E402
from physicsnemo.distributed import DistributedManager  # noqa: E402
from physicsnemo.models.diffusion_unets import SongUNetPosEmbd  # noqa: E402

from interpolant import Interpolant  # noqa: E402

NAME = "SIDrift"  # checkpoint prefix: SIDrift.<samples>.mdlus, state.<samples>.pt


def dataset_cfg(data_dir: Path, split: str) -> dict:
    cfg = OmegaConf.load(EX / "conf/base/dataset/hrrr_mini.yaml")
    cfg.data_path = str(data_dir / f"{split}.nc")
    cfg.stats_path = str(data_dir / "stats.json")
    return OmegaConf.to_container(cfg)


def build_drift(n_in: int, n_out: int, img_shape, time_embedding: str) -> SongUNetPosEmbd:
    """CorrDiff-Mini's diffusion backbone; input = [state, mu, coarse (+ t)] (+ grid, added inside)."""
    args = OmegaConf.to_container(OmegaConf.merge(
        OmegaConf.load(EX / "conf/base/model/diffusion.yaml").model_args,
        OmegaConf.load(EX / "conf/base/model_size/mini.yaml").model_args))
    t_channels = 1 if time_embedding == "channel" else 0
    if time_embedding == "positional":
        args["embedding_type"] = "positional"
    return SongUNetPosEmbd(
        img_resolution=list(img_shape),
        in_channels=n_out + n_out + n_in + t_channels + args["N_grid_channels"],
        out_channels=n_out,
        amp_mode=True,
        **args,
    )


def drift_input(x, t, mu, coarse, time_embedding: str):
    parts = [x, mu, coarse]
    if time_embedding == "channel":
        parts.append(t.expand(-1, 1, *x.shape[-2:]))
    return torch.cat(parts, dim=1)


def noise_labels(t, time_embedding: str):
    # 'zero' embedding ignores the labels; positional embedding expects a range like 0..1000
    return (1000 * t if time_embedding == "positional" else torch.zeros_like(t)).flatten()


def checkpoints(d: Path, pattern: str):
    found = [(int(m.group(1)), p) for p in d.glob("*") if (m := re.fullmatch(pattern, p.name))]
    return [p for _, p in sorted(found)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reg-ckpt", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="dir with train.nc, stats.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--samples", type=int, default=8_000_000)
    p.add_argument("--total-batch", type=int, default=256)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--eps", type=float, default=1.0, help="sigma_t = eps (1 - t)")
    p.add_argument("--time-embedding", choices=["channel", "positional"], default="channel")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=10_000, help="samples")
    p.add_argument("--save-every", type=int, default=250_000, help="samples")
    p.add_argument("--keep", type=int, default=3)
    a = p.parse_args()

    DistributedManager.initialize()
    dev = DistributedManager().device
    ckdir = a.out / "checkpoints"
    ckdir.mkdir(parents=True, exist_ok=True)
    accum = a.total_batch // a.batch
    assert accum * a.batch == a.total_batch

    # resume
    states = checkpoints(ckdir, r"state\.(\d+)\.pt")
    state = torch.load(states[-1], map_location=dev, weights_only=False) if states else None
    cur = state["cur_nimg"] if state else 0
    args = {k: str(v) for k, v in vars(a).items()}
    fixed = ("reg_ckpt", "data", "total_batch", "lr", "eps", "time_embedding")  # --samples may grow
    if state and any(args[k] != state["args"][k] for k in fixed):
        raise SystemExit(f"settings differ from the run being resumed: {state['args']}")
    torch.manual_seed(cur)

    register_dataset("hrrr_mini")
    dataset, it, _, _ = init_train_valid_datasets_from_config(
        dataset_cfg(a.data, "train"),
        {"pin_memory": True, "num_workers": a.workers, "prefetch_factor": 2},
        batch_size=a.batch, seed=0, validation=False, sampler_start_idx=cur)
    n_in, n_out = len(dataset.input_channels()), len(dataset.output_channels())

    reg = Module.from_checkpoint(str(a.reg_ckpt))
    reg.amp_mode = True
    reg = reg.eval().requires_grad_(False).to(dev)
    net = build_drift(n_in, n_out, dataset.image_shape(), a.time_embedding).to(dev).train()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, betas=(0.9, 0.999), eps=1e-8, fused=True)
    if state:
        net.load(str(ckdir / f"{NAME}.{cur}.mdlus"))
        opt.load_state_dict(state["optimizer"])
    si = Interpolant(a.eps)
    n_params = sum(q.numel() for q in net.parameters())
    (a.out / "args.json").write_text(json.dumps(args | {"n_params": n_params}, indent=1))
    print(f"SI drift: {n_params} params, start at {cur} samples, {accum} accumulation rounds", flush=True)

    t0, last_log, run_loss, run_n = time.time(), cur, 0.0, 0
    torch.cuda.reset_peak_memory_stats()
    while cur < a.samples:
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            y, c, *_ = next(it)
            y = y.to(dev, torch.float32, non_blocking=True)
            c = c.to(dev, torch.float32, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    mu = reg(torch.zeros_like(y), c).float()
                t = torch.rand(y.shape[0], 1, 1, 1, device=dev)
                xt, rt = si.sample(mu, y, t, torch.randn_like(y))
                b = net(drift_input(xt, t, mu, c, a.time_embedding), noise_labels(t, a.time_embedding))
            loss = ((b.float() - rt) ** 2).sum() / y.shape[0]
            (loss / accum).backward()
            run_loss += loss.item() / accum
        run_n += 1
        opt.step()
        cur += a.total_batch

        if cur - last_log >= a.log_every or cur >= a.samples:
            el = time.time() - t0
            print(f"samples {cur} loss {run_loss / run_n:.2f} elapsed {el:.0f}s "
                  f"samples/s {(cur - last_log) / max(el, 1e-9):.0f} "
                  f"peak_gpu_gb {torch.cuda.max_memory_allocated() / 2**30:.2f}", flush=True)
            t0, last_log, run_loss, run_n = time.time(), cur, 0.0, 0
        if cur % a.save_every < a.total_batch or cur >= a.samples:
            net.save(str(ckdir / f"{NAME}.{cur}.mdlus"))
            torch.save({"cur_nimg": cur, "optimizer": opt.state_dict(), "args": args},
                       ckdir / f"state.{cur}.pt")
            for pat in (rf"{NAME}\.(\d+)\.mdlus", r"state\.(\d+)\.pt"):
                for old in checkpoints(ckdir, pat)[:-a.keep]:
                    old.unlink()
    print("done", flush=True)


if __name__ == "__main__":
    main()
