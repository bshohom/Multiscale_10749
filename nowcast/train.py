"""Train a nowcaster (U-Net family or FNO) (MSE on VIL / 255), keep the checkpoint with the lowest validation MSE, then
score it on the test split.

    python -m nowcast.train --family plain
    python -m nowcast.train --family hermite
    python -m nowcast.train --family ses --batch 4
    python -m nowcast.train --family plain --train-events 500 --tag _n500     # data-efficiency curve
    python -m nowcast.train --family fno --train-events 100000 --epochs 10 --tag _full   # all training events

Writes runs/nowcast/<name>/{best.pt, log.txt} (checkpoints are git-ignored) and the test results via
nowcast.evaluate.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from nowcast import data, evaluate
from nowcast.models import FAMILIES, build, n_params, run_prefix

RUNS = Path(__file__).resolve().parents[1] / "runs" / "nowcast"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", default="plain", choices=FAMILIES)
    p.add_argument("--widths", type=int, nargs="+", default=[32, 64, 128, 256])
    p.add_argument("--down", type=int, default=2, help="average-pool the input by this factor (2: 2 km grid)")
    p.add_argument("--modes", type=int, default=12, help="fno: Fourier modes kept per axis")
    p.add_argument("--fno-width", type=int, default=32)
    p.add_argument("--fno-depth", type=int, default=4)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--train-events", type=int, default=data.DEFAULT_COUNTS["train"])
    p.add_argument("--val-events", type=int, default=data.DEFAULT_COUNTS["val"])
    p.add_argument("--test-events", type=int, default=data.DEFAULT_COUNTS["test"])
    p.add_argument("--val-windows", type=int, default=600, help="validation windows scored each epoch")
    p.add_argument("--seed", type=int, default=0, help="training seed (the data subsets always use seed 0)")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--tag", default="")
    p.add_argument("--no-test", action="store_true")
    p.add_argument("--full-test", action="store_true", help="score on the full test split (Earthformer's), not the subset")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = "cuda"
    name = f"{run_prefix(args.family)}{args.tag}" + (f"-s{args.seed}" if args.seed else "")
    run_dir = RUNS / name
    run_dir.mkdir(parents=True, exist_ok=True)
    logf = open(run_dir / "log.txt", "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    if args.family == "fno":
        model_args = dict(family="fno", width=args.fno_width, depth=args.fno_depth, modes=args.modes, down=args.down)
    else:
        model_args = dict(family=args.family, widths=tuple(args.widths), down=args.down)
    net = build(**model_args).to(device)
    train_rows = data.events("train", args.train_events, 0)
    val_rows = data.events("val", args.val_events, 0)
    g = torch.Generator().manual_seed(args.seed)
    dl = torch.utils.data.DataLoader(data.VILWindows(train_rows), batch_size=args.batch, shuffle=True, generator=g,
                                     num_workers=args.workers, pin_memory=True, persistent_workers=True, drop_last=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl), pct_start=0.05)
    log(f"{name}: {n_params(net):,} params | train {len(train_rows)} events ({len(dl.dataset)} windows) | "
        f"val {len(val_rows)} events | {json.dumps(vars(args))}")

    best, t_start = math.inf, time.time()
    for epoch in range(1, args.epochs + 1):
        net.train()
        t0, total, n = time.time(), 0.0, 0
        for x, y in dl:
            x = x.to(device, non_blocking=True).float() / 255.0
            y = y.to(device, non_blocking=True).float() / 255.0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(x)
            loss = (pred.float() - y).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            total, n = total + loss.item() * len(x), n + len(x)
        net.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores, _ = evaluate.evaluate(net.predict, val_rows, device, limit=args.val_windows, workers=4)
        s = scores.summary()
        val_mse = s["MSE x1e3"]
        if val_mse < best:
            best = val_mse
            torch.save(dict(name=name, model_args=model_args, train_args=vars(args), params=n_params(net),
                            state_dict=net.state_dict(), epoch=epoch, val=s), run_dir / "best.pt")
        log(f"epoch {epoch:>3}/{args.epochs}  train MSE x1e3 {1e3 * total / n:.3f}  val MSE x1e3 {val_mse:.3f}  "
            f"val CSI-M {s['CSI-M']:.4f}  CSI-181 {s['CSI-181']:.4f}  {time.time() - t0:.0f} s" +
            ("  *" if val_mse == best else ""))
    log(f"training time {(time.time() - t_start) / 60:.1f} min")
    logf.close()
    if not args.no_test:
        evaluate.main([str(run_dir / "best.pt")] + (["--full"] if args.full_test else ["--events", str(args.test_events)]))


if __name__ == "__main__":
    main()
