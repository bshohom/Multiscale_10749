"""Visualize how the four-armed, mirror-subtracted spiral kernel is built.

Panels:
  1. one arm: exp(-d / (alpha*rho)) around the one-hot golden spiral
  2. four arms: the arm plus its 90/180/270-degree rotations (literal sum)
  3. mirror: panel 2 flipped left-right (direction-reversed spiral)
  4. final kernel: (3) - (2), divided by its max |value|

Usage:
    python chiral_viz.py                  # 15x15
    python chiral_viz.py --size 129
    python chiral_viz.py --alpha 0.4 --show
    python chiral_viz.py --size 513 --clean   # also save the final kernel alone, no overlay
"""

import argparse
import math
from pathlib import Path

import torch

from spiral import chiral_kernel, exp_decay_kernel, four_arm, spiral_curve
from spiral_viz import CURVE, describe, draw_panel

HERE = Path(__file__).resolve().parent


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, default=15)
    p.add_argument("--growth", type=float, default=1.618)
    p.add_argument("--mode", choices=["per_quarter_turn", "per_turn", "b"], default="per_quarter_turn")
    p.add_argument("--alpha", type=float, default=0.25, help="decay length = alpha * radius")
    p.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    p.add_argument("--clean", action="store_true", help="also save the final kernel alone, no overlay")
    p.add_argument("--show", action="store_true")
    args = p.parse_args(argv)

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = args.size
    spiral_kw = dict(growth=args.growth, growth_mode=args.mode)
    arm = exp_decay_kernel(n, decay="scaled", alpha=args.alpha, dtype=torch.float64, **spiral_kw)
    k4 = four_arm(arm)
    mirror = k4.flip(1)
    final = chiral_kernel(n, decay="scaled", alpha=args.alpha, **spiral_kw)
    scale = (mirror - k4).abs().max().item()

    arms = [spiral_curve(n, rotation=r * math.pi / 2, **spiral_kw) for r in range(4)]
    solid = lambda c, lw: dict(color=c, lw=lw)
    dashed = lambda c, lw: dict(color=c, lw=lw, ls=(0, (4, 2)))
    big = n > 21
    lw = 1.0 if big else 1.6

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 13), constrained_layout=True)
    fig.suptitle(f"Four-armed chiral spiral kernel, {n}x{n}   |   {describe(args.growth, args.mode, 1.0)}"
                 f"   |   decay length = {args.alpha:g}·ρ", fontsize=12)
    annotate = n <= 21

    im = draw_panel(axes[0, 0], n, arm.numpy(), None, "1. one arm", "Blues", 0, 1, annotate,
                    curves=[(*arms[0], solid(CURVE, lw))])
    fig.colorbar(im, ax=axes[0, 0], shrink=0.8)

    vmax = k4.max().item()
    im = draw_panel(axes[0, 1], n, k4.numpy(), None, "2. four arms: sum of 0°, 90°, 180°, 270° rotations",
                    "Blues", 0, vmax, annotate, curves=[(x, y, solid(CURVE, lw)) for x, y in arms])
    fig.colorbar(im, ax=axes[0, 1], shrink=0.8)

    im = draw_panel(axes[1, 0], n, mirror.numpy(), None, "3. mirror: (2) flipped left-right",
                    "Blues", 0, vmax, annotate, curves=[(-x, y, dashed(CURVE, lw)) for x, y in arms])
    fig.colorbar(im, ax=axes[1, 0], shrink=0.8)

    curves = ([(x, y, solid("black", lw * 0.8)) for x, y in arms]
              + [(-x, y, dashed("black", lw * 0.8)) for x, y in arms])
    im = draw_panel(axes[1, 1], n, final.numpy(), None,
                    f"4. (3) − (2), ÷ max|value| = {scale:.3g}\n"
                    f"solid: original arms (negative)   dashed: mirrored arms (positive)",
                    "RdBu_r", -1, 1, annotate, curves=curves)
    fig.colorbar(im, ax=axes[1, 1], shrink=0.8)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"chiral_{n}x{n}_g{args.growth:g}_{args.mode}_a{args.alpha:g}.png"
    fig.savefig(path, dpi=110)
    if args.clean:
        fig2, ax2 = plt.subplots(figsize=(9, 8), constrained_layout=True)
        im2 = ax2.imshow(final.numpy(), cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
        ax2.set_title(f"Final kernel {n}x{n}  (red > 0: mirrored arms, blue < 0: original arms)", fontsize=11)
        ax2.set_xlabel("col")
        ax2.set_ylabel("row")
        fig2.colorbar(im2, ax=ax2, shrink=0.85)
        clean_path = path.with_name(path.stem + "_clean.png")
        fig2.savefig(clean_path, dpi=130)
        print(f"figure saved: {clean_path}")
    k = final.double()
    print(f"four arms: max {vmax:.3f} (centre {k4[n // 2, n // 2].item():.3f})")
    print(f"final: sum {k.sum().item():+.2e}, sum|K| {k.abs().sum().item():.4g}, "
          f"max|K| {k.abs().max().item():g}, divided by {scale:.4g}")
    print(f"figure saved: {path}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
