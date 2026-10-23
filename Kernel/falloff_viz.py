"""Visualize the exponential-decay kernel built on the one-hot log spiral.

Each pixel's value is exp(-d / lambda), d = distance to the nearest one-hot
spiral pixel. Panels:
  1. "fixed":  lambda = LENGTH px everywhere
  2. "scaled": lambda = ALPHA * (distance from centre)  -- self-similar
  3. value vs d for every pixel of both kernels, with the decay curves

Usage:
    python falloff_viz.py                        # 15x15, golden spiral, lambda = 2 px, alpha = 0.25
    python falloff_viz.py --size 129
    python falloff_viz.py --length 3 --alpha 0.4
    python falloff_viz.py --log                  # log colour scale for the far field
    python falloff_viz.py --show
"""

import argparse
import math
from pathlib import Path

import numpy as np

from spiral import decay_length, distance_to_onehot, log_spiral_kernel
from spiral_viz import describe, draw_panel

HERE = Path(__file__).resolve().parent
FIXED_COLOR = "#2a6fdb"
SCALED_COLOR = "#d9622b"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, default=15)
    p.add_argument("--growth", type=float, default=1.618)
    p.add_argument("--mode", choices=["per_quarter_turn", "per_turn", "b"], default="per_quarter_turn")
    p.add_argument("--a", type=float, default=1.0, help="radius at theta = 0 (before rotation)")
    p.add_argument("--rotation", type=float, default=0.0, help="degrees, counterclockwise")
    p.add_argument("--clockwise", action="store_true")
    p.add_argument("--length", type=float, default=2.0, help="fixed decay length lambda (px)")
    p.add_argument("--alpha", type=float, default=0.25, help="scaled: lambda = alpha * radius")
    p.add_argument("--log", action="store_true", help="logarithmic colour scale")
    p.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    p.add_argument("--show", action="store_true")
    args = p.parse_args(argv)

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    n = args.size
    spiral_kw = dict(growth=args.growth, growth_mode=args.mode, a=args.a,
                     rotation=math.radians(args.rotation), clockwise=args.clockwise)
    d = distance_to_onehot(log_spiral_kernel(n, **spiral_kw).numpy())
    lam = {"fixed": decay_length(n, "fixed", length=args.length),
           "scaled": decay_length(n, "scaled", alpha=args.alpha)}
    kernels = {name: np.exp(-d / l) for name, l in lam.items()}
    titles = {"fixed": f"fixed:  exp(−d / {args.length:g})",
              "scaled": f"scaled:  exp(−d / ({args.alpha:g}·ρ)),  ρ = distance from centre"}

    fig, axes = plt.subplots(1, 3, figsize=(20, 6.8), constrained_layout=True)
    fig.suptitle(f"Exponential decay from the one-hot spiral, {n}x{n}   |   "
                 f"{describe(args.growth, args.mode, args.a)}   |   max distance {d.max():.2f} px",
                 fontsize=12)

    vmin = max(min(k.min() for k in kernels.values()), 1e-6)
    for ax, (name, k) in zip(axes, kernels.items()):
        im = draw_panel(ax, n, k, spiral_kw, f"{titles[name]}   (sum {k.sum():.1f})", "Blues",
                        None if args.log else 0, None if args.log else 1, annotate=n <= 21)
        if args.log:
            im.set_norm(LogNorm(vmin=vmin, vmax=1))
        fig.colorbar(im, ax=ax, shrink=0.8)

    ax = axes[2]
    ax.scatter(d.ravel(), kernels["fixed"].ravel(), s=10, color=FIXED_COLOR, alpha=0.6,
               label="fixed (every pixel)", zorder=3)
    ax.scatter(d.ravel(), kernels["scaled"].ravel(), s=10, color=SCALED_COLOR, alpha=0.4,
               label="scaled (every pixel)", zorder=2)
    dd = np.linspace(0, d.max(), 300)
    ax.plot(dd, np.exp(-dd / args.length), color=FIXED_COLOR, lw=2, label=f"exp(−d/{args.length:g})")
    r_max = (n - 1) / 2
    for rho in sorted({max(1.0, round(r_max / 4)), max(1.0, round(r_max / 2)), r_max}):
        ax.plot(dd, np.exp(-dd / (args.alpha * rho)), color=SCALED_COLOR, lw=1.2, ls="--")
        x = min(args.alpha * rho, dd[-1])
        ax.annotate(f"ρ={rho:g}", (x, math.exp(-x / (args.alpha * rho))), fontsize=8,
                    color=SCALED_COLOR, xytext=(4, 4), textcoords="offset points")
    if args.log:
        ax.set_yscale("log")
        ax.set_ylim(vmin, 1.5)
    else:
        ax.set_ylim(0, 1.05)
    ax.set_xlim(0, dd[-1])
    ax.set_xlabel("distance to nearest spiral pixel, d (px)")
    ax.set_ylabel("pixel value")
    ax.set_title("value vs distance  (dashed: scaled decay at a few radii ρ)", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, frameon=False)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / (f"expdecay_{n}x{n}_g{args.growth:g}_{args.mode}"
                           f"_L{args.length:g}_a{args.alpha:g}{'_log' if args.log else ''}.png")
    fig.savefig(path, dpi=110)
    for name, k in kernels.items():
        print(f"{name:>7}: sum {k.sum():9.2f}  min {k.min():.2e}  mean {k.mean():.3f}")
    print(f"figure saved: {path}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
