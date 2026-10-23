"""Visualize the one-hot log-spiral kernel with the ideal spiral overlaid.

Panels:
  1. the one-hot kernel (pixels the spiral passes through) + the spiral
  2. how much of the spiral (arc length, px) falls in each pixel -- small
     values are pixels the curve only clips

Usage:
    python spiral_viz.py                         # 15x15, radius doubles every quarter turn
    python spiral_viz.py --size 31 --growth 1.5
    python spiral_viz.py --mode per_turn         # radius doubles every full turn
    python spiral_viz.py --a 0.7 --rotation 90 --clockwise
    python spiral_viz.py --show
"""

import argparse
import math
from pathlib import Path

import numpy as np

from spiral import spiral_arc_lengths, spiral_b, spiral_curve

HERE = Path(__file__).resolve().parent
FILL = "#a9c7ec"      # pixels set to 1
CURVE = "#c2410c"     # the ideal spiral
GRID = "#9aa3ad"


def draw_panel(ax, size, values, spiral_kwargs, title, cmap, vmin, vmax, annotate=False,
               curves=None):
    """Kernel heatmap on the pixel grid with the ideal spiral(s) overlaid.

    curves: optional list of (x, y, plot_kwargs) drawn instead of the single
    spiral described by spiral_kwargs.
    """
    from matplotlib.patches import Rectangle

    half = size / 2
    im = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest",
                   extent=(-half, half, -half, half))  # row 0 at the top, pixel centres on integers
    if size <= 21:  # pixel grid; would swamp larger kernels
        edges = np.arange(-half, half + 1)
        ax.vlines(edges, -half, half, color=GRID, lw=0.6)
        ax.hlines(edges, -half, half, color=GRID, lw=0.6)
    ax.add_patch(Rectangle((-0.5, -0.5), 1, 1, fill=False, ec="black", lw=1.5))

    if curves is None:
        x, y = spiral_curve(size, **spiral_kwargs)
        curves = [(x, y, dict(color=CURVE, lw=2))]
        ax.plot(0, 0, "o", color=CURVE, ms=4)
    for x, y, kw in curves:
        ax.plot(x, y, **kw)

    if annotate:
        c = (size - 1) / 2
        for (i, j), v in np.ndenumerate(values):
            if v != 0:
                ax.text(j - c, c - i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                        color="black", bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.6))

    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal")
    every = 1 if size <= 21 else max(1, (size - 1) // 8)
    idx = np.arange(0, size, every)
    ticks = idx - (size - 1) / 2
    ax.set_xticks(ticks, labels=[str(j) for j in idx], fontsize=6)
    ax.set_yticks(ticks, labels=[str(size - 1 - i) for i in idx], fontsize=6)
    ax.set_xlabel("col", fontsize=8)
    ax.set_ylabel("row", fontsize=8)
    ax.set_title(title, fontsize=10)
    return im


def describe(growth, mode, a):
    b = spiral_b(growth, mode)
    return (f"r = {a:g}·e^({b:.4g}θ)  |  ×{math.exp(math.pi / 2 * b):.4g} per quarter turn, "
            f"×{math.exp(2 * math.pi * b):.4g} per turn")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, default=15)
    p.add_argument("--growth", type=float, default=2.0)
    p.add_argument("--mode", choices=["per_quarter_turn", "per_turn", "b"], default="per_quarter_turn",
                   help="r multiplies by GROWTH each quarter turn / each turn; b: r = a*exp(GROWTH*theta)")
    p.add_argument("--a", type=float, default=1.0, help="radius at theta = 0 (before rotation)")
    p.add_argument("--rotation", type=float, default=0.0, help="degrees, counterclockwise")
    p.add_argument("--clockwise", action="store_true")
    p.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    p.add_argument("--show", action="store_true")
    args = p.parse_args(argv)

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    common = dict(a=args.a, rotation=math.radians(args.rotation), clockwise=args.clockwise)
    main_kw = dict(growth=args.growth, growth_mode=args.mode, **common)

    lengths = spiral_arc_lengths(args.size, **main_kw)
    onehot = (lengths > 0).astype(float)
    binary = ListedColormap(["white", FILL])

    n = args.size
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), constrained_layout=True)
    fig.suptitle(f"Log-spiral kernel {n}x{n}  —  {describe(args.growth, args.mode, args.a)}"
                 f"{'  (clockwise)' if args.clockwise else ''}"
                 f"{f'  rotated {args.rotation:g}°' if args.rotation else ''}", fontsize=12)

    draw_panel(axes[0], n, onehot, main_kw, f"one-hot kernel: {int(onehot.sum())} of {n*n} pixels = 1",
               binary, 0, 1)
    im = draw_panel(axes[1], n, lengths, main_kw, "arc length of spiral inside each pixel (px)",
                    "Blues", 0, max(lengths.max(), 1e-9), annotate=n <= 21)
    fig.colorbar(im, ax=axes[1], shrink=0.75)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"spiral_{n}x{n}_g{args.growth:g}_{args.mode}.png"
    fig.savefig(path, dpi=130)

    print(f"One-hot kernel ({n}x{n}, {int(onehot.sum())} ones):")
    for row in onehot.astype(int):
        print("  " + " ".join("#" if v else "." for v in row))
    thin = [(i, j, lengths[i, j]) for i, j in zip(*np.nonzero((lengths > 0) & (lengths < 0.1)))]
    if thin:
        print("Pixels the spiral only clips (< 0.1 px of curve):")
        for i, j, v in thin:
            print(f"  [row {i:2d}, col {j:2d}]  {v:.3f} px")
    print(f"figure saved: {path}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
