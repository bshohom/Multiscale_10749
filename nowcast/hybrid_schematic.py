"""Schematic of the hybrid nowcaster on a real storm, as SVG (plus a PNG preview).

    python -m nowcast.hybrid_schematic
        -> nowcast/outputs/figures/slides_updated/schematics/hybrid_schematic.svg (short labels),
           hybrid_schematic_nolabels.svg, hybrid_schematic.png (preview)

Pipeline drawn (nowcast/models.py, HybridUNet):
    observed frames (t-60 ... t0)  --Lucas-Kanade on the last 4 frames-->  motion field
    motion field  --semi-Lagrangian advection of t0-->  optical-flow forecast (12 frames; +30 min shown)
    [optical-flow forecast, observed frames] (25 channels)  -->  U-Net  -->  correction
    hybrid forecast = optical-flow forecast + correction   (U-Net head initialised at zero: starts as optical flow)

Data: the deck's "representative" window (sample_forecasts.npz, seed-0 hybrid). The correction panel is
hybrid - optical flow at +30 min, which is exactly the U-Net's output there before the final clamp to 0-255.
Arrows on the motion field are the 30-min displacement (6 x the 5-min vector), in the image's own km.
"""
import ast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch

from nowcast import slide_figures as sf
from nowcast.slide_figures import AXIS, C, DIV, GRAY, INK, INK2, SURF

OUT = sf.FIG / "schematics"
CASE, LEAD = "representative", 5  # +30 min
W, H = 13.6, 6.2  # figure inches
P = 2.0  # panel side, inches
plt.rcParams["svg.fonttype"] = "none"  # keep text editable in the SVG


def fx(x_in):
    return x_in / W


def fy(y_in):
    return y_in / H


def panel_ax(fig, x, y, s=P):
    ax = fig.add_axes([fx(x), fy(y), fx(s), fy(s)])
    sf.frame_axes(ax)
    return ax


def arrow(fig, a, b, color=INK2, rad=0.0, lw=1.6):
    fig.patches.append(FancyArrowPatch((fx(a[0]), fy(a[1])), (fx(b[0]), fy(b[1])), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=14, color=color, lw=lw,
                                       connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2, zorder=5))


def label(fig, x, y, text, labels, **kw):
    if labels:
        fig.text(fx(x), fy(y), text, ha="center", va="top", fontsize=10, color=INK2, **kw)


def unet_icon(fig, x, y, w, h, color):
    """Encoder bars stepping down, decoder bars stepping up, skip connections across."""
    ax = fig.add_axes([fx(x), fy(y), fx(w), fy(h)])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    levels = [(5.6, 3.2), (4.5, 2.4), (3.4, 1.6), (2.4, 0.9)]  # (top, height) per depth
    xs_enc = [0.4, 1.6, 2.8, 4.0]
    xs_dec = [8.8, 7.6, 6.4]
    bw = 0.75
    for i, (top, hh) in enumerate(levels):
        ax.add_patch(FancyBboxPatch((xs_enc[i], top - hh), bw, hh, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=color, ec="none", alpha=0.35 + 0.15 * i))
    for i, (top, hh) in enumerate(levels[:3]):
        ax.add_patch(FancyBboxPatch((xs_dec[i], top - hh), bw, hh, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=color, ec="none", alpha=0.35 + 0.15 * i))
        yc = top - hh / 2
        ax.annotate("", (xs_dec[i] - 0.05, yc), (xs_enc[i] + bw + 0.05, yc),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, ls=(0, (3, 2)), mutation_scale=9))
    return ax


def build(labels=True):
    s, cases = sf.samples()
    from pysteps import motion
    inp, truth = s[f"{CASE}_input"], s[f"{CASE}_truth"]
    of, hyb = s[f"{CASE}_optflow"].astype(float), s[f"{CASE}_hybrid"].astype(float)
    vel = motion.get_method("LK")(inp[-4:].astype(np.float64))
    box = sf.crop_box(truth[LEAD])
    y0, x0 = box[0].start, box[1].start

    fig = plt.figure(figsize=(W, H))
    top, bot = 3.75, 0.55
    # 1. observed frames: t-10, t-5 behind t0
    for k, (dx, dy) in enumerate([(0.36, 0.36), (0.18, 0.18), (0.0, 0.0)]):
        ax = panel_ax(fig, 0.25 + dx, top + dy - 0.36 + 0.18)
        sf.show(ax, inp[-3 + k], box)
    a_c = (0.25 + P / 2, top - 0.18)
    label(fig, 0.25 + P / 2 + 0.18, top - 0.25, "Observed, t₋₆₀ … t₀", labels)
    # 2. motion field
    xb = 3.25
    ax = panel_ax(fig, xb, top)
    ax.imshow(np.where(inp[-1][box] >= 16, 1.0, np.nan), cmap=plt.matplotlib.colors.ListedColormap(["#e4e4e4"]),
              interpolation="nearest")
    g = 16
    yy, xx = np.mgrid[g // 2:192:g, g // 2:192:g]
    ax.quiver(xx, yy, 6 * vel[0][y0 + yy, x0 + xx], 6 * vel[1][y0 + yy, x0 + xx], angles="xy", scale_units="xy",
              scale=1, color=C["optflow"], width=0.008, headwidth=3.5, headlength=4)
    ax.set_xlim(-0.5, 191.5)
    ax.set_ylim(191.5, -0.5)
    label(fig, xb + P / 2, top - 0.08, "Motion field", labels)
    # 3. optical-flow forecast
    xc = 6.0
    ax = panel_ax(fig, xc, top)
    sf.show(ax, of[LEAD], box, sf.csi_field(of[LEAD], truth[LEAD]))
    label(fig, xc + P / 2, top - 0.08, "Advected, +30 min", labels)
    # 4. U-Net
    xu, wu, hu = 3.2, 2.4, 1.55
    unet_icon(fig, xu, bot + 0.25, wu, hu, C["hybrid"])
    label(fig, xu + wu / 2, bot + 0.18, "U-Net", labels, fontweight="bold")
    # 5. correction
    xe = 6.0
    ax = panel_ax(fig, xe, bot)
    d = (hyb[LEAD] - of[LEAD])[box]
    v = float(np.percentile(np.abs(d), 99.5))
    im = ax.imshow(d, cmap=DIV, norm=TwoSlopeNorm(0, -v, v), interpolation="nearest")
    label(fig, xe + P / 2, bot - 0.08, "Correction, +30 min", labels)
    cax = fig.add_axes([fx(xe + P + 0.1), fy(bot), fx(0.09), fy(P * 0.55)], label="<colorbar>")
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("ΔVIL (pixel value)", color=INK2, fontsize=9)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8)
    # 6. sum node
    plus = (9.0, top + P / 2)
    fig.patches.append(Ellipse((fx(plus[0]), fy(plus[1])), 0.44 / W, 0.44 / H, transform=fig.transFigure, fc=SURF,
                               ec=INK2, lw=1.4, zorder=6))
    fig.text(fx(plus[0]), fy(plus[1]), "+", ha="center", va="center", fontsize=16, color=INK, zorder=7)
    # 7. hybrid forecast and observation
    xf = 9.75
    ax = panel_ax(fig, xf, top)
    sf.show(ax, hyb[LEAD], box, sf.csi_field(hyb[LEAD], truth[LEAD]))
    label(fig, xf + P / 2, top - 0.08, "Hybrid, +30 min", labels)
    ax = panel_ax(fig, xf, bot)
    sf.show(ax, truth[LEAD], box)
    label(fig, xf + P / 2, bot - 0.08, "Observed, +30 min", labels)
    sm = plt.cm.ScalarMappable(cmap=sf.VIL_CMAP, norm=sf.VIL_NORM)
    cax = fig.add_axes([fx(xf + P + 0.12), fy(bot), fx(0.09), fy(top + P - bot)], label="<colorbar>")
    cb = fig.colorbar(sm, cax=cax, ticks=sf.THR)
    cb.set_label("VIL (pixel value)", color=INK2)
    cb.outline.set_visible(False)

    # arrows
    yc = top + P / 2
    arrow(fig, (0.25 + P + 0.4, yc), (xb - 0.05, yc), color=C["optflow"])  # frames -> motion
    arrow(fig, (xb + P + 0.05, yc), (xc - 0.05, yc), color=C["optflow"])  # motion -> advected
    arrow(fig, (xc + P + 0.05, yc), (plus[0] - 0.25, yc), color=INK2)  # advected -> +  (residual path)
    arrow(fig, (plus[0] + 0.25, yc), (xf - 0.05, yc), color=INK2)  # + -> hybrid
    arrow(fig, (xc + 0.35, top - 0.45), (xu + wu - 0.15, bot + hu + 0.2), color=C["hybrid"], rad=0.0)  # advected -> U-Net
    arrow(fig, (0.25 + P / 2, top - 0.45), (xu + 0.1, bot + hu * 0.75), color=C["hybrid"], rad=0.25)  # observed -> U-Net
    arrow(fig, (xu + wu + 0.05, bot + P / 2), (xe - 0.05, bot + P / 2), color=C["hybrid"])  # U-Net -> correction
    arrow(fig, (xe + P + 0.05, bot + P * 0.8), (plus[0], yc - 0.25), color=C["hybrid"], rad=0.3)  # correction -> +
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for labels, name in ((True, "hybrid_schematic"), (False, "hybrid_schematic_nolabels")):
        fig = build(labels)
        fig.savefig(OUT / f"{name}.svg", bbox_inches=None)
        if labels:
            fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches=None)
        plt.close(fig)
        print("wrote", (OUT / f"{name}.svg").relative_to(sf.ROOT))


if __name__ == "__main__":
    main()
