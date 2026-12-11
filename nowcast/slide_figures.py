"""Slide figures for the full-training-set results (3 seeds of every U-Net family and the FNO, the hybrid, the
wide spiral): every candidate figure of the four stories, plus slide-ready equation images.

    python -m nowcast.sample_cases      # once: forecasts for the example windows (CPU)
    python -m nowcast.slide_figures     # -> nowcast/outputs/figures/slides_updated/*.png, equations/*.png,
                                        #    leaderboard.csv, numbers.json

Figures carry data only: axes with units, legends, model names. No titles or explanatory text; the claims,
talking points, caveats and scale choices for each figure are in nowcast/outputs/figures/slides_updated/NOTES.md.
(nowcast/outputs/figures/slides/ is the earlier, seed-0 snapshot and is not rewritten.)

Conventions: linear axes unless the data span two or more decades (spectra wavelength, parameter count,
compute); line charts start at the y axis (no margin before the first point); legends sit above the
plot area, outside every axis. Seeds are pooled where they exist (<run>, <run>-s1, <run>-s2): lines show the
seed mean, and seed ranges are drawn where they matter. Colour follows the model in every figure (validated
palette order): spiral U-Net blue, optical flow orange, plain U-Net aqua, Hermite U-Net yellow, FNO magenta,
Earthformer green, hybrid violet, persistence and published models gray. Example fields use SEVIR's VIL
colour scale, whose level boundaries include the CSI thresholds 16, 74, 133, 160, 181 and 219.

CSI comes in two aggregations here. "Pooled" is Earthformer's (hits, misses and false alarms summed over
windows, pixels and all 12 lead times, then divided), used for every headline number. "Per-lead" is the
CSI of each lead time; its mean over the 12 leads is reported where the two disagree.
"""
import ast
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "nowcast" / "outputs"
RUNS = ROOT / "runs" / "nowcast"
FIG = OUT / "figures" / "slides_updated"
EQ = FIG / "equations"

INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
GRAY = "#9c9c9c"
C = dict(spiral="#257de0", optflow="#f47230", plain="#00b894", hermite="#f2a600", fno="#ee7fac",
         earthformer="#008a17", hybrid="#6a4ce2", hybrid_spiral="#9887ef", persistence=GRAY,
         spiral_wide="#1757ac")
LABEL = dict(spiral="Spiral U-Net", optflow="Optical flow", plain="Plain U-Net", hermite="Hermite U-Net",
             fno="FNO", earthformer="Earthformer (ours)", persistence="Persistence",
             spiral_wide="Spiral U-Net 7.8M", hybrid="Hybrid U-Net", hybrid_spiral="Hybrid spiral U-Net")
RUN = dict(spiral="unet-spiral_full", optflow="optflow", plain="unet-plain_full", hermite="unet-hermite_full",
           fno="fno_full", persistence="persistence", spiral_wide="unet-spiral_w64_full",
           hybrid="unet-hybrid_full", hybrid_spiral="unet-hybrid_spiral_full",
           earthformer="earthformer_half_full", plain_sub="unet-plain", hermite_sub="unet-hermite")
THR = [16, 74, 133, 160, 181, 219]
LEADS = np.arange(5, 65, 5)

# Earthformer Table 6 (arXiv 2207.05833v2), checked against the PDF; compute read as G multiply-adds; Earthformer's
# parameter count is the released code's (8.66 M; the paper prints 15.1 M).
PUBLISHED = {  # name: (params M, G mult-adds, CSI-M, CSI-219, CSI-181, MSE x1e3)
    "UNet": (16.6, 33, 0.3593, 0.0577, 0.1580, 4.1119),
    "ConvLSTM": (14.0, 527, 0.4185, 0.1288, 0.2482, 3.7532),
    "PredRNN": (46.6, 328, 0.4080, 0.1312, 0.2324, 3.9014),
    "PhyDNet": (13.7, 701, 0.3940, 0.1288, 0.2309, 4.8165),
    "E3D-LSTM": (35.6, 523, 0.4038, 0.1239, 0.2270, 4.1702),
    "Rainformer": (184.0, 170, 0.3661, 0.0831, 0.1670, 4.0272),
    "Earthformer": (8.66, 224, 0.4419, 0.1791, 0.2848, 3.6957),
}
# G multiply-adds per 384 x 384 forecast (torch FlopCounterMode / 2). The hybrids also need the optical-flow
# forecast, which runs on the CPU (about 1.7 core-seconds per forecast) and is not counted here.
GMACS = dict(plain=6.10, hermite=54.94, spiral=6.29, fno=0.28, spiral_wide=24.47, earthformer=56.19,
             hybrid=6.23, hybrid_spiral=6.42)

# Related work placed on 4g/4h (SEVIR, 13 -> 12 frames, 384 x 384, thresholds 16-219; NOTES.md has the sources).
# CSI-M from CasCast Table 2 (arXiv 2402.04290v1; probabilistic models scored on 10-member ensembles), which also
# re-scores Earthformer's official checkpoint at 0.4310 (vs 0.4419 in Earthformer's own Table 6): an offset between
# the two papers' evaluations. Params / compute: SimVP and CasCast from exPreCast Table 2 (arXiv 2602.05204v1,
# "Flops(G)", unit not defined there); NowcastNet counted here (layer stack re-typed from the published
# architecture, 13 -> 12 frames at 384 x 384, one ensemble member, FlopCounterMode / 2; discriminator excluded).
# exPreCast (ICLR 2026), AlphaPre (CVPR 2025) and AFNO: everything from exPreCast Table 2, whose SEVIR rows for
# ConvLSTM, PhyDNet, SimVP, Earthformer and CasCast are CasCast's, i.e. the same evaluation.
RELATED = {  # name: (params M, G mult-adds, CSI-M)
    "SimVP": (2.3, 132, 0.4153),
    "NowcastNet": (33.8, 154.2, 0.4152),
    "CasCast": (392.9, 4567, 0.4401),
    "exPreCast": (32.0, 208, 0.4179),
    "AlphaPre": (32.4, 5437, 0.3996),
    "AFNO": (63.3, 142, 0.3613),
}
EARTHFORMER_CASCAST_EVAL = 0.4310

# SEVIR VIL colour scale (Veillette et al. 2020, sevir display utilities); below 16 is left blank.
VIL_LEVELS = [16, 31, 59, 74, 100, 133, 160, 181, 219, 255]
VIL_COLS = ["#4d4d4d", "#28be28", "#199619", "#0a690a", "#0a4b0a", "#f5f500", "#edac00", "#f06e00", "#a00000"]
VIL_CMAP = ListedColormap(VIL_COLS)
VIL_CMAP.set_under(SURF)
VIL_CMAP.set_over("#e700ff")
VIL_NORM = BoundaryNorm(VIL_LEVELS, VIL_CMAP.N)

NUM = {}  # numbers quoted in NOTES.md, written to numbers.json


# ---------------------------------------------------------------------------------------------- data
SUFFIXES = ("", "-s1", "-s2")


def load(stem):
    out = []
    for suffix in SUFFIXES:
        f = OUT / f"{stem}{suffix}_test-full.json"
        if f.exists():
            out.append(json.loads(f.read_text()))
    return out


def load_counts(stem):
    """Per-seed (hits, misses, false) summed over windows: each (6 thresholds, 12 leads), pixel scale."""
    out = []
    for suffix in SUFFIXES:
        f = OUT / f"{stem}{suffix}_test-full.npz"
        if f.exists():
            z = np.load(f)
            out.append(tuple(z[a].sum(0).astype(float) for a in ("hits", "misses", "false")))
    return out


def arr(rs, key, pool=0):
    return np.mean([np.array(r[key][pool]) for r in rs], 0)


def summ(rs, key):
    v = [r["summary"][key] for r in rs]
    return float(np.mean(v)), (float(np.min(v)), float(np.max(v)))


def pooled_csi(h, m, f, t):
    return h[t].sum() / (h[t] + m[t] + f[t]).sum()


def perlead_csi(h, m, f, t):
    return h[t] / np.maximum(h[t] + m[t] + f[t], 1)


def log_curve(run):
    f = RUNS / run / "log.txt"
    if not f.exists():
        return None
    rows = re.findall(r"epoch\s+(\d+)/(\d+)\s+train MSE x1e3 ([\d.]+)\s+val MSE x1e3 ([\d.]+)\s+val CSI-M ([\d.]+)"
                      r".*?(\*?)\s*$", f.read_text(), flags=re.M)
    if not rows:
        return None
    a = np.array([[float(x) for x in r[:5]] for r in rows])
    if len(a) < int(a[0, 1]):
        return None  # still training
    best = max(i for i, r in enumerate(rows) if r[5] == "*")
    return dict(epoch=a[:, 0], total=int(a[0, 1]), train=a[:, 2], val=a[:, 3], csi=a[:, 4], best=int(a[best, 0]))


R = {k: load(v) for k, v in RUN.items()}
K = {k: load_counts(v) for k, v in RUN.items() if k not in ("plain_sub", "hermite_sub")}
HAVE = {k for k, v in R.items() if v}


def nseeds(k):
    return len(R[k])


# --------------------------------------------------------------------------------------------- style
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.minor.size": 0, "ytick.minor.size": 0,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": SURF, "figure.facecolor": SURF,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
    "axes.xmargin": 0, "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 1.8,
    "lines.markersize": 6, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.12,
    "mathtext.fontset": "dejavusans",
})
DIV = LinearSegmentedColormap.from_list("red_gray_blue", ["#ec4647", "#efefef", "#257de0"])


def line(ax, x, y, key, marker=True, **kw):
    ax.plot(x, y, color=C[key], lw=1.8, marker="o" if marker else None, markeredgecolor=SURF, markeredgewidth=1.3,
            ms=5.5, clip_on=False, zorder=3, **kw)


def seed_band(ax, x, key, fn):
    """Shade the min-max over seeds of fn(result) (an array over x) when the model has more than one seed."""
    if nseeds(key) > 1:
        v = np.array([fn(r) for r in R[key]])
        ax.fill_between(x, v.min(0), v.max(0), color=C[key], alpha=0.16, lw=0, zorder=2)


def top_legend(fig, handles, labels, titled=True):
    """One legend row above every axis (above the axes titles when there are any): never overlaps data."""
    h = fig.get_figheight()
    top = max(a.get_position().y1 for a in fig.axes if a.get_label() != "<colorbar>")
    left = min(a.get_position().x0 for a in fig.axes)
    width = fig.get_figwidth() * (max(a.get_position().x1 for a in fig.axes) - left)
    chars = sum(len(s) for s in labels) + 5 * len(labels)
    ncol = len(labels) if chars * 0.075 < width else int(np.ceil(len(labels) / 2))
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(left - 0.01, top + (0.3 if titled else 0.06) / h),
               ncol=ncol, frameon=False, fontsize=9, handlelength=1.8, columnspacing=1.4)


def handles_for(keys, marker=True):
    return [Line2D([], [], color=C[k], lw=2, marker="o" if marker else None, markeredgewidth=0, ms=5.5)
            for k in keys], [LABEL[k] + (f" ({nseeds(k)} seeds)" if k in HAVE and nseeds(k) > 1 else "")
                             for k in keys]


def save(fig, name, folder=None):
    folder = folder or FIG
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png")
    plt.close(fig)
    print("wrote", (folder / f"{name}.png").relative_to(ROOT))


def lead_axis(ax, ticks=(5, 10, 20, 30, 40, 50, 60)):
    ax.set_xlim(5, 60)
    ax.set_xticks(list(ticks))
    ax.set_xlabel("Lead time (min)")


def thr_axis(ax):
    ax.set_xticks(range(6))
    ax.set_xticklabels([str(t) for t in THR])
    ax.set_xlim(0, 5)
    ax.set_xlabel("VIL threshold")


# ---------------------------------------------------------------------------------- example fields
def samples():
    f = FIG / "sample_forecasts.npz"
    if not f.exists():
        return None, None
    s = np.load(f)
    return s, ast.literal_eval(str(s["cases"]))


def crop_box(field, size=192):
    """size x size px box centred on the intense part of a field, kept inside the 384 x 384 frame."""
    w = (field >= 133).astype(float)
    if w.sum() == 0:
        w = field.astype(float)
    yy, xx = np.indices(field.shape)
    cy, cx = int((yy * w).sum() / w.sum()), int((xx * w).sum() / w.sum())
    y0 = int(np.clip(cy - size // 2, 0, field.shape[0] - size))
    x0 = int(np.clip(cx - size // 2, 0, field.shape[1] - size))
    return slice(y0, y0 + size), slice(x0, x0 + size)


def maxpool(a, p):
    if p == 1:
        return a
    h, w = a.shape
    b = a.reshape(h // p, p, w // p, p).max((1, 3))
    return np.kron(b, np.ones((p, p), a.dtype))


def csi_field(pred, truth, thr=181, pool=1):
    p, t = maxpool(pred, pool) >= thr, maxpool(truth, pool) >= thr
    h, m, f = (p & t).sum(), (~p & t).sum(), (p & ~t).sum()
    return h / max(h + m + f, 1)


def frame_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(AXIS)
        sp.set_linewidth(0.6)
    ax.grid(False)


def show(ax, field, box, score=None):
    ax.imshow(field[box], cmap=VIL_CMAP, norm=VIL_NORM, interpolation="nearest")
    frame_axes(ax)
    if score is not None:
        ax.text(0.03, 0.97, f"{score:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.2", fc=SURF, ec="none", alpha=0.85))


def vil_colorbar(fig, axes):
    sm = plt.cm.ScalarMappable(cmap=VIL_CMAP, norm=VIL_NORM)
    cb = fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.015, ticks=THR)
    cb.set_label("VIL (pixel value)", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.5)


CASE_NAMES = dict(representative="Representative", hybrid_gain="Hybrid gain", optflow_wins="Optical-flow win")


# ============================================================ story 1: move, then correct
def optflow_pipeline(case="representative"):
    """The optical-flow forecast step by step on one storm: tracked features and their vectors, the dense motion
    field, the advected forecast, the observation. Arrows are the 30-min displacement (6 x the 5-min vector), so
    their length is in the image's own km."""
    s, cases = samples()
    if s is None:
        return
    from pysteps import motion
    frames = s[f"{case}_input"][-4:].astype(np.float64)
    xy, uv = motion.get_method("LK")(frames, dense=False)
    vel = motion.get_method("LK")(frames)
    truth = s[f"{case}_truth"]
    box = crop_box(truth[5])
    y0, x0 = box[0].start, box[1].start
    from pysteps.utils.cleansing import decluster
    xyd, uvd = decluster(xy, uv, 20, 1)  # what dense LK interpolates: vectors averaged within 20 px
    speed = np.hypot(*vel) * 1000 / 300  # px (1 km) per 5 min -> m/s
    NUM["optflow_pipeline"] = dict(case=cases[case], n_vectors_tracked=int(len(xy)), n_vectors_declustered=int(len(xyd)),
                                   median_speed_ms=float(np.median(speed)), max_speed_ms=float(speed.max()),
                                   csi181_30=float(csi_field(s[f"{case}_optflow"][5], truth[5])))
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    show(axes[0], s[f"{case}_input"][-1], box)
    inb = (xyd[:, 0] >= x0) & (xyd[:, 0] < x0 + 192) & (xyd[:, 1] >= y0) & (xyd[:, 1] < y0 + 192)
    axes[0].quiver(xyd[inb, 0] - x0, xyd[inb, 1] - y0, 6 * uvd[inb, 0], 6 * uvd[inb, 1], angles="xy",
                   scale_units="xy", scale=1, color=INK, width=0.006, headwidth=3.5, headlength=4)
    axes[0].scatter(xyd[inb, 0] - x0, xyd[inb, 1] - y0, s=9, color=INK, zorder=4)
    show(axes[1], s[f"{case}_input"][-1], box)
    g = 16
    yy, xx = np.mgrid[g // 2:192:g, g // 2:192:g]
    axes[1].quiver(xx, yy, 6 * vel[0][y0 + yy, x0 + xx], 6 * vel[1][y0 + yy, x0 + xx], angles="xy",
                   scale_units="xy", scale=1, color=INK, width=0.005, headwidth=3.5, headlength=4)
    show(axes[2], s[f"{case}_optflow"][5], box, csi_field(s[f"{case}_optflow"][5], truth[5]))
    show(axes[3], truth[5], box)
    for ax, t in zip(axes, ["Tracked features", "Motion field", "Optical flow, +30 min", "Observed, +30 min"]):
        ax.set_title(t, fontsize=9.5)
    fig.subplots_adjust(wspace=0.04)
    vil_colorbar(fig, axes)
    save(fig, "1a_optflow_pipeline")


def seed_strip(name="1b_seed_strip"):
    """Every seed of every model as a dot; the bar is the seed mean."""
    keys = [k for k in ("persistence", "optflow", "fno", "plain", "hermite", "spiral", "spiral_wide",
                        "hybrid_spiral", "hybrid") if k in HAVE]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    for ax, metric in zip(axes, ("CSI-M", "CSI-219")):
        for i, k in enumerate(keys):
            v = [r["summary"][metric] for r in R[k]]
            ax.plot([np.mean(v)] * 2, [i - 0.3, i + 0.3], color=C[k], lw=2.6, solid_capstyle="round", zorder=3)
            ax.scatter(v, [i] * len(v), s=46, color=C[k], edgecolor=SURF, linewidth=1.4, zorder=4)
        pub = PUBLISHED["Earthformer"][2 if metric == "CSI-M" else 3]
        ax.axvline(pub, color=GRAY, lw=1.2, ls=(0, (4, 3)), zorder=1)
        ax.set_xlabel(metric)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(len(keys) - 0.5, -0.5)
    axes[0].set_xlim(0.25, 0.45)
    axes[0].set_xticks([0.25, 0.30, 0.35, 0.40, 0.45])
    axes[1].set_xlim(0.0, 0.19)
    axes[1].set_xticks([0.0, 0.05, 0.10, 0.15])
    axes[0].set_yticks(range(len(keys)))
    axes[0].set_yticklabels([f"{LABEL[k]} ({nseeds(k)})" if k not in ("optflow", "persistence") else LABEL[k]
                             for k in keys], fontsize=9)
    fig.subplots_adjust(wspace=0.16)
    hs = [Line2D([], [], color=INK2, marker="o", lw=0, ms=6, markeredgecolor=SURF),
          Line2D([], [], color=INK2, lw=2.6), Line2D([], [], color=GRAY, lw=1.2, ls=(0, (4, 3)))]
    top_legend(fig, hs, ["One seed", "Seed mean", "Earthformer (published)"], titled=False)
    save(fig, name)


def heatmaps(models=("plain", "hybrid"), pools=(0,), name="1c_csi_vs_optflow_heatmap"):
    nr, nc = len(pools), len(models)
    fig, axes = plt.subplots(nr, nc, figsize=(5.2 * nc, 2.7 * nr + 0.3), squeeze=False)
    diffs = {(p, m): arr(R[m], "csi", p) - arr(R["optflow"], "csi", p) for p in pools for m in models}
    v = max(abs(d).max() for d in diffs.values())
    norm = TwoSlopeNorm(0, -v, v)
    for i, p in enumerate(pools):
        for j, m in enumerate(models):
            ax = axes[i, j]
            ax.grid(False)
            im = ax.imshow(diffs[p, m], cmap=DIV, norm=norm, aspect="auto", origin="lower",
                           extent=(2.5, 62.5, -0.5, 5.5))
            ax.set_xticks([5, 10, 20, 30, 40, 50, 60])
            ax.set_yticks(range(6))
            ax.set_yticklabels([str(t) for t in THR])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(f"{LABEL[m]}{' (seed mean)' if nseeds(m) > 1 else ''} − optical flow")
            if j == 0:
                ax.set_ylabel("VIL threshold" if nr == 1 else f"{[1, 4, 16][p]} km\nVIL threshold")
            if i == nr - 1:
                ax.set_xlabel("Lead time (min)")
    NUM[name] = {f"{m}@{[1, 4, 16][p]}km": dict(min=float(d.min()), max=float(d.max()), n_negative=int((d < 0).sum()))
                 for (p, m), d in diffs.items()}
    fig.subplots_adjust(right=0.87, hspace=0.3, wspace=0.15)
    cax = fig.add_axes([0.9, 0.2, 0.014, 0.6], label="<colorbar>")
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("ΔCSI", color=INK2)
    cb.outline.set_visible(False)
    save(fig, name)


def examples_30min():
    s, cases = samples()
    if s is None:
        return
    models = ("optflow", "plain", "hybrid")
    fig, axes = plt.subplots(len(cases), 5, figsize=(11.5, 2.35 * len(cases)))
    NUM["examples_30min"] = {}
    for i, (case, info) in enumerate(cases.items()):
        truth = s[f"{case}_truth"][5]
        box = crop_box(truth)
        show(axes[i, 0], s[f"{case}_input"][-1], box)
        show(axes[i, 1], truth, box)
        NUM["examples_30min"][case] = dict(info)
        for j, m in enumerate(models):
            sc = csi_field(s[f"{case}_{m}"][5], truth)
            NUM["examples_30min"][case][m] = float(sc)
            show(axes[i, 2 + j], s[f"{case}_{m}"][5], box, sc)
        axes[i, 0].set_ylabel(f"{CASE_NAMES.get(case, case)}\n{info['date']}", color=INK2, fontsize=9)
    for j, t in enumerate(["Observed, now", "Observed, +30 min", "Optical flow", "Plain U-Net", "Hybrid U-Net"]):
        axes[0, j].set_title(t, fontsize=9.5)
    fig.subplots_adjust(wspace=0.04, hspace=0.06)
    vil_colorbar(fig, axes)
    save(fig, "1d_examples_30min")


def learned_correction(case="representative"):
    """What the hybrid's U-Net adds to optical flow: OF, the correction (hybrid - OF), the hybrid, the truth."""
    s, cases = samples()
    if s is None:
        return
    li = [1, 5, 11]
    truth = s[f"{case}_truth"]
    box = crop_box(truth[5])
    of, hy = s[f"{case}_optflow"].astype(float), s[f"{case}_hybrid"].astype(float)
    corr = hy - of
    v = float(np.percentile(abs(corr[li][(slice(None),) + box]), 99.5))
    v = max(25, 25 * np.ceil(v / 25))
    fig, axes = plt.subplots(4, len(li), figsize=(7.6, 9.6))
    stats = {}
    for j, l in enumerate(li):
        show(axes[0, j], s[f"{case}_optflow"][l], box, csi_field(s[f"{case}_optflow"][l], truth[l]))
        im = axes[1, j].imshow(corr[l][box], cmap=DIV, norm=TwoSlopeNorm(0, -v, v), interpolation="nearest")
        frame_axes(axes[1, j])
        show(axes[2, j], s[f"{case}_hybrid"][l], box, csi_field(s[f"{case}_hybrid"][l], truth[l]))
        show(axes[3, j], truth[l], box)
        axes[0, j].set_title(f"+{LEADS[l]} min", fontsize=9.5)
        heavy = of[l] >= 181
        stats[int(LEADS[l])] = dict(mean_corr_where_of_ge181=float(corr[l][heavy].mean()) if heavy.any() else None,
                                    mean_corr_where_of_lt16=float(corr[l][of[l] < 16].mean()),
                                    max_of=float(of[l].max()), max_hybrid=float(hy[l].max()), max_truth=float(truth[l].max()))
    NUM["learned_correction"] = dict(case=cases[case], by_lead=stats)
    for i, n in enumerate(["Optical flow", "Correction", "Hybrid U-Net", "Observed"]):
        axes[i, 0].set_ylabel(n, color=INK2, fontsize=9.5)
    fig.subplots_adjust(wspace=0.04, hspace=0.05, right=0.86)

    def cax_for(rows):
        y0 = min(axes[r, -1].get_position().y0 for r in rows)
        y1 = max(axes[r, -1].get_position().y1 for r in rows)
        x1 = axes[0, -1].get_position().x1
        return fig.add_axes([x1 + 0.015, y0, 0.018, y1 - y0], label="<colorbar>")

    for rows, mappable, label, ticks in (
            ([0], plt.cm.ScalarMappable(cmap=VIL_CMAP, norm=VIL_NORM), "VIL", THR),
            ([1], im, "Hybrid − optical flow", None),
            ([2, 3], plt.cm.ScalarMappable(cmap=VIL_CMAP, norm=VIL_NORM), "VIL (pixel value)", THR)):
        cb = fig.colorbar(mappable, cax=cax_for(rows), ticks=ticks)
        cb.set_label(label, color=INK2)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=8)
    save(fig, "1e_learned_correction")


def leaderboard():
    rows = []
    for k in ("hybrid", "hybrid_spiral", "spiral_wide", "spiral", "hermite", "plain", "fno", "earthformer", "optflow",
              "persistence"):
        if k not in HAVE:
            continue
        rs = R[k]
        p = rs[0].get("params")
        cm = summ(rs, "CSI-M")
        rows.append(dict(model=LABEL[k] + ("" if k in ("optflow", "persistence", "earthformer") else " (ours)"),
                         params=None if p is None else p / 1e6, gmacs=GMACS.get(k), mse=summ(rs, "MSE x1e3")[0],
                         csim=cm[0], rng=cm[1] if nseeds(k) > 1 else None, c219=summ(rs, "CSI-219")[0],
                         c181=summ(rs, "CSI-181")[0], seeds=nseeds(k), ours=True))
    for n, (p, g, cm, c219, c181, mse) in PUBLISHED.items():
        rows.append(dict(model=n + " (published)", params=p, gmacs=g, mse=mse, csim=cm, rng=None, c219=c219,
                         c181=c181, seeds=None, ours=False))
    rows.sort(key=lambda r: -r["csim"])
    hdr = ["Model", "Params (M)", "Compute (G)", "MSE (×10⁻³)", "CSI-M", "Seed range", "CSI-219", "CSI-181", "Seeds"]
    with open(FIG / "leaderboard.csv", "w") as f:
        f.write("Model,Params (M),Compute (G mult-adds),MSE (x1e-3),CSI-M (seed mean),CSI-M seed min,CSI-M seed max,"
                "CSI-219,CSI-181,Seeds\n")
        for r in rows:
            lo, hi = r["rng"] or ("", "")
            f.write(",".join("" if x is None else str(x) for x in [r["model"], r["params"], r["gmacs"], f"{r['mse']:.4f}",
                                               f"{r['csim']:.4f}", lo, hi, f"{r['c219']:.4f}", f"{r['c181']:.4f}",
                                               r["seeds"] or ""]) + "\n")
    fig, ax = plt.subplots(figsize=(10.6, 0.33 * len(rows) + 0.45))
    fig.subplots_adjust(top=0.98, bottom=0.02, left=0.01, right=0.99)
    ax.axis("off")
    cols = [0.0, 0.355, 0.455, 0.565, 0.645, 0.775, 0.855, 0.935, 1.0]
    best = {k: max(r[k] for r in rows) for k in ("csim", "c219", "c181")}
    best["mse"] = min(r["mse"] for r in rows)
    n = len(rows) + 1
    dy = 1.0 / n
    y = 1 - dy / 2
    for x, h in zip(cols, hdr):
        ax.text(x, y, h, transform=ax.transAxes, fontsize=9, color=INK2, fontweight="bold",
                ha="left" if x == 0 else "right", va="center")
    ax.plot([0, 1], [y - dy / 2, y - dy / 2], color=AXIS, lw=0.8, transform=ax.transAxes, clip_on=False)
    for r in rows:
        y -= dy
        cells = [r["model"], "—" if r["params"] is None else f"{r['params']:.2f}",
                 "—" if r["gmacs"] is None else f"{r['gmacs']:.1f}", f"{r['mse']:.3f}", f"{r['csim']:.3f}",
                 "" if r["rng"] is None else f"{r['rng'][0]:.3f}–{r['rng'][1]:.3f}",
                 f"{r['c219']:.3f}", f"{r['c181']:.3f}", "" if r["seeds"] is None else str(r["seeds"])]
        keys = [None, None, None, "mse", "csim", None, "c219", "c181", None]
        for x, c, k in zip(cols, cells, keys):
            hl = k is not None and abs(r[k] - best[k]) < 1e-9
            ax.text(x, y, c, transform=ax.transAxes, fontsize=9, color=INK, va="center",
                    fontweight="bold" if (hl or (x == 0 and r["ours"])) else "normal", ha="left" if x == 0 else "right")
        ax.plot([0, 1], [y - dy / 2, y - dy / 2], color=GRID, lw=0.5, transform=ax.transAxes, clip_on=False)
    save(fig, "1f_leaderboard")


# ============================================================ story 2: what pooled CSI hides
def csi_by_lead(name="2a_csi_by_lead"):
    keys = [k for k in ("persistence", "optflow", "plain", "spiral", "hybrid") if k in HAVE]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=False)
    for ax, ti in zip(axes, (4, 5)):
        for key in keys:
            seed_band(ax, LEADS, key, lambda r: np.array(r["csi"][0])[ti])
            line(ax, LEADS, arr(R[key], "csi")[ti], key)
        ax.set_title(f"VIL ≥ {THR[ti]}")
        lead_axis(ax)
        ax.set_ylim(0, 0.6 if ti == 4 else 0.5)
    axes[0].set_ylabel("CSI")
    top_legend(fig, *handles_for(keys))
    save(fig, name)


def bias_by_lead(name="2b_bias_by_lead"):
    keys = [k for k in ("optflow", "plain", "spiral", "hybrid") if k in HAVE]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    NUM[name] = {}
    for ax, ti in zip(axes, (0, 4, 5)):
        for key in keys:
            seed_band(ax, LEADS, key, lambda r: np.array(r["bias"][0])[ti])
            b = arr(R[key], "bias")[ti]
            line(ax, LEADS, b, key, marker=False)
            NUM[name][f"{key}@{THR[ti]}"] = dict(lead5=float(b[0]), lead30=float(b[5]), lead60=float(b[11]))
        ax.axhline(1, color=INK2, lw=0.8)
        ax.set_ylim(0, 1.3)
        lead_axis(ax, (5, 20, 40, 60))
        ax.set_title(f"VIL ≥ {THR[ti]}")
    axes[0].set_ylabel("Frequency bias")
    top_legend(fig, *handles_for(keys, marker=False))
    save(fig, name)


def counts_by_lead(ti=5, name="2c_counts_by_lead"):
    """Hits, false alarms and misses at VIL >= 219 per lead time (summed over all test windows and pixels)."""
    keys = [k for k in ("optflow", "plain", "spiral", "hybrid") if k in HAVE]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    NUM[name] = {}
    for ax, (part, idx) in zip(axes, (("Hits", 0), ("False alarms", 2), ("Misses", 1))):
        for key in keys:
            v = np.array([c[idx][ti] for c in K[key]]) / 1e6
            if len(v) > 1:
                ax.fill_between(LEADS, v.min(0), v.max(0), color=C[key], alpha=0.16, lw=0, zorder=2)
            line(ax, LEADS, v.mean(0), key, marker=False)
            NUM[name][f"{key}:{part}"] = dict(lead5=float(v.mean(0)[0]), lead30=float(v.mean(0)[5]),
                                              lead60=float(v.mean(0)[11]))
        ax.set_title(part)
        lead_axis(ax, (5, 20, 40, 60))
        ax.set_ylim(0, 1.3)
    axes[0].set_ylabel(f"Pixels ≥ {THR[ti]} (millions)")
    top_legend(fig, *handles_for(keys, marker=False))
    save(fig, name)


def silenced_optflow(name="2d_silenced_optflow"):
    """Pooled CSI of optical flow when its forecast above the threshold is switched off after lead L (L = 0: never
    forecast; L = 60: the real optical flow), against the learned models' pooled CSI."""
    keys = [k for k in ("plain", "spiral", "hybrid") if k in HAVE]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    h, m, f = K["optflow"][0]
    NUM[name] = {}
    for ax, ti in zip(axes, (4, 5)):
        Ls = np.arange(0, 13)
        cs = np.array([h[ti][:L].sum() / (h[ti][:L].sum() + m[ti].sum() + h[ti][L:].sum() + f[ti][:L].sum())
                       for L in Ls])
        for key in keys:
            v = [pooled_csi(*c, ti) for c in K[key]]
            if len(v) > 1:
                ax.axhspan(min(v), max(v), color=C[key], alpha=0.16, lw=0, zorder=1)
            ax.axhline(np.mean(v), color=C[key], lw=1.8, zorder=2)
            NUM[name][f"{key}@{THR[ti]}"] = float(np.mean(v))
        ax.plot(Ls * 5, cs, color=C["optflow"], lw=1.8, marker="o", markeredgecolor=SURF, markeredgewidth=1.3,
                ms=5.5, clip_on=False, zorder=3)
        NUM[name][f"optflow_silenced@{THR[ti]}"] = dict(best_L=int(Ls[cs.argmax()] * 5), best=float(cs.max()),
                                                         full=float(cs[-1]))
        ax.set_xlim(0, 60)
        ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
        ax.set_ylim(0, 0.25 if ti == 5 else 0.3)
        ax.set_xlabel("Optical flow forecasts this threshold up to lead (min)")
        ax.set_title(f"VIL ≥ {THR[ti]}")
    axes[0].set_ylabel("Pooled CSI")
    hs, ls = handles_for(["optflow"])
    h2, l2 = handles_for(keys, marker=False)
    top_legend(fig, hs + h2, ["Optical flow, switched off after the lead"] + l2)
    save(fig, name)


def pooled_vs_perlead(name="2e_pooled_vs_perlead"):
    keys = [k for k in ("persistence", "plain", "fno", "hermite", "spiral", "spiral_wide", "hybrid_spiral", "hybrid",
                        "optflow") if k in HAVE]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    NUM[name] = {}
    for ax, ti in zip(axes, (4, 5)):
        for i, k in enumerate(keys):
            pool = np.mean([pooled_csi(*c, ti) for c in K[k]])
            per = np.mean([perlead_csi(*c, ti).mean() for c in K[k]])
            NUM[name][f"{k}@{THR[ti]}"] = dict(pooled=float(pool), perlead=float(per))
            ax.plot([pool, per], [i, i], color=C[k], lw=1.4, zorder=2)
            ax.scatter(pool, i, s=55, color=C[k], edgecolor=SURF, linewidth=1.4, zorder=4)
            ax.scatter(per, i, s=55, facecolor=SURF, edgecolor=C[k], linewidth=1.8, zorder=4)
        ax.set_xlabel(f"CSI-{THR[ti]}")
        ax.grid(axis="y", visible=False)
        ax.set_ylim(len(keys) - 0.5, -0.5)
    axes[0].set_xlim(0.05, 0.25)
    axes[0].set_xticks([0.05, 0.10, 0.15, 0.20, 0.25])
    axes[1].set_xlim(0.0, 0.15)
    axes[1].set_xticks([0.0, 0.05, 0.10, 0.15])
    axes[0].set_yticks(range(len(keys)))
    axes[0].set_yticklabels([LABEL[k] for k in keys], fontsize=9)
    fig.subplots_adjust(wspace=0.16)
    hs = [Line2D([], [], color=INK2, marker="o", lw=0, ms=7, markeredgecolor=SURF),
          Line2D([], [], color=INK2, marker="o", lw=0, ms=7, markerfacecolor=SURF, markeredgewidth=1.8)]
    top_legend(fig, hs, ["Pooled over leads (Earthformer's)", "Mean of the 12 per-lead CSIs"], titled=False)
    save(fig, name)


def spectra(keys=("optflow", "hybrid", "spiral", "plain", "fno"), name="2g_power_ratio"):
    keys = [k for k in keys if k in HAVE]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharey=True)
    k = np.array(R["plain"][0]["wavenumber"], float)
    wl = 384.0 / np.maximum(k, 1e-9)
    m = (k >= 2) & (k < 192)  # drop the partial Nyquist ring at 2 km
    NUM[name] = {}
    for ax, li in zip(axes, (0, 5, 11)):
        for key in keys:
            ratio = np.mean([np.array(r["psd_pred"][li]) / np.array(r["psd_true"][li]) for r in R[key]], 0)
            ax.plot(wl[m], ratio[m], color=C[key], lw=1.8, zorder=3)
            NUM[name][f"{key}@+{LEADS[li]}"] = {f"{w}km": float(ratio[np.argmin(abs(wl - w))]) for w in (8, 16, 32)}
        ax.axhline(1, color=INK2, lw=0.8)
        ax.axvspan(4, 2, color="#f0f0f0", zorder=0)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xlim(192, 2)
        ax.set_xticks([192, 100, 50, 20, 10, 5, 2])
        ax.set_xticklabels(["192", "100", "50", "20", "10", "5", "2"])
        ax.set_ylim(0, 1.2)
        ax.set_title(f"+{LEADS[li]} min")
        ax.set_xlabel("Wavelength (km)")
    axes[0].set_ylabel("Power ratio (forecast / observed)")
    top_legend(fig, *handles_for(keys, marker=False))
    save(fig, name)


def example_neighbourhood(case="optflow_wins"):
    s, cases = samples()
    if s is None:
        return
    truth = s[f"{case}_truth"][5]
    box = crop_box(truth)
    cols = [("truth", "Observed"), ("optflow", "Optical flow"), ("plain", "Plain U-Net"), ("hybrid", "Hybrid U-Net")]
    fig, axes = plt.subplots(2, 4, figsize=(9.4, 4.9))
    NUM["example_neighbourhood"] = dict(case=cases[case])
    for i, pool in enumerate((1, 16)):
        for j, (k, name) in enumerate(cols):
            f = s[f"{case}_{k}"][5]
            sc = None if k == "truth" else csi_field(f, truth, pool=pool)
            if sc is not None:
                NUM["example_neighbourhood"][f"{k}@{pool}km"] = float(sc)
            show(axes[i, j], maxpool(f, pool), box, sc)
            if i == 0:
                axes[i, j].set_title(name, fontsize=9.5)
        axes[i, 0].set_ylabel("1 km" if pool == 1 else "16 km max", color=INK2, fontsize=9.5)
    fig.subplots_adjust(wspace=0.04, hspace=0.05)
    vil_colorbar(fig, axes)
    save(fig, "2h_example_neighbourhood")


# ============================================================ story 3: seeds and checkpoint selection
def val_curves(name="3a_val_csi_curves"):
    """Validation CSI-M every epoch, every seed; the ringed dot is the checkpoint kept (lowest validation MSE)."""
    fams = [f for f in ("plain", "hermite", "spiral", "hybrid") if f in HAVE]
    fig, axes = plt.subplots(1, len(fams), figsize=(3.3 * len(fams), 3.5), sharey=True)
    NUM[name] = {}
    for ax, fam in zip(axes, fams):
        for si, suf in enumerate(SUFFIXES):
            c = log_curve(RUN[fam] + suf)
            if c is None:
                continue
            ax.plot(c["epoch"], c["csi"], color=C[fam], lw=1.5, alpha=[1.0, 0.65, 0.4][si], zorder=3)
            b = c["best"] - 1
            ax.scatter(c["epoch"][b], c["csi"][b], s=55, color=C[fam], edgecolor=INK, linewidth=1.2, zorder=5)
            NUM[name][RUN[fam] + suf] = dict(kept_epoch=c["best"], kept_val_csi=float(c["csi"][b]),
                                             max_val_csi=float(c["csi"].max()),
                                             max_epoch=int(c["epoch"][c["csi"].argmax()]),
                                             val_csi_epochs10_30_sd=float(c["csi"][9:].std()),
                                             val_mse_epochs10_30_range=float(np.ptp(c["val"][9:])))
        ax.set_xlim(1, 30)
        ax.set_xticks([1, 10, 20, 30])
        ax.set_ylim(0.25, 0.4)
        ax.set_xlabel("Epoch")
        ax.set_title(LABEL[fam])
    axes[0].set_ylabel("Validation CSI-M")
    hs = [Line2D([], [], color=INK2, lw=1.5, alpha=a) for a in (1.0, 0.65, 0.4)]
    hs.append(Line2D([], [], color=SURF, marker="o", markeredgecolor=INK, markerfacecolor=GRAY, lw=0, ms=7))
    top_legend(fig, hs, ["Seed 0", "Seed 1", "Seed 2", "Kept checkpoint (lowest val MSE)"])
    save(fig, name)


def val_mse_vs_csi(name="3b_val_mse_vs_csi"):
    """Every epoch from 10 on of every full-data run: validation MSE against validation CSI-M."""
    fams = [f for f in ("plain", "hermite", "spiral", "hybrid") if f in HAVE]  # FNO sits at 3.7-4.4, off this range
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    allx, ally = [], []
    for fam in fams:
        for suf in SUFFIXES:
            c = log_curve(RUN[fam] + suf)
            if c is None:
                continue
            x, y = c["val"][9:], c["csi"][9:]
            ax.scatter(x, y, s=22, color=C[fam], alpha=0.75, edgecolor="none", zorder=3)
            if fam != "fno":
                allx += list(x)
                ally += list(y)
    NUM[name] = dict(corr_unet_epochs=float(np.corrcoef(allx, ally)[0, 1]), n=len(allx))
    ax.set_xlim(3.3, 3.7)
    ax.set_ylim(0.32, 0.4)
    ax.set_xlabel("Validation MSE (×10⁻³)")
    ax.set_ylabel("Validation CSI-M")
    hs = [Line2D([], [], color=C[f], marker="o", lw=0, ms=6) for f in fams]
    top_legend(fig, hs, [LABEL[f] for f in fams], titled=False)
    save(fig, name)


def gain_over_plain(name="3c_gain_over_plain"):
    """Seed-mean CSI minus the plain U-Net's seed mean; bars span the model's seed min-max (minus plain's mean)."""
    fig, ax = plt.subplots(figsize=(7.6, 4.1))
    base = np.array([summ(R["plain"], f"CSI-{t}")[0] for t in THR])
    hs, ls = [], []
    lo = np.array([summ(R["plain"], f"CSI-{t}")[1][0] for t in THR]) - base
    hi = np.array([summ(R["plain"], f"CSI-{t}")[1][1] for t in THR]) - base
    ax.fill_between(range(6), lo, hi, color="#e2e2e2", zorder=1, lw=0)
    hs.append(Patch(color="#e2e2e2"))
    ls.append(f"Plain U-Net seed range ({nseeds('plain')})")
    keys = [k for k in ("hybrid", "spiral", "hermite", "fno") if k in HAVE]
    off = dict(hybrid=-0.15, spiral=-0.05, hermite=0.05, fno=0.15)
    NUM[name] = {}
    for key in keys:
        x = np.arange(6) + off[key]
        mean = np.array([summ(R[key], f"CSI-{t}")[0] for t in THR]) - base
        ax.plot(x, mean, color=C[key], lw=1.6, marker="o", ms=5.5, markeredgecolor=SURF, markeredgewidth=1.2,
                zorder=4, clip_on=False)
        if nseeds(key) > 1:
            klo = np.array([summ(R[key], f"CSI-{t}")[1][0] for t in THR]) - base
            khi = np.array([summ(R[key], f"CSI-{t}")[1][1] for t in THR]) - base
            ax.vlines(x, klo, khi, color=C[key], lw=1.4, zorder=3)
        NUM[name][key] = [float(v) for v in mean]
        dp = R[key][0]["params"] - R["plain"][0]["params"]
        hs.append(Line2D([], [], color=C[key], lw=1.6, marker="o", markeredgewidth=0, ms=5.5))
        ls.append(f"{LABEL[key]} ({nseeds(key)}; {'+' if dp >= 0 else '−'}{abs(dp) / 1e3:,.0f} k params)")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(6))
    ax.set_xticklabels([str(t) for t in THR])
    ax.set_xlim(-0.3, 5.3)
    ax.set_xlabel("VIL threshold")
    ax.set_ylabel("ΔCSI vs plain U-Net")
    top_legend(fig, hs, ls, titled=False)
    save(fig, name)


def scatter_labels(ax, pts, off):
    for name, x, y, col, mk, bold in pts:
        ax.scatter(x, y, s=70 if col != GRAY or mk != "s" else 42, marker=mk, color=col, edgecolor=SURF,
                   linewidth=1.8, zorder=4)
        dx, dy, ha, *lead = off.get(name, (6, 4, "left"))
        ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, ha=ha,
                    va="center" if lead else "baseline",
                    color=INK if bold is not None else INK2, fontweight="bold" if bold else "normal",
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8, shrinkA=2, shrinkB=4) if lead else None)


def mse_vs_csi219(name="3d_mse_vs_csi219"):
    """Two panels on one y axis: the learned models (MSE 3.6-5) and the advection baselines (MSE 7-12). Labels sit
    at fixed positions (data coordinates) with leader lines, so none overlaps a marker."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True, gridspec_kw=dict(width_ratios=[3, 1]))
    mk = dict(hermite="^", fno="v", persistence="D")
    ours = ("spiral", "optflow", "plain", "spiral_wide", "hybrid")
    pts = [(n, mse, c219, GRAY, "s", False) for n, (_, _, _, c219, _, mse) in PUBLISHED.items()]
    for k in ("persistence", "hermite", "fno", "plain", "optflow", "spiral", "spiral_wide", "hybrid"):
        if k not in HAVE:
            continue
        col = C[k] if k in ours else GRAY
        a = ax2 if k in ("optflow", "persistence") else ax
        if nseeds(k) > 1:  # individual seeds, small and faint
            a.scatter([r["summary"]["MSE x1e3"] for r in R[k]], [r["summary"]["CSI-219"] for r in R[k]], s=18,
                      marker=mk.get(k, "o"), color=col, alpha=0.45, edgecolor="none", zorder=3)
        pts.append((LABEL[k], summ(R[k], "MSE x1e3")[0], summ(R[k], "CSI-219")[0], col, mk.get(k, "o"), k in ours))
    at = {"Earthformer": (3.80, 0.179), "ConvLSTM": (4.05, 0.150), "PredRNN": (4.30, 0.141),
          "PhyDNet": (4.55, 0.120), "E3D-LSTM": (4.30, 0.131), "Hybrid U-Net": (4.45, 0.114),
          "Spiral U-Net": (4.45, 0.104), "Spiral U-Net 7.8M": (3.62, 0.112), "Hermite U-Net": (3.86, 0.093),
          "Plain U-Net": (3.62, 0.068), "FNO": (4.30, 0.090), "Rainformer": (4.30, 0.075), "UNet": (4.30, 0.052),
          "Optical flow": (7.6, 0.116), "Persistence": (10.0, 0.065)}
    for name_, x, y, col, m, bold in pts:
        a = ax2 if name_ in ("Optical flow", "Persistence") else ax
        a.scatter(x, y, s=70 if col != GRAY or m != "s" else 42, marker=m, color=col, edgecolor=SURF, linewidth=1.8,
                  zorder=4)
        tx, ty = at[name_]
        a.annotate(name_, (x, y), xytext=(tx, ty), textcoords="data", fontsize=8.5, ha="left", va="center",
                   color=INK if col != GRAY or m != "s" else INK2, fontweight="bold" if bold else "normal",
                   arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8, shrinkA=1, shrinkB=4))
    ax.set_xlim(3.6, 5.3)
    ax2.set_xlim(6.5, 12.5)
    ax2.set_xticks([7, 9, 11])
    ax.set_ylim(0.04, 0.19)
    ax.set_xlabel("MSE (×10⁻³)")
    ax2.set_xlabel("MSE (×10⁻³)")
    ax.set_ylabel("CSI-219 (pooled)")
    fig.subplots_adjust(wspace=0.06)
    save(fig, name)


# ============================================================ story 4: size, compute and data (backup)
def pareto(xkey, name, xlabel):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    pts = []
    for n, (p, g, cm, *_rest) in PUBLISHED.items():
        pts.append((n, p if xkey == "params" else g, cm, GRAY, "s", None))
    mk = dict(hermite="^", fno="v", earthformer="P")
    for k in ("fno", "hermite", "plain", "spiral", "spiral_wide", "hybrid", "earthformer"):
        if k not in HAVE:
            continue
        x = R[k][0]["params"] / 1e6 if xkey == "params" else GMACS[k]
        col = C[k] if k in ("spiral", "plain", "spiral_wide", "hybrid") else GRAY
        m, (lo, hi) = summ(R[k], "CSI-M")
        if nseeds(k) > 1:  # seed range, drawn just right of the marker where markers coincide (plain, spiral)
            xb = x * {"plain": 1.04, "hybrid": 1.04, "spiral": 1.08}.get(k, 1.0) if xkey == "params" else \
                x * {"plain": 1.06, "hybrid": 1.06, "spiral": 1.12}.get(k, 1.0)
            ax.vlines(xb, lo, hi, color=col, lw=1.4, zorder=3)
        pts.append((LABEL[k], x, m, col, mk.get(k, "o"), k in ("hybrid",)))
    off = {"Plain U-Net": (-8, -3, "right"), "FNO": (6, -10, "left"), "E3D-LSTM": (6, -10, "left"),
           "Spiral U-Net": (-8, -3, "right"), "Hermite U-Net": (7, -3, "left"), "Hybrid U-Net": (-8, -3, "right"),
           "Spiral U-Net 7.8M": (7, -3, "left")}
    if xkey == "gmacs":
        off.update({"Spiral U-Net 7.8M": (0, 9, "center")})
    scatter_labels(ax, pts, off)
    ax.set_xscale("log")
    ax.minorticks_off()
    ticks = [1, 2, 5, 10, 20, 50, 100, 200] if xkey == "params" else [0.3, 1, 3, 10, 30, 100, 300, 1000]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_xlim(ticks[0] * (0.6 if xkey == "params" else 0.7), ticks[-1])
    ax.set_ylim(0.35, 0.45)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("CSI-M")
    save(fig, name)


def pareto_front(pts):
    """Points not beaten by any point that is at least as cheap: (x, y) pairs of the staircase, sorted by x."""
    front, best = [], -np.inf
    for x, y in sorted(pts, key=lambda p: (p[0], -p[1])):
        if y > best:
            front.append((x, y))
            best = y
    return front


def pareto_related(xkey, name, xlabel):
    """4a/4b plus the related work that has SEVIR numbers under our protocol (hollow diamonds: CasCast's evaluation,
    via CasCast Table 2 and exPreCast Table 2; the dotted segment joins Earthformer's own score to CasCast's re-score
    of the same checkpoint), pySTEPS optical flow (our run; no learned parameters, so a horizontal line) and the
    Pareto front over every plotted model (best CSI-M reachable at or below a given cost)."""
    fig, ax = plt.subplots(figsize=(8, 5.0))
    P = xkey == "params"
    pts = [(n, p if P else g, cm, GRAY, "s", None) for n, (p, g, cm, *_r) in PUBLISHED.items()]
    mk = dict(hermite="^", fno="v")
    for k in ("fno", "hermite", "plain", "spiral", "spiral_wide", "hybrid"):
        if k not in HAVE:
            continue
        x = R[k][0]["params"] / 1e6 if P else GMACS[k]
        col = C[k] if k in ("spiral", "plain", "spiral_wide", "hybrid") else GRAY
        m, (lo, hi) = summ(R[k], "CSI-M")
        if nseeds(k) > 1:
            xb = x * ({"plain": 1.04, "hybrid": 1.04, "spiral": 1.08} if P else {"plain": 1.06, "hybrid": 1.06, "spiral": 1.12}).get(k, 1.0)
            ax.vlines(xb, lo, hi, color=col, lw=1.4, zorder=3)
        pts.append((LABEL[k], x, m, col, mk.get(k, "o"), k == "hybrid"))
    rel = [(n, p if P else g, cm) for n, (p, g, cm) in RELATED.items()]
    # Pareto front over every plotted model (Earthformer at its own score; CasCast's re-score is the same model)
    front = pareto_front([(x, y) for _, x, y, *_ in pts] + [(x, y) for _, x, y in rel])
    fx = [x for x, _ in front] + [1e5]
    fy = [y for _, y in front] + [front[-1][1]]
    ax.step(fx, fy, where="post", color=INK2, lw=1.1, alpha=0.75, zorder=1.5)
    # optical flow (pySTEPS): no learned parameters and CPU compute, so a level line across the plot
    of = summ(R["optflow"], "CSI-M")[0]
    ax.axhline(of, color=C["optflow"], lw=1.6, ls=(0, (5, 3)), zorder=2)
    # Earthformer as re-scored by CasCast, joined to Earthformer's own number
    ef = PUBLISHED["Earthformer"]
    xe = ef[0] if P else ef[1]
    ax.plot([xe, xe], [EARTHFORMER_CASCAST_EVAL, ef[2]], color=GRAY, lw=1.0, ls=":", zorder=3)
    ax.scatter(xe, EARTHFORMER_CASCAST_EVAL, s=62, marker="D", facecolor=SURF, edgecolor=INK2, linewidth=1.5, zorder=4)
    off = {"Plain U-Net": (-8, -3, "right"), "FNO": (6, -10, "left"), "E3D-LSTM": (6, -10, "left"),
           "Spiral U-Net": (-8, -3, "right"), "Hermite U-Net": (7, -3, "left"), "Hybrid U-Net": (-8, -3, "right"),
           "Spiral U-Net 7.8M": (7, -3, "left"), "Earthformer": (7, 7, "left"),
           "SimVP": (7, -11, "left"), "CasCast": (-8, -8, "right"), "AlphaPre": (-8, 0, "right"),
           "AFNO": (8, 0, "left")}
    if P:  # the ~30 M cluster: NowcastNet, exPreCast, AlphaPre, E3D-LSTM, PredRNN
        off.update({"PredRNN": (7, -3, "left"), "E3D-LSTM": (-7, -3, "right"), "ConvLSTM": (6, 4, "left"),
                    "NowcastNet": (9, 0, "left"), "exPreCast": (4, 13, "left", 1), "AlphaPre": (8, -3, "left")})
    else:  # the 130-230 G cluster: SimVP, NowcastNet, exPreCast, AFNO, Rainformer, Earthformer
        off.update({"Spiral U-Net 7.8M": (0, 9, "center"), "SimVP": (-8, 0, "right"),
                    "NowcastNet": (-4, -15, "right", 1), "exPreCast": (-8, 12, "right", 1),
                    "AFNO": (0, -13, "center"), "AlphaPre": (0, -13, "center"), "PredRNN": (6, 5, "left"),
                    "E3D-LSTM": (6, -10, "left")})
    scatter_labels(ax, pts, off)
    for n, x, cm in rel:
        ax.scatter(x, cm, s=70, marker="D", facecolor=SURF, edgecolor=INK, linewidth=1.8, zorder=5)
        dx, dy, ha, *lead = off[n]
        ax.annotate(n, (x, cm), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, ha=ha, va="center",
                    color=INK, arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8, shrinkA=1, shrinkB=5)
                    if lead else None)
    ax.set_xscale("log")
    ax.minorticks_off()
    ticks = [1, 2, 5, 10, 20, 50, 100, 200, 500] if P else [0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_xlim(ticks[0] * (0.6 if P else 0.7), ticks[-1])
    ax.set_ylim(0.34, 0.45)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("CSI-M")
    hs = [Line2D([], [], ls="", marker="s", color=GRAY, ms=6),
          Line2D([], [], ls="", marker="D", markerfacecolor=SURF, markeredgecolor=INK, markeredgewidth=1.6, ms=6.5),
          Line2D([], [], ls="", marker="D", markerfacecolor=SURF, markeredgecolor=INK2, markeredgewidth=1.4, ms=6),
          Line2D([], [], color=C["optflow"], lw=1.6, ls=(0, (5, 3))),
          Line2D([], [], color=INK2, lw=1.1, alpha=0.75)]
    top_legend(fig, hs, ["Published (Earthformer Table 6)", "Published (CasCast evaluation)",
                         "Earthformer re-scored by CasCast", "Optical flow, pySTEPS (ours)", "Pareto front"],
               titled=False)
    NUM[name] = dict(related=RELATED, earthformer_cascast_eval=EARTHFORMER_CASCAST_EVAL, optflow_csim=of,
                     pareto_front=front)
    save(fig, name)


def scaling(name="4c_scaling"):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    hs, ls = [], []
    for fam, keys in (("plain", ["plain"]), ("spiral", ["spiral", "spiral_wide"]), ("earthformer", ["earthformer"])):
        done = [k for k in keys if k in HAVE]
        if not done:
            continue  # runs not finished are listed in NOTES.md, not plotted
        xs = [R[k][0]["params"] / 1e6 for k in done]
        ys = [summ(R[k], "CSI-M")[0] for k in done]
        for k, x in zip(done, xs):
            if nseeds(k) > 1:
                lo, hi = summ(R[k], "CSI-M")[1]
                ax.vlines(x - (0.1 if k == "plain" else 0), lo, hi, color=C[fam], lw=1.4, zorder=2)
        ax.plot(xs, ys, color=C[fam], marker="o", lw=1.8, markeredgecolor=SURF, markeredgewidth=1.5, ms=7, zorder=3)
        hs.append(Line2D([], [], color=C[fam], marker="o", lw=1.8, markeredgewidth=0, ms=7))
        ls.append(LABEL[fam] + ("" if fam == "earthformer" else " (ours)"))
    p, _, cm, *_ = PUBLISHED["Earthformer"]
    ax.scatter(p, cm, s=50, marker="s", color=GRAY, edgecolor=SURF, linewidth=1.5, zorder=3)
    hs.append(Line2D([], [], color=GRAY, marker="s", lw=0, ms=7))
    ls.append("Earthformer (published)")
    hs.append(Line2D([], [], color=INK2, lw=1.4))
    ls.append("Seed range")
    ax.set_xlim(0, 10)
    ax.set_ylim(0.35, 0.45)
    ax.set_xlabel("Parameters (M)")
    ax.set_ylabel("CSI-M")
    top_legend(fig, hs, ls, titled=False)
    save(fig, name)


def data_vs_design(name="4d_data_vs_design"):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    pts = [("plain_sub", "plain", 0), ("hermite_sub", "hermite", 0), ("plain", "plain", 1), ("hermite", "hermite", 1),
           ("spiral", "spiral", 1), ("fno", "fno", 1), ("hybrid", "hybrid", 1)]
    lines = {}
    jit = {"plain": -0.12, "hermite": -0.06, "spiral": 0.0, "fno": 0.06, "hybrid": 0.12}
    mk = {"hermite": "^", "fno": "v", "hybrid": "D"}
    for run, fam, xi in pts:
        if run not in HAVE:
            continue
        vals = [r["summary"]["CSI-M"] for r in R[run]]
        x = xi + jit[fam]
        ax.scatter([x] * len(vals), vals, s=22, color=C[fam], alpha=0.45, edgecolor="none", zorder=3)
        ax.scatter(x, np.mean(vals), s=70, color=C[fam], marker=mk.get(fam, "o"), edgecolor=SURF, linewidth=2,
                   zorder=4)
        lines.setdefault(fam, []).append((x, float(np.mean(vals))))
    for fam, p in lines.items():
        if len(p) > 1:
            ax.plot(*zip(*p), color=C[fam], lw=1.4, zorder=2)
    ax.set_xlim(-0.35, 1.45)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["2,500", "11,972"])
    ax.set_xlabel("Training events")
    ax.set_ylabel("CSI-M")
    ax.grid(axis="x", visible=False)
    fams = [f for f in ("plain", "hermite", "spiral", "fno", "hybrid") if f in lines]
    hs = [Line2D([], [], color=C[f], marker=mk.get(f, "o"), lw=0, ms=7, markeredgecolor=SURF) for f in fams]
    top_legend(fig, hs, [LABEL[f] for f in fams], titled=False)
    save(fig, name)


def training_curves(name="4e_training_curves"):
    keys = [k for k in ("plain", "hermite", "spiral", "fno", "hybrid") if k in HAVE]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), sharey=True)
    for ax, part in zip(axes, ("train", "val")):
        for key in keys:
            c = log_curve(RUN[key])
            if c is None:
                continue
            ax.plot(c["epoch"], c[part], color=C[key], lw=1.8, zorder=3)
            if part == "val":
                b = c["best"] - 1
                ax.scatter(c["epoch"][b], c["val"][b], s=55, color=C[key], edgecolor=INK, linewidth=1.2, zorder=4)
        ax.set_xlim(1, 30)
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
        ax.set_ylim(2.4, 5.5)
        ax.set_xlabel("Epoch")
        ax.set_title("Training" if part == "train" else "Validation")
    axes[0].set_ylabel("MSE (×10⁻³)")
    hs, ls = [Line2D([], [], color=C[k], lw=2) for k in keys], [LABEL[k] for k in keys]
    hs.append(Line2D([], [], color=SURF, marker="o", markeredgecolor=INK, markerfacecolor=GRAY, lw=0, ms=7))
    ls.append("Kept checkpoint")
    top_legend(fig, hs, ls)
    save(fig, name)


def best_epochs(name="4f_best_epochs"):
    groups = [("2,500 events · 20 epochs", "", 20), ("2,500 events · 60 epochs", "_e60", 60),
              ("11,972 events · 30 epochs", "_full", 30)]
    fams = ("plain", "hermite", "spiral", "fno", "hybrid")
    mk = {"hermite": "^", "fno": "v", "hybrid": "D"}
    fig, ax = plt.subplots(figsize=(8, 4.8))
    yt, yl, y, heads = [], [], 0, []
    for gname, tag, total in groups:
        first = True
        for fam in fams:
            stem = ("fno" if fam == "fno" else f"unet-{fam}") + tag
            found = [c["best"] / total for s in SUFFIXES
                     if (c := log_curve(stem + s)) is not None and c["total"] == total]
            if not found:
                continue
            if first:
                heads.append((y - 0.75, gname))
                first = False
            ax.scatter(found, [y] * len(found), s=55, color=C[fam], marker=mk.get(fam, "o"), edgecolor=SURF,
                       linewidth=1.5, zorder=3, clip_on=False)
            yt.append(y)
            yl.append(LABEL[fam])
            y += 1
        y += 1.0
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=9)
    for yy, g in heads:
        ax.text(-0.02, yy, g, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9,
                fontweight="bold", color=INK)
    ax.set_ylim(y - 0.6, -1.3)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Best epoch (fraction of training)")
    ax.grid(axis="y", visible=False)
    save(fig, name)


# ============================================================ equations (one PNG each, for slides)
EQUATIONS = {
    "eq1_brightness_constancy": r"$\dfrac{\partial I}{\partial t}+\mathbf{v}\cdot\nabla I=0$",
    "eq2_lucas_kanade": r"$\mathbf{v}_p=\mathrm{arg\,min}_{\mathbf{v}}\sum_{q\in W_p}"
                        r"\left(\nabla I(q)\cdot\mathbf{v}+\partial_t I(q)\right)^2"
                        r"=-\left(A^{\top}A\right)^{-1}A^{\top}\mathbf{b}$",
    "eq3_idw": r"$\mathbf{v}(\mathbf{x})=\dfrac{\sum_i w_i\,\mathbf{v}_i}{\sum_i w_i},\qquad"
               r"w_i=\left(\Vert\mathbf{x}-\mathbf{p}_i\Vert+0.5\right)^{-1/2}$",
    "eq4_advection": r"$\hat{I}(\mathbf{x},\,t_0+n\,\Delta t)=I\left(\mathbf{x}-\mathbf{s}_n(\mathbf{x}),\,t_0\right),"
                     r"\qquad\mathbf{s}_n\approx n\,\Delta t\,\mathbf{v}$",
    "eq5_no_growth": r"$\max_{\mathbf{x}}\,\hat{I}(\mathbf{x},t)\ \leq\ \max_{\mathbf{x}}\,I(\mathbf{x},t_0)$",
    "eq6_hybrid": r"$\hat{\mathbf{y}}=\mathrm{OF}(\mathbf{x})+f_\theta\left(\mathrm{OF}(\mathbf{x}),\,\mathbf{x}\right),"
                  r"\qquad f_\theta\equiv0\ \mathrm{at\ initialisation}$",
    "eq7_mse_optimum": r"$\min\ \mathbb{E}\,\Vert\hat{\mathbf{y}}-\mathbf{y}\Vert^2\ \Rightarrow\ "
                       r"\hat{\mathbf{y}}^{*}=\mathbb{E}[\mathbf{y}\mid\mathbf{x}],\qquad "
                       r"f_\theta^{*}=\mathbb{E}[\mathbf{y}\mid\mathbf{x}]-\mathrm{OF}(\mathbf{x})$",
    "eq8_double_penalty": r"$\mathrm{SSE}_{\mathrm{displaced}}=2\,a^2S\ \ >\ \ \mathrm{SSE}_{\mathrm{blank}}=a^2S$",
    "eq9_scores": r"$\mathrm{CSI}=\dfrac{H}{H+M+F},\quad\mathrm{POD}=\dfrac{H}{H+M},\quad"
                  r"\mathrm{SUCR}=\dfrac{H}{H+F},\quad\mathrm{BIAS}=\dfrac{H+F}{H+M}$",
    "eq10_pooled_csi": r"$\mathrm{CSI}_{\mathrm{pooled}}=\dfrac{\sum_\ell H_\ell}{\sum_\ell\,(H_\ell+M_\ell+F_\ell)}"
                       r"\qquad\overline{\mathrm{CSI}}=\dfrac{1}{12}\sum_\ell\dfrac{H_\ell}{H_\ell+M_\ell+F_\ell}$",
    "eq11_silence_rule": r"$\mathrm{forecasting\ lead\ }\ell\mathrm{\ raises\ CSI_{pooled}}\ \Leftrightarrow\ "
                         r"\dfrac{H_\ell}{F_\ell}>\dfrac{\sum_{k\neq\ell}H_k}{\sum_{k\neq\ell}(H_k+M_k+F_k)+H_\ell+M_\ell}"
                         r"\ \approx\ \mathrm{CSI_{pooled}}$",
}


def equations():
    for name, tex in EQUATIONS.items():
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.text(0, 0, tex, fontsize=20, color=INK)
        save(fig, name, EQ)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for old in list(FIG.glob("*.png")) + list(EQ.glob("*.png")):
        old.unlink()
    optflow_pipeline()
    seed_strip()
    heatmaps()
    examples_30min()
    learned_correction()
    leaderboard()
    csi_by_lead()
    bias_by_lead()
    counts_by_lead()
    silenced_optflow()
    pooled_vs_perlead()
    heatmaps(models=("plain", "hybrid"), pools=(0, 1, 2), name="2f_csi_vs_optflow_by_scale")
    spectra()
    example_neighbourhood()
    val_curves()
    val_mse_vs_csi()
    gain_over_plain()
    mse_vs_csi219()
    pareto("params", "4a_csi_vs_params", "Parameters (M)")
    pareto("gmacs", "4b_csi_vs_compute", "Compute per forecast (G multiply-adds)")
    scaling()
    data_vs_design()
    training_curves()
    best_epochs()
    pareto_related("params", "4g_csi_vs_params_related", "Parameters (M)")
    pareto_related("gmacs", "4h_csi_vs_compute_related", "Compute per forecast (G multiply-adds)")
    equations()
    (FIG / "numbers.json").write_text(json.dumps(NUM, indent=1, default=str))
    print("wrote", (FIG / "numbers.json").relative_to(ROOT))


if __name__ == "__main__":
    main()
