"""Data-overview slide figures for SEVIR VIL: raw fields and the same fields cut at the six CSI thresholds.

    python -m nowcast.data_figures      # -> nowcast/outputs/figures/slides_updated/data/*.png (+ numbers.json)

Candidates to choose from for the early "what the data looks like" slides. As in slide_figures.py, figures carry
data only (colour bars, axis labels with units); the talking points for each are in data/NOTES.md.

Two colour scales are used throughout:
    raw         continuous, white (0) -> dark blue (255), on SEVIR's 0-255 pixel values
    thresholds  six discrete classes bounded by the CSI-M thresholds 16, 74, 133, 160, 181, 219 (SEVIR's VIL
                colours at those levels); below 16 is blank, as in the example-forecast figures

Everything reads the local cache (data/raw/sevir/vil_full and, for 0k, the ir069_h60 / ir107_t0 / lght caches of
experiments/sevir_data.py). Event statistics use a fixed random sample of cached events.
"""
import json

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, Normalize

from nowcast import data
from nowcast.slide_figures import AXIS, C, FIG, GRID, INK, INK2, SURF, THR, frame_axes, plt, save, top_legend

OUT = FIG / "data"
SEVIR = data.SEVIR
T0 = 24  # frame index of the event time (minute offset ~0) in every 49-frame event

HERO = "S852075"  # test split, bow echo moving east (Thunderstorm Wind report)
HERO_START = 12  # one of the evaluation windows: inputs = frames 12-24 (-60..0 min), targets = 25-36 (+5..+60)
GALLERY = ["S852075", "S781525", "S829040", "S722345", "S713890", "R19072011028300",
           "R18072904597831", "S754478", "S831788", "R17070209407616", "R18070518538181", "S852507"]
MULTI = "S851388"  # an event with every modality cached and many GLM flashes

RAW_CMAP = LinearSegmentedColormap.from_list(
    "raw_blue", [SURF, "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e", "#081f45"])
RAW_NORM = Normalize(0, 255)
THR_COLS = ["#8fd88f", "#1e8c1e", "#f0dc00", "#edac00", "#f06e00", "#a00000"]
THR_CMAP = ListedColormap(THR_COLS)
THR_CMAP.set_under(SURF)
THR_NORM = BoundaryNorm(THR + [256], THR_CMAP.N)
TIME_CMAP = LinearSegmentedColormap.from_list("time_orange", ["#fdd9c4", "#f8a271", "#f47230", "#c4500f", "#7a2e05"])
IR_CMAP = LinearSegmentedColormap.from_list("ir_gray", ["#1c1c1c", "#7a7a7a", "#f4f4f4"])  # cold cloud tops white
GLM_CMAP = LinearSegmentedColormap.from_list("glm", [SURF, "#fdd9c4", "#f47230", "#7a2e05"])
NUM = {}


def event(sid):
    return np.load(data.CACHE / f"{sid}.npy", mmap_mode="r")


def colorbar(fig, ax, cmap, norm, label, ticks=None, **kw):
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax, ticks=ticks, **kw)
    cb.set_label(label, color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.5)
    return cb


def raw_cbar(fig, ax, label="VIL (pixel value)", **kw):
    return colorbar(fig, ax, RAW_CMAP, RAW_NORM, label, ticks=[0, 64, 128, 192, 255], **kw)


def thr_cbar(fig, ax, label="VIL class (CSI threshold)", **kw):
    return colorbar(fig, ax, THR_CMAP, THR_NORM, label, ticks=THR, **kw)


def img(ax, field, kind="raw", box=None):
    field = field if box is None else field[box]
    if kind == "raw":
        ax.imshow(field, cmap=RAW_CMAP, norm=RAW_NORM, interpolation="nearest")
    else:
        ax.imshow(field, cmap=THR_CMAP, norm=THR_NORM, interpolation="nearest")
    frame_axes(ax)


# ---------------------------------------------------------------------------------------------- sequences
def sequence(kind, name):
    """The hero window as a strip: inputs every 10 min (-60..0), a gap, targets every 10 min (+10..+60)."""
    a = event(HERO)
    times = list(range(-60, 1, 10)) + list(range(10, 61, 10))
    frames = [HERO_START + 12 + t // 5 for t in times]
    fig = plt.figure(figsize=(16, 2.3))
    w, gap, x0 = 1.0 / 13.6, 0.035, 0.0
    axes = []
    for i, (t, f) in enumerate(zip(times, frames)):
        ax = fig.add_axes([x0 + i * w + (gap if t > 0 else 0), 0.12, w * 0.96, 0.86])
        img(ax, np.array(a[f]), kind)
        ax.set_xlabel(f"{t:+d}" if t else "0", fontsize=8.5, labelpad=3)
        axes.append(ax)
    axes[-1].apply_aspect()
    pos = axes[-1].get_position()
    cax = fig.add_axes([pos.x1 + 0.012, pos.y0, 0.008, pos.height])
    (raw_cbar if kind == "raw" else thr_cbar)(fig, None, label="VIL", cax=cax)
    save(fig, name, OUT)


def sequence_two_rows(kind, name):
    """Same window, 2 rows: inputs (-60..0 every 10 min) on top, targets (+10..+60) below, all frames aligned."""
    a = event(HERO)
    fig, axes = plt.subplots(2, 7, figsize=(12.5, 3.9), gridspec_kw=dict(wspace=0.04, hspace=0.18))
    for j, t in enumerate(range(-60, 1, 10)):
        img(axes[0, j], np.array(a[HERO_START + 12 + t // 5]), kind)
        axes[0, j].set_xlabel(f"{t:+d}" if t else "0", fontsize=8.5, labelpad=2)
    axes[1, 0].axis("off")
    for j, t in enumerate(range(10, 61, 10), 1):
        img(axes[1, j], np.array(a[HERO_START + 12 + t // 5]), kind)
        axes[1, j].set_xlabel(f"+{t}", fontsize=8.5, labelpad=2)
    axes[0, 0].set_ylabel("Input", fontsize=9)
    axes[1, 1].set_ylabel("Target", fontsize=9)
    (raw_cbar if kind == "raw" else thr_cbar)(fig, axes, fraction=0.02, pad=0.015)
    save(fig, name, OUT)


# ------------------------------------------------------------------------------------- single frame views
def raw_vs_thresholds(name="0c_raw_vs_thresholds"):
    f = np.array(event(HERO)[T0])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1), gridspec_kw=dict(wspace=0.32))
    img(axes[0], f, "raw")
    img(axes[1], f, "thr")
    raw_cbar(fig, axes[0], fraction=0.046, pad=0.03)
    thr_cbar(fig, axes[1], fraction=0.046, pad=0.03)
    save(fig, name, OUT)


def threshold_masks(name="0d_threshold_masks"):
    """Raw frame, then the binary exceedance mask VIL >= t for each of the six thresholds (as CSI sees it)."""
    f = np.array(event(HERO)[T0])
    fig = plt.figure(figsize=(15.5, 2.6))
    w, h, x0, step = 0.118, 0.8, 0.055, 0.1325
    axes = [fig.add_axes([x0 + i * step, 0.17, w, h]) for i in range(7)]
    img(axes[0], f, "raw")
    axes[0].set_xlabel("Raw", fontsize=9)
    NUM["hero_frac_ge"] = {}
    for ax, t, col in zip(axes[1:], THR, THR_COLS):
        m = f >= t
        ax.imshow(m, cmap=ListedColormap([SURF, col]), vmin=0, vmax=1, interpolation="nearest")
        frame_axes(ax)
        ax.set_xlabel(f"VIL ≥ {t}", fontsize=9)
        NUM["hero_frac_ge"][t] = round(float(m.mean()), 5)
    axes[0].apply_aspect()
    pos = axes[0].get_position()
    cax = fig.add_axes([pos.x0 - 0.016, pos.y0, 0.006, pos.height])
    cb = raw_cbar(fig, None, cax=cax)
    cb.ax.yaxis.set_ticks_position("left")
    cb.ax.yaxis.set_label_position("left")
    save(fig, name, OUT)


def threshold_masks_grid(name="0d2_threshold_masks_grid"):
    """2 x 3 version of 0d: masks only, zoomed on the storm (192 px = 192 km box), each mask over the raw field."""
    f = np.array(event(HERO)[T0])
    box = crop(f)
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.9), gridspec_kw=dict(wspace=0.05, hspace=0.14))
    for ax, t, col in zip(axes.flat, THR, THR_COLS):
        ax.imshow(f[box], cmap="Greys", vmin=0, vmax=600, interpolation="nearest")  # faint raw context
        m = np.ma.masked_less(f[box], t)
        ax.imshow(np.ones_like(f[box]) * (m.mask == 0), cmap=ListedColormap([col]), alpha=(~m.mask).astype(float),
                  interpolation="nearest")
        frame_axes(ax)
        ax.set_xlabel(f"VIL ≥ {t}", fontsize=9, labelpad=3)
    save(fig, name, OUT)


def crop(field, size=192):
    w = (field >= 133).astype(float)
    yy, xx = np.indices(field.shape)
    cy, cx = int((yy * w).sum() / w.sum()), int((xx * w).sum() / w.sum())
    y0 = int(np.clip(cy - size // 2, 0, field.shape[0] - size))
    x0 = int(np.clip(cx - size // 2, 0, field.shape[1] - size))
    return slice(y0, y0 + size), slice(x0, x0 + size)


def contours_on_raw(name="0e_contours_on_raw"):
    """Zoomed raw field in gray with the six threshold contours drawn in the class colours."""
    f = np.array(event(HERO)[T0]).astype(float)
    box = crop(f)
    g = f[box]
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.imshow(g, cmap="Greys", vmin=0, vmax=330, interpolation="nearest")
    ax.contour(g, levels=THR, colors=THR_COLS, linewidths=1.1)
    frame_axes(ax)
    thr_cbar(fig, ax, fraction=0.046, pad=0.03)
    save(fig, name, OUT)


def storm_motion(thr=181, every=20, name="0f_storm_motion"):
    """VIL >= thr outline every `every` min over the hero window (inputs and targets), coloured by time, zoomed on
    the storm and drawn over the t = 0 field in gray. Fields are smoothed (Gaussian, 1.5 px) before contouring so the
    outlines read as storm cores rather than pixel noise."""
    from scipy.ndimage import gaussian_filter
    a = event(HERO)
    f0 = np.array(a[T0]).astype(float)
    box = crop(f0, 288)
    times = np.arange(-60, 61, every)
    cmap = ListedColormap([TIME_CMAP(v) for v in np.linspace(0.12, 1, len(times))])
    norm = BoundaryNorm(np.r_[times - every / 2, times[-1] + every / 2], cmap.N)
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    ax.imshow(f0[box], cmap="Greys", vmin=0, vmax=700, interpolation="nearest")
    for i, t in enumerate(times):
        fr = gaussian_filter(np.array(a[T0 + t // 5]).astype(float), 1.5)[box]
        ax.contour(fr, levels=[thr], colors=[cmap(i)], linewidths=2.2 if t == 0 else 1.5)
    frame_axes(ax)
    colorbar(fig, ax, cmap, norm, f"Time (min) of VIL ≥ {thr} outline", ticks=times, fraction=0.046, pad=0.03)
    save(fig, name, OUT)


# ------------------------------------------------------------------------------------------------ galleries
def gallery(kind, name, rows=2, cols=6):
    fig, axes = plt.subplots(rows, cols, figsize=(2.05 * cols + 0.6, 2.05 * rows),
                             gridspec_kw=dict(wspace=0.04, hspace=0.04))
    for ax, sid in zip(axes.flat, GALLERY):
        img(ax, np.array(event(sid)[T0]), kind)
    (raw_cbar if kind == "raw" else thr_cbar)(fig, axes, fraction=0.018, pad=0.012)
    save(fig, name, OUT)


def gallery_paired(name="0g3_gallery_paired"):
    """Six events, raw on top and thresholds below, so the two encodings can be compared case by case."""
    ids = GALLERY[:6]
    fig, axes = plt.subplots(2, 6, figsize=(13.4, 4.35), gridspec_kw=dict(wspace=0.04, hspace=0.04))
    for j, sid in enumerate(ids):
        f = np.array(event(sid)[T0])
        img(axes[0, j], f, "raw")
        img(axes[1, j], f, "thr")
    raw_cbar(fig, axes[0], fraction=0.018, pad=0.012)
    thr_cbar(fig, axes[1], fraction=0.018, pad=0.012)
    save(fig, name, OUT)


# ------------------------------------------------------------------------------------------- statistics
def sample_events(n=500, seed=0):
    cat = data.catalog()
    parts = []
    for split in data.SPLITS:
        e = data.events(split, cat=cat)
        e["split"] = split
        parts.append(e[[(data.CACHE / f"{i}.npy").exists() for i in e.id]])
    ev = pd.concat(parts).reset_index(drop=True)
    return ev, ev.sample(min(n, len(ev)), random_state=seed)


def stats(sample):
    """Pixel histogram and per-frame exceedance over frames 12, 18, 24, 30, 36 of each sampled event."""
    hist = np.zeros(256, np.int64)
    frame_any = np.zeros(len(THR))
    n_frames = 0
    for sid in sample.id:
        a = event(sid)
        for k in (12, 18, 24, 30, 36):
            f = np.array(a[k])
            hist += np.bincount(f.ravel(), minlength=256)
            frame_any += [(f >= t).any() for t in THR]
            n_frames += 1
    return hist, frame_any / n_frames, n_frames


def pixel_histogram(hist, name="0h_pixel_histogram"):
    p = hist / hist.sum()
    cols = [SURF if v < THR[0] else THR_COLS[np.searchsorted(THR, v, side="right") - 1] for v in range(256)]
    cols = ["#d4d4d4" if c == SURF else c for c in cols]
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    ax.bar(np.arange(256), p * 100, width=1.0, color=cols, linewidth=0)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 100)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(0, 255)
    ax.set_xticks([0] + THR + [255])
    ax.set_xlabel("VIL (pixel value)")
    ax.set_ylabel("Pixels (%)")
    ax.grid(axis="x", visible=False)
    for t in THR:
        ax.axvline(t - 0.5, color=AXIS, lw=0.7, zorder=0)
    save(fig, name, OUT)


def exceedance(hist, frame_any, name="0i_exceedance"):
    p = hist / hist.sum()
    ge = np.array([p[t:].sum() for t in THR]) * 100
    NUM["pct_pixels_ge"] = {t: round(float(v), 4) for t, v in zip(THR, ge)}
    NUM["pct_frames_any_ge"] = {t: round(float(v) * 100, 1) for t, v in zip(THR, frame_any)}
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), gridspec_kw=dict(wspace=0.32))
    x = np.arange(len(THR))
    for ax, v, ylabel, log in ((axes[0], ge, "Pixels with VIL ≥ threshold (%)", True),
                               (axes[1], frame_any * 100, "Frames with any VIL ≥ threshold (%)", False)):
        ax.bar(x, v, width=0.72, color=THR_COLS, edgecolor=SURF, linewidth=2)
        ax.set_xticks(x, [str(t) for t in THR])
        ax.set_xlim(-0.6, len(THR) - 0.4)
        ax.set_xlabel("VIL threshold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        if log:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        else:
            ax.set_ylim(0, 100)
        for xi, vi in zip(x, v):
            ax.annotate(f"{vi:.2g}" if vi < 1 else f"{vi:.0f}" if not log else f"{vi:.1f}", (xi, vi),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5,
                        color=INK2)
    save(fig, name, OUT)


def area_timeseries(name="0j_area_by_time"):
    """Area above each threshold through the hero window, inputs then targets."""
    a = event(HERO)
    t = (np.arange(data.SEQ_LEN) - 12) * 5
    area = np.array([[(np.array(a[HERO_START + k]) >= thr).sum() for k in range(data.SEQ_LEN)] for thr in THR])
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.axvspan(0, 60, color="#f4f4f4", lw=0, zorder=0)
    for row, col in zip(area, THR_COLS):
        ax.plot(t, row / 1e3, color=col, lw=2, marker="o", ms=4, markeredgecolor=SURF, markeredgewidth=0.8,
                clip_on=False, zorder=3)
    ax.set_xlim(-60, 60)
    ax.set_xticks(range(-60, 61, 20))
    ax.set_ylim(0, None)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Area (10³ km²)")
    from matplotlib.lines import Line2D
    top_legend(fig, [Line2D([], [], color=c, lw=2) for c in THR_COLS], [f"VIL ≥ {t}" for t in THR], titled=False)
    save(fig, name, OUT)


def event_map(ev, name="0l_event_map"):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    lat = (ev.llcrnrlat + ev.urcrnrlat) / 2
    lon = (ev.llcrnrlon + ev.urcrnrlon) / 2
    proj = ccrs.LambertConformal(central_longitude=-97, standard_parallels=(33, 45))
    fig = plt.figure(figsize=(8.6, 5.0))
    ax = fig.add_subplot(projection=proj)
    ax.set_extent([-121, -72, 23, 50], ccrs.PlateCarree())
    ax.add_feature(cfeature.STATES.with_scale("50m"), edgecolor=AXIS, linewidth=0.4, facecolor="none")
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor="#9c9c9c", linewidth=0.6)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#9c9c9c", linewidth=0.6)
    ax.spines["geo"].set_edgecolor(AXIS)
    order = (("train", C["spiral"], 4), ("val", C["optflow"], 9), ("test", C["plain"], 6))
    from matplotlib.lines import Line2D
    handles, labels = [], []
    for split, col, s in order:
        m = (ev.split == split).values
        ax.scatter(lon[m], lat[m], s=s, color=col, alpha=0.55, linewidths=0, transform=ccrs.PlateCarree())
        handles.append(Line2D([], [], marker="o", ls="", color=col, ms=6))
        labels.append(f"{split.capitalize()} ({m.sum():,} events)")
    NUM["events_cached"] = {split: int((ev.split == split).sum()) for split in data.SPLITS}
    top_legend(fig, handles, labels, titled=False)
    save(fig, name, OUT)


def events_by_month(ev, name="0m_events_by_month"):
    month = ev.time_utc.dt.to_period("M")
    months = pd.period_range(month.min(), month.max(), freq="M")
    fig, ax = plt.subplots(figsize=(10, 3.4))
    from matplotlib.lines import Line2D
    handles, labels = [], []
    for split, col in (("train", C["spiral"]), ("val", C["optflow"]), ("test", C["plain"])):
        c = month[ev.split == split].value_counts().reindex(months, fill_value=0)
        ax.bar(np.arange(len(months)), c.values, width=0.8, color=col, linewidth=0)
        handles.append(Line2D([], [], marker="s", ls="", color=col, ms=8))
        labels.append(split.capitalize())
    ticks = [i for i, m in enumerate(months) if m.month in (1, 7)]
    ax.set_xticks(ticks, [months[i].strftime("%b %Y") for i in ticks])
    ax.set_xlim(-0.6, len(months) - 0.4)
    ax.set_ylabel("Events")
    ax.grid(axis="x", visible=False)
    top_legend(fig, handles, labels, titled=False)
    save(fig, name, OUT)


# ------------------------------------------------------------------------------------------- modalities
def modalities(name="0k_modalities"):
    """One event at the event time: VIL, GOES-16 IR 10.7 um, IR 6.9 um, and GLM flashes in the last 10 min."""
    sid = MULTI
    vil = np.array(event(sid)[T0])
    ir107 = np.load(SEVIR / "ir107_t0" / f"{sid}.npy")
    ir069 = np.load(SEVIR / "ir069_h60" / f"{sid}.npy")[-1] / 100.0
    fl = np.load(SEVIR / "lght" / f"{sid}.npy")
    m = (fl[:, 0] >= -600) & (fl[:, 0] <= 0) & (fl[:, 3] >= 0) & (fl[:, 3] < 48) & (fl[:, 4] >= 0) & (fl[:, 4] < 48)
    glm = np.zeros((48, 48))
    np.add.at(glm, (fl[m, 4].astype(int), fl[m, 3].astype(int)), 1)
    NUM["modalities_event"] = sid
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.4), gridspec_kw=dict(wspace=0.36))
    img(axes[0], vil, "thr")
    thr_cbar(fig, axes[0], fraction=0.046, pad=0.03)
    lo, hi = np.percentile(np.r_[ir107.ravel(), ir069.ravel()], [1, 99.5])
    for ax, f, lab in ((axes[1], ir107, "IR 10.7 µm (°C)"), (axes[2], ir069, "IR 6.9 µm (°C)")):
        ax.imshow(-f, cmap=IR_CMAP, vmin=-hi, vmax=-lo, interpolation="nearest")
        frame_axes(ax)
        cb = colorbar(fig, ax, IR_CMAP.reversed(), Normalize(lo, hi), lab, fraction=0.046, pad=0.03)
        cb.ax.invert_yaxis()
    vmax = max(glm.max(), 1)
    axes[3].imshow(glm, cmap=GLM_CMAP, vmin=0, vmax=vmax, interpolation="nearest")
    frame_axes(axes[3])
    colorbar(fig, axes[3], GLM_CMAP, Normalize(0, vmax), "GLM flashes (per 8 km cell)",
             fraction=0.046, pad=0.03)
    save(fig, name, OUT)


def vil_kg_m2(x):
    """SEVIR's documented decoding of VIL pixel values to kg m^-2 (piecewise linear, then exponential)."""
    x = np.asarray(x, float)
    return np.where(x <= 5, 0.0, np.where(x <= 18, (x - 2) / 90.66, np.exp((x - 83.9) / 38.9)))


def class_table(units=False, name="0n_vil_class_table"):
    """Table: the six VIL classes (colour swatch and pixel range) on the left, the CSI threshold on the right."""
    from matplotlib.patches import Rectangle
    hi = THR[1:] + [256]
    rows = [(f"{lo}–{h - 1}", f"≥ {lo}", f"≥ {vil_kg_m2(lo):.2g}") for lo, h in zip(THR, hi)]
    head = ["VIL class (pixel value)", "CSI threshold"] + (["VIL (kg m⁻²)"] if units else [])
    cols = [0.0, 0.52] + ([0.80] if units else [])
    width = 1.12 if units else 0.86
    rh = 1.0
    fig = plt.figure(figsize=(5.6 if units else 4.4, 0.42 * (len(rows) + 1) + 0.1))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-0.02, width)
    ax.set_ylim(len(rows) + 1, 0)
    ax.axis("off")
    for x, h in zip(cols, head):
        ax.text(x + (0.11 if x == 0 else 0), 0.5, h, va="center", ha="left", fontsize=10, fontweight="bold", color=INK)
    ax.plot([-0.02, width], [rh, rh], color=AXIS, lw=0.9)
    for i, (rng, thr, kg) in enumerate(rows, 1):
        y = i + 0.5
        if i > 1:
            ax.plot([-0.02, width], [i, i], color=GRID, lw=0.7)
        ax.add_patch(Rectangle((0.0, i + 0.2), 0.08, 0.6, color=THR_COLS[i - 1], lw=0))
        ax.text(0.11, y, rng, va="center", ha="left", fontsize=10, color=INK)
        ax.text(cols[1], y, thr, va="center", ha="left", fontsize=10, color=INK)
        if units:
            ax.text(cols[2], y, kg, va="center", ha="left", fontsize=10, color=INK)
    NUM["vil_kg_m2_at_thresholds"] = {t: round(float(vil_kg_m2(t)), 3) for t in THR}
    save(fig, name, OUT)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.grid"] = True
    sequence("raw", "0a_sequence_raw")
    sequence("thr", "0b_sequence_thresholds")
    sequence_two_rows("raw", "0a2_sequence_raw_rows")
    sequence_two_rows("thr", "0b2_sequence_thresholds_rows")
    raw_vs_thresholds()
    threshold_masks()
    threshold_masks_grid()
    contours_on_raw()
    storm_motion()
    gallery("raw", "0g_gallery_raw")
    gallery("thr", "0g2_gallery_thresholds")
    gallery_paired()
    ev, sample = sample_events()
    hist, frame_any, n_frames = stats(sample)
    NUM["stats_sample"] = dict(events=int(len(sample)), frames=int(n_frames), frames_per_event=[12, 18, 24, 30, 36])
    pixel_histogram(hist)
    exceedance(hist, frame_any)
    area_timeseries()
    modalities()
    event_map(ev)
    events_by_month(ev)
    class_table()
    class_table(units=True, name="0n2_vil_class_table_units")
    NUM["hero"] = dict(id=HERO, window_start=HERO_START, gallery=GALLERY)
    (OUT / "numbers.json").write_text(json.dumps(NUM, indent=1))
    print("wrote", OUT / "numbers.json")


if __name__ == "__main__":
    main()
