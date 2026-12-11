"""Problem-setup figures: raw SEVIR VIL structures that motivate each filter family, the filter that matches each, and
where that filter responds on the frame.

    python -m nowcast.filter_motivation_figures
        -> nowcast/outputs/figures/slides_updated/filter_banks/s1_hermite_motivation.png,
           s2_spiral_motivation.png, s3_filter_banks.png, setup_numbers.json

s1 (Hermite-Gaussian family = Gaussian derivatives): isolated cell (blob: negative Laplacian of a Gaussian, orders
(2,0)+(0,2)), multicell cluster (the same blob detector at a smaller scale, one peak per core), squall line (ridge:
second derivative across the line, steered to the line's orientation from the (2,0), (1,1), (0,2) functions), sharp
storm edge (first derivative steered along the local gradient, from (1,0) and (0,1)). Responses are Gaussian-derivative
filters at the scale named in NOTES.md, on the 1 km frame.

s2 (log-spiral family): tropical-cyclone eye and rainbands, curved rainbands, a bow-shaped line. The bank is the model's
(default_spec plus mirror images, 18 kernels) but 65 px wide on the 2 km grid (130 km) instead of the model's 33 px, so
it spans whole rainbands. For each frame the kernel shown is the one whose peak response is largest relative to its
typical peak over 200 random frames (so kernels with a larger norm or support do not win by default).

s3: both banks exactly as the models use them (Hermite: order 3, sigma0 = 0.8 px on the 2 km grid, 9 x 9; spiral:
33 px on the 2 km grid, real parts, learned k and radii of the seed-1 checkpoint).

Kernel panels are drawn on a canvas of the same size in km as the data panel, so their size reads against the storm.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap
from scipy import ndimage

from nowcast import data
from nowcast import slide_figures as sf
from nowcast.slide_figures import DIV, INK2, SURF, plt

sys.path.insert(0, str(sf.ROOT / "Kernel"))
from log_spiral_bank import LogSpiralBank, default_spec  # noqa: E402

FIG = sf.FIG / "filter_banks"
RESP = LinearSegmentedColormap.from_list("resp", ["#ffffff", "#c9dcf5", "#257de0", "#0d2f5e"])
FRAME = 24  # middle frame of the 49-frame event
NUM = {}

# (event id, centre y, centre x, half-width px at 1 km)
HERMITE = [
    ("cell", "R17061710557857", 156, 229, 64, 6.0),
    ("multicell", "S753280", 203, 183, 64, 2.5),
    ("line", "S722246", 161, 171, 96, 4.0),
    ("edge", "S720679", 190, 184, 64, 2.0),
]
SPIRAL = [("bands", "R18091416387593"), ("eye", "R18091406527627"), ("bow", "S704340")]
# Hand-read centre of rotation (y, x) at 1 km, used to choose each kernel; the bow has none.
SPIRAL_CENTRE = {"bands": (185, 215), "eye": (108, 152)}


def frame(eid):
    return np.asarray(np.load(data.CACHE / f"{eid}.npy", mmap_mode="r")[FRAME]).astype(np.float64)


def crop(a, cy, cx, h):
    y0, x0 = int(np.clip(cy - h, 0, a.shape[0] - 2 * h)), int(np.clip(cx - h, 0, a.shape[1] - 2 * h))
    return a[y0:y0 + 2 * h, x0:x0 + 2 * h]


def gd(f, s, oy, ox):
    return ndimage.gaussian_filter(f, s, order=(oy, ox), mode="nearest")


def delta(n, s, combo):
    """Kernel image: the Gaussian-derivative combination applied to a unit impulse on an n x n canvas."""
    d = np.zeros((n, n))
    d[n // 2, n // 2] = 1
    return sum(w * gd(d, s, oy, ox) for (oy, ox), w in combo.items())


def panel(ax, img, cmap, norm=None, vmin=None, vmax=None):
    ax.imshow(img, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax, interpolation="nearest")
    sf.frame_axes(ax)


def kernel_panel(ax, k):
    v = np.abs(k).max()
    panel(ax, k, DIV, vmin=-v, vmax=v)


def hermite_motivation(name="s1_hermite_motivation"):
    fig, axes = plt.subplots(3, len(HERMITE), figsize=(2.55 * len(HERMITE) + 0.9, 7.9))
    NUM[name] = {}
    for j, (kind, eid, cy, cx, h, s) in enumerate(HERMITE):
        f = frame(eid)
        if kind in ("cell", "multicell"):
            resp = -(gd(f, s, 2, 0) + gd(f, s, 0, 2)) * s ** 2
            combo = {(2, 0): -1, (0, 2): -1}
        elif kind == "line":
            win = crop(f, cy, cx, h) >= 133
            yy, xx = np.nonzero(win)
            ev, vec = np.linalg.eigh(np.cov(np.stack([yy, xx])))
            ny, nx = vec[:, 0]  # across-line direction (minor axis)
            combo = {(2, 0): -ny * ny, (1, 1): -2 * ny * nx, (0, 2): -nx * nx}
            resp = sum(w * gd(f, s, oy, ox) for (oy, ox), w in combo.items()) * s ** 2
        else:
            gy, gx = gd(f, s, 1, 0), gd(f, s, 0, 1)
            resp = np.hypot(gy, gx) * s
            c = crop(np.stack([gy, gx]).transpose(1, 2, 0), cy, cx, h)
            i = np.unravel_index(np.argmax(np.hypot(c[..., 0], c[..., 1])), c.shape[:2])
            uy, ux = c[i] / np.hypot(*c[i])
            combo = {(1, 0): uy, (0, 1): ux}
        sf.show(axes[0, j], f, (slice(*_lims(cy, h)), slice(*_lims(cx, h))))
        kernel_panel(axes[1, j], delta(2 * h, s, combo))
        r = np.clip(crop(resp, cy, cx, h), 0, None)
        panel(axes[2, j], r, RESP, vmin=0, vmax=np.percentile(r, 99.5))
        NUM[name][kind] = dict(event=eid, frame=FRAME, centre_yx=[cy, cx], crop_km=2 * h, sigma_km=s,
                               combination={str(k): round(float(v), 3) for k, v in combo.items()})
    for i, lab in enumerate(["Observed VIL", "Matched filter", "Filter response"]):
        axes[i, 0].set_ylabel(lab, color=INK2)
    fig.subplots_adjust(wspace=0.05, hspace=0.06)
    _colorbars(fig, axes)
    sf.save(fig, name, FIG)


def _lims(c, h, n=384):
    lo = int(np.clip(c - h, 0, n - 2 * h))
    return lo, lo + 2 * h


def _colorbars(fig, axes, rows=((1, DIV, "Filter weight", -1), (2, RESP, "Response (normalised)", 0))):
    sm = plt.cm.ScalarMappable(cmap=sf.VIL_CMAP, norm=sf.VIL_NORM)
    p = axes[0, -1].get_position()
    cax = fig.add_axes([p.x1 + 0.012, p.y0, 0.012, p.height], label="<colorbar>")
    cb = fig.colorbar(sm, cax=cax, ticks=sf.THR)
    cb.set_label("VIL (pixel value)", color=INK2)
    cb.outline.set_visible(False)
    for row, cmap, lab, lo in rows:
        p = axes[row, -1].get_position()
        cax = fig.add_axes([p.x1 + 0.012, p.y0, 0.012, p.height], label="<colorbar>")
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, 1)), cax=cax, ticks=[lo, 0, 1] if lo else [0, 1])
        cb.set_label(lab, color=INK2)
        cb.outline.set_visible(False)


def spiral_bank(size):
    spec = default_spec()
    spec = spec + [(m, -k) for m, k in spec if m > 0]
    return LogSpiralBank(size, spec=spec, r_in="nyquist").double()


def pooled(f):
    return F.avg_pool2d(torch.from_numpy(f)[None, None], 2)


# kind: (arm count m, pitch angle deg (0 = rings), handedness +1/-1, outer radius r_out in 2 km px)
SPIRAL_SHAPES = {"bands": (2, 20.0, -1, 75.0), "eye": (0, 0.0, 1, 30.0), "bow": (1, 45.0, 1, 30.0)}
# The tropical-cyclone kernels were chosen from m = 0-4, pitch 10-45 deg, r_out 20-75 px (2 km) and both handednesses as
# the setting whose |response| is largest at the hand-read centre of rotation, relative to its frame maximum (the
# network itself learns k and the radii). hand = -1 is the cyclonic (Northern Hemisphere) sense in this display.
# For the eye frame only the m = 0 rings (r_out 30) and m = 3 peak at the eye; the rings are the more distinctive (1.17x
# their typical peak, against 1.02x). The bow keeps the bank's loose one-armed kernel (pitch 45 deg).


def spiral_kernel(m, pitch, hand, r_out, r_in=2.0):
    """Complex log-spiral w(r) exp(i(m theta + hand k ln r)) on the 2 km grid, k = m / tan(pitch) as in default_spec
    (k = 3 for the m = 0 rings). Same radial window and zero-sum correction as Kernel/log_spiral_bank.py, but without
    its 1 / r^2 amplitude, so the kernel weights the whole structure rather than its centre. Unit L2 norm."""
    n = 2 * int(np.ceil(1.3 * r_out)) + 1
    c = np.arange(n) - n // 2
    x, y = np.meshgrid(c, -c)  # y up, so +k winds counter-clockwise outward as on a map
    r = np.hypot(x, y) + 1e-6
    th = np.arctan2(y, x)
    k = 3.0 if m == 0 else m / np.tan(np.radians(pitch))
    w = (1 - np.exp(-(r / r_in) ** 2)) * np.exp(-((r / r_out) ** 4))
    psi = w * np.exp(1j * (m * th + hand * k * np.log(r)))
    psi = psi - psi.sum() / w.sum() * w
    return psi / np.sqrt((np.abs(psi) ** 2).sum()), k


def spiral_response(f2, psi):
    """|correlation| of a 2 km frame with a complex kernel (as LogSpiralBank: real and imaginary parts separately),
    reflect-padded."""
    from scipy.signal import fftconvolve
    p = psi.shape[0] // 2
    x = np.pad(f2, p, mode="reflect")
    out = fftconvolve(x, psi[::-1, ::-1], mode="valid")
    return np.abs(out)


def spiral_motivation(name="s2_spiral_motivation"):
    """Row 1: observed VIL; row 2: the log-spiral kernel convolved with it (real part, at the same km scale as the
    frame); row 3: |response| on the 2 km grid, with its peak marked. For each frame, setup_numbers.json records the
    peak response relative to the kernel's median peak over 200 random frames, and against the mirror-image kernel."""
    ids = sorted(os.listdir(data.CACHE))
    ref = np.random.default_rng(0).choice(ids, 200, replace=False)
    refs = [pooled(frame(i[:-4]) / 255)[0, 0].numpy() for i in ref]
    fig, axes = plt.subplots(3, len(SPIRAL), figsize=(2.55 * len(SPIRAL) + 0.9, 7.9))
    NUM[name] = {}
    for j, (kind, eid) in enumerate(SPIRAL):
        f = frame(eid)
        f2 = pooled(f / 255)[0, 0].numpy()
        m, pitch, hand, r_out = SPIRAL_SHAPES[kind]
        psi, k = spiral_kernel(m, pitch, hand, r_out)
        resp = spiral_response(f2, psi)
        mirror = spiral_response(f2, spiral_kernel(m, pitch, -hand, r_out)[0])
        typical = float(np.median([spiral_response(g, psi).max() for g in refs]))
        sf.show(axes[0, j], f, (slice(0, 384), slice(0, 384)))
        canvas = np.zeros((192, 192))
        n = psi.shape[0]
        if n > 192:  # wider than the frame: show the central 384 km (the window is ~0 there anyway)
            c = (n - 192) // 2
            canvas[:] = psi.real[c:c + 192, c:c + 192]
        else:
            o = (192 - n) // 2
            canvas[o:o + n, o:o + n] = psi.real
        kernel_panel(axes[1, j], canvas)
        panel(axes[2, j], resp, RESP, vmin=0, vmax=np.percentile(resp, 99.5))
        py, px = np.unravel_index(np.argmax(resp), resp.shape)
        axes[2, j].scatter([px], [py], s=70, facecolor="none", edgecolor=sf.INK, lw=1.4, zorder=4)
        cen = SPIRAL_CENTRE.get(kind)
        if cen:
            axes[2, j].scatter([cen[1] / 2], [cen[0] / 2], s=70, marker="+", color=sf.INK, lw=1.4, zorder=4)
        NUM[name][kind] = dict(event=eid, frame=FRAME, m=m, pitch_deg=pitch, k=round(k, 2), hand=hand,
                               centre_yx_km=cen,
                               peak_offset_km=None if not cen else round(float(np.hypot(2 * py - cen[0], 2 * px - cen[1])), 1),
                               r_out_km=2 * r_out, kernel_px_2km=int(psi.shape[0]),
                               peak_yx_km=[int(2 * py), int(2 * px)], peak=float(resp.max()),
                               peak_vs_typical=round(float(resp.max()) / typical, 2),
                               peak_vs_mirror=round(float(resp.max() / mirror.max()), 2))
    for i, lab in enumerate(["Observed VIL", "Log-spiral filter", "Filter response"]):
        axes[i, 0].set_ylabel(lab, color=INK2)
    fig.subplots_adjust(wspace=0.05, hspace=0.06)
    _colorbars(fig, axes)
    sf.save(fig, name, FIG)


def filter_banks(name="s3_filter_banks"):
    from model.scale_steerable import hermite_basis
    from nowcast.evaluate import load_model
    herm = hermite_basis(9, (1.0,), 3, 0.8)[0].numpy()  # (10, 9, 9); order pairs (y, x) below
    pairs = [(a, b) for a in range(4) for b in range(4 - a)]
    net, _ = load_model(sf.ROOT / "runs/nowcast/unet-spiral_full-s1/best.pt", "cpu")
    with torch.no_grad():
        sp = net.spiral.bank.kernels().real.numpy()
    spec = net.spiral.bank.spec
    fig = plt.figure(figsize=(12.6, 5.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[4, 9], wspace=0.08)
    gh = gs[0].subgridspec(4, 4, wspace=0.08, hspace=0.08)
    for a in range(4):
        for b in range(4):
            ax = fig.add_subplot(gh[a, b])
            if (a, b) in pairs:
                kernel_panel(ax, herm[pairs.index((a, b))])
            else:
                ax.axis("off")
            if b == 0:
                ax.set_ylabel(f"{a}", color=INK2, rotation=0, labelpad=8)
            if a == 0:
                ax.set_title(f"{b}", loc="center", fontweight="normal", color=INK2)
    gsp = gs[1].subgridspec(2, 10, wspace=0.08, hspace=0.25)
    right = [i for i, (m, k) in enumerate(spec) if k >= 0]  # m = 0 (blob, rings), then m = 1-4 at two pitches
    order = right
    for col, i in enumerate(right):
        m, k = spec[i]
        ax = fig.add_subplot(gsp[0, col])
        kernel_panel(ax, sp[i][8:-8, 8:-8])  # central 17 x 17 px (34 km) of the 33 px kernel
        ax.set_title(f"m={m}", loc="center", fontweight="normal", color=INK2, fontsize=8.5)
        mirror = [j for j, (mm, kk) in enumerate(spec) if mm == m and m > 0 and kk < 0
                  and abs(abs(kk) - k) == min(abs(abs(s2) - k) for mm2, s2 in spec if mm2 == m and s2 < 0)]
        if mirror:
            ax2 = fig.add_subplot(gsp[1, col])
            kernel_panel(ax2, sp[mirror[0]][8:-8, 8:-8])
    NUM[name] = dict(hermite_pairs_yx=pairs, spiral_spec=[(m, round(k, 2)) for m, k in spec], spiral_order=order)
    sf.save(fig, name, FIG)


def main():
    torch.set_num_threads(4)
    FIG.mkdir(parents=True, exist_ok=True)
    hermite_motivation()
    spiral_motivation()
    filter_banks()
    (FIG / "setup_numbers.json").write_text(json.dumps(NUM, indent=1, default=str))
    print("wrote", (FIG / "setup_numbers.json").relative_to(sf.ROOT))


if __name__ == "__main__":
    main()
