"""Preliminary result: the chiral spiral kernel (Kernel/spiral.py) convolved over HRRR fields.

For each case downloaded by scripts/download_hrrr.py, reads u/v on a few hybrid levels with the
data/ package, computes relative vorticity, convolves it with the kernel at several sizes (reflect
padding, FFT path, GPU if available) and

  * plots, around the case's storm, reflectivity + the model's 1-h max updraft helicity, and per level
    the vorticity and the kernel responses                        -> outputs/<case>.png
  * scores how unusual the response is at the storm: the max |response| within +-3 px of the storm,
    as a percentile of the same 7x7 max taken at every grid point (a fair comparison), next to the
    same score for |vorticity| itself                             -> outputs/storm_scores.csv
  * runs the same kernels on synthetic vortices whose answer is known -> outputs/synthetic_vortices.png

    python experiments/spiral_kernel_hrrr.py
    python experiments/spiral_kernel_hrrr.py --cases mayfield ian --sizes 33 129 --levels 10 20
    python experiments/spiral_kernel_hrrr.py --kernel mirror     # single arm minus its mirror image

Outputs for --kernel chiral (the default) are named as above; other kernels add a _<kernel> suffix.
"""
import argparse
import math
import sys
from pathlib import Path

import eccodes
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "Kernel"), str(ROOT / "scripts")]

from data.derived import vorticity  # noqa: E402
from data.grib import open_var  # noqa: E402
from data.regions import lon180  # noqa: E402
from download_hrrr import CASES, local_path, rotation_path  # noqa: E402
from kernel import KernelConv2d  # noqa: E402
from spiral import chiral_kernel, mirror_kernel, spiral_b  # noqa: E402

OUT = Path(__file__).resolve().parent / "outputs"
KERNELS = {"chiral": chiral_kernel, "mirror": mirror_kernel}

# Where to look for each case's storm: the strongest rotation diagnostic within SEARCH_PX of a
# reported location. None = strongest anywhere on the grid.
STORMS = {
    "mayfield": dict(latlon=(36.74, -88.64), diag="uh25", label="Mayfield KY tornado report"),
    "rolling_fork": dict(latlon=(32.91, -90.88), diag="uh25", label="Rolling Fork MS tornado report"),
    "ian": dict(latlon=(26.65, -82.30), diag="vo01", label="Ian landfall (Cayo Costa)"),
    "baseline": dict(latlon=None, diag="uh25", label="strongest updraft helicity on the grid"),
}
SEARCH_PX = 20
SCORE_HALF = 3   # +-3 px window for the storm score
ZOOM_HALF = 128  # plotted window: 257 x 257 px = 771 km


def read_rotation(path):
    """1-h maxima in the order download_hrrr fetches them (GRIB index order)."""
    fields = []
    with open(path, "rb") as f:
        while (g := eccodes.codes_grib_new_from_file(f)) is not None:
            shape = eccodes.codes_get(g, "Nj"), eccodes.codes_get(g, "Ni")
            fields.append(eccodes.codes_get_values(g).reshape(shape))
            eccodes.codes_release(g)
    # MXUPHL 5000-2000 m, 2000-0 m, 3000-0 m; RELV 2000-0 m, 1000-0 m
    return dict(uh25=fields[0], uh02=fields[1], uh03=fields[2], vo02=fields[3], vo01=fields[4])


def load_case(name, levels):
    time = CASES[name][0]
    path = local_path(time)
    u, v = open_var(path, "u", "hybrid"), open_var(path, "v", "hybrid")
    dx = float(u.attrs["GRIB_DxInMetres"])
    vort = {lev: vorticity(u.sel(hybrid=lev).values.astype(np.float64),
                           v.sel(hybrid=lev).values.astype(np.float64), dx) for lev in levels}
    return dict(time=time, vort=vort, refc=open_var(path, "refc", "atmosphere").values,
                lat=u.latitude.values, lon=lon180(u.longitude.values), dx=dx,
                **read_rotation(rotation_path(time)))


def find_storm(case, storm):
    diag = case[storm["diag"]]
    if storm["latlon"] is None:
        return np.unravel_index(np.argmax(diag), diag.shape)
    lat0, lon0 = storm["latlon"]
    d2 = (case["lat"] - lat0) ** 2 + ((case["lon"] - lon0) * math.cos(math.radians(lat0))) ** 2
    iy, ix = np.unravel_index(np.argmin(d2), d2.shape)
    ys, xs = slice(max(iy - SEARCH_PX, 0), iy + SEARCH_PX + 1), slice(max(ix - SEARCH_PX, 0), ix + SEARCH_PX + 1)
    jy, jx = np.unravel_index(np.argmax(diag[ys, xs]), diag[ys, xs].shape)
    return ys.start + jy, xs.start + jx


def window_max_percentile(field_abs, cy, cx, half=SCORE_HALF):
    """Percentile of the (2h+1)^2 max |.| at (cy, cx) among the same max at every grid point."""
    t = torch.from_numpy(np.ascontiguousarray(field_abs))[None, None]
    pooled = F.max_pool2d(t, 2 * half + 1, stride=1, padding=half)[0, 0].numpy()
    return 100.0 * (pooled < pooled[cy, cx]).mean()


def convolve(layers, field, device):
    x = torch.from_numpy(field).float()[None, None].to(device)
    with torch.no_grad():
        return {k: layer(x)[0, 0].cpu().numpy() for k, layer in layers.items()}


def zoom(a, cy, cx, half=ZOOM_HALF):
    return a[max(cy - half, 0):cy + half + 1, max(cx - half, 0):cx + half + 1]


def plot_case(name, case, storm, responses, cy, cx, sizes, levels, path, kernel_name):
    import matplotlib.pyplot as plt

    y0, x0 = max(cy - ZOOM_HALF, 0), max(cx - ZOOM_HALF, 0)
    extent_of = lambda a: (x0 - 0.5, x0 + a.shape[1] - 0.5, y0 + a.shape[0] - 0.5, y0 - 0.5)
    ncol = 1 + len(sizes)
    fig, axes = plt.subplots(1 + len(levels), ncol, figsize=(3.3 * ncol, 3.2 * (1 + len(levels))),
                             constrained_layout=True, squeeze=False)
    fig.suptitle(f"{name}, {kernel_name} kernel: {CASES[name][0]} UTC  —  {CASES[name][1]}\n"
                 f"marker: {storm['label']} → strongest rotation nearby, grid ({cy}, {cx}), "
                 f"{case['lat'][cy, cx]:.2f}°N {-case['lon'][cy, cx]:.2f}°W   |   window 771 km, 3 km px",
                 fontsize=11)

    def mark(ax):
        ax.plot(cx, cy, marker="o", ms=11, mfc="none", mec="black", mew=1.5)
        ax.set_xticks([]); ax.set_yticks([])

    refc = zoom(case["refc"], cy, cx)
    ax = axes[0, 0]
    ax.imshow(np.where(refc > 5, refc, np.nan), cmap="viridis", vmin=5, vmax=65, extent=extent_of(refc))
    uh = zoom(case["uh25"], cy, cx)
    ax.contour(np.arange(x0, x0 + uh.shape[1]), np.arange(y0, y0 + uh.shape[0]), uh, levels=[25, 75],
               colors=["#d9622b", "#7f1d1d"], linewidths=[0.8, 1.4])
    ax.set_title("composite reflectivity (dBZ, 5-65)\ncontours: 1-h max 2-5 km UH 25, 75 m²/s²", fontsize=8)
    mark(ax)
    for ax in axes[0, 1:]:
        ax.axis("off")
    axes[0, 1].text(0, 0.5, "Rows below: relative vorticity at a hybrid level, then the\n"
                    "kernel response (vorticity ⊛ kernel) for each kernel size.\n"
                    "Red/blue = sign of the response (the two spiral handednesses).\n"
                    "Colour limits: 99.5th percentile of |.| inside this window.\n"
                    "Score = percentile of the ±3 px max |.| at the marker among\n"
                    "the same max at every CONUS grid point.",
                    fontsize=9, va="center", transform=axes[0, 1].transAxes, in_layout=False)

    for row, lev in enumerate(levels, start=1):
        vz = zoom(case["vort"][lev], cy, cx)
        lim = np.percentile(np.abs(vz), 99.5) or 1
        ax = axes[row, 0]
        ax.imshow(vz, cmap="RdBu_r", vmin=-lim, vmax=lim, extent=extent_of(vz))
        ax.set_title(f"hybrid L{lev} vorticity (s⁻¹)\nscore {responses[lev]['score_field']:.1f}%", fontsize=8)
        ax.set_ylabel(f"L{lev}")
        mark(ax)
        for col, k in enumerate(sizes, start=1):
            rz = zoom(responses[lev][k], cy, cx)
            lim = np.percentile(np.abs(rz), 99.5) or 1
            ax = axes[row, col]
            ax.imshow(rz, cmap="RdBu_r", vmin=-lim, vmax=lim, extent=extent_of(rz))
            ax.set_title(f"kernel {k}×{k} ({k * 3} km)\nscore {responses[lev]['score'][k]:.1f}%", fontsize=8)
            mark(ax)
    fig.savefig(path, dpi=95)
    plt.close(fig)


def synthetic_test(sizes, device, path, kernel_name):
    """Known-answer test: vortices and spiral bands with the kernel's own pitch."""
    import matplotlib.pyplot as plt

    n = 513
    c = n // 2
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    x, y = xx - c, c - yy
    r, th = np.hypot(x, y) + 1e-9, np.arctan2(y, x)
    b, R = spiral_b(1.618), 40.0
    blob = np.exp(-(r / R) ** 2)

    def bands(m, hand=+1):
        return blob * (1 + 0.5 * np.cos(m * (th - hand * np.log(r) / b)))

    fields = {
        "axisymmetric vortex\n(Gaussian vorticity)": blob,
        "vortex v component\nv = cos θ · f(r)": np.where(r < R, r / R, R / r) * np.cos(th),
        "4-arm spiral bands\n(kernel's pitch)": bands(4, +1),
        "4-arm bands,\nopposite handedness": bands(4, -1),
        "2-arm spiral bands": bands(2, +1),
        "2-arm bands,\nopposite handedness": bands(2, -1),
    }
    k = max(s for s in sizes if s < n // 2)
    layer = KernelConv2d(KERNELS[kernel_name](k)).to(device).double()
    fig, axes = plt.subplots(2, len(fields), figsize=(3.4 * len(fields), 7), constrained_layout=True)
    fig.suptitle(f"Synthetic known-answer test, {kernel_name} kernel {k}×{k}  (+ marks the pattern's centre)",
                 fontsize=11)
    rows = []
    for col, (label, f) in enumerate(fields.items()):
        with torch.no_grad():
            out = layer(torch.from_numpy(f)[None, None].to(device))[0, 0].cpu().numpy()
        a = np.abs(out)
        iy, ix = np.unravel_index(a.argmax(), a.shape)
        rows.append(dict(field=label.replace("\n", " "), centre=out[c, c], max_abs=a.max(),
                         argmax_from_centre_px=math.hypot(iy - c, ix - c)))
        axes[0, col].imshow(f, cmap="Blues")
        axes[0, col].set_title(label, fontsize=9)
        lim = a.max() or 1
        axes[1, col].imshow(out, cmap="RdBu_r", vmin=-lim, vmax=lim)
        axes[1, col].plot(c, c, "k+", ms=10)
        axes[1, col].set_title(f"response: centre {out[c, c]:+.3g}\nmax |.| {lim:.3g} "
                               f"at {rows[-1]['argmax_from_centre_px']:.0f} px from centre", fontsize=9)
        for ax in axes[:, col]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(path, dpi=95)
    plt.close(fig)
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", nargs="+", default=list(STORMS), choices=list(STORMS))
    p.add_argument("--sizes", nargs="+", type=int, default=[17, 33, 65, 129])
    p.add_argument("--levels", nargs="+", type=int, default=[5, 10, 20, 30])
    p.add_argument("--kernel", choices=list(KERNELS), default="chiral")
    args = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    OUT.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    layers = {k: KernelConv2d(KERNELS[args.kernel](k)).to(device) for k in args.sizes}
    tag = "" if args.kernel == "chiral" else f"_{args.kernel}"

    rows = []
    for name in args.cases:
        case = load_case(name, args.levels)
        storm = STORMS[name]
        cy, cx = find_storm(case, storm)
        responses = {}
        for lev in args.levels:
            resp = convolve(layers, case["vort"][lev], device)
            score = {k: window_max_percentile(np.abs(r), cy, cx) for k, r in resp.items()}
            score_field = window_max_percentile(np.abs(case["vort"][lev]), cy, cx)
            responses[lev] = dict(resp, score=score, score_field=score_field)
            for k in args.sizes:
                h = SCORE_HALF
                local = resp[k][cy - h:cy + h + 1, cx - h:cx + h + 1]
                rows.append(dict(case=name, level=lev, kernel=k, score_response=score[k],
                                 score_vorticity=score_field,
                                 response_at_storm=local.flat[np.abs(local).argmax()],
                                 uh25_at_storm=case["uh25"][cy, cx], vo01_at_storm=case["vo01"][cy, cx]))
        fig_path = OUT / f"{name}{tag}.png"
        plot_case(name, case, storm, responses, cy, cx, args.sizes, args.levels, fig_path, args.kernel)
        print(f"{name}: storm at grid ({cy}, {cx}), UH25 {case['uh25'][cy, cx]:.0f} m2/s2 -> {fig_path}")

    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / f"storm_scores{tag}.csv", index=False)
    table = scores.pivot_table(index=["case", "level"], columns="kernel", values="score_response")
    table.insert(0, "vorticity", scores.groupby(["case", "level"])["score_vorticity"].first())
    with pd.option_context("display.float_format", "{:.1f}".format, "display.width", 140):
        print("\nScore (percentile of the ±3 px max |.| at the storm; 50 = typical, 100 = largest on CONUS):")
        print(table)
    synth = synthetic_test(args.sizes, device, OUT / f"synthetic_vortices{tag}.png", args.kernel)
    with pd.option_context("display.float_format", "{:.4g}".format, "display.width", 140):
        print("\nSynthetic known-answer test:")
        print(synth.to_string(index=False))


if __name__ == "__main__":
    main()
