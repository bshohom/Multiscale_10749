"""Figures on where and why the Hermite-Gaussian and log-spiral filter banks change the U-Net's CSI.

    python -m nowcast.filter_bank_infer               # joint obs/forecast histograms (CPU, about 1 h)
    python -m nowcast.filter_bank_infer --ablate      # spiral arm-group ablation (CPU, about 15 min)
    python -m nowcast.filter_bank_infer --cases       # example forecasts (CPU, seconds)
    python -m nowcast.filter_bank_figures             # -> nowcast/outputs/figures/slides_updated/filter_banks/

Same conventions as nowcast/slide_figures.py (style, palette, data-only figures); the claims, talking points and
caveats are in filter_banks/NOTES.md, and every quoted number is in filter_banks/numbers.json. Written to a
subfolder because slide_figures.main() clears the PNGs of slides_updated/.

"Short leads" below means the 5-30 min leads pooled (hits, misses and false alarms summed over windows, pixels and
leads 1-6), which is where the filter-bank gains sit (5a).
"""
import json

import numpy as np
import torch
from matplotlib.lines import Line2D

from nowcast import slide_figures as sf
from nowcast.slide_figures import AXIS, C, DIV, GRAY, INK, INK2, LABEL, LEADS, OUT, SURF, THR, plt
from matplotlib.colors import TwoSlopeNorm

FIG = sf.FIG / "filter_banks"
FAMS = ("plain", "hermite", "spiral")
STEM = dict(plain="unet-plain_full", hermite="unet-hermite_full", spiral="unet-spiral_full", fno="fno_full",
            spiral_wide="unet-spiral_w64_full", hybrid="unet-hybrid_full", hybrid_spiral="unet-hybrid_spiral_full")
SEEDS = ("", "-s1", "-s2")
SHORT = slice(0, 6)  # leads 5-30 min
NUM = {}


def counts(stem):
    """Per-seed per-window (hits, misses, false), each (windows, 6 thresholds, 12 leads)."""
    out = []
    for s in SEEDS:
        f = OUT / f"{stem}{s}_test-full.npz"
        if f.exists():
            z = np.load(f)
            out.append(tuple(z[a].astype(np.int64) for a in ("hits", "misses", "false")))
    return out


def scores(h, m, f):
    return dict(csi=h / np.maximum(h + m + f, 1), pod=h / np.maximum(h + m, 1), sr=h / np.maximum(h + f, 1),
                bias=(h + f) / np.maximum(h + m, 1))


def legend_top(fig, handles, labels, y=1.0, ncol=None):
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.06, y), ncol=ncol or len(labels),
               frameon=False, fontsize=9, handlelength=1.8, columnspacing=1.4)


# ---------------------------------------------------------------- 5a: where the gain sits, and what it is made of
def gain_map(name="5a_gain_map"):
    """Seed-paired difference to plain of per-lead CSI, POD and success ratio (threshold x lead), seed mean; a dot
    marks cells where all three seed pairs agree in sign."""
    K = {k: counts(STEM[k]) for k in FAMS}
    tot = {k: [tuple(a.sum(0) for a in c) for c in K[k]] for k in FAMS}
    rows = [("csi", "ΔCSI"), ("pod", "ΔPOD"), ("sr", "Δ success ratio")]
    fig, axes = plt.subplots(3, 2, figsize=(10.4, 7.6), sharex=True, sharey=True)
    NUM[name] = {}
    for i, (metric, lab) in enumerate(rows):
        d = {k: np.array([scores(*a)[metric] - scores(*b)[metric] for a, b in zip(tot[k], tot["plain"])])
             for k in ("hermite", "spiral")}
        # 97th percentile, not the max: one VIL-219 cell at 50-55 min (almost no forecast area) would set the scale
        v = float(np.percentile(np.abs(np.concatenate([x.mean(0).ravel() for x in d.values()])), 97))
        norm = TwoSlopeNorm(0, -v, v)
        for j, k in enumerate(("hermite", "spiral")):
            ax = axes[i, j]
            ax.grid(False)
            mean = d[k].mean(0)
            im = ax.imshow(mean, cmap=DIV, norm=norm, aspect="auto", origin="lower", extent=(2.5, 62.5, -0.5, 5.5))
            agree = (np.sign(d[k]) == np.sign(mean)).all(0) & (mean != 0)
            ty, tx = np.nonzero(agree)
            ax.scatter(LEADS[tx], ty, s=9, color=INK, lw=0, zorder=3)
            ax.set_xticks([5, 10, 20, 30, 40, 50, 60])
            ax.set_yticks(range(6))
            ax.set_yticklabels([str(t) for t in THR])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(f"{LABEL[k]} − plain U-Net")
            if j == 0:
                ax.set_ylabel("VIL threshold")
            if i == 2:
                ax.set_xlabel("Lead time (min)")
            NUM[name][f"{k}_{metric}"] = dict(mean=np.round(mean, 4).tolist(), all_seeds_agree=agree.astype(int).tolist())
        cb = fig.colorbar(im, ax=axes[i, :], fraction=0.03, pad=0.02, extend="both")
        cb.set_label(lab, color=INK2)
        cb.outline.set_visible(False)
    legend_top(fig, [Line2D([], [], ls="", marker="o", ms=4, color=INK)], ["All 3 seed pairs agree in sign"], y=0.93)
    sf.save(fig, name, FIG)


# --------------------------------------------- 5b: one axis explains the filter banks and the spiral's seed spread
def power_ratio(stem_seed):
    j = json.loads((OUT / f"{stem_seed}_test-full.json").read_text())
    wl = 384 / np.maximum(np.array(j["wavenumber"]), 1e-9)
    band = (wl >= 16) & (wl <= 64)
    pr, pt = np.array(j["psd_pred"])[SHORT], np.array(j["psd_true"])[SHORT]
    return float((pr[:, band].sum(1) / pt[:, band].sum(1)).mean())


def bias_vs_csi(name="5b_bias_vs_csi", ti=4):
    """Every run: frequency bias and retained 16-64 km power against CSI at VIL >= 181, short leads."""
    keys = ("plain", "hermite", "spiral", "spiral_wide", "fno", "hybrid", "hybrid_spiral")
    pts = []
    for k in keys:
        for s in SEEDS:
            f = OUT / f"{STEM[k]}{s}_test-full.npz"
            if not f.exists():
                continue
            z = np.load(f)
            h, m, fa = (z[a][:, ti, SHORT].sum() for a in ("hits", "misses", "false"))
            sc = scores(h, m, fa)
            pts.append(dict(key=k, seed=s or "-s0", csi=float(sc["csi"]), bias=float(sc["bias"]),
                            power=power_ratio(f"{STEM[k]}{s}")))
    pure = [p for p in pts if p["key"] in ("plain", "hermite", "spiral", "spiral_wide")]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), sharey=True)
    NUM[name] = dict(points=pts)
    for ax, xk, xl in ((axes[0], "bias", "Frequency bias, VIL ≥ 181"),
                       (axes[1], "power", "Forecast / observed power, 16–64 km")):
        x = np.array([p[xk] for p in pure])
        y = np.array([p["csi"] for p in pure])
        a, b = np.polyfit(x, y, 1)
        xs = np.array([min(p[xk] for p in pts), max(p[xk] for p in pts)])
        ax.plot(xs, a * xs + b, color=GRAY, lw=1.2, ls="--", zorder=1)
        r = float(np.corrcoef(x, y)[0, 1])
        resid = {p["key"] + p["seed"]: float(p["csi"] - (a * p[xk] + b)) for p in pts}
        NUM[name][xk] = dict(slope=float(a), intercept=float(b), r_pure_unets=r, n_pure=len(pure), residuals=resid)
        for p in pts:
            hyb = p["key"].startswith("hybrid")
            ax.scatter(p[xk], p["csi"], s=48, color=C[p["key"]], marker="D" if hyb else "o",
                       edgecolor=SURF, lw=1.0, zorder=3)
        ax.set_xlabel(xl)
        ax.margins(x=0.06, y=0.08)
    axes[0].set_ylabel("CSI, VIL ≥ 181, 5–30 min")
    hs, ls = [], []
    for k in keys:
        n = sum(p["key"] == k for p in pts)
        hs.append(Line2D([], [], ls="", marker="D" if k.startswith("hybrid") else "o", ms=6.5, color=C[k]))
        ls.append(f"{LABEL[k]} ({n} seed{'s' if n > 1 else ''})")
    hs.append(Line2D([], [], color=GRAY, ls="--", lw=1.2))
    ls.append("Fit: pure U-Nets")
    legend_top(fig, hs, ls, y=0.99, ncol=4)
    sf.save(fig, name, FIG)


# ------------------------------------- 5c: at matched bias, is there any skill left? (forecast-threshold sweep)
def sweep(J, T, leads=SHORT):
    """CSI and bias for every forecast threshold tau (0-255) at observed threshold T, from a joint histogram
    (12 leads, 256 obs, 256 forecast)."""
    j = J[leads].sum(0).astype(np.float64)
    yes = j[T:].sum(0)[::-1].cumsum()[::-1]  # forecast >= tau, observed >= T
    no = j[:T].sum(0)[::-1].cumsum()[::-1]  # forecast >= tau, observed < T
    obs = j[T:].sum()
    return yes / (obs + no), (yes + no) / obs


def threshold_sweep(name="5c_threshold_sweep", thr=(133, 181, 219)):
    f = OUT / "filter_bank_hist.npz"
    if not f.exists():
        print("skip", name, "(run nowcast.filter_bank_infer first)")
        return
    H = np.load(f)
    fig, axes = plt.subplots(1, len(thr), figsize=(12.6, 3.9))
    NUM[name] = dict(n_windows=int(len(H["window_index"])))
    for ax, T in zip(axes, thr):
        NUM[name][T] = {}
        for k in FAMS:
            for s in SEEDS:
                csi, bias = sweep(H[f"{k}{s}"], T)
                ok = (bias > 0.05) & (bias < 1.6)
                ax.plot(bias[ok], csi[ok], color=C[k], lw=1.3, alpha=0.9, zorder=2)
                ax.scatter(bias[T], csi[T], s=40, color=C[k], edgecolor=SURF, lw=1.0, zorder=4)
                best = int(np.argmax(csi))
                NUM[name][T][f"{k}{s or '-s0'}"] = dict(csi_at_T=float(csi[T]), bias_at_T=float(bias[T]),
                                                        csi_best=float(csi[best]), tau_best=best,
                                                        bias_best=float(bias[best]))
        ax.axvline(1, color=AXIS, lw=0.9, zorder=1)
        ax.set_xlim(0, 1.6)
        ax.set_xlabel(f"Frequency bias, VIL ≥ {T}")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("CSI, 5–30 min")
    for T in thr:
        best = {k: [NUM[name][T][f"{k}{s or '-s0'}"]["csi_best"] for s in SEEDS] for k in FAMS}
        at = {k: [NUM[name][T][f"{k}{s or '-s0'}"]["csi_at_T"] for s in SEEDS] for k in FAMS}
        NUM[name][T]["summary"] = {k: dict(csi_at_T_mean=float(np.mean(at[k])), csi_best_mean=float(np.mean(best[k])),
                                           gain_at_T=float(np.mean(at[k]) - np.mean(at["plain"])),
                                           gain_best=float(np.mean(best[k]) - np.mean(best["plain"])))
                                   for k in FAMS}
    hs = [Line2D([], [], color=C[k], lw=1.6) for k in FAMS] + [
        Line2D([], [], ls="", marker="o", ms=6, color=INK2)]
    legend_top(fig, hs, [f"{LABEL[k]} (3 seeds)" for k in FAMS] + ["Forecast threshold = observed threshold"],
               y=0.99)
    sf.save(fig, name, FIG)


# ----------------------------------------------------------- 5d: which log-spiral channels the network leans on
def spiral_ablation(name="5d_spiral_ablation"):
    f = OUT / "spiral_ablation.npz"
    if not f.exists():
        print("skip", name, "(run nowcast.filter_bank_infer --ablate first)")
        return
    A = np.load(f)
    c = A["counts"].astype(np.float64)  # (seed, group, hmf, thr, lead)
    groups = [str(g) for g in A["groups"]]
    from nowcast.evaluate import load_model
    net, _ = load_model(sf.ROOT / "runs/nowcast/unet-spiral_full-s1/best.pt", "cpu")
    with torch.no_grad():
        ker = net.spiral.bank.kernels().real.numpy()
    spec = net.spiral.bank.spec
    pick = [next(i for i, (m, k) in enumerate(spec) if m == mm and (mm == 0 or k > 0)) for mm in range(5)]
    show_groups = ["m0", "m1", "m2", "m3", "m4", "all"]
    fig = plt.figure(figsize=(10.4, 5.4))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 2.1], hspace=0.35, wspace=0.25)
    bottom = gs[1, :].subgridspec(1, 2, wspace=0.32)
    for j, i in enumerate(pick):
        ax = fig.add_subplot(gs[0, j])
        kk = ker[i][8:-8, 8:-8]  # central 17 x 17 px (34 km): the kernels' support
        v = abs(kk).max()
        ax.imshow(kk, cmap=DIV, vmin=-v, vmax=v, interpolation="nearest")
        sf.frame_axes(ax)
        ax.set_title(f"m = {j}", loc="center", fontweight="normal", color=INK2)
    NUM[name] = dict(n_windows=int(len(A["window_index"])), groups=groups)
    for col, (ti, lab) in enumerate(((4, "ΔCSI, VIL ≥ 181, 5–30 min"), (4, "Δ frequency bias, VIL ≥ 181, 5–30 min"))):
        ax = fig.add_subplot(bottom[0, col])
        metric = "csi" if col == 0 else "bias"
        val = np.array([[scores(*(c[s, g, q, ti, SHORT].sum() for q in range(3)))[metric] for g in range(len(groups))]
                        for s in range(c.shape[0])])
        d = val - val[:, [groups.index("none")]]
        xs = np.arange(len(show_groups))
        for s, mk in zip(range(c.shape[0]), ("o", "s", "^")):
            ax.scatter(xs, [d[s, groups.index(g)] for g in show_groups], color=C["spiral"], marker=mk, s=34,
                       edgecolor=SURF, lw=0.8, zorder=3)
        ax.hlines([d[:, groups.index(g)].mean() for g in show_groups], xs - 0.28, xs + 0.28, color=INK, lw=1.4,
                  zorder=4)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(["m = 0", "m = 1", "m = 2", "m = 3", "m = 4", "All"])
        ax.set_xlabel("Spiral channels replaced by their mean")
        ax.set_ylabel(lab)
        ax.set_xlim(-0.5, len(xs) - 0.5)
        NUM[name][metric] = dict(baseline=val[:, groups.index("none")].tolist(),
                                 delta={g: d[:, groups.index(g)].tolist() for g in show_groups})
    hs = [Line2D([], [], ls="", marker=mk, ms=6, color=C["spiral"]) for mk in ("o", "s", "^")] + [
        Line2D([], [], color=INK, lw=1.4)]
    legend_top(fig, hs, ["Spiral seed 0", "Spiral seed 1", "Spiral seed 2", "Seed mean"], y=0.97)
    sf.save(fig, name, FIG)


# ------------------------------------------------------------------------------------ 5e: one storm, three models
def example(name="5e_example", leads=(1, 3, 5)):
    f = OUT / "filter_bank_case.npz"
    if not f.exists():
        print("skip", name, "(run nowcast.filter_bank_infer --cases first)")
        return
    s = np.load(f)
    truth = s["truth"]
    box = sf.crop_box(truth[leads[1]])
    rows = [("truth", "Observed")] + [(k, LABEL[k]) for k in FAMS]
    fig, axes = plt.subplots(len(rows), len(leads), figsize=(2.35 * len(leads) + 1.2, 2.35 * len(rows)))
    NUM[name] = dict(id=str(s["id"]), start=int(s["start"]), date=str(s["date"]), seeds=dict(plain=0, hermite=0, spiral=1))
    for i, (k, lab) in enumerate(rows):
        for j, li in enumerate(leads):
            field = s[k][li]
            score = None if k == "truth" else sf.csi_field(field, truth[li])
            sf.show(axes[i, j], field, box, score)
            if k != "truth":
                NUM[name][f"{k}_csi181_{LEADS[li]}min"] = float(score)
            if i == 0:
                axes[i, j].set_title(f"+{LEADS[li]} min", loc="center", fontweight="normal", color=INK2)
            if j == 0:
                axes[i, j].set_ylabel(lab, color=INK2)
    fig.subplots_adjust(wspace=0.04, hspace=0.06)
    sf.vil_colorbar(fig, axes)
    sf.save(fig, name, FIG)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    gain_map()
    bias_vs_csi()
    threshold_sweep()
    spiral_ablation()
    example()
    (FIG / "numbers.json").write_text(json.dumps(NUM, indent=1, default=str))
    print("wrote", (FIG / "numbers.json").relative_to(sf.ROOT))


if __name__ == "__main__":
    main()
