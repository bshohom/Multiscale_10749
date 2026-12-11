"""Where the Hermite and log-spiral filter banks help, storm by storm, and the windows that show it best.

    python -m nowcast.filter_bank_cases     # -> nowcast/outputs/figures/slides_updated/filter_banks/6*.png,
                                            #    cases.json (selected windows with their per-seed gains and features)

Per-window score: CSI at VIL >= 181 over the 5-30 min leads of that window (hits, misses and false alarms summed over
its pixels and leads 1-6), from the evaluation files. Gain = family seed k minus plain seed k, for k = 0, 1, 2.
Only windows in the top half of observed VIL >= 181 area (5-30 min) are used, so a window's CSI rests on enough pixels.

Selection (one window per SEVIR event):
    robust win    all three seed-paired gains > 0, ranked by the smallest of the three (not seed luck)
    robust loss   all three < 0, ranked by the largest of the three
Example forecasts come from each family's median seed by CSI-M (plain s0, Hermite s0, spiral s1) on the CPU.

Storm descriptors are measured on the last input frame (t = 0): heavy cores are 4-connected VIL >= 181 regions of at
least 4 px; the envelope is VIL >= 133.
"""
import json

import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import ndimage

from nowcast import data
from nowcast import slide_figures as sf
from nowcast.evaluate import load_model
from nowcast.slide_figures import C, GRAY, INK, INK2, LABEL, LEADS, OUT, SURF, plt

FIG = sf.FIG / "filter_banks"
STEM = dict(plain="unet-plain_full", hermite="unet-hermite_full", spiral="unet-spiral_full")
SEEDS = ("", "-s1", "-s2")
SHOW_SEED = dict(plain="", hermite="", spiral="-s1")
TI, T, SHORT, SHOW_LEAD = 4, 181, slice(0, 6), 3  # VIL 181; 5-30 min; display +20 min
FEATS = [("plain_bias", "Plain U-Net bias, VIL ≥ 181"), ("core_fraction", "Core area / envelope area"),
         ("n_cores", "Heavy cores (count)"), ("edge_gradient", "Envelope edge gradient (VIL / km)")]


def per_window():
    z = {k: [np.load(OUT / f"{v}{s}_test-full.npz") for s in SEEDS] for k, v in STEM.items()}
    hmf = {k: [np.stack([zz[a][:, TI, SHORT].sum(1).astype(float) for a in ("hits", "misses", "false")]) for zz in v]
           for k, v in z.items()}
    csi = {k: np.array([h / np.maximum(h + m + f, 1) for h, m, f in v]) for k, v in hmf.items()}  # (3, N)
    obs = hmf["plain"][0][0] + hmf["plain"][0][1]
    big = obs >= np.percentile(obs[obs > 0], 50)
    bias = np.mean([(h + f) / np.maximum(h + m, 1) for h, m, f in hmf["plain"]], 0)
    gain = {k: csi[k] - csi["plain"] for k in ("hermite", "spiral")}
    return z["plain"][0], big, gain, bias, csi


def descriptors(ids, starts, idx):
    out = np.full((len(idx), 3), np.nan)
    for n, i in enumerate(idx):
        f = np.asarray(np.load(data.CACHE / f"{ids[i]}.npy", mmap_mode="r")[starts[i] + data.IN_LEN - 1])
        lab, _ = ndimage.label(f >= T)
        sizes = np.bincount(lab.ravel())[1:]
        env = f >= 133
        edge = env ^ ndimage.binary_erosion(env)
        g = np.hypot(*np.gradient(f.astype(float)))
        out[n] = [(sizes >= 4).sum(), (f >= T).sum() / max(env.sum(), 1), g[edge].mean() if edge.any() else np.nan]
    return out


def pick(ids, order, n, taken):
    """First n windows in `order` from events not used yet."""
    out = []
    for i in order:
        if ids[i] not in taken:
            out.append(int(i))
            taken.add(ids[i])
        if len(out) == n:
            break
    return out


# ------------------------------------------------------------------------- 6a: which storms the gain comes from
def gain_by_storm(feat, gain, big, name="6a_gain_by_storm_type"):
    fig, axes = plt.subplots(1, len(FEATS), figsize=(13.2, 3.7), sharey=True)
    num = {}
    for ax, (key, lab) in zip(axes, FEATS):
        x = feat[key][big]
        ok = np.isfinite(x)
        q = np.quantile(x[ok], [0, 0.25, 0.5, 0.75, 1])
        b = np.digitize(x, q[1:-1])
        num[key] = dict(quartile_edges=q.tolist())
        for off, k in ((-0.1, "hermite"), (0.1, "spiral")):
            g = gain[k][:, big]
            per_seed = np.array([[g[s, ok & (b == j)].mean() for j in range(4)] for s in range(3)])
            xs = np.arange(4) + off
            ax.vlines(xs, per_seed.min(0), per_seed.max(0), color=C[k], lw=1.4, zorder=2)
            ax.plot(xs, per_seed.mean(0), color=C[k], lw=1.6, marker="o", ms=5.5, markeredgecolor=SURF,
                    markeredgewidth=1.2, zorder=3)
            num[key][k] = dict(mean=per_seed.mean(0).tolist(), seed_min=per_seed.min(0).tolist(),
                               seed_max=per_seed.max(0).tolist())
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(range(4))
        ax.set_xticklabels([f"{q[j]:.2g}\n–{q[j + 1]:.2g}" for j in range(4)], fontsize=8.5)
        ax.set_xlim(-0.4, 3.4)
        ax.set_xlabel(lab)
    axes[0].set_ylabel("ΔCSI vs plain, VIL ≥ 181, 5–30 min")
    hs = [Line2D([], [], color=C[k], lw=1.6, marker="o", ms=5.5, markeredgewidth=0) for k in ("hermite", "spiral")]
    hs.append(Line2D([], [], color=INK2, lw=1.4))
    fig.legend(hs, [f"{LABEL[k]} − plain (seed mean)" for k in ("hermite", "spiral")] + ["Range over 3 seed pairs"],
               loc="lower left", bbox_to_anchor=(0.06, 0.98), ncol=3, frameon=False, fontsize=9)
    sf.save(fig, name, FIG)
    return num


# ---------------------------------------------------------------------------------------------- case galleries
CONT = ListedColormap(["#ececec", "#4d4d4d", "#ec4647", "#257de0"])  # rain < 181, hit, miss, false alarm


def contingency(pred, truth):
    c = np.full(truth.shape, np.nan)
    c[truth >= 16] = 0
    p, o = pred >= T, truth >= T
    c[p & o], c[~p & o], c[p & ~o] = 1, 2, 3
    return c


def forecasts(ids, starts, idx, nets):
    out = {}
    for i in idx:
        seq = np.asarray(np.load(data.CACHE / f"{ids[i]}.npy", mmap_mode="r")[starts[i]:starts[i] + data.SEQ_LEN])
        x = torch.from_numpy(seq[None, :data.IN_LEN].copy())
        f = dict(truth=seq[data.IN_LEN:])
        with torch.no_grad():
            for k, net in nets.items():
                f[k] = np.round(net.predict(x)[0].numpy()).clip(0, 255)
        out[i] = f
    return out


def gallery(cases, fc, z, name, lead=SHOW_LEAD):
    models = ("plain", "hermite", "spiral")
    n = len(cases)
    fig, axes = plt.subplots(n, 7, figsize=(15.4, 2.3 * n + 0.2), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1] * 4 + [1] * 3, wspace=0.04, hspace=0.06))
    for r, i in enumerate(cases):
        f = fc[i]
        truth = f["truth"][lead]
        box = sf.crop_box(truth)
        sf.show(axes[r, 0], truth, box)
        for c, k in enumerate(models, 1):
            sf.show(axes[r, c], f[k][lead], box, sf.csi_field(f[k][lead], truth))
            ax = axes[r, 3 + c]
            ax.imshow(contingency(f[k][lead], truth)[box], cmap=CONT, vmin=-0.5, vmax=3.5, interpolation="nearest")
            sf.frame_axes(ax)
        axes[r, 0].set_ylabel(f"{z['dates'][i]}\n{z['ids'][i]}", color=INK2, fontsize=9)
    for c, lab in enumerate(["Observed"] + [LABEL[k] for k in models] + [LABEL[k] for k in models]):
        axes[0, c].set_title(lab, loc="center", fontweight="normal", color=INK2, fontsize=9.5)
    # gap between the field block and the contingency block
    for r in range(n):
        for c in range(4, 7):
            p = axes[r, c].get_position()
            axes[r, c].set_position([p.x0 + 0.012, p.y0, p.width, p.height])
    sm = plt.cm.ScalarMappable(cmap=sf.VIL_CMAP, norm=sf.VIL_NORM)
    p0 = axes[-1, 0].get_position()
    cax = fig.add_axes([p0.x0, p0.y0 - 0.07, axes[-1, 3].get_position().x1 - p0.x0, 0.018], label="<colorbar>")
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=sf.THR)
    cb.set_label(f"VIL (pixel value), +{LEADS[lead]} min", color=INK2)
    cb.outline.set_visible(False)
    hs = [Patch(color=c) for c in CONT.colors[1:]] + [Patch(color=CONT.colors[0])]
    p1 = axes[-1, 4].get_position()
    fig.legend(hs, [f"Hit (VIL ≥ {T})", "Miss", "False alarm", f"Observed rain < {T}"], loc="upper left",
               bbox_to_anchor=(p1.x0, p1.y0 - 0.035), ncol=2, frameon=False, fontsize=9)
    sf.save(fig, name, FIG)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    z, big, gain, bias, csi = per_window()
    ids, starts = z["ids"], z["starts"]
    bi = np.where(big)[0]
    d = np.full((len(ids), 3), np.nan)
    d[bi] = descriptors(ids, starts, bi)
    feat = dict(plain_bias=bias, n_cores=d[:, 0], core_fraction=d[:, 1], edge_gradient=d[:, 2])
    strat = gain_by_storm(feat, gain, big)

    taken, sel = set(), {}
    for k in ("hermite", "spiral"):
        g = gain[k]
        win = np.where(big & (g > 0).all(0))[0]
        sel[f"{k}_win"] = pick(ids, win[np.argsort(-g[:, win].min(0))], 3, taken)
        loss = np.where(big & (g < 0).all(0))[0]
        sel[f"{k}_loss"] = pick(ids, loss[np.argsort(g[:, loss].max(0))], 1, taken)
    every = sorted({i for v in sel.values() for i in v})
    nets = {k: load_model(sf.ROOT / "runs" / "nowcast" / f"{STEM[k]}{s}" / "best.pt", "cpu")[0].eval()
            for k, s in SHOW_SEED.items()}
    fc = forecasts(ids, starts, every, nets)
    gallery(sel["hermite_win"], fc, z, "6b_hermite_cases")
    gallery(sel["spiral_win"], fc, z, "6c_spiral_cases")
    gallery(sel["hermite_loss"] + sel["spiral_loss"], fc, z, "6d_counter_cases")

    def info(i):
        return dict(index=i, id=str(ids[i]), start=int(starts[i]), date=str(z["dates"][i]),
                    csi181_5to30=dict(plain=csi["plain"][:, i].round(3).tolist(), hermite=csi["hermite"][:, i].round(3).tolist(),
                                      spiral=csi["spiral"][:, i].round(3).tolist()),
                    gain_hermite=gain["hermite"][:, i].round(3).tolist(), gain_spiral=gain["spiral"][:, i].round(3).tolist(),
                    **{k: (None if not np.isfinite(v[i]) else round(float(v[i]), 3)) for k, v in feat.items()},
                    shown_csi181=dict(lead_min=int(LEADS[SHOW_LEAD]), **{k: round(sf.csi_field(fc[i][k][SHOW_LEAD],
                                      fc[i]["truth"][SHOW_LEAD]), 3) for k in STEM}))
    pop = {k: dict(median=float(np.nanmedian(v[big]))) for k, v in feat.items()}
    (FIG / "cases.json").write_text(json.dumps(dict(stratification=strat, population=pop,
                                                    cases={k: [info(i) for i in v] for k, v in sel.items()}), indent=1))
    print("wrote", (FIG / "cases.json").relative_to(sf.ROOT))


if __name__ == "__main__":
    main()
