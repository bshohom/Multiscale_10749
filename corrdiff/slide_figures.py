"""Slide figures for the CorrDiff-Mini replication and its stochastic-interpolant (SI) variant, in the style
of the nowcasting deck (nowcast/slide_figures.py, figures 1a-1f): data only, no titles or sentences in the
figures; assertions, talking points and caveats are in corrdiff/figures/slides/NOTES.md.

    ~/miniconda3/envs/corrdiff/bin/python corrdiff/slide_figures.py [RUN]      # RUN defaults to mini_ref

Reads runs/<RUN>/eval/{regression,all,si_35,si_200}.nc (205 test times in 2021, 64 members, 64 x 64 HRRR
patches at 3 km, 10 m u and v in m/s). Scores are recomputed here from the samples (they match
eval/summary.txt to 3 decimals) and cached with the spectra and rank counts in figures/slides/cache.npz.

Categorical scores use the nowcast leaderboard's scorer unchanged (nowcast.metrics.Scores: hits, misses and
false alarms pooled over samples and pixels, one CSI per threshold, CSI-M = their mean, headline at pool 1).
The field is 10 m wind speed. The six thresholds are the speeds exceeded by the same fraction of pixels as
SEVIR's VIL thresholds 16, 74, 133, 160, 181, 219 (21.9 ... 0.058%, nowcast data NOTES 0i), read off the
2018-2020 training HRRR so the test year does not set them. Speeds go in multiplied by 255, so Scores' /255
leaves MSE in (m/s)^2. An ensemble is scored two ways: each member as its own deterministic forecast
(counts pooled over the 64 members; the per-member spread is the "member range"), and the ensemble mean.

Maps show 10 m wind speed |(u, v)| with direction arrows every 8 px. Per-panel badges are the CSI-M of the
field shown for that time (thresholds with no event in either field are skipped, as in Scores.result()).

Colour follows the model in every figure (the deck's validated slot order): UNet gray (deterministic
baseline), CorrDiff blue, SI 200 steps orange, SI 35 steps aqua.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import netCDF4  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
RUN = sys.argv[1] if len(sys.argv) > 1 else "mini_ref"
EVAL = HERE / "runs" / RUN / "eval"
FIG = HERE / "figures" / "slides"
FIG.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
GRAY = "#9c9c9c"
MODELS = ["regression", "all", "si_35", "si_200"]
LABEL = dict(regression="UNet", all="CorrDiff", si_35="SI, 35 steps", si_200="SI, 200 steps")
C = dict(regression=GRAY, all="#257de0", si_200="#f47230", si_35="#00b894")
NFE = dict(regression=1, all=35, si_35=35, si_200=200)
# Params (M) and G multiply-adds per network call on a 64 x 64 patch (torch FlopCounterMode / 2, as the nowcast
# deck counts): regression UNet 10.861 M / 10.402 G, EDM denoiser 10.862 M / 10.406 G, SI drift 10.863 M / 10.409 G.
PARAMS = dict(regression=10.861, all=10.861 + 10.862, si_35=10.861 + 10.863, si_200=10.861 + 10.863)
GMACS = dict(regression=10.402, all=10.402 + 35 * 10.406, si_35=10.402 + 35 * 10.409, si_200=10.402 + 200 * 10.409)
MEMBERS = 64
KM = 3.0  # HRRR grid spacing
NUM = {}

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
})
# wind speed: the deck's one-hue blue ramp (steps 100-700), stepped like the VIL scale, 2 m/s bins
SPD_LEVELS = list(range(0, 30, 2))
SPD_CMAP = ListedColormap(["#f4f8fe", "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced",
                           "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"])
SPD_NORM = BoundaryNorm(SPD_LEVELS, SPD_CMAP.N)
# ensemble spread: second sequential context, violet (orange is taken by SI)
SPR_CMAP = LinearSegmentedColormap.from_list("violet", ["#f6f4fe", "#c9bff7", "#9887ef", "#6a4ce2", "#3d2a8f"])
DIV = LinearSegmentedColormap.from_list("red_gray_blue", ["#ec4647", "#efefef", "#257de0"])


# ------------------------------------------------------------------------------------------------ data
def load(name):
    ds = netCDF4.Dataset(EVAL / f"{name}.nc")
    t = np.stack([np.asarray(ds["truth"][v][:], np.float32) for v in ("10u", "10v")])          # (2,T,y,x)
    p = np.stack([np.asarray(ds["prediction"][v][:], np.float32) for v in ("10u", "10v")])     # (2,M,T,y,x)
    x = np.stack([np.asarray(ds["input"][v][:], np.float32) for v in ("u10m", "v10m")])         # (2,T,y,x)
    times = np.asarray(ds["time"][:])
    return t, p, x, times


def crps_ens(p, t):
    """Per-pixel ensemble CRPS, E|X - y| - E|X - X'| / 2 (xskillscore's estimator). p (M,...), t (...)."""
    m = p.shape[0]
    ps = np.sort(p, 0)
    i = np.arange(1, m + 1).reshape((m,) + (1,) * t.ndim)
    return np.abs(p - t[None]).mean(0) - ((2 * i - m - 1) * ps).sum(0) / m ** 2


def radial_psd(f):
    """Hann-windowed radial power spectrum over the last two axes (64 x 64) -> (..., 32) for k = 1..32."""
    n = f.shape[-1]
    w = np.outer(np.hanning(n), np.hanning(n))
    F = np.abs(np.fft.fft2((f - f.mean((-1, -2), keepdims=True)) * w)) ** 2
    ky, kx = np.meshgrid(np.fft.fftfreq(n) * n, np.fft.fftfreq(n) * n, indexing="ij")
    kr = np.rint(np.hypot(kx, ky)).astype(int)
    out = np.stack([F[..., kr == k].sum(-1) for k in range(1, n // 2 + 1)], -1)
    return out


def compute():
    cache = FIG / "cache.npz"
    if cache.exists() and all(cache.stat().st_mtime > (EVAL / f"{m}.nc").stat().st_mtime for m in MODELS):
        return dict(np.load(cache))
    d = {}
    rng = np.random.default_rng(0)
    pix = rng.integers(0, 64, (2, 4000))
    for name in MODELS:
        t, p, x, times = load(name)
        if "truth" not in d:
            d["truth"], d["input"], d["times"] = t, x, times
            d["psd_truth"] = (radial_psd(t[0]) + radial_psd(t[1])).mean(0)
        else:
            assert np.array_equal(d["truth"], t), f"{name}: different truth"
        mean = p.mean(1)
        d[f"{name}_crps"] = np.stack([crps_ens(p[v], t[v]).mean((-1, -2)) for v in range(2)])   # (2,T)
        d[f"{name}_rmse"] = np.sqrt(((mean - t) ** 2).mean((-1, -2)))                           # (2,T)
        d[f"{name}_spread"] = p.std(1).mean((-1, -2))                                            # (2,T)
        d[f"{name}_var"] = p.var(1, ddof=1).mean((-1, -2))                                       # (2,T)
        d[f"{name}_mse"] = ((mean - t) ** 2).mean((-1, -2))                                      # (2,T)
        d[f"{name}_members"] = p[:, :4]                                                          # (2,4,T,y,x)
        d[f"{name}_mean"] = mean
        d[f"{name}_spd_std"] = np.hypot(p[0], p[1]).std(0)                                       # (T,y,x)
        d[f"{name}_psd"] = (radial_psd(p[0, :16]) + radial_psd(p[1, :16])).mean((0, 1))          # 16 members
        if name != "regression":  # rank of the truth among the 64 members, 4000 pixels per time and component
            sub = p[:, :, :, pix[0], pix[1]]                                                     # (2,M,T,P)
            tt = t[:, :, pix[0], pix[1]]
            d[f"{name}_rank"] = np.bincount((sub < tt[:, None]).sum(1).ravel(), minlength=p.shape[1] + 1)
        del p
        print("computed", name, flush=True)
    np.savez_compressed(cache, **d)
    return d


D = compute()

sys.path.insert(0, str(HERE.parent))
from nowcast.metrics import Scores  # noqa: E402  the nowcast leaderboard's scorer, unchanged
import torch  # noqa: E402

SEVIR_PCT_GE = [21.8784, 9.9589, 2.2435, 0.7917, 0.3555, 0.0582]  # % of SEVIR pixels >= 16, 74, ..., 219
SCALE = 255.0


def thresholds():
    """Wind speeds (m/s, 0.1 m/s) exceeded by SEVIR's per-threshold pixel fractions, on 2018-2020 HRRR."""
    ds = netCDF4.Dataset(HERE / "data" / "hrrr_mini_split" / "train.nc")
    spd = np.hypot(np.asarray(ds["output"]["10u"][::5]), np.asarray(ds["output"]["10v"][::5]))
    return [round(float(q), 1) for q in np.quantile(spd, 1 - np.array(SEVIR_PCT_GE) / 100)]


def scores_for(fields, thr):
    """One Scores over all test times; fields (T, y, x) wind speed in m/s."""
    sc = Scores(1, size=64, thresholds=[t * SCALE for t in thr])
    sc.update(torch.from_numpy(fields[:, None] * SCALE), torch.from_numpy(D["truth_spd"][:, None] * SCALE))
    return sc


def per_time_csim(sc):
    """CSI-M per test time from Scores.samples() (pool 1), skipping undefined thresholds like result()."""
    s = sc.samples()
    h, m, f = (s[k][:, :, 0].astype(float) for k in ("hits", "misses", "false"))  # (T, thr)
    with np.errstate(invalid="ignore", divide="ignore"):
        csi = np.where(h + m + f > 0, h / (h + m + f), np.nan)
    return [None if np.isnan(r).all() else float(np.nanmean(r)) for r in csi]


def headline(sc, thr):
    s = sc.summary(1)
    r = sc.result()  # frequency bias per threshold, pool 1, the single "lead"
    return dict(csim=s["CSI-M"], mse=s["MSE x1e3"] / 1e3,
                **{f"csi_{t}": s[f"CSI-{st}"] for t, st in zip(thr, sc.thresholds)},
                bias=[float(b) for b in r["bias"][0, :, 0]])


def categorical():
    cache = FIG / "categorical.json"
    if cache.exists() and cache.stat().st_mtime > (FIG / "cache.npz").stat().st_mtime:
        return json.loads(cache.read_text())
    thr = thresholds()
    out = dict(thresholds=thr)
    for name in MODELS:
        ds = netCDF4.Dataset(EVAL / f"{name}.nc")
        u, v = (np.asarray(ds["prediction"][c][:], np.float64) for c in ("10u", "10v"))  # (M, T, y, x)
        spd = np.hypot(u, v)
        n = 1 if name == "regression" else spd.shape[0]
        pooled = Scores(1, size=64, thresholds=[t * SCALE for t in thr])
        member_csim, member_csi_top, first = [], [], None
        for k in range(n):
            sc = scores_for(spd[k], thr)
            hk = headline(sc, thr)
            member_csim.append(hk["csim"])
            member_csi_top.append(hk[f"csi_{thr[-1]}"])
            if k == 0:
                first = per_time_csim(sc)
            pooled.update(torch.from_numpy(spd[k][:, None] * SCALE), torch.from_numpy(D["truth_spd"][:, None] * SCALE))
        mean_sc = scores_for(np.hypot(u.mean(0), v.mean(0)), thr)
        out[name] = dict(members=headline(pooled, thr), member_csim=member_csim, member_csi_top=member_csi_top,
                         mean=headline(mean_sc, thr), per_time_member1=first, per_time_mean=per_time_csim(mean_sc))
        print("scored", name, flush=True)
    cache.write_text(json.dumps(out))
    return out


D["truth_spd"] = np.hypot(*D["truth"]).astype(np.float64)
CAT = categorical()
THR = CAT["thresholds"]
T = D["truth"].shape[1]
DATES = [np.datetime64("1990-01-01T00") + np.timedelta64(int(h), "h") for h in D["times"]]


def date(i):
    return str(DATES[i]).replace("T", " ")[:13] + " UTC"


def crps(name, i=None):
    v = D[f"{name}_crps"].mean(0)
    return v if i is None else float(v[i])


# ------------------------------------------------------------------------------------------------ cases
# Cases picked on CSI-M of the fields shown (member 1), as 1d picks on CSI. Eligible: the truth reaches the
# third threshold, so CSI-M is defined at three or more thresholds. gain > 0: the generative members beat the UNet.
truth_spd = np.hypot(*D["truth"])
csim1 = {m: np.array([np.nan if v is None else v for v in CAT[m]["per_time_member1"]]) for m in MODELS}
gain = (csim1["all"] + csim1["si_200"]) / 2 - csim1["regression"]
ok = np.where((truth_spd.max((-1, -2)) >= THR[2]) & ~np.isnan(gain))[0]
order = ok[np.argsort(gain[ok])]
# representative: the eligible time whose per-model CSI-Ms are closest to the leaderboard's (members pooled)
dist = sum(abs(csim1[m] - CAT[m]["members"]["csim"]) for m in MODELS)
CASES = {
    "Representative": int(ok[np.argmin(dist[ok])]),
    "Generative gain": int(order[-1]),
    "UNet win": int(order[0]),
    "Strongest wind": int(np.argmax(truth_spd.max((-1, -2)))),
}
NUM["case_selection"] = dict(eligible_times=int(len(ok)), median_gain=float(np.median(gain[ok])),
                             frac_gain_positive=float((gain[ok] > 0).mean()))
NUM["cases"] = {k: dict(index=i, date=date(i), truth_max_speed=float(truth_spd[i].max()),
                        crps={m: crps(m, i) for m in MODELS},
                        csim_member1={m: CAT[m]["per_time_member1"][i] for m in MODELS},
                        csim_ens_mean={m: CAT[m]["per_time_mean"][i] for m in MODELS})
                for k, i in CASES.items()}


# ------------------------------------------------------------------------------------------------ helpers
def frame_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(AXIS)
        sp.set_linewidth(0.6)
    ax.grid(False)


def csim_badge(name, i, kind="member1"):
    v = CAT[name]["per_time_member1" if kind == "member1" or name == "regression" else "per_time_mean"][i]
    return "—" if v is None else f"{v:.2f}"


def badge(ax, s):
    ax.text(0.03, 0.97, s, transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.2", fc=SURF, ec="none", alpha=0.85))


def wind(ax, u, v, score=None, arrows=True):
    ax.imshow(np.hypot(u, v), cmap=SPD_CMAP, norm=SPD_NORM, interpolation="nearest", origin="lower")
    if arrows:
        s = 8
        yy, xx = np.mgrid[s // 2:64:s, s // 2:64:s]
        ax.quiver(xx, yy, u[s // 2::s, s // 2::s], v[s // 2::s, s // 2::s], color=INK, alpha=0.75,
                  scale=260, width=0.006, headwidth=3.5, headlength=4, pivot="mid")
    frame_axes(ax)
    ax.set_xlim(-0.5, 63.5)
    ax.set_ylim(-0.5, 63.5)
    if score is not None:
        badge(ax, score)


def colorbar(fig, axes, mappable, label, ticks=None, cax=None):
    kw = dict(cax=cax) if cax is not None else dict(ax=axes, fraction=0.025, pad=0.015)
    cb = fig.colorbar(mappable, ticks=ticks, **kw)
    cb.set_label(label, color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.5)
    return cb


def speed_bar(fig, axes, cax=None):
    return colorbar(fig, axes, plt.cm.ScalarMappable(cmap=SPD_CMAP, norm=SPD_NORM), "Wind speed (m/s)",
                    SPD_LEVELS[::2], cax)


def top_legend(fig, handles, labels, y_pad=0.06):
    top = max(a.get_position().y1 for a in fig.axes)
    left = min(a.get_position().x0 for a in fig.axes)
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(left - 0.01, top + y_pad / fig.get_figheight()),
               ncol=len(labels), frameon=False, fontsize=9, handlelength=1.8, columnspacing=1.4)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("wrote", (FIG / f"{name}.png").relative_to(HERE.parent))


def member(name, k, i):
    m = D[f"{name}_members"]
    return m[0, k, i], m[1, k, i]


# ------------------------------------------------------------------------------------------------ figures
def examples():
    """c1: ERA5 input, HRRR, UNet, one CorrDiff member, one SI member, for three test times."""
    cols = [("ERA5 input", None), ("HRRR (truth)", None), ("UNet", "regression"),
            ("CorrDiff, member 1", "all"), ("SI 200 steps, member 1", "si_200")]
    fig, axes = plt.subplots(len(CASES), len(cols), figsize=(11.5, 2.35 * len(CASES)))
    for r, (case, i) in enumerate(CASES.items()):
        wind(axes[r, 0], *D["input"][:, i])
        wind(axes[r, 1], *D["truth"][:, i])
        for c, (_, m) in enumerate(cols[2:], 2):
            wind(axes[r, c], *member(m, 0, i), csim_badge(m, i))
        axes[r, 0].set_ylabel(f"{case}\n{date(i)[:10]}", color=INK2, fontsize=9)
    for c, (t, _) in enumerate(cols):
        axes[0, c].set_title(t, fontsize=9.5)
    fig.subplots_adjust(wspace=0.04, hspace=0.06)
    speed_bar(fig, axes)
    save(fig, "c1_examples")


def ensemble(case="Representative"):
    """c2: four members, the ensemble mean and the spread, CorrDiff vs SI 200 steps."""
    i = CASES[case]
    rows = ["all", "si_200"]
    fig, axes = plt.subplots(len(rows), 6, figsize=(13.2, 2.35 * len(rows)))
    vmax = max(float(np.percentile(D[f"{m}_spd_std"][i], 99.5)) for m in rows)
    vmax = float(np.ceil(vmax))
    for r, m in enumerate(rows):
        for k in range(4):
            wind(axes[r, k], *member(m, k, i), arrows=False)
        wind(axes[r, 4], *D[f"{m}_mean"][:, i], arrows=False)
        im = axes[r, 5].imshow(D[f"{m}_spd_std"][i], cmap=SPR_CMAP, vmin=0, vmax=vmax, origin="lower",
                               interpolation="nearest")
        frame_axes(axes[r, 5])
        badge(axes[r, 4], csim_badge(m, i, "mean"))
        axes[r, 0].set_ylabel(LABEL[m], color=INK2, fontsize=9.5)
    for c, t in enumerate(["Member 1", "Member 2", "Member 3", "Member 4", "Ensemble mean", "Spread"]):
        axes[0, c].set_title(t, fontsize=9.5)
    fig.subplots_adjust(wspace=0.04, hspace=0.06, right=0.86)
    pos = [a.get_position() for a in axes[:, 4]] + [a.get_position() for a in axes[:, 5]]
    x1 = axes[0, 5].get_position().x1
    y0, y1 = min(p.y0 for p in pos), max(p.y1 for p in pos)
    h = (y1 - y0) / 2 - 0.04
    speed_bar(fig, axes, fig.add_axes([x1 + 0.012, y1 - h, 0.012, h]))
    colorbar(fig, axes, im, "Spread (m/s)", None, fig.add_axes([x1 + 0.012, y0, 0.012, h]))
    NUM["ensemble"] = dict(case=case, date=date(i),
                           mean_spread_speed={m: float(D[f"{m}_spd_std"][i].mean()) for m in rows})
    save(fig, "c2_ensemble")


def residuals(case="Representative"):
    """c3: what each generative stage adds to the UNet mean (u component), against the true residual."""
    i = CASES[case]
    u_mu = D["regression_mean"][0, i]
    panels = [("HRRR − UNet", D["truth"][0, i] - u_mu, None),
              ("CorrDiff − UNet", member("all", 0, i)[0] - u_mu, "all"),
              ("SI 200 steps − UNet", member("si_200", 0, i)[0] - u_mu, "si_200"),
              ("SI 35 steps − UNet", member("si_35", 0, i)[0] - u_mu, "si_35")]
    v = max(float(np.percentile(abs(p[1]), 99.5)) for p in panels)
    v = float(np.ceil(v))
    fig, axes = plt.subplots(1, len(panels), figsize=(10.4, 2.7))
    NUM["residuals"] = dict(case=case, date=date(i))
    for ax, (t, f, m) in zip(axes, panels):
        im = ax.imshow(f, cmap=DIV, norm=TwoSlopeNorm(0, -v, v), origin="lower", interpolation="nearest")
        frame_axes(ax)
        ax.set_title(t, fontsize=9.5)
        NUM["residuals"][t] = dict(std=float(f.std()), mean=float(f.mean()))
    fig.subplots_adjust(wspace=0.04)
    colorbar(fig, axes, im, "Δu (m/s)")
    save(fig, "c3_residuals")


def probabilistic():
    """c4b: ensemble scores over the 205 test times, recomputed from the samples."""
    rows = []
    for m in MODELS:
        r = dict(model=LABEL[m], nfe=NFE[m])
        for v, comp in enumerate("uv"):
            r[f"rmse_{comp}"] = float(D[f"{m}_rmse"][v].mean())
            r[f"crps_{comp}"] = float(D[f"{m}_crps"][v].mean())
            r[f"spread_{comp}"] = float(D[f"{m}_spread"][v].mean())
            r[f"ssr_{comp}"] = (float(np.sqrt(D[f"{m}_var"][v].mean() * 65 / 64) / np.sqrt(D[f"{m}_mse"][v].mean()))
                                if m != "regression" else None)
        r["win"] = float((crps(m) < crps("regression")).mean()) if m != "regression" else None
        rows.append(r)
    NUM["probabilistic"] = rows
    hdr = ["Model", "NFE", "RMSE u", "RMSE v", "CRPS u", "CRPS v", "Spread/skill u", "Spread/skill v",
           "Beats UNet"]
    keys = [None, None, "rmse_u", "rmse_v", "crps_u", "crps_v", "ssr_u", "ssr_v", "win"]
    best = {k: min(r[k] for r in rows) for k in ("rmse_u", "rmse_v", "crps_u", "crps_v")}
    for k in ("ssr_u", "ssr_v"):  # closest to 1
        best[k] = min((r[k] for r in rows if r[k] is not None), key=lambda x: abs(x - 1))
    best["win"] = max(r["win"] for r in rows if r["win"] is not None)
    fig, ax = plt.subplots(figsize=(10.6, 0.33 * len(rows) + 0.75))
    fig.subplots_adjust(top=0.98, bottom=0.02, left=0.01, right=0.99)
    ax.axis("off")
    xs = [0.0, 0.25, 0.35, 0.45, 0.55, 0.65, 0.78, 0.9, 1.0]
    dy = 1.0 / (len(rows) + 1)
    y = 1 - dy / 2
    for x, h in zip(xs, hdr):
        ax.text(x, y, h, transform=ax.transAxes, fontsize=9, color=INK2, fontweight="bold",
                ha="left" if x == 0 else "right", va="center")
    ax.plot([0, 1], [y - dy / 2] * 2, color=AXIS, lw=0.8, transform=ax.transAxes, clip_on=False)
    for r in rows:
        y -= dy
        for x, k in zip(xs, keys):
            if k is None:
                s = r["model"] if x == 0 else str(r["nfe"])
                hl = False
            elif r[k] is None:
                s, hl = "—", False
            else:
                s = f"{100 * r[k]:.0f}%" if k == "win" else f"{r[k]:.3f}" if k[:3] != "ssr" else f"{r[k]:.2f}"
                hl = abs(r[k] - best[k]) < 1e-9
            ax.text(x, y, s, transform=ax.transAxes, fontsize=9, color=INK, va="center",
                    fontweight="bold" if hl else "normal", ha="left" if x == 0 else "right")
        ax.plot([0, 1], [y - dy / 2] * 2, color=GRID, lw=0.5, transform=ax.transAxes, clip_on=False)
    save(fig, "c4b_probabilistic")
    with open(FIG / "probabilistic.csv", "w", newline="") as f:
        keys = ("model", "nfe", "rmse_u", "rmse_v", "crps_u", "crps_v", "spread_u", "spread_v", "ssr_u", "ssr_v", "win")
        w = csv.writer(f)
        w.writerow(["model", "NFE", "RMSE_u", "RMSE_v", "CRPS_u", "CRPS_v", "spread_u", "spread_v", "spread_skill_u",
                    "spread_skill_v", "frac_times_CRPS_beats_UNet"])
        for r in rows:
            w.writerow(["" if r[k] is None else r[k] for k in keys])


def leaderboard():
    """c4: the nowcast leaderboard's columns (1f) for wind speed: CSI-M from nowcast.metrics.Scores."""
    rows = []
    for m in MODELS:
        c = CAT[m]
        if m == "regression":
            rows.append(dict(model="UNet", params=PARAMS[m], gmacs=GMACS[m], rng=None, n=1, **c["members"]))
            continue
        rows.append(dict(model=f"{LABEL[m]}, one member", params=PARAMS[m], gmacs=GMACS[m],
                         rng=(min(c["member_csim"]), max(c["member_csim"])), n=MEMBERS, **c["members"]))
        rows.append(dict(model=f"{LABEL[m]}, ensemble mean", params=PARAMS[m],
                         gmacs=GMACS["regression"] + MEMBERS * (GMACS[m] - GMACS["regression"]), rng=None,
                         n=MEMBERS, **c["mean"]))
    rows.sort(key=lambda r: -r["csim"])
    hi, mid = f"csi_{THR[-1]}", f"csi_{THR[-2]}"
    NUM["leaderboard"] = dict(thresholds_m_s=THR, rows=rows)
    with open(FIG / "leaderboard.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Params (M)", "Compute (G mult-adds)", "MSE (m2/s2)", "CSI-M", "CSI-M member min",
                    "CSI-M member max"] + [f"CSI-{t}" for t in THR] + [f"BIAS-{t}" for t in THR] + ["Members"])
        for r in rows:
            lo, hi_ = r["rng"] or ("", "")
            w.writerow([r["model"], f"{r['params']:.3f}", f"{r['gmacs']:.1f}", f"{r['mse']:.4f}", f"{r['csim']:.4f}",
                        lo if lo == "" else f"{lo:.4f}", hi_ if hi_ == "" else f"{hi_:.4f}"]
                       + [f"{r[f'csi_{t}']:.4f}" for t in THR] + [f"{b:.3f}" for b in r["bias"]] + [r["n"]])
    hdr = ["Model", "Params (M)", "Compute (G)", "MSE (m²/s²)", "CSI-M", "Member range", f"CSI-{THR[-1]:g}",
           f"CSI-{THR[-2]:g}", "Members"]
    keys = [None, None, None, "mse", "csim", None, hi, mid, None]
    best = {k: max(r[k] for r in rows) for k in ("csim", hi, mid)}
    best["mse"] = min(r["mse"] for r in rows)
    fig, ax = plt.subplots(figsize=(11.4, 0.33 * len(rows) + 0.45))
    fig.subplots_adjust(top=0.98, bottom=0.02, left=0.01, right=0.99)
    ax.axis("off")
    cols = [0.0, 0.31, 0.41, 0.525, 0.6, 0.735, 0.81, 0.885, 1.0]
    dy = 1.0 / (len(rows) + 1)
    y = 1 - dy / 2
    for x, h in zip(cols, hdr):
        ax.text(x, y, h, transform=ax.transAxes, fontsize=9, color=INK2, fontweight="bold",
                ha="left" if x == 0 else "right", va="center")
    ax.plot([0, 1], [y - dy / 2] * 2, color=AXIS, lw=0.8, transform=ax.transAxes, clip_on=False)
    for r in rows:
        y -= dy
        cells = [r["model"], f"{r['params']:.2f}", f"{r['gmacs']:,.0f}" if r["gmacs"] >= 100 else f"{r['gmacs']:.1f}",
                 f"{r['mse']:.3f}", f"{r['csim']:.3f}", "" if r["rng"] is None else f"{r['rng'][0]:.3f}–{r['rng'][1]:.3f}",
                 f"{r[hi]:.3f}", f"{r[mid]:.3f}", str(r["n"])]
        for x, cell, k in zip(cols, cells, keys):
            hl = k is not None and abs(r[k] - best[k]) < 1e-9
            ax.text(x, y, cell, transform=ax.transAxes, fontsize=9, color=INK, va="center",
                    fontweight="bold" if hl else "normal", ha="left" if x == 0 else "right")
        ax.plot([0, 1], [y - dy / 2] * 2, color=GRID, lw=0.5, transform=ax.transAxes, clip_on=False)
    save(fig, "c4_leaderboard")


def member_strip():
    """c5 (as 1b): every member's CSI-M and top-threshold CSI as a dot; bar = members pooled; ring = ensemble mean."""
    rng = np.random.default_rng(2)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
    hi = f"csi_{THR[-1]}"
    for ax, (key, mkey, lab) in zip(axes, (("csim", "member_csim", "CSI-M"),
                                            (hi, "member_csi_top", f"CSI-{THR[-1]:g}"))):
        for j, m in enumerate(MODELS):
            c = CAT[m]
            v = np.array(c[mkey])
            ax.scatter(v, j + rng.uniform(-0.12, 0.12, len(v)), s=22, color=C[m], edgecolor=SURF, linewidth=0.8,
                       zorder=4, alpha=0.85)
            ax.plot([c["members"][key]] * 2, [j - 0.3, j + 0.3], color=C[m], lw=2.6, solid_capstyle="round", zorder=3)
            if m != "regression":
                ax.scatter([c["mean"][key]], [j], s=70, facecolor="none", edgecolor=INK, linewidth=1.6, zorder=5)
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(len(MODELS) - 0.5, -0.5)
    axes[0].set_xlim(0.2, 0.6)
    axes[1].set_xlim(0.0, 0.4)
    axes[0].set_yticks(range(len(MODELS)))
    axes[0].set_yticklabels([LABEL[m] for m in MODELS])
    fig.subplots_adjust(wspace=0.12)
    top_legend(fig, [Line2D([], [], color=INK2, marker="o", lw=0, ms=6, markeredgecolor=SURF),
                     Line2D([], [], color=INK2, lw=2.6),
                     Line2D([], [], marker="o", lw=0, ms=8, markerfacecolor="none", markeredgecolor=INK, mew=1.6)],
               ["One member", "Members pooled", "Ensemble mean"])
    save(fig, "c5_member_strip")


def strip():
    """c5b: per-test-time CRPS and ensemble-mean RMSE (mean of u and v): one dot per time, bar = mean."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.0), sharey=True)
    rng = np.random.default_rng(1)
    for ax, (key, lab) in zip(axes, (("crps", "CRPS (m/s)"), ("rmse", "RMSE of ensemble mean (m/s)"))):
        for j, m in enumerate(MODELS):
            v = D[f"{m}_{key}"].mean(0)
            ax.scatter(v, j + rng.uniform(-0.22, 0.22, len(v)), s=11, color=C[m], alpha=0.45, lw=0, zorder=3)
            ax.plot([v.mean()] * 2, [j - 0.34, j + 0.34], color=INK, lw=2.2, solid_capstyle="round", zorder=4)
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(len(MODELS) - 0.5, -0.5)
        ax.set_xlim(0, 3.5 if key == "crps" else 4.0)
    axes[0].set_yticks(range(len(MODELS)))
    axes[0].set_yticklabels([LABEL[m] for m in MODELS])
    fig.subplots_adjust(wspace=0.08)
    top_legend(fig, [Line2D([], [], color=INK2, marker="o", lw=0, ms=5, alpha=0.6),
                     Line2D([], [], color=INK, lw=2.2)], ["One test time", "Mean over 205 times"])
    NUM["strip"] = {m: dict(crps_median=float(np.median(crps(m))), crps_p90=float(np.percentile(crps(m), 90)))
                    for m in MODELS}
    save(fig, "c5b_per_time_crps")


def spectra():
    """c6: kinetic-energy spectrum ratio, model / HRRR, vs wavelength."""
    k = np.arange(1, 33)
    wl = 64 * KM / k
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    NUM["spectra"] = {}
    for m in MODELS:
        ratio = D[f"{m}_psd"] / D["psd_truth"]
        ax.plot(wl, ratio, color=C[m], lw=1.8, zorder=3)
        NUM["spectra"][LABEL[m]] = {f"{w:.0f}km": float(ratio[np.argmin(abs(wl - w))]) for w in (6, 12, 24, 48)}
    ax.axhline(1, color=INK2, lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_xlim(192, 6)
    ax.set_xticks([192, 96, 48, 24, 12, 6])
    ax.set_xticklabels(["192", "96", "48", "24", "12", "6"])
    ax.set_ylim(0.01, 10)
    ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1, 3, 10])
    ax.set_yticklabels(["0.01", "0.03", "0.1", "0.3", "1", "3", "10"])
    ax.set_xlabel("Wavelength (km)")
    ax.set_ylabel("Power ratio (model / HRRR)")
    top_legend(fig, [Line2D([], [], color=C[m], lw=2) for m in MODELS], [LABEL[m] for m in MODELS])
    save(fig, "c6_spectra")


def rank_hist():
    """c7: rank of the HRRR value among the 64 members (u and v pooled), 5 ranks per bin; 1 = calibrated."""
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    NUM["rank_hist"] = {}
    for m in ("all", "si_200", "si_35"):
        h = D[f"{m}_rank"].astype(float)            # 65 ranks
        b = np.add.reduceat(h, np.arange(0, 65, 5))  # 13 bins of 5 ranks
        b = b / b.sum() * 13
        x = (np.arange(13) * 5 + 2) / 64       # bin centre, as a fraction of members
        ax.plot(x, b, color=C[m], lw=1.8, marker="o", ms=5, markeredgecolor=SURF, markeredgewidth=1.2,
                clip_on=False, zorder=3)
        NUM["rank_hist"][LABEL[m]] = dict(first_bin=float(b[0]), last_bin=float(b[-1]),
                                          outside=float((h[0] + h[-1]) / h.sum()))
    ax.axhline(1, color=INK2, lw=0.8)
    ax.set_xlim(2 / 64, 62 / 64)
    ax.set_xticks([0.25, 0.5, 0.75])
    ax.set_ylim(0, 3)
    ax.set_xlabel("Fraction of members below HRRR")
    ax.set_ylabel("Relative frequency")
    top_legend(fig, [Line2D([], [], color=C[m], lw=2, marker="o", ms=5) for m in ("all", "si_200", "si_35")],
               [LABEL[m] for m in ("all", "si_200", "si_35")])
    save(fig, "c7_rank_histogram")


if __name__ == "__main__":
    examples()
    ensemble()
    residuals()
    leaderboard()
    probabilistic()
    member_strip()
    strip()
    spectra()
    rank_hist()
    (FIG / "numbers.json").write_text(json.dumps(NUM, indent=1))
    print("wrote", (FIG / "numbers.json").relative_to(HERE.parent))
