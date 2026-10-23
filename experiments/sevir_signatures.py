"""Preliminary result: log-spiral wavelet signatures of severe vs other GOES-16 IR patches (SEVIR).

Data. The 10.7 um brightness temperature (SEVIR ir107: 192 x 192 px, 2 km, 384 km) at the frame
nearest each sample's event time, for three groups from the SEVIR catalog:

    severe       Storm Events type Tornado / Hail / Thunderstorm Wind
    nonsevere    convective but not severe: Flash Flood / Flood / Heavy Rain / Lightning / Funnel Cloud
    random       SEVIR "random events" (no Storm Events record; often clear or quiet sky)

SEVIR storm patches are centred on the reported event (checked against NOAA Storm Events
coordinates: median offset < 1 px), so features near the centre describe the reporting storm.

Features. |response| of Kernel/log_spiral_bank.LogSpiralBank kernels (arm counts 0-4, two pitches)
pooled near the centre, log-transformed. Baselines: coldest pixel, spread and cold (< -50 C)
fraction, over both the central 128 px and the central 32 px.

Protocol (selection never sees the test set):
  1. Dates are split 60/40 into development and test sets.
  2. On development dates only, a date-grouped, repeated 5-fold CV compares a small, fixed set of
     variants (bank version x pooling) by how much they add to the baselines for severe vs
     nonsevere. The best variant is chosen.
  3. That variant, the baselines, and a version whose spiral parameters are *trained* by gradient
     descent (the learnable layer) are fitted on all development dates and scored once on the test
     dates, with date-block bootstrap 95% intervals.

Outputs go to experiments/outputs/sevir_* (figures, per-sample features, dev and test tables).
Samples are read from the public SEVIR bucket (s3://sevir, anonymous), cached in data/raw/sevir/.

    python experiments/sevir_signatures.py                     # 400 per group
    python experiments/sevir_signatures.py --per-group 150 --repeats 5
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "Kernel")]
from kernel import fft_correlate2d  # noqa: E402
from log_spiral_bank import LogSpiralBank, default_spec  # noqa: E402

OUT = Path(__file__).resolve().parent / "outputs"
CACHE = ROOT / "data" / "raw" / "sevir"
GROUPS = {
    "severe": ["Tornado", "Hail", "Thunderstorm Wind"],
    "nonsevere": ["Flash Flood", "Flood", "Heavy Rain", "Lightning", "Funnel Cloud"],
    "random": None,
}
COLORS = {"severe": "#c2410c", "nonsevere": "#2a6fdb", "random": "#6b7280"}
KERNEL = 65  # px (130 km)

# Variants compared on the development set. Banks: v1 = original (inner radius 1.5 px), v2 = each
# kernel starts where its spiral is resolvable on the grid, v2h = v2 plus the mirror-image
# (opposite-handedness) kernel for every m >= 1. Pooling of |response|: 95th percentile over the
# central 128 px, max over the central 32 px (64 km), or the value at the centre (event) pixel.
BANKS = {"v1": dict(r_in=1.5, hands=False), "v2": dict(r_in="nyquist", hands=False),
         "v2h": dict(r_in="nyquist", hands=True)}
POOLS = {"p95_128": 128, "max_32": 32, "centre": 1}


# ----------------------------------------------------------------------------- data

def catalog():
    path = CACHE / "CATALOG.csv"
    if not path.exists():
        import s3fs
        CACHE.mkdir(parents=True, exist_ok=True)
        s3fs.S3FileSystem(anon=True).get("sevir/CATALOG.csv", str(path))
    return pd.read_csv(path, low_memory=False, parse_dates=["time_utc"])


def pick(cat, per_group, seed):
    ir = cat[(cat.img_type == "ir107") & (cat.pct_missing == 0)].drop_duplicates("id")
    rows = []
    for group, types in GROUPS.items():
        sel = ir[ir.event_type.isna()] if types is None else ir[ir.event_type.isin(types)]
        sel = sel.sample(min(per_group, len(sel)), random_state=seed)
        rows.append(sel.assign(group=group))
    return pd.concat(rows, ignore_index=True)


def load_frames(samples):
    """IR brightness temperature (deg C) at the frame nearest the event time, (n, 192, 192)."""
    cache = CACHE / "ir107_t0"
    cache.mkdir(parents=True, exist_ok=True)
    frames, todo = [None] * len(samples), []
    for i, s in samples.iterrows():
        f = cache / f"{s.id}.npy"
        if f.exists():
            frames[i] = np.load(f)
        else:
            todo.append(i)
    if todo:
        import h5py
        import s3fs
        fs = s3fs.S3FileSystem(anon=True)
        print(f"reading {len(todo)} samples from s3://sevir ...")
        for file_name, grp in samples.loc[todo].groupby("file_name"):
            with fs.open(f"sevir/data/{file_name}", "rb", block_size=4 * 2**20) as fh, h5py.File(fh, "r") as h5:
                for i, s in grp.iterrows():
                    offsets = np.array([int(o) for o in s.minute_offsets.split(":")])
                    block = h5["ir107"][int(s.file_index)]  # (192, 192, 49) int16, deg C * 100
                    frame = block[..., np.argmin(np.abs(offsets))].astype(np.float32) / 100.0
                    np.save(cache / f"{s.id}.npy", frame)
                    frames[i] = frame
    return np.stack(frames)


# ----------------------------------------------------------------------------- features

def make_bank(name, device):
    cfg = BANKS[name]
    spec = default_spec()
    if cfg["hands"]:
        spec = spec + [(m, -k) for m, k in spec if m > 0]
    return LogSpiralBank(KERNEL, spec=spec, r_in=cfg["r_in"]).to(device)


def pooled_magnitudes(bank, x, window, chunk=32):
    """log pooled |response| per kernel, (n, n_kernels). x: (n, 1, H, W) on the bank's device.

    Only the crop needed for the central `window` px is correlated ('valid', no padding).
    """
    h, w = x.shape[-2:]
    side = window + KERNEL - 1  # crop side whose 'valid' correlation is window x window
    y0, x0 = h // 2 - side // 2, w // 2 - side // 2
    crop = x[..., y0:y0 + side, x0:x0 + side]
    psi = bank.kernels()
    psi = torch.complex(psi.real.to(x.dtype), psi.imag.to(x.dtype))
    n_k = psi.shape[0]
    feats = []
    for i in range(0, len(x), chunk):
        c = crop[i:i + chunk].expand(-1, n_k, -1, -1)
        mag = torch.complex(fft_correlate2d(c, psi.real[:, None]), fft_correlate2d(c, psi.imag[:, None])).abs()
        flat = mag.flatten(2)
        if window == POOLS["p95_128"]:
            pooled = torch.quantile(flat, 0.95, dim=-1)
        else:
            pooled = flat.amax(-1)  # max over the 32 px window, or the single centre value
        feats.append(torch.log(pooled + 1e-6))
    return torch.cat(feats)


def baselines(frames):
    out = []
    for win in (128, 32):
        h0 = (frames.shape[-1] - win) // 2
        core = frames[:, h0:h0 + win, h0:h0 + win]
        out.append(np.c_[core.min((1, 2)), core.std((1, 2)), (core < -50).mean((1, 2))])
    return np.hstack(out)


BASE_NAMES = ["minT_128", "stdT_128", "cold_128", "minT_32", "stdT_32", "cold_32"]


# ----------------------------------------------------------------------------- evaluation

def logistic():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))


def grouped_cv(feature_sets, y, groups, repeats):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    out = {k: [] for k in feature_sets}
    for rep in range(repeats):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(y, y, groups):
            if len(set(y[te])) < 2:
                continue
            for k, X in feature_sets.items():
                out[k].append(roc_auc_score(y[te], logistic().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]))
    return {k: np.array(v) for k, v in out.items()}


def bootstrap_auc(y, scores, groups, n=2000, seed=0):
    """Date-block bootstrap of AUC for each score, and of each score's AUC minus the first one's."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    names = list(scores)
    boot = {k: [] for k in names}
    for _ in range(n):
        idx = np.concatenate([idx_by[g] for g in rng.choice(uniq, len(uniq))])
        if len(set(y[idx])) < 2:
            continue
        for k in names:
            boot[k].append(roc_auc_score(y[idx], scores[k][idx]))
    boot = {k: np.array(v) for k, v in boot.items()}
    ref = names[0]
    return {k: dict(auc=roc_auc_score(y, scores[k]), ci=np.percentile(boot[k], [2.5, 97.5]).tolist(),
                    gain=float(np.mean(boot[k] - boot[ref])),
                    gain_ci=np.percentile(boot[k] - boot[ref], [2.5, 97.5]).tolist(),
                    p_gain_le_0=float(np.mean(boot[k] - boot[ref] <= 0)))
            for k in names}


def train_learnable(bank, x_tr, y_tr, base_tr, window, steps=300, lr=0.02, seed=0):
    """Fit the spiral parameters (pitch, radii) and a logistic head jointly by gradient descent.

    The head sees [standardised baselines, standardised log pooled |response|]; standardisation
    statistics are recomputed (without gradient) from the training set every step.
    """
    torch.manual_seed(seed)
    dev = x_tr.device
    yb = torch.as_tensor(y_tr, dtype=torch.float32, device=dev)
    b = torch.as_tensor(base_tr, dtype=torch.float32, device=dev)
    b = (b - b.mean(0)) / b.std(0)
    n_k = bank.kernels().shape[0]
    head = torch.nn.Linear(b.shape[1] + n_k, 1).to(dev)
    opt = torch.optim.Adam([{"params": bank.parameters(), "lr": lr},
                            {"params": head.parameters(), "lr": 0.05, "weight_decay": 1e-3}])
    init = {k: v.detach().clone() for k, v in bank.named_parameters()}
    n, chunk = len(x_tr), 64
    for step in range(steps):
        with torch.no_grad():  # standardisation statistics for this step
            f_all = pooled_magnitudes(bank, x_tr, window).float()
            mu, sd = f_all.mean(0), f_all.std(0) + 1e-6
        opt.zero_grad()
        loss = 0.0
        for i in range(0, n, chunk):  # gradient accumulation keeps GPU memory bounded
            f = pooled_magnitudes(bank, x_tr[i:i + chunk], window).float()
            logit = head(torch.cat([b[i:i + chunk], (f - mu) / sd], 1))[:, 0]
            part = torch.nn.functional.binary_cross_entropy_with_logits(logit, yb[i:i + chunk], reduction="sum") / n
            part.backward()
            loss += float(part.detach())
        opt.step()
    stats = dict(mu=mu, sd=sd, b_mu=torch.as_tensor(base_tr, dtype=torch.float32, device=dev).mean(0),
                 b_sd=torch.as_tensor(base_tr, dtype=torch.float32, device=dev).std(0))

    def predict(x, base):
        with torch.no_grad():
            f = (pooled_magnitudes(bank, x, window).float() - stats["mu"]) / stats["sd"]
            bb = (torch.as_tensor(base, dtype=torch.float32, device=dev) - stats["b_mu"]) / stats["b_sd"]
            return torch.sigmoid(head(torch.cat([bb, f], 1))[:, 0]).cpu().numpy()

    moved = {k: (init[k].cpu().numpy(), v.detach().cpu().numpy()) for k, v in bank.named_parameters()}
    return predict, float(loss), moved


# ----------------------------------------------------------------------------- figures

def plot_bank(bank, path, title):
    import matplotlib.pyplot as plt
    psi = bank.kernels().detach().cpu().numpy()
    n = len(psi)
    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.8 * cols, 2.9 * rows), constrained_layout=True, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for i, (m, k) in enumerate(bank.spec):
        ax = axes.flat[i]
        lim = np.abs(psi[i].real).max()
        ax.imshow(psi[i].real, cmap="RdBu_r", vmin=-lim, vmax=lim)
        pitch = "" if m == 0 else f", pitch {np.degrees(np.arctan2(m, abs(k))):.0f}°{'' if k > 0 else ' (mirror)'}"
        ax.set_title(f"m={m}, k={k:+.2f}{pitch}", fontsize=8)
        ax.axis("on"); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_examples(samples, frames, path, n=4):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(GROUPS), n, figsize=(3 * n, 3.2 * len(GROUPS)), constrained_layout=True)
    for row, group in enumerate(GROUPS):
        for ax, i in zip(axes[row], samples.index[samples.group == group][:n]):
            im = ax.imshow(frames[i], cmap="gray_r", vmin=-80, vmax=30)
            s = samples.loc[i]
            ax.set_title(f"{group}: {s.event_type if isinstance(s.event_type, str) else 'random'}\n"
                         f"{s.time_utc:%Y-%m-%d %H:%M}Z", fontsize=9)
            ax.plot(95.5, 95.5, "+", color="#c2410c", ms=10)
            ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.6, label="10.7 µm brightness temperature (°C); + = event location")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_signatures(spec, feats, samples, path, title):
    import matplotlib.pyplot as plt
    labels = [f"m{m}\nk{k:+.1f}" for m, k in spec]
    x = np.arange(len(spec))
    fig, ax = plt.subplots(figsize=(max(9, 0.75 * len(spec)), 4.6), constrained_layout=True)
    for j, group in enumerate(GROUPS):
        d = feats[samples.group.values == group]
        med, lo, hi = np.median(d, 0), np.percentile(d, 25, 0), np.percentile(d, 75, 0)
        ax.errorbar(x + (j - 1) * 0.22, med, yerr=[med - lo, hi - med], fmt="o", ms=5, capsize=3, lw=1.4,
                    color=COLORS[group], label=f"{group} (n={len(d)})")
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylabel("log pooled |response|")
    ax.set_title(title + "\nmedian and interquartile range per group (all dates; descriptive)", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_test(test, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True, sharey=True)
    for ax, (comp, res) in zip(axes, test.items()):
        names = list(res)
        auc = [res[k]["auc"] for k in names]
        lo = [res[k]["auc"] - res[k]["ci"][0] for k in names]
        hi = [res[k]["ci"][1] - res[k]["auc"] for k in names]
        y = np.arange(len(names))[::-1]
        ax.errorbar(auc, y, xerr=[lo, hi], fmt="o", color="#1f2937", ecolor="#6b7280", capsize=3, ms=6)
        for yy, a in zip(y, auc):
            ax.annotate(f"{a:.3f}", (a, yy), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
        ax.set_yticks(y, names, fontsize=9)
        ax.axvline(0.5, color="#9aa3ad", lw=0.8)
        ax.set_xlim(0.45, 1.0)
        ax.set_title(f"{comp}: held-out test AUC, 95% date-block bootstrap", fontsize=10)
        ax.grid(alpha=0.25, axis="x")
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-group", type=int, default=400)
    p.add_argument("--repeats", type=int, default=10, help="repeats of the date-grouped 5-fold CV on dev")
    p.add_argument("--test-fraction", type=float, default=0.4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train-steps", type=int, default=300)
    args = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    OUT.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    samples = pick(catalog(), args.per_group, args.seed)
    frames = load_frames(samples)
    x = torch.from_numpy(frames)[:, None].to(device)
    base = baselines(frames)
    dates = samples.time_utc.dt.strftime("%Y-%m-%d").values
    uniq = np.unique(dates)
    test_dates = set(np.random.default_rng(args.seed).permutation(uniq)[:int(round(args.test_fraction * len(uniq)))])
    is_test = np.array([d in test_dates for d in dates])
    print({g: int((samples.group == g).sum()) for g in GROUPS}, f"| dates: {len(uniq)} "
          f"({len(test_dates)} test) | samples dev/test: {(~is_test).sum()}/{is_test.sum()}")

    # 1) features for every variant
    feats = {}
    for bname in BANKS:
        bank = make_bank(bname, device)
        for pname, win in POOLS.items():
            with torch.no_grad():
                feats[(bname, pname)] = pooled_magnitudes(bank, x, win).cpu().numpy()

    # 2) variant selection on dev only (severe vs nonsevere, gain over baselines)
    sel = samples.group.isin(["severe", "nonsevere"]).values
    dev = sel & ~is_test
    y_dev = (samples.group.values[dev] == "severe").astype(int)
    sets = {"baselines": base[dev]} | {f"{b}/{p}": np.c_[base[dev], f[dev]] for (b, p), f in feats.items()}
    cv = grouped_cv(sets, y_dev, dates[dev], args.repeats)
    dev_rows = [dict(variant=k, auc_mean=v.mean(), auc_sd=v.std(),
                     gain_vs_baselines=(v - cv["baselines"]).mean(),
                     folds_better=(v > cv["baselines"]).mean()) for k, v in cv.items()]
    dev_table = pd.DataFrame(dev_rows).sort_values("gain_vs_baselines", ascending=False)
    dev_table.to_csv(OUT / "sevir_dev_selection.csv", index=False)
    best = dev_table[dev_table.variant != "baselines"].iloc[0].variant
    bname, pname = best.split("/")
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 140):
        print("\nDev selection (severe vs nonsevere, date-grouped 5-fold CV x %d):" % args.repeats)
        print(dev_table.to_string(index=False))
    print(f"-> selected {best}")

    # 3) fit on dev, score once on test, both comparisons
    test, learned = {}, {}
    for other in ("nonsevere", "random"):
        m = samples.group.isin(["severe", other]).values
        tr, te = m & ~is_test, m & is_test
        y_tr = (samples.group.values[tr] == "severe").astype(int)
        y_te = (samples.group.values[te] == "severe").astype(int)
        f = feats[(bname, pname)]
        scores = {
            "baselines (6 features)": logistic().fit(base[tr], y_tr).predict_proba(base[te])[:, 1],
            f"spiral only ({f.shape[1]})": logistic().fit(f[tr], y_tr).predict_proba(f[te])[:, 1],
            f"baselines + spiral ({base.shape[1] + f.shape[1]})":
                logistic().fit(np.c_[base[tr], f[tr]], y_tr).predict_proba(np.c_[base[te], f[te]])[:, 1],
        }
        bank = make_bank(bname, device)
        predict, loss, moved = train_learnable(bank, x[torch.as_tensor(tr, device=device)], y_tr, base[tr],
                                               POOLS[pname], steps=args.train_steps, seed=args.seed)
        scores["baselines + learned spiral"] = predict(x[torch.as_tensor(te, device=device)], base[te])
        learned[other] = dict(final_train_loss=loss, k_init=moved["k"][0].tolist(), k_learned=moved["k"][1].tolist(),
                              r_in_init=np.exp(moved["log_r_in"][0]).tolist(),
                              r_in_learned=np.exp(moved["log_r_in"][1]).tolist(),
                              r_out_init=np.exp(moved["log_r_out"][0]).tolist(),
                              r_out_learned=np.exp(moved["log_r_out"][1]).tolist(), spec=make_bank(bname, "cpu").spec)
        if other == "nonsevere":
            plot_bank(bank.cpu(), OUT / "sevir_bank_learned.png",
                      f"Learned bank (severe vs nonsevere): bank {bname} after {args.train_steps} steps")
            bank.to(device)
        test[f"severe vs {other}"] = dict(n_test=int(te.sum()), n_pos=int(y_te.sum()), n_test_dates=len(set(dates[te])),
                                          **bootstrap_auc(y_te, scores, dates[te], seed=args.seed))

    # figures and tables
    plot_bank(make_bank(bname, "cpu"), OUT / "sevir_bank.png", f"Log-spiral wavelet bank {bname} "
              f"({KERNEL}×{KERNEL} px, {2 * KERNEL} km at 2 km): real part")
    plot_examples(samples, frames, OUT / "sevir_examples.png")
    plot_signatures(make_bank(bname, "cpu").spec, feats[(bname, pname)], samples, OUT / "sevir_signatures.png",
                    f"Spiral signatures, bank {bname}, pooling {pname}")
    plot_test({k: {n: v for n, v in r.items() if isinstance(v, dict)} for k, r in test.items()},
              OUT / "sevir_test_auc.png")
    cols = [f"{b}/{p}/m{m}k{k:+.2f}" for (b, p), f in feats.items() for m, k in make_bank(b, "cpu").spec]
    pd.concat([samples[["id", "group", "event_type", "time_utc"]].assign(split=np.where(is_test, "test", "dev")),
               pd.DataFrame(base, columns=BASE_NAMES),
               pd.DataFrame(np.hstack(list(feats.values())), columns=cols)], axis=1).to_csv(
        OUT / "sevir_features.csv", index=False)
    summary = dict(per_group={g: int((samples.group == g).sum()) for g in GROUPS}, seed=args.seed,
                   n_dates=len(uniq), n_test_dates=len(test_dates), selected_variant=best,
                   test=test, learned=learned)
    (OUT / "sevir_test_results.json").write_text(json.dumps(summary, indent=1, default=float))

    print("\nHeld-out test (fit on dev dates, scored once):")
    for comp, r in test.items():
        print(f"  {comp}  (n={r['n_test']}, {r['n_pos']} severe, {r['n_test_dates']} dates)")
        for k, v in r.items():
            if isinstance(v, dict):
                print(f"    {k:28s} AUC {v['auc']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]   "
                      f"vs baselines {v['gain']:+.3f} [{v['gain_ci'][0]:+.3f}, {v['gain_ci'][1]:+.3f}]")
    print(f"\noutputs in {OUT}")


if __name__ == "__main__":
    main()
