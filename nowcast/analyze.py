"""Multi-seed comparison on the full test set, with paired date-block bootstrap intervals.

Models are grouped by family (all seeds of e.g. unet-plain, unet-plain-s1, unet-plain-s2). For a
family, each score is the mean over its seeds of the per-seed score; CSI uses Earthformer's
definition (hits, misses and false alarms summed over windows, lead times and pixels). A paired
difference A - B is the mean over seeds of A's score minus the mean over seeds of B's, and its 95%
interval comes from resampling test dates with replacement (the same resample for every model).

    python -m nowcast.analyze                         # 20-epoch runs
    python -m nowcast.analyze --suffix _e60           # 60-epoch runs
    python -m nowcast.analyze --suffix _full          # full training set (plain, hermite, spiral, fno)
"""
import argparse
import re
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "outputs"
THR = (16, 74, 133, 160, 181, 219)


def load(name, split):
    z = np.load(OUT / f"{name}_{split}.npz")
    return {k: z[k] for k in z.files}


def per_date(z, dates):
    """Counts summed per date: hits/misses/false (D, thr, lead), sq (D, lead), n (D,)."""
    inv = np.searchsorted(dates, z["dates"])
    out = {}
    for k in ("hits", "misses", "false", "sq"):
        a = np.zeros((len(dates),) + z[k].shape[1:])
        np.add.at(a, inv, z[k])
        out[k] = a
    out["n"] = np.bincount(inv, minlength=len(dates)).astype(float)
    return out


def scores(c, w=None):
    """Scores from per-date counts, optionally weighted by bootstrap date weights w (B, D)."""
    agg = (lambda a: np.tensordot(w, a, axes=(1, 0))) if w is not None else (lambda a: a.sum(0))
    h, m, f = agg(c["hits"]), agg(c["misses"]), agg(c["false"])  # (..., thr, lead)
    H, M, Fa = h.sum(-1), m.sum(-1), f.sum(-1)  # summed over leads
    s = {"CSI-M": (H / (H + M + Fa)).mean(-1)}
    for j, t in enumerate(THR):
        s[f"CSI-{t}"] = H[..., j] / (H[..., j] + M[..., j] + Fa[..., j])
        s[f"POD-{t}"] = H[..., j] / (H[..., j] + M[..., j])
        s[f"SUCR-{t}"] = H[..., j] / np.maximum(H[..., j] + Fa[..., j], 1)
        s[f"BIAS-{t}"] = (H[..., j] + Fa[..., j]) / (H[..., j] + M[..., j])
    s["MSE x1e3"] = 1e3 * agg(c["sq"]).sum(-1) / (agg(c["n"]) * c["sq"].shape[-1])
    lead_csi = h / (h + m + f)  # (..., thr, lead)
    for j, t in enumerate(THR):
        for li in (0, 5, 11):
            s[f"CSI-{t}@{5 * (li + 1)}min"] = lead_csi[..., j, li]
    return s


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="test-full")
    p.add_argument("--suffix", default="", help="run-name suffix selecting a training setting, e.g. _e60")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--extra", nargs="*", default=[], help="further run stems, e.g. unet-plain_d1 (tag before suffix)")
    args = p.parse_args(argv)

    names = sorted(f.name[: -len(f"_{args.split}.npz")] for f in OUT.glob(f"*_{args.split}.npz"))
    families = {"persistence": ["persistence"], "optflow": ["optflow"]}
    for stem in ("unet-plain", "unet-hermite", "unet-ses", "unet-spiral", "fno") + tuple(args.extra):
        pat = re.compile(rf"^{re.escape(stem)}{re.escape(args.suffix)}(-s\d+)?$")
        runs = [n for n in names if pat.match(n)]
        if runs:
            families[f"{stem}{args.suffix}"] = runs
    families = {k: v for k, v in families.items() if all(n in names for n in v)}

    ref = load(families["optflow"][0], args.split)
    dates = np.unique(ref["dates"])
    counts = {}
    for runs in families.values():
        for n in runs:
            z = load(n, args.split)
            if not (np.array_equal(z["ids"], ref["ids"]) and np.array_equal(z["starts"], ref["starts"])):
                raise SystemExit(f"{n}: different test windows from optflow")
            counts[n] = per_date(z, dates)

    rng = np.random.default_rng(args.seed)
    w = rng.multinomial(len(dates), np.full(len(dates), 1 / len(dates)), size=args.n_boot).astype(float)
    point = {n: scores(c) for n, c in counts.items()}
    boot = {n: scores(c, w) for n, c in counts.items()}
    fam_point = {f: {k: np.mean([point[n][k] for n in runs]) for k in point[runs[0]]} for f, runs in families.items()}
    fam_sd = {f: {k: (np.std([point[n][k] for n in runs], ddof=1) if len(runs) > 1 else 0.0) for k in point[runs[0]]}
              for f, runs in families.items()}
    fam_boot = {f: {k: np.mean([boot[n][k] for n in runs], 0) for k in boot[runs[0]]} for f, runs in families.items()}

    print(f"{args.split}: {len(ref['ids'])} windows on {len(dates)} dates; families: "
          + ", ".join(f"{f} ({len(r)} seed{'s' * (len(r) > 1)})" for f, r in families.items()))
    cols = ["CSI-M", "CSI-16", "CSI-74", "CSI-133", "CSI-160", "CSI-181", "CSI-219", "MSE x1e3"]
    print(f"\n{'family':<22}" + "".join(f"{c:>15}" for c in cols))
    for f in families:
        print(f"{f:<22}" + "".join(f"{fam_point[f][c]:>8.4f}±{fam_sd[f][c]:.4f}"[:15].rjust(15) for c in cols))
    print(f"\n{'family':<22}" + "".join(f"{c:>11}" for c in ["POD-133", "SUCR-133", "BIAS-133", "POD-181", "SUCR-181", "BIAS-181"]))
    for f in families:
        print(f"{f:<22}" + "".join(f"{fam_point[f][c]:>11.3f}" for c in ["POD-133", "SUCR-133", "BIAS-133", "POD-181", "SUCR-181", "BIAS-181"]))

    def diff(a, b, keys):
        print(f"\n{a} minus {b} (seed means; 95% date-block interval):")
        for k in keys:
            d = fam_boot[a][k] - fam_boot[b][k]
            lo, hi = np.percentile(d, [2.5, 97.5])
            print(f"  {k:<16} {fam_point[a][k] - fam_point[b][k]:+.4f}  [{lo:+.4f}, {hi:+.4f}]")

    keys = cols + [f"CSI-16@{t}min" for t in (5, 30, 60)] + [f"CSI-181@{t}min" for t in (5, 30, 60)]
    unets = [f for f in families if f not in ("persistence", "optflow")]
    for f in unets:
        diff(f, "optflow", keys)
    for f in unets[1:]:  # every learned family against the first (the plain U-Net)
        diff(f, unets[0], cols)


if __name__ == "__main__":
    main()
