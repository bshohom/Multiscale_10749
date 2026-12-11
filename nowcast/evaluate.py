"""Score a nowcasting method on a split, and compare saved results.

    python -m nowcast.evaluate persistence
    python -m nowcast.evaluate optflow
    python -m nowcast.evaluate runs/nowcast/unet-plain/best.pt
    python -m nowcast.evaluate --compare                 # table, paired bootstrap, figures

Each evaluation writes nowcast/outputs/<name>_<split>.json (aggregate scores, spectra) and
nowcast/outputs/<name>_<split>.npz (per-window counts, for the paired date-block bootstrap).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from nowcast import baselines, data
from nowcast.metrics import Scores, paired_bootstrap, to_jsonable

OUT = Path(__file__).resolve().parent / "outputs"


def evaluate(predict, rows, device, batch=8, workers=4, limit=None, optflow=False):
    """predict: (N, 13, H, W) float pixel values on `device` -> (N, 12, H, W). Returns (Scores, window ids).
    optflow: prepend the cached optical-flow forecast to the inputs, (N, 12 + 13, H, W) (hybrid models)."""
    ds = data.VILWindows(rows, optflow=optflow)
    if limit:
        ds = torch.utils.data.Subset(ds, range(min(limit, len(ds))))
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, pin_memory=True)
    scores = Scores(data.OUT_LEN, device=device)
    for x, y in dl:
        x, y = x.to(device, non_blocking=True).float(), y.to(device, non_blocking=True).float()
        scores.update(predict(x).to(device).float(), y)
    base = ds.dataset if isinstance(ds, torch.utils.data.Subset) else ds
    windows = [base.window(i) for i in (ds.indices if isinstance(ds, torch.utils.data.Subset) else range(len(ds)))]
    return scores, windows


def save(name, split, scores, windows, rows, extra=None):
    OUT.mkdir(exist_ok=True)
    date = dict(zip(rows.id, rows.time_utc.dt.strftime("%Y-%m-%d")))
    res = to_jsonable(scores.result())
    res.update(name=name, split=split, n_windows=len(windows), summary={k: float(v) for k, v in scores.summary().items()},
               summary_pool4={k: float(v) for k, v in scores.summary(4).items()}, **(extra or {}))
    (OUT / f"{name}_{split}.json").write_text(json.dumps(res, default=float))
    np.savez_compressed(OUT / f"{name}_{split}.npz", ids=np.array([w[0] for w in windows]),
                        starts=np.array([w[1] for w in windows]), dates=np.array([date[w[0]] for w in windows]),
                        **scores.samples())


def load_model(path, device):
    from nowcast.models import build
    ckpt = torch.load(path, map_location=device, weights_only=False)
    net = build(**ckpt["model_args"]).to(device).eval()
    net.load_state_dict(ckpt["state_dict"])
    return net, ckpt


def compare(split="test", reference="optflow", figures=True):
    files = sorted(OUT.glob(f"*_{split}.json"))
    if not files:
        sys.exit(f"no results in {OUT}")
    res = {json.loads(f.read_text())["name"]: json.loads(f.read_text()) for f in files}
    keys = ["CSI-M", "CSI-16", "CSI-74", "CSI-133", "CSI-160", "CSI-181", "CSI-219", "BIAS-74", "MSE x1e3", "MAE x1e3"]
    print(f"{split}: all 12 lead times (5-60 min), pool 1; CSI from counts summed over windows, leads and pixels")
    print(f"{'method':<22}" + "".join(f"{k:>10}" for k in keys))
    for name, r in res.items():
        print(f"{name:<22}" + "".join(f"{r['summary'][k]:>10.4f}" for k in keys))
    print(f"\nCSI-M at pool 4: " + ", ".join(f"{n} {r['summary_pool4']['CSI-M']:.4f}" for n, r in res.items()))
    if reference in res:
        a = dict(np.load(OUT / f"{reference}_{split}.npz"))
        print(f"\nPaired date-block bootstrap vs {reference} (positive CSI / negative MSE = better):")
        for name in res:
            if name == reference:
                continue
            b = dict(np.load(OUT / f"{name}_{split}.npz"))
            if not np.array_equal(a["ids"], b["ids"]) or not np.array_equal(a["starts"], b["starts"]):
                print(f"  {name:<22} skipped: different windows")
                continue
            r = paired_bootstrap(a, b, a["dates"])
            print(f"  {name:<22} " + "   ".join(f"d{m} {v[0]:+.4f} [{v[1][0]:+.4f}, {v[1][1]:+.4f}]" for m, v in r.items()))
    if figures:
        plot(res, split)


def plot(res, split):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = OUT / "figures"
    fig_dir.mkdir(exist_ok=True)
    lead = np.arange(1, data.OUT_LEN + 1) * 5
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    any_r = next(iter(res.values()))
    for ax, thr in zip(axes[:3], (16, 133, 181)):
        j = any_r["thresholds"].index(thr)
        for name, r in res.items():
            ax.plot(lead, np.array(r["csi"])[0, j], marker="o", ms=3, label=name)
        ax.set(title=f"CSI, VIL >= {thr}", xlabel="lead time (min)", ylim=(0, None))
    for name, r in res.items():
        k = np.array(r["wavenumber"])[1:]
        ratio = np.array(r["psd_pred"])[-1, 1:] / np.maximum(np.array(r["psd_true"])[-1, 1:], 1e-30)
        axes[3].loglog(384.0 / k, ratio, label=name)
    axes[3].axhline(1, color="k", lw=0.8)
    axes[3].set(title="power ratio forecast / truth at 60 min", xlabel="wavelength (km)")
    axes[3].invert_xaxis()
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / f"compare_{split}.png", dpi=130)
    print(f"\nwrote {fig_dir / f'compare_{split}.png'}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("method", nargs="?", help="persistence | optflow | path to a checkpoint")
    p.add_argument("--split", default="test", choices=list(data.SPLITS))
    p.add_argument("--events", type=int, default=None, help="events in the split subset (default: data.DEFAULT_COUNTS)")
    p.add_argument("--full", action="store_true",
                   help="use every event of the split (Earthformer's full test set); results are labelled '<split>-full'")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="score only the first N windows (quick checks)")
    p.add_argument("--name", default=None)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--reference", default="optflow")
    args = p.parse_args(argv)
    label = f"{args.split}-full" if args.full else args.split
    if args.compare:
        return compare(label, args.reference)
    if not args.method:
        p.error("give a method or --compare")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = data.events(args.split, None if args.full else (args.events or data.DEFAULT_COUNTS[args.split]), args.seed)
    extra, optflow = {}, False
    if args.method == "persistence":
        predict, name = baselines.persistence, "persistence"
    elif args.method == "optflow":
        of = baselines.OpticalFlow()
        predict, name = of, "optflow"
    else:
        from nowcast.models import needs_optflow
        net, ckpt = load_model(args.method, device)
        predict, name = net.predict, ckpt["name"]
        optflow = needs_optflow(ckpt["model_args"])
        extra = dict(model_args=ckpt["model_args"], train_args=ckpt.get("train_args"), params=ckpt.get("params"))
    name = args.name or name
    t0 = time.time()
    scores, windows = evaluate(predict, rows, device, limit=args.limit, optflow=optflow)
    extra["seconds"] = time.time() - t0
    if args.method == "optflow":
        of.close()
    save(name, label, scores, windows, rows, extra)
    s = scores.summary()
    print(f"{name} on {label} ({len(windows)} windows, {extra['seconds']:.0f} s): " +
          ", ".join(f"{k} {v:.4f}" for k, v in s.items()))


if __name__ == "__main__":
    main()
