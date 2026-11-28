"""Exploratory: does a scale-equivariant steerable CNN beat a plain CNN on severe vs non-severe?

Same data, groups and date split as experiments/sevir_signatures.py (GOES-16 10.7 um brightness
temperature, 192 x 192 px at 2 km, frame nearest the event; 60/40 date split with the same seed),
so the held-out test set is the same one and the AUCs are comparable with the spiral results.

Models, all trained end to end on the image with identical settings (fixed in advance, nothing is
tuned on the test set):

    plain3      3 stride-2 blocks of ordinary 3 x 3 convolutions (parameter-matched to `ses`)
    plain7      the same with 7 x 7 convolutions (larger receptive field, about 5x the parameters)
    hermite1    Hermite-Gaussian basis filters at a single scale: `ses` without the scale axis
    ses         scale-equivariant steerable CNN, 4 scales from 1 to 2 (model/scale_steerable.py)

Each is trained from several seeds. Reported: per-seed test AUC (mean, sd) and the AUC of the
seed-averaged logit with a date-block bootstrap interval, next to the 6 brightness-temperature
baselines fitted by logistic regression.

    python experiments/sevir_scale_steerable.py
    python experiments/sevir_scale_steerable.py --per-group 2000 --seeds 5
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from model.scale_steerable import PlainClassifier, SESClassifier, default_scales  # noqa: E402
from sevir_signatures import baselines, bootstrap_auc, catalog, load_frames, logistic, pick  # noqa: E402

OUT = Path(__file__).resolve().parent / "outputs"
MODELS = {
    "plain3": lambda: PlainClassifier(kernel_size=3),
    "plain7": lambda: PlainClassifier(kernel_size=7),
    "hermite1": lambda: SESClassifier(scales=(1.0,), sigma0=2.0 ** 0.5),
    "ses": lambda: SESClassifier(scales=default_scales(4, 2.0), sigma0=1.0),
}


def augment(x, gen):
    """Random flips and quarter turns, one draw per batch."""
    if torch.rand((), generator=gen) < 0.5:
        x = x.flip(-1)
    return torch.rot90(x, int(torch.randint(4, (), generator=gen)), dims=(-2, -1))


def train(make, x_tr, y_tr, x_te, seed, epochs, batch, lr, weight_decay):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = make().to(x_tr.device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * ((len(x_tr) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(x_tr), generator=gen).to(x_tr.device)
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(augment(x_tr[idx], gen)), y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    with torch.no_grad():
        logits = lambda x: torch.cat([net(x[i:i + 128]) for i in range(0, len(x), 128)])
        train_logit, test_logit = logits(x_tr), logits(x_te)
    return test_logit.cpu().numpy(), train_logit.cpu().numpy()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-group", type=int, default=400)
    p.add_argument("--seed", type=int, default=0, help="sampling and date-split seed (as sevir_signatures.py)")
    p.add_argument("--test-fraction", type=float, default=0.4)
    p.add_argument("--seeds", type=int, default=5, help="training seeds per model")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--tag", default="")
    args = p.parse_args(argv)
    from sklearn.metrics import roc_auc_score

    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(exist_ok=True)

    # The split is drawn over the dates of all three groups, exactly as in sevir_signatures.py,
    # then the random group is dropped.
    samples = pick(catalog(), args.per_group, args.seed)
    all_dates = samples.time_utc.dt.strftime("%Y-%m-%d").values
    uniq = np.unique(all_dates)
    test_dates = set(np.random.default_rng(args.seed).permutation(uniq)[:int(round(args.test_fraction * len(uniq)))])
    keep = (samples.group != "random").values
    samples = samples[keep].reset_index(drop=True)
    dates = all_dates[keep]
    frames = load_frames(samples)
    y = (samples.group == "severe").values.astype(int)
    is_test = np.array([d in test_dates for d in dates])
    tr, te = np.where(~is_test)[0], np.where(is_test)[0]
    print(f"train {len(tr)} ({y[tr].sum()} severe, {len(set(dates[tr]))} dates) | "
          f"test {len(te)} ({y[te].sum()} severe, {len(set(dates[te]))} dates) | {device}")

    base = baselines(frames)
    scores = {"baselines (6 features)": logistic().fit(base[tr], y[tr]).predict_proba(base[te])[:, 1]}

    mu, sd = frames[tr].mean(), frames[tr].std()
    x = torch.from_numpy((frames - mu) / sd)[:, None].to(device)
    x_tr, x_te = x[torch.as_tensor(tr, device=device)], x[torch.as_tensor(te, device=device)]
    y_tr = torch.as_tensor(y[tr], dtype=torch.float32, device=device)

    per_seed = {}
    for name in args.models:
        n_params = sum(q.numel() for q in MODELS[name]().parameters())
        t0, rows, logits = time.time(), [], []
        for s in range(args.seeds):
            test_logit, train_logit = train(MODELS[name], x_tr, y_tr, x_te, s, args.epochs, args.batch,
                                            args.lr, args.weight_decay)
            rows.append(dict(seed=s, test_auc=roc_auc_score(y[te], test_logit),
                             train_auc=roc_auc_score(y[tr], train_logit)))
            logits.append(test_logit)
        aucs = np.array([r["test_auc"] for r in rows])
        per_seed[name] = dict(params=n_params, seconds_per_run=(time.time() - t0) / args.seeds, runs=rows,
                              test_auc_mean=aucs.mean(), test_auc_sd=aucs.std(ddof=1) if len(aucs) > 1 else 0.0,
                              train_auc_mean=float(np.mean([r["train_auc"] for r in rows])))
        scores[name] = np.mean(logits, 0)
        print(f"  {name:<9} {n_params:>6} params  {per_seed[name]['seconds_per_run']:5.1f} s/run  "
              f"test AUC {aucs.mean():.3f} +- {per_seed[name]['test_auc_sd']:.3f} over {args.seeds} seeds "
              f"[{aucs.min():.3f}, {aucs.max():.3f}]  train AUC {per_seed[name]['train_auc_mean']:.3f}")

    ens = bootstrap_auc(y[te], scores, dates[te])
    print("\nSeed-averaged logit, held-out test, date-block bootstrap (gain is vs the baselines):")
    for k, r in ens.items():
        print(f"  {k:<24} AUC {r['auc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]   "
              f"gain {r['gain']:+.3f} [{r['gain_ci'][0]:+.3f}, {r['gain_ci'][1]:+.3f}]")
    pair = None
    if "ses" in scores and "plain3" in scores:
        pair = bootstrap_auc(y[te], {"plain3": scores["plain3"], "ses": scores["ses"]}, dates[te])["ses"]
        print(f"  ses vs plain3: {pair['gain']:+.3f} [{pair['gain_ci'][0]:+.3f}, {pair['gain_ci'][1]:+.3f}], "
              f"P(gain <= 0) = {pair['p_gain_le_0']:.2f}")

    out = OUT / f"sevir_scale_steerable{args.tag}.json"
    out.write_text(json.dumps(dict(args=vars(args), n_train=len(tr), n_test=len(te), per_seed=per_seed,
                                   ensemble=ens, ses_vs_plain3=pair), indent=2, default=float))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
