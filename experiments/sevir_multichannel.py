"""Exploratory: which SEVIR channels add skill for severe vs non-severe?

Same events and date split as sevir_scale_steerable.py --per-group 2500. One
model/multichannel.MultiChannelClassifier is trained per channel set, from several seeds, with
settings fixed in advance; events that lack a channel are kept and flagged as missing.

Channel sets: ir107 alone, ir107 plus each other channel, and all four. Reported as in
sevir_scale_steerable.py: per-seed test AUC, and the seed-averaged logit with a date-block
bootstrap interval against the 6 brightness-temperature baselines and against ir107 alone.

    python experiments/sevir_data.py                    # fetch the channels first
    python experiments/sevir_multichannel.py
    python experiments/sevir_multichannel.py --family plain --tag _plain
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
import sevir_data  # noqa: E402
from model.multichannel import FAMILIES, SEVIR_CHANNELS, MultiChannelClassifier  # noqa: E402
from sevir_signatures import baselines, bootstrap_auc, logistic  # noqa: E402

OUT = Path(__file__).resolve().parent / "outputs"
SETS = {
    "ir107": ["ir107"],
    "ir107+ir069": ["ir107", "ir069"],
    "ir107+vil": ["ir107", "vil"],
    "ir107+lght": ["ir107", "lght"],
    "all four": ["ir107", "ir069", "vil", "lght"],
}


def normalise(data, present, train_idx):
    """Per-channel scaling from the training events that have the channel. Returns (n, 1, H, W) arrays."""
    out = {}
    for ch, a in data.items():
        if ch == "lght":
            a = np.log1p(a)
        elif ch == "vil":
            a = a / 255.0
        ref = a[train_idx][present[ch][train_idx]]
        a = (a - ref.mean()) / ref.std()
        a[~present[ch]] = 0.0
        out[ch] = a[:, None].astype(np.float32)
    return out


def augment(x, gen):
    """The same random flip and quarter turn for every channel."""
    flip, k = bool(torch.rand((), generator=gen) < 0.5), int(torch.randint(4, (), generator=gen))
    return {c: torch.rot90(v.flip(-1) if flip else v, k, dims=(-2, -1)) for c, v in x.items()}


def take(x, idx):
    return {c: v[idx] for c, v in x.items()}


def train(make, x, present, y, tr, te, seed, epochs, batch, lr, weight_decay):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    dev = y.device
    net = make().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, pct_start=0.1,
                                                total_steps=epochs * ((len(tr) + batch - 1) // batch))
    for _ in range(epochs):
        net.train()
        perm = tr[torch.randperm(len(tr), generator=gen).to(dev)]
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            logit = net(augment(take(x, idx), gen), take(present, idx))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    with torch.no_grad():
        predict = lambda ids: torch.cat([net(take(x, ids[i:i + 128]), take(present, ids[i:i + 128]))
                                         for i in range(0, len(ids), 128)]).cpu().numpy()
        return predict(te), predict(tr)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-group", type=int, default=2500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--family", default="hermite", choices=FAMILIES)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    p.add_argument("--tag", default="")
    args = p.parse_args(argv)
    from sklearn.metrics import roc_auc_score

    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(exist_ok=True)
    samples, dates, is_test, _ = sevir_data.select(args.per_group, args.seed)
    data, present = sevir_data.load(samples)
    y = (samples.group == "severe").values.astype(int)
    tr, te = np.where(~is_test)[0], np.where(is_test)[0]
    print(f"train {len(tr)} ({y[tr].sum()} severe) | test {len(te)} ({y[te].sum()} severe, "
          f"{len(set(dates[te]))} dates) | family {args.family} | {device}")
    for ch in data:
        print(f"  {ch:<6} present for {present[ch].mean():.1%} of events "
              f"(severe {present[ch][y == 1].mean():.1%}, non-severe {present[ch][y == 0].mean():.1%})")

    base = baselines(data["ir107"])
    scores = {"baselines (6 features)": logistic().fit(base[tr], y[tr]).predict_proba(base[te])[:, 1]}

    x = {c: torch.from_numpy(v).to(device) for c, v in normalise(data, present, tr).items()}
    pres = {c: torch.from_numpy(v).to(device) for c, v in present.items()}
    yt = torch.as_tensor(y, dtype=torch.float32, device=device)
    tr_t, te_t = torch.as_tensor(tr, device=device), torch.as_tensor(te, device=device)

    per_seed = {}
    for name in args.sets:
        chans = SETS[name]
        make = lambda: MultiChannelClassifier({c: SEVIR_CHANNELS[c] for c in chans}, family=args.family)
        xs, ps = {c: x[c] for c in chans}, {c: pres[c] for c in chans}
        t0, rows, logits = time.time(), [], []
        for s in range(args.seeds):
            test_logit, train_logit = train(make, xs, ps, yt, tr_t, te_t, s, args.epochs, args.batch,
                                            args.lr, args.weight_decay)
            rows.append(dict(seed=s, test_auc=roc_auc_score(y[te], test_logit),
                             train_auc=roc_auc_score(y[tr], train_logit)))
            logits.append(test_logit)
        aucs = np.array([r["test_auc"] for r in rows])
        per_seed[name] = dict(params=sum(q.numel() for q in make().parameters()),
                              seconds_per_run=(time.time() - t0) / args.seeds, runs=rows,
                              test_auc_mean=aucs.mean(), test_auc_sd=aucs.std(ddof=1) if len(aucs) > 1 else 0.0,
                              train_auc_mean=float(np.mean([r["train_auc"] for r in rows])))
        scores[name] = np.mean(logits, 0)
        r = per_seed[name]
        print(f"  {name:<12} {r['params']:>6} params  {r['seconds_per_run']:5.1f} s/run  test AUC "
              f"{aucs.mean():.3f} +- {r['test_auc_sd']:.3f} [{aucs.min():.3f}, {aucs.max():.3f}]  "
              f"train AUC {r['train_auc_mean']:.3f}", flush=True)

    ens = bootstrap_auc(y[te], scores, dates[te])
    print("\nSeed-averaged logit, held-out test, date-block bootstrap (gain is vs the baselines):")
    for k, r in ens.items():
        print(f"  {k:<24} AUC {r['auc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]   "
              f"gain {r['gain']:+.3f} [{r['gain_ci'][0]:+.3f}, {r['gain_ci'][1]:+.3f}]")
    vs_ir = None
    if "ir107" in scores and len(args.sets) > 1:
        vs_ir = bootstrap_auc(y[te], {k: scores[k] for k in args.sets}, dates[te]) if args.sets[0] == "ir107" else None
        if vs_ir:
            print("Gain over ir107 alone:")
            for k in args.sets[1:]:
                r = vs_ir[k]
                print(f"  {k:<24} {r['gain']:+.3f} [{r['gain_ci'][0]:+.3f}, {r['gain_ci'][1]:+.3f}]  "
                      f"P(gain <= 0) = {r['p_gain_le_0']:.3f}")

    out = OUT / f"sevir_multichannel{args.tag}.json"
    out.write_text(json.dumps(dict(args=vars(args), n_train=len(tr), n_test=len(te),
                                   present={c: float(v.mean()) for c, v in present.items()},
                                   per_seed=per_seed, ensemble=ens, vs_ir107=vs_ir), indent=2, default=float))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
