"""Joint histograms of observed vs forecast VIL for the plain, Hermite and spiral U-Nets (3 seeds each), for the
filter-bank figures (nowcast/filter_bank_figures.py).

    python -m nowcast.filter_bank_infer [--windows 3000] [--threads 12]
        -> nowcast/outputs/filter_bank_hist.npz
    python -m nowcast.filter_bank_infer --ablate [--windows 400]
        -> nowcast/outputs/spiral_ablation.npz

--ablate: for each spiral U-Net seed, replace the log-spiral channels of one arm count m (both pitches and both
handednesses) by their mean over a sample of inputs and re-score hits / misses / false alarms on windows with
observed VIL >= 181 at +5 min. The CSI drop measures how much the trained network relies on that group.

The evaluation files keep only hits / misses / false alarms at forecast threshold = observed threshold. To ask whether
a structured filter bank adds skill or only forecasts more heavy-rain area, the forecast threshold has to be swept
independently of the observed one. A joint histogram (12 leads x 256 observed x 256 forecast pixel values) gives
every such count exactly: hits(T, tau) = #(obs >= T and floor(pred) >= tau).

Windows: a fixed random subset of the full test split (same windows for every model). Runs on the CPU, so it does
not compete with training on the GPU (about 0.05 s per forecast for plain/spiral, 0.15 s for Hermite with 12 threads).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from nowcast import data
from nowcast.evaluate import load_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "nowcast" / "outputs"
MODELS = dict(plain="unet-plain_full", hermite="unet-hermite_full", spiral="unet-spiral_full")
SEEDS = ("", "-s1", "-s2")


THR = (16, 74, 133, 160, 181, 219)


def load_windows(ids, starts, sel):
    return np.stack([np.load(data.CACHE / f"{ids[i]}.npy", mmap_mode="r")[starts[i]:starts[i] + data.SEQ_LEN]
                     for i in sel])


def ablate(a):
    """CSI counts of each spiral seed with one arm group of spiral channels replaced by its mean."""
    z = np.load(OUT / "unet-plain_full_test-full.npz")
    ids, starts = z["ids"], z["starts"]
    heavy = np.where(z["hits"][:, 4, 0] + z["misses"][:, 4, 0] > 0)[0]
    idx = np.sort(np.random.default_rng(0).choice(heavy, a.windows, replace=False))
    ref = np.random.default_rng(1).choice(len(ids), 48, replace=False)
    groups = ["none", "m0", "m1", "m2", "m3", "m4", "all"]
    counts = np.zeros((len(SEEDS), len(groups), 3, len(THR), data.OUT_LEN), np.int64)  # hits, misses, false
    t0 = time.time()
    for si, s in enumerate(SEEDS):
        net, _ = load_model(ROOT / "runs" / "nowcast" / f"{MODELS['spiral']}{s}" / "best.pt", "cpu")
        net.eval()
        bank = net.spiral
        m = np.array([mm for mm, _ in bank.bank.spec])
        with torch.no_grad():
            xr = torch.from_numpy(load_windows(ids, starts, ref)[:, :data.IN_LEN]).float() / 255
            mean = bank(torch.nn.functional.avg_pool2d(xr, net.down)).mean((0, 2, 3))  # (18,)
        orig = bank.forward
        for gi, g in enumerate(groups):
            drop = np.zeros(len(m), bool) if g == "none" else np.ones(len(m), bool) if g == "all" else m == int(g[1])
            drop_t = torch.from_numpy(drop)

            def fwd(x, _orig=orig, _drop=drop_t):
                f = _orig(x)
                return torch.where(_drop[None, :, None, None], mean[None, :, None, None].to(f.dtype), f)
            bank.forward = fwd
            for b in range(0, len(idx), a.batch):
                seq = load_windows(ids, starts, idx[b:b + a.batch])
                with torch.no_grad():
                    pred = net.predict(torch.from_numpy(seq[:, :data.IN_LEN].copy())).numpy()
                obs = seq[:, data.IN_LEN:]
                for ti, t in enumerate(THR):
                    p, o = pred >= t, obs >= t
                    counts[si, gi, 0, ti] += (p & o).sum((0, 2, 3))
                    counts[si, gi, 1, ti] += (~p & o).sum((0, 2, 3))
                    counts[si, gi, 2, ti] += (p & ~o).sum((0, 2, 3))
            bank.forward = orig
            print(f"seed{s or '-s0'} {g}: {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(OUT / "spiral_ablation.npz", counts=counts, groups=np.array(groups), window_index=idx,
                        thresholds=np.array(THR))
    print("wrote", (OUT / "spiral_ablation.npz").relative_to(ROOT))


CASE_SEEDS = dict(plain="", hermite="", spiral="-s1")  # each family's median seed by CSI-M (0.376, 0.384, 0.383)


def cases(a):
    """Example forecasts for one heavy-rain window where Hermite beats plain on CSI-181 at +15 min by about its 90th
    percentile margin (median seed of each family; per-window scores from the evaluation files)."""
    z = {k: np.load(OUT / f"{MODELS[k]}{s}_test-full.npz") for k, s in CASE_SEEDS.items()}
    ids, starts = z["plain"]["ids"], z["plain"]["starts"]
    t, lead = 4, 2  # VIL 181, +15 min
    area = z["plain"]["hits"][:, t, lead] + z["plain"]["misses"][:, t, lead]
    heavy = np.where(area >= np.percentile(area[area > 0], 80))[0]

    def csi(k):
        h, m, f = (z[k][c][:, t, lead].astype(float) for c in ("hits", "misses", "false"))
        return h / np.maximum(h + m + f, 1)
    gain = csi("hermite") - csi("plain")
    i = int(heavy[np.argmin(abs(gain[heavy] - np.percentile(gain[heavy], 90)))])
    seq = load_windows(ids, starts, [i])[0]
    x = torch.from_numpy(seq[None, :data.IN_LEN].copy())
    out = dict(input=seq[:data.IN_LEN], truth=seq[data.IN_LEN:])
    for k, s in CASE_SEEDS.items():
        net, _ = load_model(ROOT / "runs" / "nowcast" / f"{MODELS[k]}{s}" / "best.pt", "cpu")
        with torch.no_grad():
            out[k] = np.round(net.eval().predict(x)[0].numpy()).clip(0, 255).astype(np.uint8)
    np.savez_compressed(OUT / "filter_bank_case.npz", index=i, id=str(ids[i]), start=int(starts[i]),
                        date=str(z["plain"]["dates"][i]), **out)
    print("case", ids[i], starts[i], "gain", gain[i], "wrote", (OUT / "filter_bank_case.npz").relative_to(ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", action="store_true")
    p.add_argument("--windows", type=int, default=3000)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--ablate", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if a.ablate:
        return ablate(a)
    if a.cases:
        return cases(a)
    z = np.load(OUT / "unet-plain_full_test-full.npz")
    ids, starts = z["ids"], z["starts"]
    idx = np.sort(np.random.default_rng(0).choice(len(ids), a.windows, replace=False))
    nets = {}
    for k, stem in MODELS.items():
        for s in SEEDS:
            net, _ = load_model(ROOT / "runs" / "nowcast" / f"{stem}{s}" / "best.pt", "cpu")
            nets[f"{k}{s}"] = net.eval()
    hist = {k: np.zeros((data.OUT_LEN, 256 * 256), np.int64) for k in nets}
    t0 = time.time()
    for b in range(0, len(idx), a.batch):
        sel = idx[b:b + a.batch]
        seq = np.stack([np.load(data.CACHE / f"{ids[i]}.npy", mmap_mode="r")[starts[i]:starts[i] + data.SEQ_LEN]
                        for i in sel])
        x = torch.from_numpy(seq[:, :data.IN_LEN].copy())
        obs = seq[:, data.IN_LEN:].astype(np.int64) * 256  # (B, 12, H, W)
        for k, net in nets.items():
            with torch.no_grad():
                pred = net.predict(x).floor().to(torch.int64).numpy()
            code = obs + pred
            for t in range(data.OUT_LEN):
                hist[k][t] += np.bincount(code[:, t].ravel(), minlength=256 * 256)
        if b // a.batch % 25 == 0:
            done = b + len(sel)
            print(f"{done}/{len(idx)} windows, {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(OUT / "filter_bank_hist.npz", window_index=idx,
                        **{k: v.reshape(data.OUT_LEN, 256, 256) for k, v in hist.items()})
    print("wrote", (OUT / "filter_bank_hist.npz").relative_to(ROOT), f"in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
