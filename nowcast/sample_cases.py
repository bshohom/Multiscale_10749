"""Forecasts for a few test windows, for the example-case slide figures.

    python -m nowcast.sample_cases      # -> nowcast/outputs/figures/slides_updated/sample_forecasts.npz

Cases are chosen from the per-window counts of the full-test evaluations (nowcast/outputs/*_test-full.npz),
among windows whose observed VIL >= 181 area at +30 min is in the top 20% (heavy-rain windows):

    representative   per-window CSI-181 at +30 min of plain, hybrid and optical flow closest to their means
                     over heavy-rain windows (largest storm among the 15 nearest)
    hybrid_gain      hybrid - plain CSI-181 at +30 min at the 90th percentile
    optflow_wins     optical flow - hybrid CSI-181 at +30 min at the 90th percentile

Models run on the CPU (seed-0 checkpoints of the _full runs), so this does not compete with training. The hybrid
reads the cached optical-flow forecast (nowcast/optflow_cache.py), exactly as in its evaluation.
"""
from pathlib import Path

import numpy as np
import torch

from nowcast import baselines, data
from nowcast.evaluate import load_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "nowcast" / "outputs"
FIG = OUT / "figures" / "slides_updated"
CKPT = dict(plain=ROOT / "runs/nowcast/unet-plain_full/best.pt", spiral=ROOT / "runs/nowcast/unet-spiral_full/best.pt",
            hybrid=ROOT / "runs/nowcast/unet-hybrid_full/best.pt")
HYB = "unet-hybrid_full"
T181, L30 = 4, 5


def per_window_csi(z, t, lead):
    h, m, f = (z[a][:, t, lead].astype(float) for a in ("hits", "misses", "false"))
    return h / np.maximum(h + m + f, 1)


def select():
    z = {k: np.load(OUT / f"{k}_test-full.npz") for k in ("optflow", "unet-plain_full", HYB)}
    area = z["optflow"]["hits"][:, T181, L30] + z["optflow"]["misses"][:, T181, L30]
    heavy = np.where(area >= np.percentile(area[area > 0], 80))[0]
    s = np.stack([per_window_csi(z[k], T181, L30) for k in ("unet-plain_full", HYB, "optflow")], 1)
    near = heavy[np.argsort(np.linalg.norm(s[heavy] - s[heavy].mean(0), axis=1))[:15]]
    cases = dict(representative=int(max(near, key=lambda i: area[i])))
    for name, score in (("hybrid_gain", s[:, 1] - s[:, 0]), ("optflow_wins", s[:, 2] - s[:, 1])):
        target = np.percentile(score[heavy], 90)
        cases[name] = int(heavy[np.argmin(abs(score[heavy] - target))])
    ids, starts, dates = z["optflow"]["ids"], z["optflow"]["starts"], z["optflow"]["dates"]
    return {k: dict(index=i, id=str(ids[i]), start=int(starts[i]), date=str(dates[i])) for k, i in cases.items()}


def main():
    cases = select()
    nets = {k: load_model(p, "cpu")[0] for k, p in CKPT.items()}
    out = {}
    for name, c in cases.items():
        a = np.load(data.CACHE / f"{c['id']}.npy", mmap_mode="r")[c["start"]:c["start"] + data.SEQ_LEN]
        x = torch.from_numpy(np.array(a[:data.IN_LEN]))[None]
        out[f"{name}_input"] = np.array(a[:data.IN_LEN])
        out[f"{name}_truth"] = np.array(a[data.IN_LEN:])
        out[f"{name}_optflow"] = baselines._optflow_one((x[0, -baselines.OPTFLOW_FRAMES:].numpy(), data.OUT_LEN))
        for k, net in nets.items():
            xin = x
            if k == "hybrid":  # cached optical-flow forecast first, then the observed frames (as data.VILWindows)
                of = np.load(data.OF_CACHE / f"{c['id']}.npy", mmap_mode="r")[c["start"] // data.STRIDE]
                xin = torch.cat([torch.from_numpy(np.array(of))[None], x], 1)
            with torch.no_grad():
                out[f"{name}_{k}"] = net.predict(xin)[0].numpy()
        print(name, c, flush=True)
    out = {k: np.round(v).clip(0, 255).astype(np.uint8) for k, v in out.items()}
    FIG.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FIG / "sample_forecasts.npz", cases=np.array(repr(cases)), **out)
    print("wrote", (FIG / "sample_forecasts.npz").relative_to(ROOT))


if __name__ == "__main__":
    main()
