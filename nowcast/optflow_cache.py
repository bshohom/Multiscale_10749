"""Precompute the optical-flow forecast of every window, the base forecast of the hybrid U-Net.

Same method as baselines.optflow (pySTEPS Lucas-Kanade on the last 4 input frames + semi-Lagrangian
advection), rounded to uint8. One file per event, (3, 12, 384, 384) uint8, one forecast per window start
(frames 0, 12, 24): data/raw/sevir/optflow/<id>.npy, ~5.3 MB per event.

    python -m nowcast.optflow_cache                  # val subset, all train, all test (~87 GB, ~1.5 h on 16 cores)
    python -m nowcast.optflow_cache --workers 8

Resumable: events already cached are skipped; files are written to a temporary name and renamed.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per worker: the GPU job's data loader shares these cores
import numpy as np  # noqa: E402

from nowcast import data  # noqa: E402
from nowcast.baselines import OPTFLOW_FRAMES, _optflow_one  # noqa: E402

OF_CACHE = data.OF_CACHE
STARTS = range(0, data.N_FRAMES - data.SEQ_LEN + 1, data.STRIDE)


def _event(sid):
    a = np.load(data.CACHE / f"{sid}.npy", mmap_mode="r")
    out = np.empty((len(STARTS), data.OUT_LEN, data.SIZE, data.SIZE), np.uint8)
    for j, s in enumerate(STARTS):
        frames = np.array(a[s + data.IN_LEN - OPTFLOW_FRAMES:s + data.IN_LEN])
        out[j] = np.rint(_optflow_one((frames, data.OUT_LEN)))
    tmp = OF_CACHE / f"{sid}.tmp.npy"
    np.save(tmp, out)
    tmp.rename(OF_CACHE / f"{sid}.npy")
    return sid


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--val-events", type=int, default=data.DEFAULT_COUNTS["val"])
    args = p.parse_args(argv)
    OF_CACHE.mkdir(parents=True, exist_ok=True)
    cat = data.catalog()
    # val first (needed from the first epoch), then train, then test (needed only at the end)
    ids = []
    for split, n in (("val", args.val_events), ("train", None), ("test", None)):
        ids += [i for i in data.events(split, n, 0, cat).id if not (OF_CACHE / f"{i}.npy").exists()]
    ids = list(dict.fromkeys(ids))
    print(f"{len(ids)} events to compute with {args.workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        for n, _ in enumerate(pool.map(_event, ids, chunksize=4), 1):
            if n % 250 == 0 or n == len(ids):
                el = time.time() - t0
                print(f"  {n}/{len(ids)}  {el / 60:.0f} min elapsed, ~{el / n * (len(ids) - n) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
