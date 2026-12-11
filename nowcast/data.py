"""SEVIR vertically integrated liquid (VIL) sequences for nowcasting.

Task (as in Veillette et al. 2020 and Gao et al. 2022, "Earthformer"): from 13 VIL frames
(65 min at 5 min spacing) predict the next 12 (60 min). Frames are 384 x 384 px at 1 km, stored by
SEVIR as uint8 "pixel values" 0-255; models see value / 255.

Splits follow Earthformer's date boundaries; we use a fixed random subset of each because the full
VIL archive is 147 GB:

    train   time < 2019-01-01
    val     2019-01-01 <= time < 2019-06-01
    test    time >= 2019-06-01        (the archive ends 2019-11-30)

Every event has 49 frames; windows of 25 frames start at frames 0, 12 and 24 (stride 12), so each
event gives 3 samples.

Cache (git-ignored, shared by every branch): data/raw/sevir/vil_full/<id>.npy, (49, 384, 384) uint8.

    python -m nowcast.data                      # fetch the default subset (~28 GB)
    python -m nowcast.data --train 200 --val 50 --test 100    # small subset for a quick start
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
SEVIR = ROOT / "data" / "raw" / "sevir"
CACHE = SEVIR / "vil_full"
OF_CACHE = SEVIR / "optflow"  # optical-flow forecasts per window (nowcast/optflow_cache.py), for the hybrid U-Net
SIZE, N_FRAMES = 384, 49
IN_LEN, OUT_LEN, STRIDE = 13, 12, 12
SEQ_LEN = IN_LEN + OUT_LEN
SPLITS = {
    "train": (None, "2019-01-01"),
    "val": ("2019-01-01", "2019-06-01"),
    "test": ("2019-06-01", None),
}
DEFAULT_COUNTS = {"train": 2500, "val": 400, "test": 1000}


def catalog():
    path = SEVIR / "CATALOG.csv"
    if not path.exists():
        import s3fs
        SEVIR.mkdir(parents=True, exist_ok=True)
        s3fs.S3FileSystem(anon=True).get("sevir/CATALOG.csv", str(path))
    return pd.read_csv(path, low_memory=False, parse_dates=["time_utc"])


def events(split, n=None, seed=0, cat=None):
    """Catalog rows of VIL events in a split (no missing pixels), a fixed random subset of size n."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}, got {split!r}")
    cat = catalog() if cat is None else cat
    v = cat[(cat.img_type == "vil") & (cat.pct_missing == 0)].drop_duplicates("id")
    lo, hi = SPLITS[split]
    if lo:
        v = v[v.time_utc >= lo]
    if hi:
        v = v[v.time_utc < hi]
    v = v.sort_values("id")
    if n is not None and n < len(v):
        v = v.sample(n, random_state=seed)
    return v.reset_index(drop=True)


def fetch(rows, workers=16):
    """Download the full 49-frame VIL block of every event not yet cached (one byte-range request each)."""
    import h5py
    import s3fs
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = rows[[not (CACHE / f"{i}.npy").exists() for i in rows.id]]
    if todo.empty:
        return
    block = SIZE * SIZE * N_FRAMES
    print(f"fetching {len(todo)} VIL events ({len(todo) * block / 1e9:.1f} GB) ...", flush=True)
    fs = s3fs.S3FileSystem(anon=True)
    offsets = {}
    for name in todo.file_name.unique():
        with fs.open(f"sevir/data/{name}", "rb") as fh, h5py.File(fh, "r") as h5:
            d = h5["vil"]
            if d.chunks is not None or d.dtype != np.uint8 or d.shape[1:] != (SIZE, SIZE, N_FRAMES):
                raise RuntimeError(f"unexpected layout in {name}: {d.shape} {d.dtype} chunks={d.chunks}")
            offsets[name] = d.id.get_offset()

    def one(r):
        start = offsets[r.file_name] + int(r.file_index) * block
        for attempt in range(4):
            try:
                raw = fs.cat_file(f"sevir/data/{r.file_name}", start=start, end=start + block)
                break
            except Exception:
                if attempt == 3:
                    raise
        a = np.frombuffer(raw, np.uint8).reshape(SIZE, SIZE, N_FRAMES).transpose(2, 0, 1)
        tmp = CACHE / f"{r.id}.tmp.npy"
        np.save(tmp, np.ascontiguousarray(a))
        tmp.rename(CACHE / f"{r.id}.npy")

    with ThreadPoolExecutor(workers) as pool:
        for n, _ in enumerate(pool.map(one, (r for _, r in todo.iterrows())), 1):
            if n % 250 == 0:
                print(f"  {n}/{len(todo)}", flush=True)


class VILWindows(torch.utils.data.Dataset):
    """(inputs, targets) = (13, 384, 384), (12, 384, 384) uint8 tensors, for every window of every event.

    Files are memory-mapped, so only the 25 frames of a window are read.
    """

    def __init__(self, rows, starts=range(0, N_FRAMES - SEQ_LEN + 1, STRIDE), optflow=False):
        missing = [i for i in rows.id if not (CACHE / f"{i}.npy").exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} events not cached (first: {missing[0]}); run python -m nowcast.data")
        self.ids, self.starts, self.optflow = list(rows.id), list(starts), optflow
        if optflow:  # inputs become (12 + 13, H, W): the cached optical-flow forecast, then the observed frames
            if list(self.starts) != list(range(0, N_FRAMES - SEQ_LEN + 1, STRIDE)):
                raise ValueError("the optical-flow cache holds the default window starts only")
            missing = [i for i in self.ids if not (OF_CACHE / f"{i}.npy").exists()]
            if missing:
                raise FileNotFoundError(f"{len(missing)} events lack an optical-flow forecast (first: {missing[0]}); "
                                        "run python -m nowcast.optflow_cache")

    def __len__(self):
        return len(self.ids) * len(self.starts)

    def window(self, i):
        return self.ids[i // len(self.starts)], self.starts[i % len(self.starts)]

    def __getitem__(self, i):
        sid, s = self.window(i)
        a = np.load(CACHE / f"{sid}.npy", mmap_mode="r")[s:s + SEQ_LEN]
        a = torch.from_numpy(np.array(a))  # copy out of the read-only memory map
        if self.optflow:
            of = np.load(OF_CACHE / f"{sid}.npy", mmap_mode="r")[s // STRIDE]
            return torch.cat([torch.from_numpy(np.array(of)), a[:IN_LEN]]), a[IN_LEN:]
        return a[:IN_LEN], a[IN_LEN:]


def loader(split, n=None, seed=0, batch=8, shuffle=False, workers=4):
    rows = events(split, n, seed)
    return torch.utils.data.DataLoader(VILWindows(rows), batch_size=batch, shuffle=shuffle,
                                       num_workers=workers, pin_memory=True, persistent_workers=workers > 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for split, n in DEFAULT_COUNTS.items():
        p.add_argument(f"--{split}", type=int, default=n, help=f"events in the {split} subset")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    cat = catalog()
    for split in SPLITS:
        rows = events(split, getattr(args, split), args.seed, cat)
        print(f"{split}: {len(rows)} events ({(rows.event_type.notna()).mean():.0%} storm events, "
              f"{rows.time_utc.min():%Y-%m-%d} to {rows.time_utc.max():%Y-%m-%d})", flush=True)
        fetch(rows)
    n = len(list(CACHE.glob("*.npy")))
    print(f"cache: {n} events, {sum(f.stat().st_size for f in CACHE.glob('*.npy')) / 1e9:.1f} GB in {CACHE}")
