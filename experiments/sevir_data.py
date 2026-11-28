"""SEVIR multi-channel samples for the severe / non-severe experiments, cached under data/raw/sevir/.

Channels (all cover the same 384 km x 384 km patch, centred on the event):

    ir107   GOES-16 10.7 um brightness temperature   192 px, 2 km   deg C
    ir069   GOES-16 6.9 um (water vapour)            192 px, 2 km   deg C
    vil     NEXRAD vertically integrated liquid      384 px, 1 km   0-255 (SEVIR's encoding)
    lght    GOES-16 GLM flashes                       48 px, 8 km   flash count in a time window

Visible imagery is left out: it is 768 px (58 MB per event to fetch) and empty at night.

Cache layout (data/raw/ is git-ignored, so the files are shared by every branch):

    ir107_t0/<id>.npy     (192, 192) float32, frame nearest the event   [written by sevir_signatures.py]
    ir069_h60/<id>.npy    (7, 192, 192) int16, deg C * 100; frames at -60, -50, ..., 0 min
    vil_h60/<id>.npy      (7, 384, 384) uint8; same frames
    lght/<id>.npy         (n_flashes, 5) float32: seconds, lat, lon, x px, y px

The image files on S3 are uncompressed and contiguous, so each event's block is fetched with one
byte-range request, many in parallel. Only the last frame (0 min) is used so far; the earlier ones
are kept because the whole 49-frame block has to be transferred anyway.

    python experiments/sevir_data.py --per-group 2500      # fetch everything for that selection
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments")]
from sevir_signatures import CACHE, catalog, load_frames, pick  # noqa: E402

HISTORY_MIN = (-60, -50, -40, -30, -20, -10, 0)
IMAGE = {"ir069": dict(size=192, dtype="<i2"), "vil": dict(size=384, dtype="|u1")}
N_FRAMES = 49
LGHT_SIZE = 48
LGHT_WINDOW_S = (-600.0, 0.0)  # flashes in the 10 minutes up to the event time
CHANNELS = ("ir107", "ir069", "vil", "lght")


def select(per_group=2500, seed=0, test_fraction=0.4):
    """The severe and non-severe samples and the date split of sevir_scale_steerable.py.

    Returns (samples, dates, is_test, cat); samples has one row per event (ir107 catalog rows).
    """
    cat = catalog()
    samples = pick(cat, per_group, seed)
    all_dates = samples.time_utc.dt.strftime("%Y-%m-%d").values
    uniq = np.unique(all_dates)
    test_dates = set(np.random.default_rng(seed).permutation(uniq)[:int(round(test_fraction * len(uniq)))])
    keep = (samples.group != "random").values
    samples, dates = samples[keep].reset_index(drop=True), all_dates[keep]
    return samples, dates, np.array([d in test_dates for d in dates]), cat


def _rows(cat, ids, img_type):
    """Catalog rows of one channel for these event ids, indexed by id (missing ids are absent)."""
    rows = cat[(cat.img_type == img_type) & cat.id.isin(set(ids))].drop_duplicates("id")
    return rows.set_index("id")


def fetch_images(cat, ids, img_type, workers=16):
    """Download the HISTORY_MIN frames of every event that has this channel and is not cached."""
    import h5py
    import s3fs
    spec = IMAGE[img_type]
    out = CACHE / f"{img_type}_h60"
    out.mkdir(parents=True, exist_ok=True)
    rows = _rows(cat, ids, img_type)
    todo = rows[[not (out / f"{i}.npy").exists() for i in rows.index]]
    if todo.empty:
        return
    fs = s3fs.S3FileSystem(anon=True)
    block = spec["size"] ** 2 * N_FRAMES * np.dtype(spec["dtype"]).itemsize
    print(f"{img_type}: fetching {len(todo)} events ({len(todo) * block / 1e9:.1f} GB transfer) ...", flush=True)
    offsets = {}
    for name in todo.file_name.unique():
        with fs.open(f"sevir/data/{name}", "rb") as fh, h5py.File(fh, "r") as h5:
            d = h5[img_type]
            if d.chunks is not None or d.dtype != np.dtype(spec["dtype"]) or d.shape[1:] != (spec["size"],) * 2 + (N_FRAMES,):
                raise RuntimeError(f"unexpected layout in {name}: {d.shape} {d.dtype} chunks={d.chunks}")
            offsets[name] = d.id.get_offset()

    def one(item):
        sid, r = item
        start = offsets[r.file_name] + int(r.file_index) * block
        for attempt in range(4):
            try:
                raw = fs.cat_file(f"sevir/data/{r.file_name}", start=start, end=start + block)
                break
            except Exception:
                if attempt == 3:
                    raise
        a = np.frombuffer(raw, spec["dtype"]).reshape(spec["size"], spec["size"], N_FRAMES)
        minutes = np.array([int(o) for o in r.minute_offsets.split(":")])
        idx = [int(np.argmin(np.abs(minutes - m))) for m in HISTORY_MIN]
        tmp = out / f"{sid}.tmp.npy"
        np.save(tmp, np.ascontiguousarray(a[..., idx].transpose(2, 0, 1)))
        tmp.rename(out / f"{sid}.npy")

    with ThreadPoolExecutor(workers) as pool:
        for n, _ in enumerate(pool.map(one, todo.iterrows()), 1):
            if n % 250 == 0:
                print(f"  {img_type} {n}/{len(todo)}", flush=True)


def fetch_lightning(cat, ids):
    import h5py
    import s3fs
    out = CACHE / "lght"
    out.mkdir(parents=True, exist_ok=True)
    rows = _rows(cat, ids, "lght")
    todo = rows[[not (out / f"{i}.npy").exists() for i in rows.index]]
    if todo.empty:
        return
    fs = s3fs.S3FileSystem(anon=True)
    print(f"lght: fetching {len(todo)} events from {todo.file_name.nunique()} files ...", flush=True)
    for name, grp in todo.groupby("file_name"):
        with fs.open(f"sevir/data/{name}", "rb", block_size=16 * 2**20) as fh, h5py.File(fh, "r") as h5:
            for sid in grp.index:
                np.save(out / f"{sid}.npy", h5[sid][:].astype(np.float32))


def fetch_all(per_group=2500, seed=0):
    samples, _, _, cat = select(per_group, seed)
    load_frames(samples)  # ir107
    fetch_lightning(cat, samples.id)
    for img_type in IMAGE:
        fetch_images(cat, samples.id, img_type)
    return samples


def lightning_raster(flashes, window=LGHT_WINDOW_S):
    """(48, 48) flash counts in the time window (seconds relative to the event time)."""
    grid = np.zeros((LGHT_SIZE, LGHT_SIZE), np.float32)
    if len(flashes):
        t, x, y = flashes[:, 0], flashes[:, 3], flashes[:, 4]
        ok = (t >= window[0]) & (t <= window[1]) & (x >= 0) & (x < LGHT_SIZE) & (y >= 0) & (y < LGHT_SIZE)
        np.add.at(grid, (y[ok].astype(int), x[ok].astype(int)), 1.0)
    return grid


def load(samples, channels=CHANNELS):
    """{channel: (n, H, W) float32 in physical units}, {channel: (n,) bool present}.

    Events without a channel get zeros and present = False. Run fetch_all first.
    """
    n = len(samples)
    data, present = {}, {}
    for ch in channels:
        if ch == "ir107":
            data[ch], present[ch] = load_frames(samples), np.ones(n, bool)
            continue
        size = LGHT_SIZE if ch == "lght" else IMAGE[ch]["size"]
        arr, has = np.zeros((n, size, size), np.float32), np.zeros(n, bool)
        folder = CACHE / ("lght" if ch == "lght" else f"{ch}_h60")
        for i, sid in enumerate(samples.id):
            f = folder / f"{sid}.npy"
            if not f.exists():
                continue
            a = np.load(f)
            if ch == "lght":
                arr[i] = lightning_raster(a)
            elif ch == "ir069":
                arr[i] = a[-1].astype(np.float32) / 100.0
            else:
                arr[i] = a[-1]
            has[i] = True
        data[ch], present[ch] = arr, has
    return data, present


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-group", type=int, default=2500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    samples = fetch_all(args.per_group, args.seed)
    data, present = load(samples)
    for ch in CHANNELS:
        d = data[ch][present[ch]]
        print(f"{ch:<6} present {present[ch].sum():>5}/{len(samples)}  shape {data[ch].shape[1:]}  "
              f"min {d.min():.1f}  mean {d.mean():.2f}  max {d.max():.1f}")
    size = sum(f.stat().st_size for f in CACHE.rglob("*.npy")) / 1e9
    print(f"cache: {size:.1f} GB in {CACHE}")
