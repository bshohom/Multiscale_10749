"""Patch datasets for the level-prediction tasks, read from the preprocessing cache."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .grib import find_gribs
from .preprocess import build_cache, load_cache
from .tasks import TARGET_POSITION, check_task, naive_fill


def split_tiles(shape, n_files, tile, patch, val_fraction, seed):
    """Cut each file's (y, x) plane into tile x tile blocks and send a seeded random val_fraction of them
    to validation. Patches are drawn inside one tile, so train and val never share grid points.

    Edge blocks smaller than a patch are dropped. Returns (train, val) lists of (file, y0, y1, x0, x1).
    """
    ny, nx = shape
    tiles = [(f, y, min(y + tile, ny), x, min(x + tile, nx))
             for f in range(n_files) for y in range(0, ny, tile) for x in range(0, nx, tile)
             if min(tile, ny - y) >= patch and min(tile, nx - x) >= patch]
    if len(tiles) < 2:
        raise ValueError(f"{ny}x{nx} grid gives {len(tiles)} tile(s) of {tile} px; need 2 for a train/val split")
    order = np.random.default_rng(seed).permutation(len(tiles))
    n_val = min(len(tiles) - 1, max(1, round(val_fraction * len(tiles))))
    return [tiles[i] for i in order[n_val:]], [tiles[i] for i in order[:n_val]]


class LevelPatchDataset(Dataset):
    """Random (patch, level-window) samples for one task in data/tasks.py.

    Items are dicts of float32 tensors, normalised per (variable, level):
        x      [window * (n_vars + 1) + 1, patch, patch]: the window's levels with the target level zeroed
               (level-major, variables inside), one one-hot plane per window level marking the target,
               and one plane with the window's height in the column (0 = bottom, 1 = top)
        y      [n_vars, patch, patch]  the target level
        naive  [n_vars, patch, patch]  tasks.naive_fill, the no-learning baseline for y

    seed=None draws new samples every epoch from torch's RNG (reproducible under torch.manual_seed and
    different in each worker); an int fixes sample i, for validation.
    """

    def __init__(self, files, mean, std, variables, tiles, task, window, patch, samples, seed=None):
        check_task(task, window)
        self.files, self._arrays = list(files), None
        self.mean = np.asarray(mean, np.float32)[..., None, None]
        self.std = np.maximum(np.asarray(std, np.float32), 1e-12)[..., None, None]
        self.variables, self.tiles = list(variables), tiles
        self.task, self.window, self.patch, self.samples, self.seed = task, window, patch, samples, seed
        self.n_vars, self.n_levels = self.arrays[0].shape[:2]
        if window > self.n_levels:
            raise ValueError(f"window {window} > {self.n_levels} cached levels")
        sizes = np.array([(y1 - y0 - patch + 1) * (x1 - x0 - patch + 1) for _, y0, y1, x0, x1 in tiles], float)
        self.tile_p = sizes / sizes.sum()  # uniform over all patch positions

    @property
    def arrays(self):
        """Memory-mapped cache arrays, opened lazily so each DataLoader worker maps its own."""
        if self._arrays is None:
            self._arrays = [np.load(f, mmap_mode="r") for f in self.files]
        return self._arrays

    def __getstate__(self):
        return {**self.__dict__, "_arrays": None}

    @property
    def in_channels(self):
        return self.window * (self.n_vars + 1) + 1

    @property
    def out_channels(self):
        return self.n_vars

    @property
    def uv_pairs(self):
        """(u, v) input-channel index pairs, one per window level, for the filters in model/heuristics.py."""
        if not {"u", "v"} <= set(self.variables):
            return []
        iu, iv = self.variables.index("u"), self.variables.index("v")
        return [(w * self.n_vars + iu, w * self.n_vars + iv) for w in range(self.window)]

    def __len__(self):
        return self.samples

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i) if self.seed is not None else int(torch.randint(2 ** 62, ())))
        p, w = self.patch, self.window
        f, y0, y1, x0, x1 = self.tiles[rng.choice(len(self.tiles), p=self.tile_p)]
        y, x = rng.integers(y0, y1 - p + 1), rng.integers(x0, x1 - p + 1)
        k = int(rng.integers(self.n_levels - w + 1))
        lev = slice(k, k + w)

        block = (self.arrays[f][:, lev, y:y + p, x:x + p] - self.mean[:, lev]) / self.std[:, lev]
        block = block.transpose(1, 0, 2, 3)  # [window, var, y, x]
        pos = TARGET_POSITION[self.task](w, rng)
        target, naive = block[pos].copy(), naive_fill(block, pos)
        block[pos] = 0.0

        onehot = np.zeros((w, p, p), np.float32)
        onehot[pos] = 1.0
        height = np.full((1, p, p), k / max(self.n_levels - w, 1), np.float32)
        inputs = np.concatenate([block.reshape(-1, p, p), onehot, height])
        return {"x": torch.from_numpy(inputs), "y": torch.from_numpy(target), "naive": torch.from_numpy(naive)}


def build_datasets(data, task, root=".", seed=0):
    """(train, val) datasets from a config's `data` and `task` sections; builds the cache on first use."""
    cache = build_cache(find_gribs(data["gribs"], root), data["variables"], data["level_type"],
                        data["level_range"], data["region"], Path(root) / data["cache_dir"])
    files, meta = load_cache(cache)
    train_tiles, val_tiles = split_tiles(meta["shape"][-2:], len(files), data["tile"], data["patch"],
                                         data["val_fraction"], seed)
    common = dict(files=files, mean=meta["mean"], std=meta["std"], variables=meta["variables"],
                  task=task["name"], window=task["window"], patch=data["patch"])
    return (LevelPatchDataset(tiles=train_tiles, samples=data["train_samples"], **common),
            LevelPatchDataset(tiles=val_tiles, samples=data["val_samples"], seed=seed, **common))
