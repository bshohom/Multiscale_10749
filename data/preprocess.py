"""GRIB -> cached float32 arrays + normalisation stats, so training never decodes GRIB.

Decoding one full 3-D HRRR field takes several seconds, so the dataloader memory-maps a cache instead:

    <cache_dir>/<key>/<i>_<grib stem>.npy   float32 [variable, level, y, x], one per GRIB file
    <cache_dir>/<key>/meta.json             settings, levels, grid, per-(variable, level) mean/std

<key> hashes the settings, so changing the variables, levels, region or files builds a new cache next to
the old one. meta.json is written last and marks a cache as complete.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from .derived import DERIVED
from .grib import open_var
from .levels import available_levels, level_dim
from .regions import region_window


def grib_inputs(variable):
    """GRIB shortNames needed to produce a variable (itself, or the inputs of a derived field)."""
    return DERIVED[variable][0] if variable in DERIVED else (variable,)


def load_fields(path, variables, level_type, level_range, region):
    """Variables of one GRIB file on levels level_range[0]..level_range[1] (inclusive) over region.

    Returns float32 [variable, level, y, x] and the grid description stored in meta.json.
    """
    raw, grid = {}, None
    for name in dict.fromkeys(n for v in variables for n in grib_inputs(v)):
        da = open_var(path, name, level_type)
        dim = level_dim(da)
        if dim is None:
            raise ValueError(f"{name}/{level_type} has a single level; the cache needs multi-level fields")
        if grid is None:
            ys, xs = region_window(da.latitude.values, da.longitude.values, region)
        da = da.sel({dim: slice(*level_range)}).isel(y=ys, x=xs)
        raw[name] = da.values.astype(np.float32)
        if grid is None:
            y0, x0 = int(ys.start or 0), int(xs.start or 0)
            grid = dict(levels=available_levels(da), dx_m=float(da.attrs["GRIB_DxInMetres"]),
                        window=dict(y=[y0, y0 + da.sizes["y"]], x=[x0, x0 + da.sizes["x"]]))
    fields = [DERIVED[v][1](*(raw[n] for n in grib_inputs(v)), grid["dx_m"]) if v in DERIVED else raw[v]
              for v in variables]
    return np.stack(fields).astype(np.float32), grid


def build_cache(gribs, variables, level_type, level_range, region, cache_dir):
    """Write the cache for these settings unless it already exists. Returns its directory."""
    settings = dict(gribs=[str(p) for p in gribs], variables=list(variables), level_type=level_type,
                    level_range=list(level_range), region=region)
    out = Path(cache_dir) / hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:10]
    if (out / "meta.json").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)

    files, total, total_sq, n = [], 0.0, 0.0, 0
    for i, path in enumerate(gribs):
        arr, grid = load_fields(path, variables, level_type, level_range, region)
        files.append(f"{i:03d}_{Path(path).stem}.npy")
        np.save(out / files[-1], arr)
        total = total + arr.sum(axis=(-2, -1), dtype=np.float64)
        total_sq = total_sq + np.square(arr, dtype=np.float64).sum(axis=(-2, -1))
        n += arr.shape[-2] * arr.shape[-1]
    mean = total / n
    std = np.sqrt(np.maximum(total_sq / n - mean ** 2, 0.0))

    meta = dict(settings, files=files, shape=list(arr.shape), **grid, mean=mean.tolist(), std=std.tolist())
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return out


def load_cache(cache):
    """(paths of the cached arrays, meta dict) for a directory written by build_cache."""
    cache = Path(cache)
    meta = json.loads((cache / "meta.json").read_text())
    return [cache / f for f in meta["files"]], meta
