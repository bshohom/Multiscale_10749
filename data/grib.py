"""Reading HRRR GRIB2 files: find them, list their messages, open one variable as a DataArray."""
import glob
from pathlib import Path

import eccodes
import pandas as pd
import xarray as xr

INVENTORY_KEYS = ("shortName", "name", "typeOfLevel", "level", "units", "stepType")


def find_gribs(patterns, root="."):
    """Files matching each glob (relative to root), in pattern order, duplicates dropped."""
    found = {}
    for pattern in patterns:
        for p in sorted(glob.glob(str(Path(root) / pattern))):
            found.setdefault(Path(p).resolve(), None)
    if not found:
        raise FileNotFoundError(f"No files match {list(patterns)} under {Path(root).resolve()}")
    return list(found)


def grib_inventory(path):
    """One row per GRIB message, read from headers only (no data decoded)."""
    rows = []
    with open(path, "rb") as f:
        while (gid := eccodes.codes_grib_new_from_file(f, headers_only=True)) is not None:
            rows.append({k: eccodes.codes_get(gid, k) for k in INVENTORY_KEYS})
            eccodes.codes_release(gid)
    return pd.DataFrame(rows)


def level_type_variables(inv, level_type):
    """Variables on one level type with their level ranges. Raises listing valid level types."""
    rows = inv[inv.typeOfLevel == level_type]
    if rows.empty:
        raise ValueError(f"level type {level_type!r} not in file. Choose from: {sorted(inv.typeOfLevel.unique())}")
    return (rows.groupby(["shortName", "name", "units", "stepType"])
                .agg(n_levels=("level", "nunique"), level_min=("level", "min"), level_max=("level", "max"))
                .reset_index())


def check_selection(inv, short_name, level_type, step_type=None):
    """Raise with the valid options if short_name/level_type/step_type does not pick one variable."""
    on_type = inv[inv.typeOfLevel == level_type]
    sel = on_type[on_type.shortName == short_name]
    if sel.empty or short_name == "unknown":
        raise ValueError(f"{short_name!r} not available on {level_type!r}. "
                         f"Choose from: {sorted(set(on_type.shortName) - {'unknown'})}")
    if step_type is not None:
        if sel[sel.stepType == step_type].empty:
            raise ValueError(f"stepType {step_type!r} not available for {short_name}/{level_type}; "
                             f"options: {sorted(sel.stepType.unique())}")
    elif sel.stepType.nunique() > 1:
        raise ValueError(f"{short_name}/{level_type} mixes stepTypes {sorted(sel.stepType.unique())}; pick one")


def open_var(path, short_name, level_type, step_type=None):
    """One GRIB variable as a lazy DataArray. cfgrib may rename it (e.g. 2t -> t2m), so take the only data var."""
    keys = {"typeOfLevel": level_type, "shortName": short_name}
    if step_type is not None:
        keys["stepType"] = step_type
    ds = xr.open_dataset(path, engine="cfgrib", decode_timedelta=True,
                         backend_kwargs={"filter_by_keys": keys, "indexpath": ""})
    if len(ds.data_vars) != 1:
        raise ValueError(f"{short_name}/{level_type} decodes to {list(ds.data_vars)}; add a stepType filter")
    return ds[next(iter(ds.data_vars))]
