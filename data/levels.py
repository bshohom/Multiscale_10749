"""Vertical levels: which ones a field has, and what each hybrid level means physically."""
import warnings

import numpy as np
import pandas as pd

HORIZONTAL = ("y", "x")


def level_dim(da):
    """The non-horizontal dimension of a field (e.g. "hybrid"), or None for single-level fields."""
    return next((d for d in da.dims if d not in HORIZONTAL), None)


def available_levels(da):
    """Level values of a field, as ints where possible. Taken from the decoded data, because some
    layer types (e.g. soil) share one GRIB "level" number."""
    dim = level_dim(da)
    if dim is None:
        return []
    return [int(v) if float(v).is_integer() else float(v) for v in np.atleast_1d(da[dim].values)]


def pick_levels(available, wanted, n_auto=5):
    """The wanted levels that exist. If none do, up to n_auto evenly spaced ones. Warns on any change."""
    if len(available) <= 1:
        return available[:1]
    picked = [l for l in wanted if l in available]
    if not picked:
        picked = available[:: max(1, len(available) // n_auto)][:n_auto]
        warnings.warn(f"none of levels {wanted} exist; available {available}, using {picked}")
    elif len(picked) < len(wanted):
        warnings.warn(f"skipping levels {sorted(set(wanted) - set(picked))}; available {available}")
    return picked


def level_table(field, pres, gh, orog):
    """Per-hybrid-level summary over the field's area: pressure, height ASL/AGL, spacing, field stats.

    Hybrid levels follow terrain near the ground and flatten to ~isobaric aloft, so "level N" is not a
    fixed height; this table says what each level means for this case.
    """
    name = field.name
    gh_mean = gh.mean(HORIZONTAL).values
    p_lo, p_hi = pres.min(HORIZONTAL).values / 100, pres.max(HORIZONTAL).values / 100
    return pd.DataFrame({
        "p_mean_hPa": pres.mean(HORIZONTAL).values / 100,
        "p_min..max_hPa": [f"{lo:.0f}..{hi:.0f}" for lo, hi in zip(p_lo, p_hi)],
        "z_ASL_mean_km": gh_mean / 1000,
        "z_AGL_mean_km": (gh - orog).mean(HORIZONTAL).values / 1000,
        "dz_mean_m": np.r_[np.nan, np.diff(gh_mean)],
        f"{name}_min": field.min(HORIZONTAL).values,
        f"{name}_mean": field.mean(HORIZONTAL).values,
        f"{name}_max": field.max(HORIZONTAL).values,
        f"{name}_std": field.std(HORIZONTAL).values,
    }, index=pd.Index(field[level_dim(field)].values, name=f"{level_dim(field)} level"))
