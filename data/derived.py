"""Fields computed from GRIB variables, usable in a config's `variables` list like any shortName.

HRRR u/v are grid-relative and the grid scans west->east and south->north (jScansPositively=1), so
centred differences along the array axes are d/dx (east) and d/dy (north). The Lambert map factor,
which is within a few % of 1 over CONUS, is ignored.
"""
import numpy as np


def wind_speed(u, v, dx):
    return np.hypot(u, v)


def vorticity(u, v, dx):
    """Relative vorticity dv/dx - du/dy [1/s]; positive = cyclonic (counter-clockwise) in the NH."""
    return np.gradient(v, dx, axis=-1) - np.gradient(u, dx, axis=-2)


def divergence(u, v, dx):
    """Horizontal divergence du/dx + dv/dy [1/s]."""
    return np.gradient(u, dx, axis=-1) + np.gradient(v, dx, axis=-2)


# name -> (GRIB shortNames it needs, fn(*inputs, dx_m))
DERIVED = {
    "wspd": (("u", "v"), wind_speed),
    "vort": (("u", "v"), vorticity),
    "div": (("u", "v"), divergence),
}
