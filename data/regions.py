"""Named lat/lon boxes on the HRRR grid and their index windows.

HRRR domain: lat ~21.1..52.6, lon ~-134.1..-60.9. Those are the corners of a Lambert grid, so not every
lat/lon pair inside these bounds is on the grid.
"""
import numpy as np

REGIONS = {
    "conus":        None,                                 # full 1799 x 1059 grid (3 km spacing)
    "rockies":      dict(lat=(35, 45), lon=(-115, -102)),
    "great_plains": dict(lat=(32, 45), lon=(-104, -92)),
    "northeast":    dict(lat=(38, 47), lon=(-82, -67)),
    "california":   dict(lat=(32, 42), lon=(-125, -114)),
}


def lon180(lon):
    """Longitude in -180..180 (GRIB stores 0..360)."""
    return ((lon + 180) % 360) - 180


def region_window(lat, lon, region):
    """(y, x) index slices of the smallest grid window covering region.

    region: a REGIONS name, None (full grid) or dict(lat=(lo, hi), lon=(lo, hi)) with lon in -180..180.
    """
    if isinstance(region, str):
        region = REGIONS[region]
    if region is None:
        return slice(None), slice(None)
    lat, lon = np.asarray(lat), lon180(np.asarray(lon))
    inside = ((lat >= region["lat"][0]) & (lat <= region["lat"][1])
              & (lon >= region["lon"][0]) & (lon <= region["lon"][1]))
    rows, cols = np.where(inside.any(axis=1))[0], np.where(inside.any(axis=0))[0]
    if rows.size == 0:
        raise ValueError(f"region {region} is outside the grid")
    return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)
