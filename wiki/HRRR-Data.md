# HRRR data

## File in hand

`data_noaa_hrrr_failover_hrrr.20221208_conus_hrrr.t00z.wrfnatf00.grib2_hrrr.t00z.wrfnatf00.grib2`
(670 MB, repo root, git-ignored)

- Model: HRRR CONUS, cycle 2022-12-08 00z, forecast hour 00 (analysis)
- Product: `wrfnat`, i.e. fields on the model's **native hybrid (sigma-pressure) levels**
- Suggested rename: `data/raw/hrrr.20221208.t00z.wrfnatf00.grib2` (`data/` is now the preprocessing package; `data/raw/` is git-ignored)

GRIB2 files are read directly. There is nothing to untar or unzip.

## References

| Guide | Covers |
|---|---|
| [NOAA inventory: HRRR wrfnatf00](https://www.nco.ncep.noaa.gov/pmb/products/hrrr/hrrr.t00z.wrfnatf00.grib2.shtml) | Fields, levels, parameter names, units |
| [cfgrib README](https://github.com/ecmwf/cfgrib#readme) | GRIB2 → xarray, `filter_by_keys` |
| [ecCodes `grib_ls`](https://confluence.ecmwf.int/display/ECC/grib_ls) | Inspecting metadata from the terminal |
| [wgrib2](https://www.cpc.ncep.noaa.gov/products/wesley/wgrib2/) | NOAA CLI for inspection/extraction/conversion |

## What's in it (checked)

- 1133 GRIB messages across 28 level types. 1000 of them are on `hybrid` levels: 20 variables × 50
  levels, including `u`, `v`, `w` (omega, Pa/s), `t`, `q`, `pres`, `gh`, `tke`, `cc` and the
  hydrometeor mixing ratios (`clwmr`, `rwmr`, `snmr`, `grle`), plus 5 the ecCodes tables leave as
  `unknown` (likely cloud ice mixing ratio, number concentrations and smoke mass density)
- No geometric vertical velocity (m/s) on hybrid levels. Only omega
- Grid: Lambert conformal, 1799 × 1059, Dx = 3 km, LoV 262.5°, Latin1 = Latin2 = 38.5°
- `resolutionAndComponentFlags = 8`, so u/v are **grid-relative**
- Hybrid level 1 is ~10 m AGL (~967 hPa mean). L20 is ~440 hPa / ~6 km, L30 is ~225 hPa /
  ~10.8 km, L40 is ~86 hPa / ~16.7 km
- About 150 surface and single-level diagnostics (`2t`, `10u`/`10v`, `refc`, `cape`, `orog`, `blh`,
  ...)

[`notebooks/notebook_1_hrrr_visualizer.ipynb`](../notebooks/notebook_1_hrrr_visualizer.ipynb)
prints the full inventory.

## Inspecting the file

```bash
grib_ls -p shortName,name,typeOfLevel,level,units data/hrrr.20221208.t00z.wrfnatf00.grib2
```

This lists the messages without decoding the data arrays. `grib_ls` comes with conda-forge
`eccodes` (see [Environment Setup](Environment-Setup.md)).

## Reading one variable on native levels

HRRR files mix level types and fields. If you open the whole file as one dataset, cfgrib fails with
**"multiple values for unique key"**. Filter to a single group:

```python
import xarray as xr

path = "data/hrrr.20221208.t00z.wrfnatf00.grib2"

ds = xr.open_dataset(
    path,
    engine="cfgrib",
    backend_kwargs={
        "filter_by_keys": {"typeOfLevel": "hybrid", "shortName": "u"},
        "indexpath": "",  # don't write a .idx sidecar
    },
)

print(ds["u"].dims, ds["u"].shape)   # expect ~(50, 1059, 1799): (hybrid, y, x)

patch = ds.isel(hybrid=slice(0, 5), y=slice(400, 528), x=slice(700, 828))
u = patch["u"].values                # numpy [level, y, x]
patch.to_netcdf("hrrr_u_patch.nc")   # optional
```

Change `"u"` to `"v"` for the other horizontal component. `cfgrib.open_datasets(path)` finds all
compatible groups automatically, but it is slow on a 670 MB file.

## Physical caveats for the fluid calculations

- **Hybrid level index ≠ height.** Use the pressure and geopotential-height fields on the same
  hybrid levels to place each level in physical space. The spacing varies with terrain and time.
- **`VVEL` is pressure vertical velocity ω, in Pa/s**, not w in m/s. Its sign is opposite to w
  (negative ω means upward motion). The hydrostatic approximation gives w ≈ −ω / (ρ g). Check the
  inventory for a geometric vertical velocity field before converting.
- **The grid is Lambert conformal, about 3 km.** `x`/`y` are grid indices, and `latitude`/`longitude`
  are 2-D coordinates. `u`/`v` in HRRR GRIB2 are usually **grid-relative**, not earth-relative.
  Check the `resolutionAndComponentFlags` GRIB key before rotating to east/north components.
  Grid-relative components are what you want for finite differences on the grid.

## Provenance

Seeded from an assistant's notes on the dataset (2026-10-20). The code above has been run against the file in the `multiscale` env.
