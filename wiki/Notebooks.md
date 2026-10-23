# Notebooks

Run them with the `multiscale` env (see [Environment Setup](Environment-Setup.md)). To make the
kernel show up in Jupyter/VS Code:
`python -m ipykernel install --user --name multiscale --display-name "Python (multiscale)"`.

## notebook_1_hrrr_visualizer

[`notebooks/notebook_1_hrrr_visualizer.ipynb`](../notebooks/notebook_1_hrrr_visualizer.ipynb).
Three cells: imports, config + data check, plot. GRIB reading, region windows, the level table and the power spectrum come from the repo's `data/` library (shared with training). Change only the `CONFIG` block in cell 2. Its comments list every valid option, including all fields per level type, checked against the 2022-12-08 file.

| Setting | Meaning |
|---|---|
| `FIELD`, `LEVEL_TYPE` | GRIB shortName and level type. Cell 2 prints every variable on that level type and fails with a list of options if your choice doesn't exist |
| `STEP_TYPE` | `None` normally. Set it only for the two fields that mix time-processing types: `sdwe`/`surface` (`"instant"` or `"accum"`) and `refd`/`isothermal` (`"instant"` or `"max"`) |
| `LEVELS` | hybrid level numbers drawn as maps (1 = ~10 m AGL, 50 = model top) |
| `REGION` | `"conus"`, `"rockies"`, `"great_plains"`, `"northeast"`, `"california"`, or `dict(lat=(lo,hi), lon=(lo,hi))` |
| `SHARED_COLORBAR` | one scale across levels (compare magnitudes) vs per-level scale (see structure). Use `False` for `w`, `tke`, `q` |
| `XSEC_LAT`, `PROFILE_LATLON` | where the cross-section and profile are taken |
| `MAP_STRIDE` | plot thinning only. Statistics and spectra always use every grid point |

Runtime: about 8 s to load a full CONUS 3-D field (u + pres + gh, about 1.1 GB in RAM) and about
3–6 s to plot. The first run downloads Natural Earth coastlines/states (needs internet once).

### What cell 2 prints

- An inventory of all 1133 GRIB messages by level type, read from headers only, with no data decoded
- Field metadata: cycle/valid time, dims, memory, region size in km, projection, min/mean/max/std
- For hybrid fields, a **per-level table** with mean/min/max pressure, mean height ASL and AGL, layer
  thickness and field stats. This is the quickest way to see what "level 20" physically means
  (~440 hPa, ~6 km) and that levels are ~30 m apart near the ground but ~600 m apart in the mid
  troposphere

### How to read the figure (hybrid fields)

1. **Map row:** horizontal slices. Each title gives the level, its mean pressure and height AGL, and
   min/mean/max. The dashed line marks the cross-section and the star marks the profile point.
2. **Cross-section:** the field against real height (from `gh`), with terrain in grey. The thin lines
   are the map levels. They hug the terrain at the bottom and flatten aloft, which shows why
   "level N" ≠ "height N".
3. **Vertical profile:** the profile at the star against the region's median and 10–90% spread at each
   level.
4. **Power spectrum:** radially averaged FFT variance against wavenumber, one curve per map level.
   Reference slopes are k⁻³ (large-scale, quasi-2-D turbulence) and k⁻⁵ᐟ³ (mesoscale). Vertical
   lines mark the grid limit (2Δx = 6 km) and the model's typical effective resolution (~7Δx ≈ 21 km).
   Power falling off faster than either slope at the right-hand end is numerical dissipation, not
   physics.

Single-level fields (for example `2t` on `heightAboveGround`) get a map, a histogram and a spectrum.

### Things worth looking at first (2022-12-08 00Z case)

- `u` at L30 (~225 hPa, ~10.8 km): the jet stream, peaking at 84 m/s over the central US
- `u` spectra: upper levels follow k⁻³ at large scales and drop off below ~20 km. L1 (near surface)
  is flatter and keeps more small-scale variance, because terrain and the boundary layer force it
- `w` with `REGION="rockies"`, `SHARED_COLORBAR=False`: mountain-wave and terrain-forced vertical
  motion. Its spectrum is almost flat, so vertical velocity variance sits at small scales, which is
  the opposite of `u`
- `t` and `q`: the vertical structure (lapse rate, moist boundary layer) in the profile panel
- `tke`: where the model thinks the boundary layer is turbulent
- Surface diagnostics: `2t`/`heightAboveGround`, `refc`/`atmosphere` (composite radar
  reflectivity), `orog`/`surface` (terrain), `blh`/`surface` (boundary-layer height)

## Ideas for later views

- **Wind speed and earth-relative winds:** load `u` and `v` together, rotate grid-relative → earth
  using the Lambert cone angle, and plot speed with quivers
- **Re-gridding to constant height or pressure:** interpolate hybrid levels to fixed z/p using `gh`
  and `pres`, so levels compare like-for-like and FFTs aren't mixing heights over terrain
- **Kinetic energy spectrum:** ½(û² + v̂²) instead of a single component, which is the standard
  multiscale diagnostic
- **Scale decomposition:** band-pass the field (e.g. >200 km, 20–200 km, <20 km) and show each band
  as a map
- **Vertical velocity in m/s:** w ≈ −ω/(ρg) with ρ = p/(R_d·T) from `pres` and `t`
