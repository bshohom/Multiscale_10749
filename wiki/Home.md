# Multiscale_10749 wiki

Project wiki for the 10749 scientific computing project (multiscale analysis of NOAA HRRR fields).

These pages live in `wiki/` in the main repo. To move them into the GitHub wiki later, clone
`https://github.com/<owner>/Multiscale_10749.wiki.git` and copy the files across. GitHub uses the
file names as page titles.

## Pages

- [Environment Setup](Environment-Setup.md): what's installed on the dev machine, what's wrong with
  `requirements.txt`, and the two ways to build an environment
- [Notebooks](Notebooks.md): how to run and read the notebooks, what to look at first
- [HRRR Data](HRRR-Data.md): reading the HRRR native-level GRIB2 file with xarray + cfgrib, and
  physical caveats

## Dev machine (as of 2026-10-20)

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5080 (Blackwell, sm_120), 16 GB |
| Driver | 570.211.01, which supports CUDA ≤ 12.8 |
| Conda | miniconda3 25.9.1 (+ mamba), channels: conda-forge, defaults |
| System Python | `/usr/bin/python3.12` is available |
| Free disk | ~93 GB on `/` (90% used) |
