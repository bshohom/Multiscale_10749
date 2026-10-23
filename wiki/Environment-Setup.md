# Environment setup

Status: **`environment.yaml` added and dry-run solved (2026-10-20); env not built yet.** Driver is now 595.99 (CUDA 13.2), so the cu130/CUDA 13 path in 2a is unblocked. This page records what needs to happen before `requirements.txt` works on
the dev machine.

## 1. What `requirements.txt` assumes vs. what exists

`requirements.txt` says it is the "pip equivalent of environment.yml (the 'multiscale' conda env)".
On this machine:

- There is **no `environment.yml`** in the repo.
- There is **no `multiscale` conda env.** The existing envs are `DMD`, `DMDcu128`, `LPBFDiffusion`,
  `hack_cmu_26` and `hack_cmu_cv`.
- **None of the existing envs has the weather stack** (xarray, cfgrib, eccodes, netCDF4, zarr,
  metpy, cartopy, herbie). Every pinned version in `requirements.txt` is also newer than anything
  installed locally.
- The comments are written for Windows (`py -3.12`, `.venv\Scripts\activate`, the Pillow/pyproj
  warning). This machine runs Linux.

The closest existing env is `hack_cmu_26` (Python 3.12.14, numpy 2.5.3, pandas 3.0.5,
scipy 1.18.1, torch 2.11.0+cu128). It isn't worth cloning: its packages come from a pip/conda mix,
and the GRIB/geo stack would still have to be added on top. **A fresh env is the cleaner route.**

## 2. Blocking problems in `requirements.txt`

### a. PyTorch `+cu130` will not run on this GPU driver

| Index | Latest torch with a cp312 Linux wheel | Latest torchvision |
|---|---|---|
| cu128 | 2.11.0 | 0.26.0 |
| cu129 | 2.13.0 | 0.28.0 |
| cu130 | **2.14.1** (the pinned version) | **0.29.1** |

`torch==2.14.1` is only published for CUDA 13.0. CUDA 13 wheels need NVIDIA driver **≥ 580**. The
installed driver is **570.211.01**, which reports CUDA 12.8. The install would succeed, but
`torch.cuda.is_available()` would return `False`. Options:

1. **Upgrade the driver to ≥ 580** (for example with `sudo ubuntu-drivers install` or the
   `nvidia-driver-580` package) and keep the pins as they are. This is the only way to keep
   torch 2.14.1 from pip.
2. **Downgrade the pins to cu128:** `torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`,
   `--extra-index-url .../cu128`. These match the builds the other envs on this machine already
   run on the RTX 5080.
3. **Use the conda route (section 3).** conda-forge ships `pytorch` 2.14.1. Choose a CUDA 12.x
   build (`cuda-version=12.8`), which runs on driver 570. This still needs to be checked at build
   time.

The RTX 5080 is Blackwell (sm_120), which needs CUDA ≥ 12.8. Do not drop below cu128.

### b. `eccodes==2.50.0` has no Linux wheel on PyPI

On PyPI, `eccodes` 2.50.0 has Windows wheels and an sdist. It lists no dependency that supplies the
ecCodes C library, so a pip install on Linux gives you Python bindings that `findlibs` can't connect
to a `libeccodes.so`. `cfgrib` would then fail at import or in `python -m cfgrib selfcheck`. Fix for
the pip route: add the binary library wheel, which is already published:

```
eccodeslib==2.50.0.33   # check the exact build suffix at build time
```

You can also install the system library (`sudo apt install libeccodes-dev libeccodes-tools`). The
conda route avoids this problem completely.

### c. Housekeeping

- The comment header refers to `environment.yml`, which doesn't exist. Either add the file
  (section 3) or reword the header.
- Linux activation is `source .venv/bin/activate`. `python3.12 -m venv` may need the
  `python3.12-venv` apt package first.
- `py -3.12` is a Windows launcher command.

All the other pins (numpy 2.5.4 through pytest 9.1.1) were checked and exist on PyPI.

## 3. Recommended route: a conda env built from `environment.yaml`

conda-forge has every weather/geo package at the exact pinned versions (checked: xarray 2026.9.0,
cfgrib 0.9.15.1, eccodes 2.50.0, metpy 1.7.1, cartopy 0.26.0, herbie-data 2026.9.2, netcdf4 1.7.4,
zarr 3.4.1) and pytorch 2.14.1. One solver then handles PROJ/GEOS/HDF5/ecCodes, and conda-forge's
`eccodes` also installs the `grib_ls` / `grib_dump` CLI tools. The committed file is [`environment.yaml`](../environment.yaml). It uses the CUDA 13 build (`pytorch 2.14.1 cuda134`), which the solver accepts with the CUDA 13.2 driver. The draft below is the earlier CUDA 12.8 version and is kept for reference:

```yaml
# environment.yml (DRAFT)
name: multiscale
channels:
  - conda-forge
dependencies:
  - python=3.12
  - cuda-version=12.8          # keeps the CUDA runtime compatible with driver 570
  - pytorch=2.14.1=cuda*       # conda-forge GPU build
  - torchvision=0.29.1
  # core
  - numpy=2.5.4
  - scipy=1.18.1
  - pandas=3.0.6
  - pyarrow=25.0.0
  # gridded data / GRIB2
  - xarray=2026.9.0
  - dask=2026.8.0
  - netcdf4=1.7.4
  - h5netcdf=1.8.1
  - zarr=3.4.1
  - cfgrib=0.9.15.1
  - eccodes=2.50.0
  - wgrib2                     # optional NOAA CLI
  # data access
  - fsspec=2026.9.0
  - s3fs=2026.9.0
  - gcsfs=2026.10.1
  - requests=2.34.2
  - herbie-data=2026.9.2
  # met / geo
  - metpy=1.7.1
  - cartopy=0.26.0
  # ML / tooling
  - scikit-learn=1.9.1
  - tensorboard=2.21.0
  - tqdm=4.70.1
  - pyyaml=6.0.3
  - matplotlib=3.11.2
  - jupyterlab=4.6.4
  - ipykernel=7.4.0
  - ipywidgets=8.1.9
  - pytest=9.1.1
```

Things to check when building: whether conda-forge actually has a `pytorch 2.14.1` + `cuda-version
12.8` build and the matching torchvision. If not, relax to `cuda-version=12.9`, which also runs on
driver 570 through CUDA minor-version compatibility. Exact patch versions such as pyarrow, dask and
tensorboard may differ slightly on conda-forge, so loosen any pin the solver rejects.

Build and verify (when ready):

```bash
mamba env create -f environment.yaml
conda activate multiscale
python -m cfgrib selfcheck
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name())"
python -m ipykernel install --user --name multiscale
```

Budget roughly 6–10 GB of disk for the env (mostly CUDA libraries).

## 4. Keeping the two files in sync

Treat `environment.yaml` as the source of truth. Treat `requirements.txt` as the fallback for
machines without conda. After a successful build, regenerate the exact pins from the env with
`conda list -n multiscale` rather than by hand.

## Checklist

- [x] Decide on the GPU/torch path (driver upgraded to 595.99 / CUDA 13.2; conda CUDA 13): driver ≥ 580 + cu130, **or** cu128 pins, **or** conda CUDA 12.x
- [x] Add `environment.yaml` (dry-run solve: 481 packages, ~3 GB download)
- [ ] Fix `requirements.txt`: torch index/pins, add `eccodeslib`, Linux instructions
- [ ] Build env, run `cfgrib selfcheck` + torch CUDA check
- [ ] Register Jupyter kernel
- [x] `.gitignore` for `*.grib2` / `*.idx` / `*.nc` (the 670 MB data file must not be committed)
