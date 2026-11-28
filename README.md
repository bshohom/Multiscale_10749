# Multiscale_10749
Project repo for work on 10749 scientific computing project. 

**Current direction (final report):** storm nowcasting on SEVIR, classical optical-flow advection vs.
learned and structured U-Nets. Goals, baselines, hypotheses and how to run: [nowcast/README.md](nowcast/README.md).
The HRRR material below is the original setup.

ML on NOAA HRRR native-level winds: level-prediction targets, CNN/FNO baselines, and heuristic spiral
filters to compare against them. Environment: [wiki/Environment-Setup.md](wiki/Environment-Setup.md)
(`conda activate multiscale`). Data: [wiki/HRRR-Data.md](wiki/HRRR-Data.md).

## Layout

| Path | Contents |
|---|---|
| `data/` | preprocessing library and dataloaders: GRIB reading, regions, level summaries, spectra, derived fields (`wspd`, `vort`, `div`), the GRIB → `.npy` cache, tasks and patch datasets. Raw GRIB files go in `data/raw/`; the cache is written to `data/cache/` (both git-ignored) |
| `model/` | `cnn.py`, `fno.py` (same lift → residual blocks → project skeleton, in `blocks.py`), `heuristics.py` (spiral filter bank front end) |
| `loss/` | `mse`, `l1`, `rel_l2`, `spectral`, combined as a weighted sum |
| `runners/` | `Trainer` (epochs, metrics, W&B, checkpoints) and optimizer/scheduler builders |
| `config/` | YAML runs. `base.yaml` holds every setting; the others inherit from it and override or sweep |
| `main.py` | loads a config, expands its sweep, builds data/model/loss and trains each run |
| `logs/` | `logs/<group>/<run>.log` and W&B files |
| `runs/` | `runs/<group>/<run>/{config.yaml, best.pt, last.pt}` |
| `notebooks/` | exploration; uses the `data/` library |

## Training targets

Each sample is a 128 × 128 px patch (384 km) of a window of consecutive hybrid levels. One level is hidden:

- `interlayer`: the middle level, predicted from the levels around it
- `next_layer`: the top level, predicted from the levels below it
- `masked_layer`: a random level in the window

Every metric is reported next to a naive baseline (mean of the adjacent levels). `skill = 1 - mse / naive_mse`,
so a run is only useful once `val/skill > 0`. With `task.residual: true` (the default), the model predicts a
correction to that baseline.

## Running

```bash
python main.py config/smoke.yaml                      # ~1 min end-to-end check, W&B disabled
python main.py config/ablation_baselines.yaml --dry-run   # list the 12 runs (3 tasks x 4 models)
python main.py config/ablation_baselines.yaml          # CNN/FNO baselines
python main.py config/spiral_frontend.yaml             # same backbones with/without spiral filters
python main.py config/base.yaml --set model.name=fno --set model.modes=16 --set wandb.mode=offline
```

Run `wandb login` once before using `wandb.mode: online`. The first run with new `data` settings decodes
the GRIB file(s) into `data/cache/` (about 10 s and 0.7 GB for u, v on 50 levels over CONUS). Later runs
memory-map that cache.
