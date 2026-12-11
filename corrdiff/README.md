# CorrDiff-Mini replication

A from-scratch replication of CorrDiff (Mardani et al. 2024, *Residual corrective diffusion modeling
for km-scale atmospheric downscaling*, Communications Earth & Environment) at the scale NVIDIA released for
teaching: **CorrDiff-Mini on HRRR-Mini**. It trains both stages with NVIDIA's reference code and
scores them on a held-out year, as the paper does for Taiwan.

**What this replicates and what it does not.** The method and code are the paper's: a regression
UNet predicts the mean, then an EDM diffusion model is trained on the residual and sampled to form
an ensemble. The data and model size are not. The paper downscales ERA5 (25 km) to WRF (2 km) over
Taiwan, on 448 × 448 images and with a normal-size network trained on many GPUs. HRRR-Mini
downscales 8 × 8 ERA5 patches to 64 × 64 HRRR patches (3 km, random CONUS locations) with a smaller
network (64 channels, multipliers [1, 2, 2]). Our numbers can be compared with each other
(CorrDiff vs. UNet), not with the paper's tables. The full Taiwan dataset is 468 GB zipped and
would not fit on this machine.

## Setup (done once)

| Item | Where / what |
|---|---|
| Code | NVIDIA PhysicsNeMo, cloned to `~/src/physicsnemo`, commit `a881d50` (2026-12-09); example `examples/weather/corrdiff`. Nothing in it is modified |
| Env | conda env `corrdiff`: Python 3.12, torch 2.15 (CUDA 13.2), PhysicsNeMo installed editable from the clone, plus the example's `requirements.txt`. Kept apart from `multiscale` so the nowcast runs are unaffected |
| Data | `corrdiff/data/hrrr_mini/` (NGC resource `nvidia/modulus/modulus_datasets-hrrr_mini:1`, CC BY-NC-ND 4.0). 100,000 samples, Aug 2018 – Dec 2021; 26 ERA5 inputs + elevation and land-sea mask; outputs 10 m u, v (2 m T and precipitation are in the file but not used by the reference config) |
| Split | `split_hrrr_mini.py` → `corrdiff/data/hrrr_mini_split/`: `train.nc` 2018–2020 (70,647 samples), `test.nc` 2021 (29,353). It also writes `conf/config_generate_hrrr_mini_test2021.yaml`: 205 test hours spread evenly over 2021, 64 ensemble members (the Taiwan generation setting) |

To rebuild the env:

```bash
conda create -n corrdiff python=3.12 && conda activate corrdiff
pip install torch && pip install -e ~/src/physicsnemo
pip install -r ~/src/physicsnemo/examples/weather/corrdiff/requirements.txt
```

## Running

```bash
bash corrdiff/run.sh mini_ref                      # split, regression, diffusion, generate, score
bash corrdiff/run.sh mini_ref diffusion generate   # any subset of stages, in order
```

Outputs go to `corrdiff/runs/<run>/`: `regression/`, `diffusion/` (checkpoints, Hydra config),
`eval/` (`all.nc` = CorrDiff samples, `regression.nc` = UNet alone, `scores_*.nc`, `summary.txt`),
one log per stage and `run.txt` (what ran, when, on which commit). A training stage that is
interrupted resumes from its newest checkpoint when rerun.

## Differences from NVIDIA's HRRR-Mini recipe

| | NVIDIA | Here | Why |
|---|---|---|---|
| Training data | all of `hrrr_mini_train.nc` | 2018–2020 | keep 2021 unseen for scoring, as the paper holds out 2021 |
| Evaluation | 1 time, 2 members, inside the training data | 205 times in 2021, 64 members; CorrDiff and the regression UNet alone | a test set, and the paper's CorrDiff vs. UNet comparison |
| Batch per step | 256 | 64 × 4 accumulation rounds = 256 | 256 per step needs more than 16 GB |
| Checkpoints | every 5k samples, all kept (~250 GB) | every 250k samples, newest 3 kept | disk |
| Generation batch | 1 member at a time | 64 members at a time | speed only: same seeds, same samples |

Everything else is NVIDIA's config: 2M training samples for regression and 8M for diffusion,
lr 2e-4, bf16 autocast, stochastic sampler with 18 steps.

## Cost on this machine (RTX 5080, 16 GB)

Measured in the smoke tests: regression ≈ 435 samples/s (8.8 GB peak), diffusion ≈ 307 samples/s
(8.9 GB peak). Full budgets: regression ≈ 1.3 h, diffusion ≈ 7.2 h. Generation of both passes
(205 times × 64 members) ≈ 12 min, scoring ≈ 3 min; each pass writes a ~0.5 GB `.nc`.

The generation config batches all 64 members at once (`seed_batch_size: 64`; NVIDIA's is 1). Member
*i* still uses seed *i*, so the samples are the same, but batches of 1 take ~18 s per time on
64 × 64 images: over an hour per pass.

## Stochastic-interpolant variant (`si/`)

The same pipeline with CorrDiff's generative stage (EDM diffusion on the residual) replaced
by a **stochastic interpolant from the regression mean to the HRRR field**. This follows Chen et al.
(2024), *Probabilistic forecasting with stochastic interpolants and Föllmer processes* (ICML,
arXiv:2403.13724), which builds the same interpolant from a point mass. Albergo et al. (2023),
*Stochastic interpolants with data-dependent couplings* (arXiv:2310.03725), use this framework for
super-resolution.

With x₀ = μ(c), the regression UNet's prediction from the coarse input c, and x₁ the HRRR field:

    I_t = (1 − t) x₀ + t² x₁ + ε(1 − t) W_t                (Chen et al.'s coefficients, ε = 1)
    loss:  ‖ b̂(I_t, t | μ, c) − (−x₀ + 2t x₁ − ε W_t) ‖²,   W_t = √t z,  t ~ U(0, 1)
    sample: dX = b̂ dt + ε(1 − t) dW,  X₀ = μ(c),  Euler–Maruyama to t = 1

Their Thm 3.1 shows X₁ has the law of x₁ given c. CorrDiff adds a diffusion-generated residual to μ.
SI starts *at* μ and transports it to an ensemble, so no noise-to-data map is learned.
`si/test_interpolant.py` checks the coefficients and the sampler on a Gaussian problem with a
closed-form drift (it recovers the target mean and std to < 0.005 for ε = 0.5, 1, 2).

**Held equal to CorrDiff:** the regression checkpoint (SI uses the final one from the same run),
data and sample order (the example's loader and sampler, seed 0), conditioning (μ + 28 channels),
backbone (CorrDiff-Mini's SongUNetPosEmbd, 10.86 M params), optimiser and lr, bf16, effective batch
256, 8M training samples, evaluation times, members, seeds per member, output format and scorer.

**Different:** the loss and sampler above, and one extra input channel holding t (+576 weights).
CorrDiff's Mini config gives its network no noise-level embedding (`embedding_type: zero`); EDM's
input scaling tells it σ. The SI drift needs t, so it gets it as a constant channel
(`--time-embedding positional` gives a learned embedding instead).

**Evaluated twice:** 35 Euler–Maruyama steps, the same number of network evaluations as CorrDiff's
sampler (18 Heun steps), and 200 steps, Chen et al.'s Navier–Stokes setting.

**Not tuned:** ε = 1 is the paper's value; nothing was tuned on 2021. Tuning ε, or the
sampling-time diffusion coefficient their Thm 3.2 allows, would need a validation split carved out
of 2018–2020.

```bash
bash corrdiff/run.sh mini_ref si_train si_generate score   # after the regression stage
```

Outputs: `runs/<run>/si/` (checkpoints, `args.json`), `eval/si_35.nc`, `eval/si_200.nc`, and their
rows in `eval/summary.txt`. `si/queue_after.sh PID RUN` waits for a running `run.sh` and then
runs these stages, but only if that run finished cleanly.

## Caveats

- `stats.json` (normalisation) was computed by NVIDIA on the whole file, 2021 included. Only means
  and standard deviations leak, and NVIDIA's own recipe has the same property.
- Generation takes the first sample at each requested time, so each test time is a single 64 × 64
  patch at one location.
- The paper also compares against interpolated ERA5; that baseline is not included here.
- NVIDIA describes CorrDiff-Mini as for learning only; its forecasts are not meant for use.
