# Storm nowcasting on SEVIR: classical advection vs. learned and structured U-Nets

**Central question.** Short-range storm forecasts (0–60 min) are classically made by *advecting* the
latest radar image along an estimated motion field, which amounts to solving a transport equation under
the assumption that storms move but do not grow, decay or rotate. **Where, in lead time, intensity and
spatial scale, does a learned forecaster beat this numerical baseline, and does building scale
structure into the network's filters (smooth Hermite-Gaussian bases, scale equivariance) change that
picture?**

This replaces the midterm's question (do log-spiral features improve severe-weather classification of
single infrared images?). The reasons, and what happens to the earlier work, are in
[Why this direction](#why-this-direction).

## Contents

1. [Why this direction](#why-this-direction)
2. [Task and data](#task-and-data)
3. [Evaluation](#evaluation)
4. [Methods to be compared](#methods-to-be-compared)
5. [Papers the baselines and setup come from](#papers-the-baselines-and-setup-come-from)
6. [Hypotheses and predicted results](#hypotheses-and-predicted-results)
7. [Experiment plan, compute and timeline](#experiment-plan-compute-and-timeline)
8. [Status and how to run](#status-and-how-to-run)
9. [Caveats](#caveats)
10. [References](#references)

---

## Why this direction

**It fits the course brief.** The assignment asks for a project where scientific computing and ML are
both central and, for methodology projects, that "establish appropriate baselines … compare against
classical numerical methods where relevant, as well as ML approaches." Here the classical method is a
genuine numerical scheme: optical-flow motion estimation plus semi-Lagrangian advection, which
discretely solves ∂ψ/∂t + **u**·∇ψ = 0 with a frozen velocity field (Germann & Zawadzki 2002;
Pulkkinen et al. 2019). Forecasting is one of the course topics named in the brief. The midterm task
(image classification with hand-built features) had neither element.

**It is an established task with published baselines.** SEVIR's own paper defines VIL nowcasting with
persistence, optical-flow and U-Net baselines (Veillette et al. 2020), and Earthformer (Gao et al.
2022) fixed the split and metrics that later work reports. We can place our numbers next to theirs
rather than only next to baselines we invented.

**The hypotheses have a physical basis.** The advection baseline's assumptions are known to be wrong in
specific, measurable ways: storms grow and decay, and small scales lose predictability fastest
(Germann & Zawadzki 2002). This gives concrete predictions about *where* a learned model should help
and *how* MSE-trained models fail (blurring at small scales; Ravuri et al. 2021, Ayzel et al. 2020),
which we can test by stratifying the test set and looking at power spectra.

**It reuses what we built and learned.**

- *Data:* the SEVIR access code, now fetching full 4-hour radar sequences with one byte-range request
  per event.
- *Evaluation discipline:* development/test separation by date, a single scoring of the test set, and
  date-block bootstrap intervals, which is the strongest part of the midterm and carries over.
- *Structured filters:* on the exploratory branch (`explore/scale-steerable`), a CNN whose filters are
  built from a Hermite-Gaussian basis beat a parameter-matched plain CNN on SEVIR infrared
  classification (+0.035 AUC, 95% CI [+0.017, +0.054]), while adding a scale axis gave almost nothing
  more. That result motivates hypotheses H3 and H4 below.
- *The log-spiral study* becomes an informative unsuccessful approach in the final report: the
  hand-built spiral kernel was exactly zero at the centre of any axisymmetric vortex, and the learnable
  spiral bank added no reliable skill over six brightness-temperature statistics.

**What it does not fix by itself.** The radiosonde motivation from the midterm does not carry over;
nowcasting does not recover vertical profiles. The final report should motivate this work by
short-range warning (the 0–60 min window in which advection-based nowcasts are used operationally),
not by the 2025 sounding cuts.

## Task and data

| | |
|---|---|
| Input | 13 VIL frames, 5 min apart (65 min of radar), 384 × 384 px at 1 km |
| Output | the next 12 frames (5–60 min lead time) |
| Data | SEVIR NEXRAD vertically integrated liquid, stored as uint8 "pixel values" 0–255 (Veillette et al. 2020) |
| Samples | every SEVIR event has 49 frames; windows of 25 start at frames 0, 12 and 24, so 3 windows per event (as in Earthformer) |
| Splits | Earthformer's dates (`train_val_split_date: [2019, 1, 1]`, `train_test_split_date: [2019, 6, 1]` in its released SEVIR config): train before 2019-01-01, validation 2019-01-01 to 2019-06-01, test from 2019-06-01 (the archive ends 2019-11-30). SEVIR's own paper uses the same test boundary, with everything before 2019-06-01 for training |
| Subset | fixed random subset (seed 0): 2,500 train, 400 validation, 1,000 test events, so 7,500 / 1,200 / 3,000 windows; events with missing pixels are excluded. Earthformer uses all of them: 35,718 / 9,060 / 12,159 sequences (its Table 1) |

The full VIL archive is 147 GB uncompressed, more than the system drive had free, hence the subset.
On the dev machine the SEVIR cache lives on the data drive, `/data/Multiscale_10749/sevir` (2 TB
free), and `data/raw/sevir` is a symlink to it; the full archive would now fit there if needed. Subsets are nested: the first *n* training events of the 2,500 are exactly the
`--train-events n` subset, which makes data-efficiency curves clean. About 20% of events are SEVIR
storm events and 80% are SEVIR's random events; we keep that mixture, as the published setup does.

## Evaluation

**Categorical scores** at the six SEVIR VIL thresholds (16, 74, 133, 160, 181, 219 in pixel units, from
light precipitation to intense convection), counted over all pixels and frames of the test set:

- **CSI** = hits / (hits + misses + false alarms), the main score in the SEVIR literature; **CSI-M** is
  its mean over thresholds.
- **POD**, **SUCR** (1 − false-alarm ratio) and **BIAS** (forecast area / observed area). BIAS separates
  "wrong place" from "too little": an MSE-trained model is expected to under-forecast high thresholds
  (BIAS < 1).
- **Pooled CSI** (max-pool 4 and 16 px before thresholding) forgives small displacement errors, so a
  forecast that has the storm 3 km off is not scored as a total miss.

**Continuous scores:** MSE and MAE on VIL / 255.

**Spectra:** radially averaged power spectral density of forecast and truth at each lead time. The
ratio forecast / truth shows at which wavelengths and lead times a method loses (or invents) structure.
This is the main tool for H2 and connects the project to scale-dependent predictability.

**Stratification** (for H4 and H5): test windows grouped by how much the area above a threshold changes
between the last input frame and the 60-min target (growth, steady, decay), and by intensity.

**Statistics:** every comparison is reported as a paired difference with a 95% date-block bootstrap
interval (windows on the same date are resampled together, as in the midterm). Model selection
(epochs, variants) uses the validation split only; the test split is scored once per final model.
Learned models are trained from several seeds where the budget allows.

## Methods to be compared

| Method | What it is | Source | Status |
|---|---|---|---|
| **Persistence** | the last frame, unchanged (Eulerian persistence) | standard; Veillette et al. 2020 | implemented, tested |
| **Optical flow** | pyramidal Lucas–Kanade motion from the last 4 frames, then backward semi-Lagrangian advection of the last frame (Lagrangian persistence). SEVIR's paper used the rainymotion package with a dense flow from the last 2 frames and the same semi-Lagrangian advection; we use pySTEPS, the more widely used library | Lucas & Kanade 1981, Bouguet 2001; Germann & Zawadzki 2002; pySTEPS (Pulkkinen et al. 2019) | implemented, tested |
| **U-Net (plain)** | 4-level U-Net, 3 × 3 convolutions, MSE loss, 2.0 M parameters | Ronneberger et al. 2015; the SEVIR U-Net baseline of Veillette et al. 2020 | implemented, smoke-tested |
| **U-Net (Hermite)** | identical, but every filter is a learned combination of 10 Hermite-Gaussian basis functions (9 × 9 support), 2.2 M parameters | structured receptive fields, Jacobsen et al. 2016 | implemented, smoke-tested |
| **U-Net (scale-equivariant)** | identical, but the basis is applied at 3 scales (1, 1.4, 2) with shared coefficients; features carry a scale axis, max-pooled before the output | Sosnovik et al. 2020 | implemented, smoke-tested; ~6–9× the training cost |
| **U-Net (log-spiral front end)** | the plain U-Net, plus 18 extra input channels: \|response\| of a learnable log-spiral wavelet bank (ψ = w(r) r⁻² e^{i(mθ + k ln r)}, m = 0–4 arms, both handednesses, 66 km support) to the latest frame. The midterm's spiral features, now tested on a task with a measurable target | midterm; log-spiral wavelets in [`Kernel/log_spiral_bank.py`](../Kernel/log_spiral_bank.py) | implemented, tested; same cost as plain |
| **FNO** | Fourier neural operator: 1 × 1 lift, 4 residual blocks of (spectral convolution on the lowest 12 × 12 modes + 1 × 1 convolution), 1 × 1 projection; width 32, 2.4 M real parameters, same 2 km grid | Li et al. 2021 | implemented, tested; same cost as plain |
| *E1. Hybrid: advection + learned correction* | U-Net that takes the optical-flow forecast as an extra input and predicts a correction to it | the "learned correction to a numerical solver" pattern, e.g. Kochkov et al. 2021 | planned (extension) |
| *E2. Rotation-equivariant U-Net* | steerable filters equivariant to rotation | Weiler & Cesa 2019 (`escnn` library) | optional |

The U-Nets share depth, widths, normalisation, pooling, skips, head, loss, optimiser and schedule,
so differences between them isolate the filter family (or, for the spiral variant, the extra input).
All learned models, the FNO included, work on a 2 km grid (input average-pooled by 2) and their output
is upsampled back to 1 km; every method is scored at 1 km. One plain U-Net run at full 1 km input
resolution (`down=1`) tests whether that pooling costs skill.

The FNO is the learned model closest to a numerical method: each block is a global spectral
operator, as in a pseudo-spectral PDE solver, truncated to wavelengths ≥ 32 km (384 km / 12) with
the 1 × 1 path carrying finer detail. It asks whether a global, smooth operator suits advection-
dominated fields better than the U-Net's local filters, and its spectra show whether the truncation
shows up as lost small-scale power.

**What is deliberately out of scope:** generative models (GANs, diffusion: DGMR, PreDiff) and large
space-time transformers (Earthformer). They are the state of the art and are cited as such, but
training them on this data and hardware in two weeks is not realistic, and the question here is about
the classical/learned boundary and filter structure, not the best leaderboard number.

## Papers the baselines and setup come from

What each paper establishes was checked against the paper itself (see [References](#references) for
how). Quotes are from the papers.

| Paper | What we take from it |
|---|---|
| Veillette, Samsi & Mattioli 2020 (SEVIR, NeurIPS) | the dataset and the nowcasting task: 13 VIL frames at 5-min spacing → next 12, three sequences per event, test from 2019-06-01; thresholds 16, 74, 133, 160, 181, 219, which are the six VIP intensity levels; CSI, POD, SUCR, BIAS aggregated over the test set. Baselines: persistence, optical flow (rainymotion, semi-Lagrangian advection) and a U-Net trained with MSE, style + content, MSE + style + content, and cGAN + MAE losses. Findings we build on: the MSE U-Net "washes out detail and much of the higher intensity weather for longer leads"; all U-Nets beat both baselines on MSE; the MSE U-Nets "provide higher CSI … compared to persistence, but fail [to] outperform optical flow"; the U-Nets are conservative (higher SUCR, lower POD) while optical flow is the opposite |
| Gao et al. 2022 (Earthformer, NeurIPS) | the split dates and 13 → 12 setup (released config), CSI-M as the mean CSI over all six thresholds (its Appendix E), and the published SEVIR results table (its Table 6, reproduced below). The table has no optical-flow row |
| Gao et al. 2023 (PreDiff, NeurIPS) | CSI reported at 4 × 4 and 16 × 16 pooling, to credit forecasts that are close but displaced; diffusion models as the generative alternative that reduces blurring. PreDiff ran on a downsampled SEVIR, so its numbers are not on our scale |
| Pulkkinen et al. 2019 (pySTEPS, GMD 12) | the Lucas–Kanade optical flow and semi-Lagrangian extrapolation we run |
| Germann & Zawadzki 2002 (MWR 130) | the methodology our analysis mirrors: estimate motion, advect with a semi-Lagrangian scheme under stationary motion, compare Eulerian and Lagrangian persistence with observations, and repeat on scale-decomposed images to measure how the lifetime of precipitation patterns (predictability) depends on scale (basis for H2, H5) |
| Ayzel, Scheffer & Heistermann 2020 (RainNet, GMD 13) | a U-Net nowcaster (German radar) that beat optical flow (rainymotion) on MAE and on CSI at 0.125, 1 and 5 mm/h up to 60 min, while optical flow was "superior in predicting the exceedance of higher intensity thresholds (here 10 and 15 mm h−1)"; the authors attribute this to "a high level of spatial smoothing introduced by the model" (basis for H1) |
| Ravuri et al. 2021 (DGMR, Nature 597) | radially averaged power spectra as a nowcast diagnostic; UNet forecasts have "medium- and small-scale precipitation variability that decreases with increasing lead time", with an effective resolution of 32 km at T+90 min (its Fig. 2b) (basis for H2) |
| Shi et al. 2015 (ConvLSTM, NIPS 28) | the first deep-learning nowcaster, which beat the Hong Kong Observatory's operational optical-flow method (ROVER); context |
| Ronneberger, Fischer & Brox 2015 (U-Net, MICCAI) | the architecture |
| Jacobsen et al. 2016 (CVPR) | filters as learned combinations of a fixed Gaussian-derivative basis improve CNNs considerably on small and medium datasets (basis for H3) |
| Sosnovik, Szmaja & Smeulders 2020 (ICLR) | scale-equivariant steerable convolutions (basis for H4) |
| Weiler & Cesa 2019 (NeurIPS) | rotation- and reflection-equivariant steerable CNNs (optional E2) |
| Kochkov et al. 2021 (PNAS 118) | learning corrections inside a numerical solver, matching solvers at 8–10× finer resolution in 2D turbulence (precedent for E1) |

**Published reference numbers** (Earthformer, Table 6; full SEVIR test set, 384 × 384; MSE on
VIL / 255):

| Model | CSI-M | CSI-219 | CSI-181 | CSI-160 | CSI-133 | CSI-74 | CSI-16 | MSE (10⁻³) |
|---|---|---|---|---|---|---|---|---|
| Persistence | 0.2613 | 0.0526 | 0.0969 | 0.1278 | 0.2155 | 0.4705 | 0.6047 | 11.5338 |
| UNet (Veillette et al. 2020) | 0.3593 | 0.0577 | 0.1580 | 0.2157 | 0.3274 | 0.6531 | 0.7441 | 4.1119 |
| ConvLSTM | 0.4185 | 0.1288 | 0.2482 | 0.2928 | 0.4052 | 0.6793 | 0.7569 | 3.7532 |
| Earthformer | 0.4419 | 0.1791 | 0.2848 | 0.3232 | 0.4271 | 0.6860 | 0.7513 | 3.6957 |

Note how little the published UNet gains over persistence at the highest threshold (CSI-219 0.0577
vs 0.0526), consistent with H1.

**On comparing with these numbers.** Final numbers are scored on the full test split
(`python -m nowcast.evaluate <method> --full`, results labelled `test-full`): 4,072 events, 12,216
windows against Earthformer's 12,159. The split sizes after our missing-pixel filter (35,916 /
9,147 / 12,216 windows) are within 0.6% of Earthformer's Table 1 (35,718 / 9,060 / 12,159), so the
filter very likely matches theirs; unfiltered counts would be 15% larger. Persistence needs no
training, so its full-test score against the 0.2613 / 11.53 above checks that our evaluation
reproduces theirs. Optical flow has no published number on this split; our run provides it. The
1,000-event test subset (`test`) remains for quick checks. Our U-Nets (2M parameters, 2 km grid)
are not the published 16.6M-parameter UNet, so model rows are comparisons on the same test set, not
reproductions.

## Hypotheses and predicted results

Each hypothesis states a prediction made *before* the runs, why we expect it, and what would refute it.

**H1. Learned beats advection on MSE, but not on intense cells.**
*Prediction:* the plain U-Net beats optical flow on MSE at every lead time. On CSI it beats optical
flow only at the lowest threshold (16), and only beyond about 20 min; from 133 upward optical flow
wins at every lead time. The U-Net is conservative: SUCR above POD and BIAS below 1, falling with
threshold and lead time. Optical flow is the reverse.
*Why:* an MSE-trained model predicts the conditional mean, which spreads intensity and cuts peaks,
while advection carries peak values along unchanged. The literature splits on the low thresholds,
which is why the prediction is narrow there: RainNet beat optical flow at low intensities on German
radar (Ayzel et al. 2020), but on SEVIR itself the MSE U-Net beat optical flow on MSE and not on CSI
at 74 or 133, with exactly this SUCR/POD pattern (Veillette et al. 2020).
*Test:* CSI, POD, SUCR, BIAS and MSE by threshold and lead time; paired bootstrap against optical flow.
*Refuted if:* the U-Net wins at 133 and above, loses on MSE, or is not conservative.

**H2. Learned forecasts discard small scales in order of their predictability.**
*Prediction:* the U-Net's forecast/truth power ratio drops below 1 at small wavelengths, and the
wavelength at which it drops grows with lead time, reaching roughly 20–30 km by 60 min. DGMR's
spectra put a UNet's effective resolution at 32 km by 90 min on UK radar (Ravuri et al. 2021).
Optical flow's ratio stays near 1, with mild loss at the smallest scales from the interpolation in the
semi-Lagrangian step.
*Why:* Germann & Zawadzki (2002) measured, on scale-decomposed radar, that the lifetime of
precipitation patterns grows with scale; for unpredictable scales the MSE-optimal forecast is their
mean, i.e. smooth. Blurring is then the *correct* MSE answer, and its scale tells us where
predictability is lost.
*Test:* spectra by lead time; compare the cut-off scale with the scale at which optical flow's own
skill (correlation with truth, per wavelength band) falls to zero.
*Refuted if:* no lead-time dependence of the cut-off, or the cut-off is unrelated to where advection loses skill.

**H3. Structured (Hermite) filters make the U-Net more data-efficient.**
*Prediction:* at the full 2,500 training events the Hermite U-Net matches the plain U-Net (|ΔCSI-M| <
0.01); at 250 and 500 events it is clearly better, with the gap shrinking as data grows.
*Why:* a smooth, band-limited filter basis is a strong prior that matters most when data are scarce
(Jacobsen et al. 2016), and this is what we found for classification on the exploratory branch.
*Test:* CSI-M and MSE against number of training events (250, 500, 1,000, 2,500), several seeds,
paired bootstrap at each size.
*Refuted if:* no gain at small data, or a gain that does not shrink with more data.
*Evidence so far (against the regularisation argument):* trained 60 epochs on the 2,500-event subset,
the Hermite U-Net overfits *earlier* than the plain one (best validation MSE at epoch 11–14 vs.
23–26, 3 seeds each) and its training loss falls faster. The smooth basis does not act as a
regulariser here.

**H4. Scale equivariance helps little on average; any gain is in growing and decaying storms.**
*Prediction:* the scale-equivariant U-Net is within noise of the Hermite U-Net overall. If it helps,
the gain is concentrated in windows where storm area changes most between the last input and the 60-min
target, since a growing storm is a change of scale over time.
*Why:* on classification the scale axis added +0.004 AUC, inside seed noise. Radar pixels have a fixed
physical size, so absolute scale is informative and full scale invariance may even discard useful
information.
*Test:* overall paired comparison, then the same comparison within growth/steady/decay strata. Cost is
reported at equal accuracy, as the brief asks for efficiency claims.
*Refuted if:* a clear overall gain, or a gain concentrated in steady storms.

**H5. Advection fails on growth and decay, and that is where learning helps.**
*Prediction:* optical-flow error is several times larger in growth and decay windows than in steady
ones, and the learned models' advantage over it is largest there. The hybrid E1 beats both components,
most clearly at high thresholds, because it keeps advection's sharp, correctly placed cells while
learning intensity change.
*Why:* Lagrangian persistence assumes intensity is conserved along trajectories; growth and decay
violate exactly that assumption (Germann & Zawadzki 2002).
*Test:* errors by stratum; E1 against both components with paired bootstrap.
*Refuted if:* optical-flow error is similar across strata (then motion errors, not growth/decay,
dominate), or the learned advantage is uniform.

**Fallback.** If training underperforms (e.g. the U-Nets do not beat optical flow at all), the project
is still complete as a scientific comparison: H2 and H5 are answered by the baselines and the spectra
alone, and a documented failure of MSE-trained models against a numerical scheme on this data is a
legitimate result under the brief ("careful negative results … can receive full credit").

## Experiment plan, compute and timeline

Training cost measured on the RTX 5080 (bf16): plain and Hermite U-Nets about 6–9 ms per training
sample (~1–2 min per epoch on 7,500 windows once the data are in the page cache), scale-equivariant
about 50 ms (~6–7 min per epoch). Optical flow is CPU-bound, about 1–2 s per window per core (~5 min for
the 3,000 test windows on 22 processes).

| # | Run | Answers | Approx. cost |
|---|---|---|---|
| 1 | persistence, optical flow on test | baselines; subset sanity check against published values | 10 min |
| 2 | plain and Hermite U-Net, 2,500 events, 20 epochs, 3 seeds | H1, H2, H3 (full data) | ~4 h |
| 3 | plain and Hermite at 250 / 500 / 1,000 events, 3 seeds | H3 | ~3 h |
| 4 | scale-equivariant U-Net, 2,500 events, 1–2 seeds | H4 | ~2.5 h per seed |
| 5 | stratified and spectral analysis of 1–4 | H2, H4, H5 | analysis only |
| 6 | E1 hybrid (precompute optical flow for train/val windows first) | H5 | ~1.5 h |
| 7 | **full training set** (11,972 events, as Earthformer): plain, Hermite, log-spiral, FNO × 3 seeds, 30 epochs; plain at 1 km input × 1 seed; all scored on the full test set (`run_full.sh`) | headline comparison with published numbers; H1–H3 | ~1 h per run (~4 h for 1 km), ~16 h total |

Timeline (fill in the presentation date):

| When | What |
|---|---|
| Nov 25–27 | data download; runs 1–2 |
| Nov 28–30 | runs 3–4; first stratified and spectral analysis |
| **Presentation (last week of class, date TBD)** | baselines, plain vs. Hermite, spectra, H1–H3 |
| Dec 1–6 | run 6 (E1), seeds, error analysis, figures |
| Dec 7–11 | final report (8 pages, NeurIPS format); reproducibility check from a clean clone |

**Proposed division of work** (for the team to agree; the brief requires equitable, documented
contributions): one person owns the classical side and evaluation (baselines, metrics, spectral and
stratified analysis: H1, H2, H5); the other owns the learned side (U-Net families, data-efficiency
runs, E1: H3, H4). Both write the report. As the midterm's work division was uneven, the final report
should show each person owning a complete strand.

## Status and how to run

Everything below is implemented and was smoke-tested end to end (training, checkpointing, scoring,
paired bootstrap, figures) on a handful of events. No full-scale results exist yet.

| File | Contents |
|---|---|
| [`data.py`](data.py) | event selection, splits, parallel byte-range download, window dataset |
| [`metrics.py`](metrics.py) | CSI/POD/SUCR/BIAS at thresholds and pools, MSE/MAE, spectra, per-window counts, paired date-block bootstrap |
| [`baselines.py`](baselines.py) | persistence; optical flow (pySTEPS Lucas–Kanade + semi-Lagrangian) |
| [`models.py`](models.py) | U-Net with `plain` / `hermite` / `ses` convolutions (filters from [`model/scale_steerable.py`](../model/scale_steerable.py)), `spiral` front end, `fno` |
| [`analyze.py`](analyze.py) | multi-seed family comparison on the full test set with paired date-block intervals |
| [`train.py`](train.py) | training with validation-based checkpointing, then a single test evaluation |
| [`evaluate.py`](evaluate.py) | scores any method on a split; `--compare` prints the table, bootstrap and figures |

```bash
conda activate multiscale                 # pysteps and h5py added to environment.yaml
python -m nowcast.data                    # ~28 GB into data/raw/sevir/vil_full/ (git-ignored)

python -m nowcast.evaluate persistence    # run 1
python -m nowcast.evaluate optflow
bash nowcast/run_main.sh                  # run 2: plain + Hermite, seeds 0-2 (log: runs/nowcast/run_main.log)
bash nowcast/run_full.sh                  # run 7: full training set, 4 families x 3 seeds + 1 km plain
python -m nowcast.analyze --suffix _full --extra unet-plain_d1   # seed means, paired date-block intervals
python -m nowcast.train --family plain    # or one run at a time (--seed N for other seeds)
python -m nowcast.train --family plain --train-events 500 --tag _n500    # run 3
python -m nowcast.train --family ses --batch 4                           # run 4
python -m nowcast.evaluate --compare      # table, bootstrap vs optical flow, figures
```

Outputs: `runs/nowcast/<run>/{best.pt, log.txt}` (checkpoints git-ignored), and
`nowcast/outputs/<method>_<split>.{json,npz}` plus `nowcast/outputs/figures/`.

Not yet implemented: growth/decay stratification (H4, H5), per-band optical-flow skill (H2), the E1
hybrid, and a figure of example forecasts.

### First results: baselines on the test subset (3,000 windows, 2026-11-25)

| Method | CSI-M | CSI-219 | CSI-181 | CSI-160 | CSI-133 | CSI-74 | CSI-16 | BIAS-74 | MSE (10⁻³) |
|---|---|---|---|---|---|---|---|---|---|
| Persistence (ours) | 0.2696 | 0.0546 | 0.0998 | 0.1307 | 0.2228 | 0.4916 | 0.6184 | 0.99 | 11.93 |
| Persistence (Earthformer, full test set) | 0.2613 | 0.0526 | 0.0969 | 0.1278 | 0.2155 | 0.4705 | 0.6047 | | 11.53 |
| Optical flow (ours, pySTEPS) | 0.3521 | 0.1110 | 0.1793 | 0.2144 | 0.3128 | 0.6043 | 0.6908 | 0.90 | 7.67 |

CSI here follows Earthformer's definition (counts summed over samples, lead times and pixels, then one
CSI per threshold). An earlier version of this table averaged the 12 per-lead CSIs instead, which gave
persistence 0.2776 and optical flow 0.3630; the definitions are not interchangeable.

- **The subset is representative.** Persistence on our subset is within 3% of the published MSE and
  0.002–0.02 above the published CSI at every threshold. The full-test rescoring should close the gap.
- **Optical flow is a strong baseline.** Without any training it nearly matches the published U-Net's
  CSI-M (0.3593) and doubles its CSI-219 (0.0577), while the U-Net's MSE (4.11) is far lower. This is
  the pattern H1 predicts, already visible in published numbers. Optical flow beats persistence by
  about +0.08 CSI-M (95% date-block interval [+0.075, +0.090] for the mean-over-leads version; to be
  recomputed on the full test set).
- **Spectra:** optical flow keeps 90–100% of the observed power at 60 min down to ~10 km wavelength,
  falling to ~60% near 2 km: the mild smoothing from the semi-Lagrangian interpolation that H2
  anticipated. Figure: `nowcast/outputs/figures/compare_test.png`.

## Caveats

- **Subset and comparability.** See [Papers](#papers-the-baselines-and-setup-come-from). Treat
  published numbers as context; conclusions rest on our own paired comparisons.
- **Model grid.** The U-Nets work at 2 km, so wavelengths below 4 km are beyond what they can
  represent; spectral comparisons are meaningful above that.
- **Validation during training** uses the first 600 of 1,200 validation windows each epoch to save
  time; the checkpoint is chosen on validation MSE.
- **Labels and events.** 80% of windows are SEVIR random events, many with little precipitation; CSI at
  high thresholds is driven by the 20% storm events. Report both, and consider a storm-only test subset.
- **Single-seed results** from the smoke stage are not evidence; use the bootstrap and seeds.
- **AI tools.** The brief requires disclosure of substantive AI use: this module, the exploratory
  branch code and parts of this README were written with an AI assistant (Claude), and the report must
  say so. The citations were checked (see below), but whoever writes each report section should still
  read the cited passage, since the brief makes the team responsible for every claim.

## References

**How these were checked (2026-11-25).** Read in full text: SEVIR (NeurIPS PDF), Earthformer (arXiv
v2 PDF and its released SEVIR config), DGMR (PubMed Central). Checked against the publisher or
arXiv abstract page: pySTEPS, Germann & Zawadzki, RainNet, PreDiff, Kochkov et al., ConvLSTM,
Sosnovik et al., Weiler & Cesa, Jacobsen et al., Bouguet. Not checked: Lucas & Kanade and U-Net
(standard references; confirm details when writing the bibliography). Bouguet's report is dated
2000 in some sources and 2001 in others; pySTEPS cites it as 2001.

- Ayzel, G., Scheffer, T., & Heistermann, M. (2020). RainNet v1.0: a convolutional neural network for radar-based precipitation nowcasting. *Geoscientific Model Development*, 13, 2631–2644.
- Bouguet, J.-Y. (2001). Pyramidal implementation of the Lucas Kanade feature tracker: description of the algorithm. Intel Corporation, Microprocessor Research Labs.
- Gao, Z., Shi, X., Wang, H., Zhu, Y., Wang, Y., Li, M., & Yeung, D.-Y. (2022). Earthformer: Exploring space-time transformers for Earth system forecasting. *NeurIPS*. arXiv:2207.05833.
- Gao, Z., et al. (2023). PreDiff: Precipitation nowcasting with latent diffusion models. *NeurIPS*. arXiv:2307.10422.
- Germann, U., & Zawadzki, I. (2002). Scale-dependence of the predictability of precipitation from continental radar images. Part I: Description of the methodology. *Monthly Weather Review*, 130(12), 2859–2873.
- Jacobsen, J.-H., van Gemert, J., Lou, Z., & Smeulders, A. W. M. (2016). Structured receptive fields in CNNs. *CVPR*. arXiv:1605.02971.
- Kochkov, D., Smith, J. A., Alieva, A., Wang, Q., Brenner, M. P., & Hoyer, S. (2021). Machine learning–accelerated computational fluid dynamics. *PNAS*, 118(21). doi:10.1073/pnas.2101784118.
- Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., & Anandkumar, A. (2021). Fourier neural operator for parametric partial differential equations. *ICLR*. arXiv:2010.08895. (Added 2026-11-25 from memory; not yet checked against the source.)
- Lucas, B. D., & Kanade, T. (1981). An iterative image registration technique with an application to stereo vision. *IJCAI*.
- Pulkkinen, S., et al. (2019). Pysteps: an open-source Python library for probabilistic precipitation nowcasting (v1.0). *Geoscientific Model Development*, 12, 4185–4219. doi:10.5194/gmd-12-4185-2019.
- Ravuri, S., et al. (2021). Skilful precipitation nowcasting using deep generative models of radar. *Nature*, 597, 672–677.
- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI*.
- Shi, X., Chen, Z., Wang, H., Yeung, D.-Y., Wong, W.-K., & Woo, W.-C. (2015). Convolutional LSTM network: A machine learning approach for precipitation nowcasting. *Advances in Neural Information Processing Systems 28*, 802–810.
- Sosnovik, I., Szmaja, M., & Smeulders, A. (2020). Scale-equivariant steerable networks. *ICLR*. arXiv:1910.11093.
- Veillette, M., Samsi, S., & Mattioli, C. (2020). SEVIR: A storm event imagery dataset for deep learning applications in radar and satellite meteorology. *Advances in Neural Information Processing Systems 33*, 22009–22019.
- Weiler, M., & Cesa, G. (2019). General E(2)-equivariant steerable CNNs. *NeurIPS*. arXiv:1911.08251.
