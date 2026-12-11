# SEVIR nowcasting: full-training-set results (2026-11-30)

All models were trained on the full SEVIR training split: 11,972 events before 2019-01-01, 35,916
windows. Each was trained for 30 epochs with batch 8, AdamW at learning rate 1e-3 and a OneCycle schedule.
The checkpoint kept is the one with the lowest validation MSE (600 validation windows). Every model is
scored on the full test split: 4,072 events from 2019-06-01 on, 12,216 windows of 13 → 12 frames
(5–60 min). This is Earthformer's test set; their count of 12,159 windows differs from ours by 0.5%.

CSI follows Earthformer's definition. Hits, misses and false alarms are summed over windows, lead
times and pixels, and one CSI is computed per VIL threshold. CSI-M is the mean CSI over the six thresholds.
MSE is on VIL / 255, ×10⁻³. "±" is the standard deviation over 3 training seeds. Paired intervals are 95%
date-block bootstrap intervals on the test set. They show test-sampling uncertainty only, **not** seed
variation (see §3).

Sources: `nowcast/outputs/*_full*_test-full.json` and the `nowcast.analyze --suffix _full` output at the
end of `runs/nowcast/run_full.log`.

## 1. What ran

| Model | Params | GMACs / forecast | Seeds | Notes |
|---|---|---|---|---|
| Persistence | – | – | – | last frame repeated |
| Optical flow (pySTEPS) | – | CPU | – | Lucas–Kanade + semi-Lagrangian advection |
| U-Net, plain | 1.95 M | 6.1 | 3 | 3 × 3 convolutions, 2 km input grid |
| U-Net, Hermite | 2.17 M | 54.9 | 3 | filters from a Hermite–Gaussian basis |
| U-Net, log-spiral | 1.96 M | 6.3 | 3 | plain + 18 log-spiral wavelet magnitudes as input channels |
| FNO | 2.37 M | ≥ 0.3 † | 3 | Fourier neural operator |
| **U-Net, log-spiral, 4× params** | 7.80 M | 24.5 | 1 | widths 64–512 (default 32–256) |
| **Hybrid (optical flow + plain U-Net correction)** | 1.95 M | 6.3 + optical flow | 1 | output = optical flow + U-Net; starts as exactly optical flow |
| **Hybrid (optical flow + spiral U-Net correction)** | 1.96 M | 6.4 + optical flow | 1 | same, spiral U-Net |

† PyTorch's FLOP counter skips FFTs, so the FNO figure is a lower bound. GMACs are multiply-adds for one
384 × 384 forecast. Earthformer's published "GFLOPS" are on the same scale: our count of its released code
is 224 G multiply-adds, against the 257 the paper prints.

Not run: Earthformer at our size (2.18 M) and at full size (8.66 M) are on standby
(`nowcast/run_earthformer.sh`). The plain U-Net at 1 km input died at start-up and was not retried.

## 2. Headline table

Bold marks the best learned result of ours in each column.

| Model | CSI-M | CSI-16 | CSI-74 | CSI-133 | CSI-160 | CSI-181 | CSI-219 | MSE |
|---|---|---|---|---|---|---|---|---|
| Persistence | 0.262 | 0.605 | 0.471 | 0.216 | 0.128 | 0.097 | 0.053 | 11.52 |
| Optical flow | 0.346 | 0.683 | 0.591 | 0.308 | 0.212 | 0.176 | 0.108 | 7.27 |
| U-Net, plain | 0.378 ± 0.005 | **0.750** | 0.665 | 0.341 | 0.237 | 0.189 | 0.087 ± 0.008 | 3.762 ± 0.009 |
| U-Net, Hermite | 0.386 ± 0.003 | 0.744 | 0.668 | 0.360 | 0.246 | 0.197 | 0.098 ± 0.003 | 3.801 ± 0.009 |
| U-Net, spiral | 0.386 ± 0.018 | 0.749 | 0.665 | 0.348 | 0.249 | 0.204 | 0.103 ± 0.029 | 3.776 ± 0.007 |
| FNO | 0.361 ± 0.004 | 0.725 | 0.646 | 0.328 | 0.214 | 0.166 | 0.087 ± 0.003 | 4.224 ± 0.017 |
| U-Net, spiral, 7.8 M (1 seed) | 0.388 | 0.748 | **0.671** | 0.356 | 0.249 | 0.202 | 0.101 | **3.713** |
| **Hybrid, plain (1 seed)** | **0.399** | 0.748 | 0.669 | **0.371** | **0.263** | **0.219** | **0.124** | 3.795 |
| Hybrid, spiral (1 seed) | 0.391 | 0.750 | 0.667 | 0.361 | 0.251 | 0.204 | 0.111 | 3.795 |
| *Published (Earthformer, Table 6):* | | | | | | | | |
| UNet (16.6 M, 33 G) | 0.359 | 0.744 | 0.653 | 0.327 | 0.216 | 0.158 | 0.058 | 4.112 |
| PredRNN (46.6 M, 328 G) | 0.408 | 0.751 | 0.671 | 0.386 | 0.277 | 0.232 | 0.131 | 3.901 |
| ConvLSTM (14.0 M, 527 G) | 0.419 | 0.757 | 0.679 | 0.405 | 0.293 | 0.248 | 0.129 | 3.753 |
| Earthformer (15.1 M ‡, 257 G) | 0.442 | 0.751 | 0.686 | 0.427 | 0.323 | 0.285 | 0.179 | 3.696 |
| Persistence (theirs) | 0.261 | 0.605 | 0.471 | 0.216 | 0.128 | 0.097 | 0.053 | 11.53 |

‡ The paper reports 15.1 M. The released code built with the released SEVIR config has 8.66 M. The paper's
appendix architecture table matches that config.

- **Our scoring reproduces theirs.** Our persistence matches the published row to within 0.0007 CSI and
  0.15% MSE, so the published rows are directly comparable.
- **The hybrid is our best model.** Its CSI-M is 0.399, against 0.408 for PredRNN and 0.419 for ConvLSTM.
  It has 1.95 M parameters, against 14–47 M for those two.
- **Our best MSE is the 7.8 M spiral's 3.713.** That is lower than ConvLSTM's 3.753 and 0.017 above
  Earthformer's 3.696.

## 3. Seed variation: the spiral's advantage is mostly within noise

| Model | Seed 0 | Seed 1 | Seed 2 | Mean ± sd |
|---|---|---|---|---|
| U-Net, plain | 0.376 | 0.374 | 0.384 | 0.378 ± 0.005 |
| U-Net, Hermite | 0.384 | 0.389 | 0.383 | 0.386 ± 0.003 |
| U-Net, spiral | **0.406** | 0.383 | 0.370 | 0.386 ± 0.018 |
| FNO | 0.357 | 0.364 | 0.362 | 0.361 ± 0.004 |

CSI-M by seed. For CSI-219, the spiral's seeds score 0.135, 0.095 and 0.078 (plain: 0.080, 0.086, 0.096).

- **Seed 0 was a lucky draw for the spiral.** Our earlier single-seed claim ("spiral +0.030 CSI-M,
  +0.055 CSI-219 over plain") was that luck. The averages over three seeds are +0.008 CSI-M and
  +0.015 CSI-219.
- **Paired by seed, the spiral − plain gaps are +0.030, +0.009 and −0.014.** Hermite − plain is +0.008,
  +0.015 and −0.001: a gain of the same size, but more consistent.
- **The bootstrap interval for spiral − plain is [+0.007, +0.010].** That reflects test-set sampling
  only. Seed variation (sd 0.018) dominates it.
- **Conclusion:** both structured filter families give about +0.008 CSI-M over plain. Neither gain is
  established with 3 seeds. The spiral U-Net's result depends much more on the seed than the others'.

## 4. Lead time: who wins where

Seed means. CSI and bias at the 5, 30 and 60 min lead times. Bias is forecast area above threshold over
observed area: 1 is unbiased, < 1 means too little area.

| Model | CSI-219 (5/30/60) | Bias-219 (5/30/60) | CSI-74 (5/30/60) | Bias-16 at 60 min |
|---|---|---|---|---|
| Persistence | 0.299 / 0.023 / 0.008 | 1.00 / 1.03 / 1.09 | 0.747 / 0.461 / 0.342 | 1.00 |
| Optical flow | **0.455** / 0.070 / **0.017** | 0.92 / 0.93 / 0.95 | 0.841 / 0.587 / 0.441 | 0.84 |
| U-Net, plain | 0.359 / 0.035 / 0.002 | 0.61 / 0.07 / 0.01 | 0.832 / 0.664 / 0.549 | 1.16 |
| U-Net, Hermite | 0.384 / 0.039 / 0.003 | 0.74 / 0.09 / 0.02 | 0.833 / 0.668 / 0.555 | 1.19 |
| U-Net, spiral | 0.378 / 0.054 / 0.004 | 0.72 / 0.12 / 0.02 | 0.834 / 0.665 / 0.550 | 1.17 |
| FNO | 0.338 / 0.039 / 0.004 | 0.64 / 0.11 / 0.03 | 0.804 / 0.647 / 0.531 | 1.22 |
| U-Net, spiral, 7.8 M | 0.403 / 0.041 / 0.002 | 0.76 / 0.09 / 0.01 | 0.839 / **0.672** / **0.555** | 1.20 |
| Hybrid, plain | 0.452 / **0.071** / 0.016 | 0.82 / 0.19 / 0.07 | 0.851 / 0.669 / 0.553 | 1.20 |
| Hybrid, spiral | 0.450 / 0.048 / 0.007 | 0.83 / 0.11 / 0.04 | **0.852** / 0.667 / 0.547 | 1.15 |

- **Every pure learned model erases heavy rain.** By 30 min they forecast 7–12% of the observed area
  above VIL 219, and by 60 min 1–3%. Optical flow keeps 92–95% throughout.
- **They also spread light rain too wide.** At 60 min they cover 116–122% of the observed area above
  VIL 16.
- **Optical flow beats every pure learned model at heavy rain.** All four families score below it on
  CSI-219 (plain −0.021 [−0.027, −0.015], spiral −0.006 [−0.011, −0.001]). At 5 min it beats them on
  CSI-181 too.
- **Learning wins at light and moderate rain beyond the first few minutes.** Plain minus optical flow on
  CSI-16 is −0.004 at 5 min, +0.070 at 30 min and +0.113 at 60 min. CSI-74 at 30 min is 0.65–0.67,
  against 0.59 for optical flow.
- **The hybrid is the only learned model that matches optical flow at heavy rain at every lead time.**
  It also keeps the U-Net's light-rain skill. Against optical flow it gains +0.016 CSI-219
  [+0.011, +0.020] and +0.042 CSI-181 [+0.034, +0.051]. The two hybrids are the only learned models that
  beat optical flow at 5 min, though narrowly (CSI-16 +0.009, CSI-181 +0.006).
- **Even the hybrid still blurs.** Its heavy-rain bias falls to 0.19 by 30 min. That is less erasure
  than the pure U-Nets (0.07–0.12), but far from optical flow's 0.93.

## 5. Spectra: blur is scale-selective

Ratio of forecast to observed power at one wavelength. 1 means all detail is kept.

| Model | 16 km at 30 min | 32 km at 60 min |
|---|---|---|
| Optical flow | 0.97 | 0.96 |
| U-Nets (plain / Hermite / spiral / 7.8 M) | 0.11–0.12 | 0.15–0.16 |
| FNO | 0.08 | 0.14 |
| Hybrids | 0.15 | 0.16–0.17 |

The models trained on MSE keep almost no power below about 30 km after 30 min. Optical flow keeps
nearly all of it. This is the MSE-optimal response to unpredictable small scales (H2). No architecture
change here alters it much.

## 6. More parameters: better MSE, same CSI

Single seed, compared with the spiral's 3-seed mean.

| | 1.96 M (3 seeds) | 7.80 M (1 seed) |
|---|---|---|
| CSI-M | 0.386 ± 0.018 | 0.388 |
| CSI-219 | 0.103 ± 0.029 | 0.101 |
| MSE | 3.776 ± 0.007 | **3.713** |
| Best-validation epoch | 13 (seed 0) | 11 |

- **4× the parameters lowers MSE by 0.063.** That is about 9 seed standard deviations, so the
  improvement is real.
- **CSI doesn't move.** The added capacity goes into the quantity being optimised and checkpointed
  (MSE), not into storm skill.
- **Correction:** my earlier note that the larger model was *worse* at storms compared it against
  the lucky seed 0.
- **Checkpointing by MSE may cost CSI.** The 7.8 M spiral's validation CSI-M kept rising to epoch 19
  (0.397, on 600 windows) after its MSE-chosen checkpoint at epoch 11. Saving a best-CSI checkpoint as
  well would test this at no extra training cost.

## 7. Overfitting

Every model reaches its best validation MSE at epochs 7–14 of 30, then overfits. For seed 0 and the
1-seed runs: Hermite 7, FNO 9, 7.8 M spiral 11, hybrids 12, spiral 13, plain 14.
- **7.8 M spiral:** training MSE 2.48 against validation MSE 3.59 at epoch 30.
- **Hermite:** overfits most among the 2 M models (2.57 against 3.72), so its smooth basis is not acting
  as a regulariser (against H3).

## 8. What we've learned

1. **Our full-data U-Nets beat the published 16.6 M UNet on every metric** with about 2 M parameters
   and 5× less compute.
2. **A low MSE hides missing storms.** Every model trained only on MSE erases heavy rain within
   30 min and loses nearly all detail below about 30 km. Optical flow, with twice the MSE, beats every
   such model at VIL 219.
3. **Filter structure helps a little, if at all.** Hermite and spiral filters each give about +0.008
   CSI-M over plain. With 3 seeds, the spiral's gain is not distinguishable from seed noise.
4. **Capacity buys MSE, not storm skill.** 4× the parameters gave the best MSE of all our models and
   no CSI change.
5. **Keeping advection and learning a correction works best.** The hybrid is our best model: +0.021
   CSI-M over plain ([+0.017, +0.024]; above all three plain seeds). It is the first learned model to
   match or beat optical flow at heavy rain while keeping the learned models' light-rain skill. It
   needs a precomputed optical-flow forecast (87 GB cache, about 1.5 h on 16 cores).
6. **The spiral base didn't help the hybrid** (0.391 against 0.399). That is a single seed each, and
   the spiral's seed spread is 0.018, so this is not a conclusion.

## 9. Corrections to earlier statements

| Earlier claim | Corrected |
|---|---|
| Spiral beats plain by +0.030 CSI-M and +0.055 CSI-219 | +0.008 and +0.015 averaged over 3 seeds; seed 0 was lucky |
| The 7.8 M spiral is worse at storms than the 2 M spiral | Same CSI as the 2 M spiral's 3-seed mean, better MSE |
| "Spiral 92% of Earthformer at 4.4× fewer params" | Use the mean: 0.386 is 87% of 0.442. The hybrid's 0.399 is 90% |
| "CSI-74 at 30 min: spiral 0.364, plain 0.328, optical flow 0.290" | Those were CSI-133 (indexing slip). CSI-74 at 30 min is 0.665 / 0.664 / 0.587 |
| Seed spread is ~0.002 at full data | True for plain (sd 0.005), Hermite (0.003) and FNO (0.004); not for spiral (0.018) |

## 10. Open items

- **Hybrid seeds 1–2:** the hybrid is the best model but has one seed (about 40 min per run).
- **Best-CSI checkpoint:** save it beside the best-MSE one to measure what choosing by MSE costs.
- **Earthformer at 2.18 M and 8.66 M under our recipe:** on standby (about 13–19 h and 1–1.5 days on the
  local GPU; about 6–10 h on an H100 for full size).
- **Plain U-Net at 1 km input:** tests whether the 2 km pooling costs skill. It died at start-up and
  was not retried.
- **Not done:** growth/decay stratification (H4, H5) and per-band optical-flow skill (H2).
