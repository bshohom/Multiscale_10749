# Slide figure notes

The figures in this folder carry data only (axes, units, legends, model names). This file holds what goes
on the slide and what to say. Each entry has:

- **Assertion**: a suggested one-sentence headline for the slide.
- **Notes**: talking points.
- **Caveats**: what not to over-claim.

Regenerate everything with `python -m nowcast.sample_cases` (example forecasts, CPU, once) and then
`python -m nowcast.slide_figures`.

## Status (2026-11-29, 20:15)

**Data and seeds**
- **Data:** every result is on the full SEVIR test split (12,216 windows), with models trained on the full
  training set (11,972 events, 30 epochs).
- **Seeds:** the plain U-Net has 2 seeds; every other model has 1. Seeds 1 and 2 of all four models finish
  around 02:00 on Nov 30. Rerunning the script then adds seed ranges and seed means.

**Wide spiral U-Net (7.8 M parameters, seed 0): done.**
- **Test scores:** CSI-M 0.388 and CSI-219 0.101, both below the 2 M spiral's 0.406 and 0.135. Its MSE of
  3.71 is the lowest of all our models.
- **Checkpoint:** the kept checkpoint is from epoch 11, the best on validation MSE. Later epochs reached higher
  validation CSI-M (0.388 at epoch 22, against 0.373 at epoch 11).
- **Reading:** picking checkpoints by MSE favours the blurrier model, which is the same mechanism as story 1.
  This rests on one seed.

**Earthformer at our size:** on standby, not run. The 2d scaling figure shows only finished runs.

**Plotting conventions**
- **Published numbers:** Earthformer Table 6 (arXiv 2207.05833v2), checked against the PDF.
- **Earthformer's parameter count:** 8.66 M is the released code's count. The paper prints 15.1 M; footnote
  this if you quote it.
- **Published compute:** the paper's GFLOPS column is read as G multiply-adds. Our own count of the released
  Earthformer is 224 G against the paper's 257.
- **Scales:** axes are linear except in 1c, 2a and 2b. Each of those entries gives the reason.

## Recommended deck (story 1: low error, missing storms)

| Slide | Assertion | Figure |
|---|---|---|
| 1 | Lower MSE does not mean better heavy-rain forecasts. | 1b (backup: 1a) |
| 2 | MSE-trained models smear storms out and lose their intense cores. | 1i + 1d (backup: 1c, 3d) |
| 3 | Spiral filters recover part of the heavy rain for 5 k extra parameters. | 1h + 1g (backup: 1e, 1f) |

Optional closing point, with 3e or the 16 km row of 3b: at neighbourhood scale, advection still wins every
heavy-rain threshold. This motivates the hybrid model and the Earthformer comparison.

---

## Story 1: low error, missing storms

### 1a_leaderboard: table
**Assertion:** Our 2 M-parameter spiral U-Net ranks with the published recurrent models on SEVIR.

**Notes**
- Bold rows are ours, and the bold number is the best in each column.
- Our persistence row reproduces the published one (CSI-M 0.262 against 0.261; MSE 11.52 against 11.53), so
  our scoring matches Earthformer's.
- The spiral U-Net's CSI-M (0.406) is above E3D-LSTM (0.404) and PhyDNet (0.394), and just below PredRNN
  (0.408) and ConvLSTM (0.418).
- It does this with 1.96 M parameters and 6.3 G multiply-adds per forecast.

**Caveats**
- Most of our rows are a single seed; seed-to-seed spread so far is about 0.002 CSI-M (plain: 0.376 and 0.374).
- The published rows use their own training recipes.
- Compute: "Compute (G)" is G multiply-adds per 384 × 384 forecast. The FNO count leaves out its FFTs.

### 1b_mse_vs_csi219
**Assertion:** Lower MSE does not mean better heavy-rain forecasts.

**Notes**
- The learned models (squares are published, circles and triangles are ours) span MSE 3.7–4.2 but CSI-219
  0.06–0.18. MSE barely separates them; heavy-rain skill varies threefold.
- Optical flow has about twice their MSE (7.27), yet beats the plain U-Net on CSI-219 (0.108 against 0.083).
- The 7.8 M spiral has lower MSE than the 2 M spiral (3.71 against 3.78) but lower CSI-219 (0.101 against
  0.135).

**Caveats**
- CSI-219 is the scarcest class, so its values are noisier than CSI-M's.

### 1c_power_ratio
**Assertion:** Learned forecasts lose fine-scale structure as lead time grows; optical flow keeps it.

**Notes**
- The y-axis is forecast power over observed power at each wavelength: 1 means no smoothing.
- At +30 min, at 10–20 km (the size of convective cores), the U-Nets keep 8–18% of the observed power.
  Optical flow keeps 94–98%.
- The spiral and plain U-Nets blur by the same amount, so the spiral's gain is not sharper forecasts (see 1d).
- FNO falls off at about 32 km at every lead: that is its 12-Fourier-mode cut-off (384 km / 12).

**Caveats**
- The shaded band (2–4 km) lies below the U-Nets' 2 km working grid, so they cannot represent it; their rise
  there is an up-sampling artefact. The dip at about 5 km at +5 min is partly the same artefact.

**Scale:** wavelength on a log axis. It spans two decades (2–192 km), and the scales of interest (5–20 km)
would be squeezed into the edge of a linear axis.

### 1d_bias_by_threshold
**Assertion:** MSE-trained models spread light rain and erase heavy rain.

**Notes**
- Frequency bias is forecast area over observed area above a threshold; 1 is unbiased.
- At +60 min, VIL ≥ 219: the plain U-Net forecasts 0.8% of the observed area and the spiral 3.5%. Optical
  flow forecasts 95%, persistence 109%.
- At VIL ≥ 16 the U-Nets overforecast (bias 1.17–1.20). An MSE forecast trades intensity for area.
- The spiral's bias stays higher at every threshold ≥ 133; at +30 min, VIL ≥ 219, it is 0.18 against plain's
  0.07.

### 1e_csi_vs_optflow_heatmap
**Assertion:** Spiral filters turn the plain U-Net's heavy-rain losses to optical flow into wins at 10–30 min.

**Notes**
- Each cell is the model's CSI minus optical flow's, by threshold and lead time. Blue means the learned model
  is better; red means optical flow is.
- Plain U-Net: red across the whole 219 row and most of the 181 row.
- Spiral U-Net: blue at 133–181 from 10 to 60 min, and at 219 from 10 to 30 min.
- At +5 min optical flow wins everywhere: the last frame advected for 5 minutes is hard to beat.

### 1f_csi219_vs_lead
**Assertion:** On heavy rain, the spiral U-Net matches or beats optical flow for the first half hour.

**Notes**
- The spiral U-Net is above optical flow from 10 to 30 min (at 10 min: 0.296 against 0.288; at 30 min: 0.074
  against 0.070).
- The plain U-Net is below optical flow at every lead, and below persistence from 45 min (at 50 min: 0.005
  against 0.010).
- Beyond 40 min every method is under 0.04 at this threshold.

### 1g_gain_over_plain
**Assertion:** The spiral U-Net's gain over the plain U-Net grows with rain intensity.

**Notes**
- The y-axis is CSI minus plain U-Net's CSI. Every model shown uses the same data and recipe; only the
  filters or architecture differ.
- Spiral U-Net (+5 k parameters): −0.003 at 16, +0.042 at 133, +0.052 at 219.
- Hermite U-Net (+216 k parameters): peaks at +0.028 at 133.
- FNO: about −0.02 at every threshold except 219.
- 7.8 M spiral: +0.018 at 219. Four times the parameters gives a third of the gain (see the status section).
- The gray band is the plain U-Net's own seed-to-seed range (2 seeds, at most ±0.007). At every threshold
  ≥ 133 the spiral's gain is at least 6 times the band's half-width.

### 1h_examples_30min: example storms
**Assertion:** What the scores look like: optical flow keeps the storm cells; the U-Nets smear them.

**Notes**
- Columns: the last observed frame, the observed field 30 min later, then each forecast for +30 min. Colours
  are SEVIR's VIL scale; the colour-bar ticks are the CSI thresholds.
- The number in each forecast panel is that model's CSI-181 on that storm at +30 min.
- **Representative** (2019-06-01): its scores (plain 0.16, spiral 0.18, optical flow 0.16) are closest to the
  averages over heavy-rain windows (0.156, 0.201, 0.165).
- **Spiral gain** (2019-09-28): the spiral's gain over plain is at the 90th percentile. The spiral keeps the
  orange cores along the line; plain keeps only yellow.
- **Optical-flow win** (2019-08-19): optical flow's lead over the spiral is at the 90th percentile.

**How the cases were chosen**
- Pool: the 1,542 test windows whose observed VIL ≥ 181 area at +30 min is in the top 20% (at least 1,501
  px).
- Each crop is 192 × 192 km, centred on the intense part of the observed +30 min field.
- Selection code: `nowcast/sample_cases.py`.
- These CPU forecasts reproduce the evaluated per-window CSI to within 0.005.

### 1i_example_lead_sequence: one storm, five lead times
**Assertion:** The blur grows with lead time until the intense cores vanish.

**Notes**
- The representative case at +10, +20, +30, +45 and +60 min. The number in each panel is CSI-181 at that
  lead time.
- At +10 min the U-Nets still show the cell structure. By +30 min they show broad yellow bands. By +60 min no
  orange or red remains (plain CSI-181 is 0.00).
- Optical flow keeps sharp red cells throughout, but they drift out of place (CSI-181 falls from 0.43 to
  0.04).

---

## Story 2: structure beats size (backup material)

### 2a_csi_vs_params, 2b_csi_vs_compute
**Assertion:** The spiral U-Net reaches 92% of Earthformer's CSI-M with 4.4× fewer parameters and about 35×
less compute.

**Notes**
- Spiral U-Net: CSI-M 0.406, 1.96 M parameters, 6.3 G multiply-adds per forecast.
- Earthformer: CSI-M 0.442, 8.66 M parameters, 224 G multiply-adds (by our count).
- Ratios: 0.406 / 0.442 = 92%; 8.66 / 1.96 = 4.4; 224 / 6.3 = 35 (41 against the paper's 257).

**Caveats**
- Our U-Nets work on a 2 km grid, which by itself cuts their compute by about 4×.
- The comparison mixes training recipes.
- The 7.8 M spiral scores below the 2 M one, so "more parameters" does not help here.
- The FNO compute count leaves out its FFTs.

**Scale:** log x-axis, because parameters span 2 to 184 M and compute 0.3 to 701 G (2–3 decades). On a
linear axis every model but one would sit in the leftmost few percent.

### 2c_same_size_ablation
**Assertion:** At the same size, only the spiral filters move heavy-rain skill.

**Notes**
- CSI-M ranges over 0.357–0.406 (a modest spread on an axis from zero).
- CSI-219 is 0.135 for the spiral against 0.083–0.094 for the others, about 60% higher than plain.
- Parameters (M) and compute (G multiply-adds): plain 1.95 and 6.1; Hermite 2.17 and 54.9; spiral 1.96 and
  6.3; FNO 2.37 and 0.3 (FNO without FFTs).
- The black tick on plain is its 2-seed range.

### 2d_scaling
**Assertion:** Scaling the spiral U-Net from 2 to 7.8 M parameters did not improve it.

**Notes**
- The spiral line falls from 0.406 to 0.388.
- The gray square is the published Earthformer (8.66 M) at 0.442, trained with its own 100-epoch recipe.
- Earthformer at our size (2.18 M; every width halved) is on standby and not shown.
  Script: `nowcast/run_earthformer.sh half`.

**Caveats**
- Single seed, and checkpoints chosen by validation MSE (see the status section).
- Before claiming a size effect, rerun the 7.8 M spiral with checkpoints chosen by validation CSI, or with
  more seeds.

---

## Story 3: who wins when (backup material)

### 3b_csi_vs_optflow_by_scale
**Assertion:** Asked "is there an intense cell nearby?", optical flow still wins.

**Notes**
- Rows are pixel scale, then forecast and observation both max-pooled over 4 km and 16 km before
  thresholding.
- At 16 km optical flow wins every threshold ≥ 133 at every lead: by 0.09–0.26 against plain and 0.07–0.22
  against spiral.
- At 4 km optical flow beats plain at every threshold ≥ 133. Against the spiral it is roughly a tie (−0.05 to
  +0.01).
- Learned models still win VIL ≥ 16 at longer leads at every scale.
- Mechanism: max-pooling rewards keeping peak values, and only advection keeps them (see 1d).

### 3c_csi_by_lead_grid
**Assertion:** Learned models overtake advection within 10–15 minutes, except on the heaviest rain.

**Notes**
- At thresholds 16–133 both U-Nets pass optical flow by 10–15 min and stay ahead.
- At 219 only the spiral U-Net does, for 10–30 min (the same data as 1f).

### 3d_bias_by_lead
**Assertion:** Learned models shrink intense areas steadily with lead time; advection does not.

**Notes**
- VIL ≥ 219: the spiral starts unbiased at +5 min (1.0) while plain starts at 0.56. Both decay toward zero
  by 60 min.
- Optical flow stays at 0.92–0.95.
- VIL ≥ 16: the U-Nets grow to 1.2 (spreading); optical flow drifts to 0.84 (rain advected out of the frame).

### 3e_example_neighbourhood
**Assertion:** At neighbourhood scale, smeared forecasts lose the intense cells advection keeps.

**Notes**
- The optical-flow-win case at +30 min. Top row: pixel scale. Bottom row: each field max-pooled over 16 km
  blocks.
- The number in each panel is CSI-181 at that scale.
- Pooled, optical flow scores 0.45; both U-Nets score 0.12. Their pooled fields have almost no orange or red
  blocks.

---

## Story 4: data or design (backup material)

### 4a_training_curves
**Assertion:** Hermite and FNO overfit; the plain and spiral U-Nets plateau.

**Notes**
- Validation MSE rise from its best to epoch 30: Hermite +0.33, FNO +0.15, plain +0.11, spiral +0.10.
- Hermite reaches the lowest training MSE (2.57), but its validation MSE is no better.
- The ringed dots are the checkpoints kept (best validation MSE). Seed 0.

### 4b_data_vs_design
**Assertion:** Changing the filters gained more than 4.8× more data.

**Notes**
- Moving from 2,500 to 11,972 training events: plain +0.021 CSI-M, Hermite +0.028.
- Spiral against plain at 11,972 events: +0.031.
- Small dots are individual seeds; large dots are seed means.

**Caveats**
- The full-data runs also took 7.2× more gradient steps (30 against 20 epochs, on 4.8× the windows), so data
  and training length are confounded.
- There is no spiral run at 2,500 events.

### 4c_best_epochs
**Assertion:** The Hermite basis makes the U-Net overfit sooner, not later (against H3).

**Notes**
- Hermite peaks earliest in every setting: 0.5–0.6 of training at 2,500 events and 20 epochs, 0.18–0.23 at
  60 epochs, and 0.23 on the full data. The plain U-Net peaks at 0.38–1.0.
- Only finished runs are plotted.
