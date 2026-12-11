# Filter-bank figures: what the Hermite and log-spiral banks change, and why (2026-11-30)

The figures carry data only. Each entry below gives an **Assertion** (slide headline), **Notes** (what to say) and
**Caveats** (what not to claim). Numbers are in `numbers.json`, `cases.json` and `setup_numbers.json`.

**Regenerating** (all CPU; the GPU is left for training):
1. `python -m nowcast.filter_bank_infer` (about 1 h), then `--ablate` (about 15 min), then `--cases` (seconds).
2. `python -m nowcast.filter_bank_figures` (5a–5e).
3. `python -m nowcast.filter_bank_cases` (6a–6d).
4. `python -m nowcast.filter_motivation_figures` (s1–s3).

This folder is separate from `slides_updated/` because `slide_figures.main()` deletes the PNGs there.

**Definitions:**
- **Short leads:** the 5–30 min leads, pooled. This is where the gains are.
- **Seed pairs:** family seed k minus plain seed k, for k = 0, 1, 2.
- **Bias:** frequency bias, forecast area over observed area above the threshold. 1 is unbiased.
- **POD:** probability of detection, hits / (hits + misses).
- **Success ratio:** hits / (hits + false alarms).

## The story in one paragraph

Both filter banks raise heavy-rain CSI at short leads (VIL ≥ 133–219, 5–30 min). They do it the same way: they
forecast more heavy-rain area, gaining hits (POD) at the cost of more false alarms (success ratio). Every
MSE-trained U-Net under-forecasts heavy rain (bias 0.42–0.64 at VIL ≥ 181), so more area means more CSI. All 10
pure U-Net runs sit on one line of CSI against bias (r = 0.98). The filter banks move a model along that line, not
above it. Once each model's forecast threshold is tuned (5c), plain, Hermite and spiral are equal within ±0.006
CSI, and simply lowering plain's threshold is worth +0.07 CSI-181, far more than either filter bank.

The two banks differ in reliability:
- **Hermite does it in every seed,** helped by finding its MSE minimum early (epochs 7–9).
- **The spiral does it only if the seed lands that way.** Its heavy-rain amplitude is driven by the m = 0 (blob)
  and m = 1 (gradient-like) channels and held back by the m = 3–4 channels, and the balance differs by seed.

---

## Problem setup (raw SEVIR)

### s1_hermite_motivation

**Assertion:** Radar storms are built from blobs, ridges and edges, which are what Gaussian-derivative (Hermite)
filters detect.

**Notes**
- **Columns (raw VIL, frame 24 of each event):**
  1. Isolated cell `R17061710557857`.
  2. Multicell cluster `S753280`.
  3. Squall line `S722246`.
  4. Sharp-edged cell `S720679`.
- **Row 2, the matched Hermite combination:**
  - Cell and multicell: blob detector, −(G₂₀ + G₀₂). σ = 6 km for the cell, 2.5 km for the multicell.
  - Squall line: second derivative across the line, steered to the line's orientation from G₂₀, G₁₁, G₀₂
    (σ = 4 km).
  - Edge: first derivative along the local gradient, from G₁₀ and G₀₁ (σ = 2 km).
- **Row 3, where each filter responds:** the cell core, each core of the multicell separately, the line's axis, and
  the storm edge.
- **Talking point: steerability.** Any orientation of a derivative is a linear combination of a few fixed basis
  functions, so a small basis covers lines and edges in every direction.
- **Story tie-in:** the multicell column is the storm type on which the Hermite U-Net gains most (6a, 6b).

**Caveats**
- The display scales (σ = 2–6 km) were chosen to match each feature. The model's basis is σ₀ = 0.8 px on the 2 km
  grid, with 9 × 9 support (18 km) per layer (s3); larger scales arise from depth and pooling.
- The examples were picked automatically by shape scores (roundness, isolation, elongation, edge gradient) from
  1,500 random events, then by eye.

### s2_spiral_motivation

**Assertion:** Some storms rotate: a log-spiral filter fitted to a hurricane's bands responds at the centre of
rotation, and a ring filter responds at its eye.

**Notes**
- **Rows:** observed VIL (full 384 km frame), the log-spiral filter that is convolved (real part, drawn at the
  frame's km scale), and |response| on the 2 km grid. ○ marks the response peak; + marks the hand-read centre of
  rotation.
- **Column 1: Hurricane Florence, 2018-09-14 16:38 UTC** (`R18091416387593`).
  - Filter: two-armed cyclonic log-spiral, 20° pitch, 150 km outer radius.
  - The response has one clear peak, 14 km from the centre of rotation.
  - The peak is 2.2× this filter's typical peak over 200 random SEVIR frames, and 1.5× that of the mirror-image
    (anticyclonic) spiral. The filter is selective for both the spiral geometry and the sense of rotation.
- **Column 2: Florence's open eye, 2018-09-14 06:52 UTC** (`R18091406527627`).
  - Filter: m = 0 rings (k = 3, 60 km radius).
  - The response peaks at the eye (17 km off the hand-read centre). Only 1.17× typical: a weaker, but correct,
    match.
- **Column 3: bow-shaped line** (`S704340`, a tornado event).
  - Filter: the bank's loose one-armed kernel (45° pitch).
  - The response follows the line itself rather than a centre of curvature. That is the gradient-like behaviour
    the ablation found for the m = 1 channels (5d), and it bridges to the results.
- **Why log-spirals:** a log-spiral looks the same after rotation and rescaling. The bank's magnitudes are therefore
  insensitive to a storm's orientation and size within the window.

**Caveats**
- **The tropical-cyclone filters are fitted, not learned.** Each was chosen from m = 0–4, pitch 10–45°, radius
  40–150 km and both handednesses as the setting that responds most at the hand-read centre. The model's bank is
  fixed at m = 0–4 with two pitches, 66 km wide, and learns only k and the radii (s3). Present column 1 as "the
  structure exists and a log-spiral can find it", not "the model finds hurricanes".
- **Not every cyclone works.** For Harvey (2017-08-26, `R17082615527447`) no setting peaks at the centre, which is
  broad weak rain without bands, so it was dropped.
- **Kernels differ from the model's.** Unlike the model's kernels, these omit the 1/r² amplitude, so they weight the
  whole band structure rather than the centre. With the 1/r² amplitude the magnitudes follow band edges and texture
  (the bank's peak on these frames is only 1.0–1.7× its typical value).
- **Tropical cyclones are rare in SEVIR:** about 130 events from 7 storms in the full catalog.

### s3_filter_banks (backup)

**Assertion:** Both banks are small, fixed families of shapes; the network learns only how to combine them.

**Notes**
- **Left, the Hermite basis exactly as used:** order ≤ 3, so 10 functions, 9 × 9 on the 2 km grid, σ₀ = 0.8 px.
  The row is the y order and the column is the x order.
- **Right, the spiral bank as used:** central 17 × 17 px (34 km) of the 33 px kernels, real parts, with learned
  pitch and radii (seed 1).
  - Top row: m = 0 (blob, rings), then m = 1–4 at two pitches.
  - Bottom row: the mirror-image kernels.
- Parameters per filter: Hermite 10 coefficients against plain's 9. The spiral bank adds 18 input channels
  (+12 k parameters).

---

## Where the gains are

### 5a_gain_map

**Assertion:** Hermite's gain is concentrated in heavy rain at short leads, and it comes from more hits paid for with
more false alarms.

**Notes**
- **Plotted:** seed-paired differences to plain of per-lead CSI, POD and success ratio, by threshold and lead
  (seed mean). Dots mark cells where all 3 seed pairs agree in sign.
- **Hermite:** CSI +0.01 to +0.03 at VIL 133–219 within 5–30 min, dotted throughout. POD rises in the same cells
  (up to +0.056); the success ratio falls (−0.03 to −0.06). At VIL 16 it loses slightly in every seed, because it
  spreads light rain more.
- **Spiral:** the same sign pattern (POD up, success ratio down), and if anything a broader CSI gain (VIL 160–219
  out to 60 min). But almost no cell is dotted: the seeds disagree.

**Caveats**
- These are per-lead CSIs. Pooled CSI-219 has the hedging problem described in the main NOTES.
- The colour scale is clipped at the 97th percentile. One VIL-219 cell at 50–55 min has almost no forecast area, and
  its success ratio would otherwise set the scale.

### 5b_bias_vs_csi (key figure)

**Assertion:** Short-lead heavy-rain CSI is set by how much heavy rain a model dares to forecast, and the filter banks
move models along that line, not above it.

**Notes**
- **One point per trained run:** x is the bias at VIL ≥ 181 (left) or the forecast / observed power at 16–64 km
  (right); y is CSI-181 at 5–30 min.
- **Pure U-Nets (plain, Hermite, spiral, 7.8 M spiral; 10 runs):** CSI = 0.17 + 0.28 × bias, r = 0.98, and every
  residual is within ±0.004. Hermite sits higher on the line than plain in every seed. The spiral's three seeds
  span the whole line: seed 0 at the top (bias 0.64), seed 2 at the bottom (0.42, below every plain seed).
- **FNO:** about 0.028 below the line. It loses skill at matched bias.
- **Hybrids:**
  - Bias axis: on the line (+0.002 to +0.006). Even their short-lead gain is mostly more area.
  - Power axis: 0.017–0.026 above the line. They reach the same CSI with less retained small-scale power, i.e.
    their extra area is in the right place, not just sharper.

**Caveats**
- Pooled over 5–30 min, VIL ≥ 181 only. The same picture holds for CSI-M (r = 0.98 against bias) but is not
  plotted.
- Correlation across runs, not a controlled intervention. 5c tests the same idea within each model.

### 5c_threshold_sweep (key figure)

**Assertion:** Once each model forecasts the right amount of heavy rain, the plain, Hermite and spiral U-Nets are
equally skilful.

**Notes**
- **Plotted:** CSI against frequency bias as the forecast threshold sweeps 0–255, at observed thresholds 133 / 181 /
  219, pooled over 5–30 min.
  - Lines: one per model and seed, 9 in all. Data: 3,000 random test windows, the same for every model.
  - Dots: forecast threshold = observed threshold, the usual evaluation.
- **The 9 curves lie almost on top of each other.** Every dot sits on the rising side, at bias 0.25–0.9, short of
  the peak near bias 1. The filter banks only move the dot up the shared curve.
- **CSI, seed mean:**

  | | At observed threshold (plain / Hermite / spiral) | At best threshold (plain / Hermite / spiral) |
  |---|---|---|
  | CSI-133 | 0.447 / 0.466 / 0.453 | 0.482 / 0.481 / 0.485 |
  | CSI-181 | 0.300 / 0.311 / 0.316 | 0.369 / 0.363 / 0.371 |
  | CSI-219 | 0.160 / 0.178 / 0.180 | 0.243 / 0.239 / 0.247 |

  - The best-threshold gains over plain are within ±0.006. Hermite's is slightly negative (−0.006 at 181): its
    curve runs a little below plain's beyond bias 0.7.
  - The spiral's seed spread disappears at the best threshold (CSI-181 0.371–0.373 across seeds, against
    0.287–0.349 at the observed threshold).
- **Recalibration beats architecture.** Lowering the plain U-Net's forecast threshold for VIL 181 to about 164 gains
  +0.07 CSI-181 (5–30 min), about six times either filter bank's gain. The best forecast thresholds are 122–130 for
  133, 162–172 for 181, and 197–208 for 219.

**Caveats**
- The best threshold is chosen on the test windows themselves, so these are upper bounds. Choosing it on validation
  data is the fair version, and with 3,000 windows the optimum is broad, so little should change.
- Short leads only. At long leads the learned models' heavy-rain area collapses (bias about 0.01 by 60 min), and no
  single threshold shift fixes that.
- Recalibrating only changes the forecast threshold. It does not create the missing cores (the fields stay blurred,
  2g), so it is not a substitute for a better loss.

### 6a_gain_by_storm_type

**Assertion:** Hermite helps on the storms the plain U-Net washes out: many small cores inside a broad envelope.

**Notes**
- **Windows:** the top half by observed VIL ≥ 181 area. Gain = per-window CSI-181 at 5–30 min minus plain's, binned
  by quartiles of each descriptor. Dots are the seed mean; bars span the 3 seed pairs.
- **Plain U-Net's own bias on the window:** the clearest axis. Hermite gains +0.031 in the quartile where plain
  forecasts least (bias < 0.21), and −0.005 where plain already over-forecasts. The spiral shows the same trend.
- **Core area / envelope area** (VIL ≥ 181 over VIL ≥ 133 at t = 0): Hermite +0.024 when cores are a small part of
  the envelope, +0.001 when they dominate.
- **Core count:** Hermite +0.003 for 1–13 cores, +0.012 to +0.017 for more.
- **Envelope edge gradient:** Hermite +0.022 for soft edges, +0.006 for sharp ones.
- **Spiral:** flat on all three storm descriptors. Its bars span about ±0.05 in every bin because the seed decides.

**Caveats**
- Descriptors are measured on the last input frame only.
- I also tested core size and core roundness for a spiral niche (round, large cores): spiral minus Hermite is flat
  across them and set by the seed (+0.05 for seed 0, −0.005 for seed 1, −0.03 for seed 2). There is no spiral niche
  in this data.

### 6b_hermite_cases

**Assertion:** Where the plain U-Net smears small embedded cores into the envelope, the Hermite U-Net keeps them.

**Notes**
- **Selection:** windows where Hermite beats plain in all 3 seed pairs, ranked by the smallest of the three gains,
  one per event. These are robust examples, not seed luck.
- **Panels:**
  - Left: VIL at +20 min. The number in each panel is that frame's CSI-181.
  - Right: hits, misses and false alarms at VIL ≥ 181.
  - Models are each family's median seed (plain s0, Hermite s0, spiral s1).
- **Row 1, 2019-08-15 (best for a slide):** a multicell scene with 19 cores where plain's bias is 0.10. CSI-181 at
  +20 min: plain 0.04, Hermite 0.35, spiral 0.06. The contingency map shows the gain is almost all extra hits.
- **Rows 2–3:** a line with embedded cores and a mesoscale cluster. Same pattern, smaller margins.
- **All three:** plain bias 0.10–0.25 (median over heavy windows 0.37), 18–21 cores, core fraction ≤ 0.28.

**Caveats**
- These are the extremes (gains of +0.15 to +0.23 per window). The average gain is +0.01.

### 6c_spiral_cases

**Assertion:** When the spiral U-Net helps, it keeps a core's intensity that the others let decay.

**Notes**
- Same selection rule, for the spiral.
- **Row 1, 2019-07-20 (best for a slide):** a large, intense, round core. At +20 min the spiral scores 0.53, plain
  0.39 and Hermite 0.13. The spiral keeps the VIL ≥ 219 centre; Hermite washes it out.
- **Row 3:** a line where Hermite helps as much.

**Caveats**
- **Anecdotal.** The large-round-core niche does not survive the statistics (6a caveat). Present this as "what a win
  looks like", not "what the spiral is for".
- Row 2's visual margin is small (0.15 → 0.18 at +20 min); the selection used the 5–30 min window score.

### 6d_counter_cases

**Assertion:** Each bank also has storms where it consistently hurts.

**Notes**
- **Row 1 (Hermite's most robust loss), 2019-08-25:** a single compact, intense, sharp-edged cell (4 cores, core
  fraction 0.52, edge gradient 28 VIL/km against a median of 19). Hermite's CSI-181 is 0.00 at +20 min; plain 0.14,
  spiral 0.15. This mirrors 6a: Hermite helps on soft, multicore envelopes and hurts on isolated sharp cells.
- **Row 2 (the spiral's most robust loss), 2019-06-16:** a broad multicell complex where the spiral forecasts too
  little heavy area.

**Caveats**
- One window each. 6a gives the population view.

### 5e_example (backup)

A single multicell case (2019-07-20, `S847970`) at +10, +20 and +30 min, chosen at the 90th-percentile Hermite gain
at +15 min. CSI-181:

| Lead | Plain | Hermite | Spiral (s1) |
|---|---|---|---|
| +10 min | 0.36 | 0.46 | 0.46 |
| +20 min | 0.24 | 0.32 | 0.29 |
| +30 min | 0.17 | 0.22 | 0.05 |

Superseded by 6b for slides.

---

## Why: hypotheses and evidence

### H1. The gain is an amplitude effect, not new skill (confirmed)

- 5a: the gain is POD up and success ratio down.
- 5b: the CSI–bias line has r = 0.98.
- 6a: the gain is largest exactly where plain under-forecasts most.
- 5c: with each model's threshold tuned, the gains vanish (within ±0.006; Hermite −0.006 at VIL 181).

### H2. Why Hermite keeps more amplitude (two candidate mechanisms, confounded)

**(a) Smooth, larger filters.**
- Hermite filters are 9 × 9 on the 2 km grid (18 km), against plain's 3 × 3. That is why Hermite costs 9× the
  compute (55 against 6 G multiply-adds).
- A blob or second-derivative detector of core size is one basis function, so a core survives in fewer layers.
- Evidence: Hermite keeps more 8 km power at +5 min in every seed (0.33–0.36 of observed, against 0.26–0.30 for
  plain).
- **Confound:** the kernel size, not the basis, may be what matters. A plain U-Net with 9 × 9 (or 5 × 5) kernels is
  the control that would separate them.

**(b) Checkpoint timing.**
- Hermite reaches its lowest validation MSE at epochs 7–9; plain at 14–19.
- Over training, every family peaks at about the same validation CSI-M: plain 0.376–0.380, Hermite 0.378–0.385,
  spiral 0.378–0.385.
- At the chosen checkpoint: plain 0.357–0.365, Hermite 0.366–0.372.
- So part of the Hermite gain is being checkpointed before late-training smoothing (see 3a/3b in the main deck).
- The best-CSI-checkpoint experiment in the main NOTES would measure it.

### H3. How the spiral bank is used: an amplitude knob, not a shape detector (5d)

- **Test:** mean-replace one arm group of spiral channels and measure CSI-181 at 5–30 min, on 400 heavy-rain
  windows.
- **m = 0 (blob, rings):** ΔCSI −0.14 to −0.16, bias falls by 0.29–0.38 in every seed.
- **m = 1:** ΔCSI −0.20 to −0.28, bias falls by 0.37–0.58. A one-armed log-spiral's magnitude is essentially a
  smoothed gradient magnitude, so these channels carry "edge of an intense core here".
- **m = 3 and m = 4:** removing them raises bias by 0.37–0.58 and CSI by up to +0.05. They act as a brake.
- **The seed spread lives here.** Seeds 1 and 2 gain +0.045 to +0.054 when m = 3 or m = 4 is removed, reaching seed
  0's score (0.35–0.37). Seed 0 gains only +0.003 to +0.014. Seed 0 is the lucky seed because it barely uses the
  brake.
- Weight norms of the first layer agree: the most-used spiral channels are m = 0 (k = 0) and the two loose m = 1
  kernels (right- and left-handed, equal weight, as expected for a gradient-like feature).
- **Removing every spiral channel** drops CSI-181 to 0.11–0.13. The network routes heavy-rain amplitude through
  these channels rather than through the raw frames.

**Caveats for 5d**
- Mean replacement is out of distribution, so the size of each drop is an upper bound on reliance, not a clean
  causal effect.
- The rise with m = 3 and m = 4 removed is again an amplitude change. On the 5b line it is what more area alone
  would give.

### H4. Spiral structure itself is not what helps

- **Data:** spiral rainbands exist in SEVIR but are rare (tropical cyclones; s2), and log-spiral magnitudes on VIL
  respond mostly to band edges (s2 caveats).
- **Gains:** no storm-type dependence (6a), and the arms above m = 1 act as a brake (5d).
- **Implication:** the useful part of the spiral bank is a multi-scale blob and gradient detector, which is what the
  Hermite basis already provides.
