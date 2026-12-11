# CorrDiff-Mini and stochastic-interpolant slide figures (run `mini_ref`, 2026-12-11)

The figures carry data only. Slide text and talking points are here, one entry per figure:
**Assertion** (the slide headline), **Notes** (what to say) and **Caveats** (what not to over-claim).
Every number quoted is in `numbers.json`, `leaderboard.csv`, `probabilistic.csv` or `categorical.json`.

Regenerate (about 20 s; the first run builds `cache.npz` and `categorical.json`):

    ~/miniconda3/envs/corrdiff/bin/python corrdiff/slide_figures.py mini_ref

## Setup, for the first slide

- **Task:** downscale ERA5 (about 25 km) to HRRR 10 m wind (3 km) on 64 × 64 patches of HRRR-Mini.
- **Train / test:** trained on 2018–2020, tested on 205 times spread evenly over 2021, with 64 ensemble members each.
- **Models:**
  - **UNet:** CorrDiff's regression stage alone (deterministic).
  - **CorrDiff:** the UNet plus EDM diffusion on the residual. 18 Heun steps, which is 35 network evaluations.
  - **SI:** the same UNet, then a stochastic interpolant transports the UNet mean to an ensemble (Chen et al. 2024).
    Run with 35 or 200 Euler–Maruyama steps.
- **Held equal:** the regression checkpoint, the generative backbone (10.86 M params), the data, the
  optimiser and the 8 M training samples. Details are in `corrdiff/README.md`.

### CSI-M: the same metric and code as the nowcast leaderboard (1f)

- **Scorer:** `nowcast.metrics.Scores`, imported and used unchanged. Hits, misses and false alarms are
  pooled over all test times and pixels, giving one CSI per threshold. CSI-M is the mean of the six.
  The headline is at pool 1, i.e. no max-pooling.
- **Field:** 10 m wind speed, which plays the role of VIL.
- **Thresholds (6.1, 7.8, 10.9, 13.0, 14.6, 18.0 m/s):** the wind speeds exceeded by the same fraction
  of pixels as SEVIR's VIL thresholds 16 / 74 / 133 / 160 / 181 / 219. Those fractions are 21.9%, 9.96%,
  2.24%, 0.79%, 0.36% and 0.058% (data NOTES, figure 0i). They are read off the 2018–2020 training HRRR,
  so the test year doesn't set them. Each class is exactly as rare as its VIL counterpart:
  - CSI-18 ↔ CSI-219
  - CSI-14.6 ↔ CSI-181
- **Units:** speeds are passed in × 255, so `Scores`' ÷255 leaves MSE in (m/s)². CSI is unaffected because
  the thresholds are scaled the same way.
- **Ensembles are scored two ways:**
  - **One member:** each of the 64 members is treated as its own deterministic forecast, with counts pooled
    over the members. The **member range** is the min–max of the 64 separate CSI-Ms, the analogue of 1f's
    seed range.
  - **Ensemble mean:** the speed of the mean (u, v).
- **Compute:** G multiply-adds per forecast, counted the deck's way (`FlopCounterMode` ÷ 2). Every network
  call on a 64 × 64 patch costs about 10.4 G. One member costs the UNet call plus 35 (or 200) generative
  calls. The ensemble mean needs all 64 members.

### Probabilistic scores (c4b, c5b, c7)

- **CRPS:** the ensemble's probabilistic error, in m/s. For the deterministic UNet it equals the MAE.
- **Spread/skill:** √(mean member variance × 65/64) ÷ RMSE of the ensemble mean. A value of 1 means
  calibrated, < 1 overconfident, > 1 too wide.
- **Check:** these are recomputed from the sample files and match `runs/mini_ref/eval/summary.txt` to 3 decimals.

---

## c1_examples.png: sample fields (as 1d)

**Assertion:** A CorrDiff or SI member looks like HRRR, while the UNet is smooth. On CSI-M, the
member's realism helps only when its texture lands in the right place.

**Notes:**
- **Panels:** colour is 10 m wind speed and the arrows are direction (every 8th pixel). Badge = CSI-M of
  the field shown at that time. As in `Scores.result()`, thresholds where neither field has an event are
  skipped.
- **How the cases were picked:** on CSI-M of the fields shown, as 1d picks on CSI. Eligible times are the
  48 where HRRR reaches ≥ 10.9 m/s; calmer times have too few thresholds for CSI-M to mean much.
  "Gain" = the mean of the CorrDiff and SI-200 member CSI-Ms minus the UNet's. It is positive at 63% of
  eligible times.
- **Rows:**
  - **Representative (2021-12-06 22 UTC):** the time whose four CSI-Ms are closest to the leaderboard.
    UNet 0.47, CorrDiff 0.47, SI-200 0.45.
  - **Generative gain (2021-07-07 21 UTC):** SI-200's member gets 0.82 against the UNet's 0.43. This is
    mostly SI's gain: CorrDiff's member scores 0.41 here.
  - **UNet win (2021-04-13 00 UTC):** UNet 0.60, CorrDiff 0.44, SI-200 0.45. Both members put
    realistic-looking texture in the wrong place. Their ensemble means score 0.62 and 0.63, above the UNet.
  - **Strongest wind (2021-02-21 22 UTC):** HRRR reaches 25 m/s, but ERA5 gives about 12 m/s, so every
    model is far too weak. All three score 0.35. This is an input limitation the models can't fix.
- **CorrDiff texture:** CorrDiff's members carry pixel-scale speckle, and in strong flow some near-zero-speed
  pixels (row 4).

**Caveats:**
- **Noisy badges:** single-time CSI-M is noisy. It comes from one 64 × 64 patch, often with only 3–4
  thresholds defined.
- **Map orientation:** HRRR-Mini patches have no lat/lon (NaN in the file), so the location is unknown. The
  figure also assumes row index increases northwards. If that's wrong, the arrows are flipped vertically but
  the speeds are unaffected.

## c2_ensemble.png: four members, the ensemble mean and the spread (Representative case)

**Assertion:** CorrDiff's members spread about 1.7× wider than SI's. The two ensemble means are almost
the same smooth field.

**Notes:**
- **Mean spread:** the mean member-to-member spread of wind speed for this case is 1.82 m/s for CorrDiff
  and 1.07 m/s for SI-200.
- **Ensemble-mean badges:** CSI-M 0.47 for CorrDiff and 0.42 for SI-200.
- **CorrDiff outliers:** member 3 shows a streak of near-calm pixels, the kind of outlier that drives
  CorrDiff's widest member range in c5.

**Caveats:** this is one time; c5 and c5b show the distribution.

## c3_residuals.png: what each generative stage adds to the UNet (u component, Representative case)

**Assertion:** The true residual, HRRR − UNet, is a −1 m/s offset with about 0.8 m/s of texture. One
member of each model adds a residual of similar size, with its own pattern.

**Notes:**
- **Residual statistics (mean ± spatial std, m/s):**
  - HRRR − UNet: −1.08 ± 0.83
  - CorrDiff: −0.58 ± 1.31
  - SI-200: +0.22 ± 1.12
  - SI-35: −0.34 ± 0.88
- **What a member is:** each member is one draw, so it should look like a residual, not match this one.
- **Rougher texture:** CorrDiff's residual is the roughest.
- **Edge rim:** SI-200 has a thin rim along the patch border, which is a boundary artefact.

**Caveats:** single member, single time. This is illustration only.

## c4_leaderboard.png: the 1f leaderboard, for wind speed (`leaderboard.csv`)

**Assertion:** On the nowcast deck's CSI-M, SI with 200 steps is the best downscaler, with 0.457 for one
member against 0.424 for the UNet. A single CorrDiff member scores below the UNet.

**Notes:**
- **CSI-M (sorted, as in 1f):**

  | Model | CSI-M |
  |---|---|
  | SI-200, ensemble mean | 0.461 |
  | SI-200, one member | 0.457 |
  | CorrDiff, ensemble mean | 0.451 |
  | UNet | 0.424 |
  | CorrDiff, one member | 0.410 |
  | SI-35, one member | 0.295 |
  | SI-35, ensemble mean | 0.286 |

- **Bias drives CSI, as in the nowcast deck:** the UNet forecasts too little strong wind. Its frequency bias
  falls from 0.72 at 6.1 m/s to 0.10 at 18 m/s. Its mean speed is 4.16 m/s against HRRR's 4.86, because a
  mean of wind vectors is slower than the typical wind.
- **CorrDiff members:** close to unbiased at low thresholds (0.92 → 0.61). That earns them the best CSI-18
  (0.167, tied with SI-200), but they lose CSI-M at the middle thresholds through misplaced texture.
- **SI-35:** worse than the UNet on everything categorical, with frequency bias 0.59 → 0.03. With 35 steps
  the interpolant hasn't finished transporting the UNet mean toward HRRR, so its winds are even weaker than
  the UNet's.
- **Member range:** CorrDiff's is wide (0.250–0.468) because a few members are outliers (c5). SI-200's is
  tight (0.424–0.475): 63 of 64 SI-200 members beat the UNet (0.4239), and the 64th is 0.0003 below it.
  37 of 64 CorrDiff members score below the UNet.
- **Lowest MSE:** the SI-200 ensemble mean (2.35 m²/s²), just below the UNet (2.40). Single members always
  have higher MSE (the double penalty).
- **Compute:** one member costs 375 G (35 calls) or 2,092 G (200 calls), against 10.4 G for the UNet.
  An ensemble mean costs 64 members.

**Caveats:**
- **Top threshold:** CSI-18 rests on 3,129 test pixels at 4 of the 205 times. It is as volatile as
  CSI-219 was.
- **Seeds:** one training seed per model, so there's no seed range. The member range is not a seed range.
- **Comparability:** these are not comparable to the SEVIR numbers in 1f. Only the definition is shared.
- **Thresholds:** they are a choice that matches rarity, not physical impact. The script derives them in
  `thresholds()`, so they can be swapped (for example, for Beaufort classes).
- **CSI at the patch scale:** CSI rewards placement at 3 km pixels. The paper's own metrics are CRPS and
  MAE (c4b).

## c4b_probabilistic.png: ensemble scores (`probabilistic.csv`)

**Assertion:** Both generative stages cut CRPS by about a quarter against the UNet. CorrDiff's ensembles
are slightly too wide, SI's too narrow.

**Notes:**
- **CRPS (u / v, m/s):**
  - UNet 1.045 / 1.022
  - CorrDiff 0.802 / 0.738
  - SI-200 0.825 / 0.743
  - SI-35 0.950 / 0.874
- **RMSE of the ensemble mean:** stays at the UNet's level, as the CorrDiff paper reports.
- **Spread/skill (u / v):** CorrDiff 1.06 / 1.27, SI-200 0.64 / 0.76, SI-35 0.51 / 0.60.
- **Beats UNet:** the fraction of test times on which the ensemble's CRPS beats the UNet's MAE: CorrDiff 94%,
  SI-200 89%, SI-35 75%.

**Caveats:**
- **CRPS vs a deterministic model:** this rewards any sensible spread; CorrDiff vs SI is the fair comparison.
- **SI's ε:** ε = 1 is untuned.
- **Scorer quirk:** NVIDIA's `score_samples.py` doesn't slice predictions by time when `--n-ensemble` is -1,
  so `scores_*.nc` have 205² rows. Their means are still right, which the independent recompute confirms.

## c5_member_strip.png: every member as a dot (as 1b)

**Assertion:** On CSI-M, 63 of 64 SI-200 members beat the UNet, against 27 of 64 CorrDiff members.
CorrDiff's members scatter widely, with a tail of outliers.

**Notes:**
- **Encoding:** dots are the 64 individual members. The bar is the members pooled (the leaderboard's "one
  member" number). The black ring is the ensemble mean. The right panel is CSI-18, the CSI-219 analogue.
- **CSI-18:** members of both CorrDiff and SI-200 reach 0.17 pooled against the UNet's 0.06, because they
  forecast strong wind at all. Their ensemble means lose most of that (0.09 and 0.11), which is the
  smoothing again.

**Caveats:** see the CSI-18 caveat under c4.

## c5b_per_time_crps.png: per-test-time CRPS and ensemble-mean RMSE

**Assertion:** The CRPS gain is consistent across the year and largest on the hardest times.

**Notes:**
- **CRPS median:** UNet 0.94, CorrDiff 0.71, SI-200 0.71, SI-35 0.83.
- **CRPS 90th percentile:** UNet 1.61, CorrDiff 1.16, SI-200 1.27, SI-35 1.55.

**Caveats:** each dot is one patch at one location.

## c6_spectra.png: kinetic-energy power ratio, model / HRRR, vs wavelength

**Assertion:** The UNet is missing most of HRRR's variance at all scales. SI-200 restores it to 70–90%.
CorrDiff overshoots by 1.6× at all scales, rising to 4.7× at 6 km.

**Notes:**
- **Method:** Hann-windowed radial spectra of u and v, summed, using 16 members and averaged over the 205 times.
- **Ratios at 48 / 24 / 12 / 6 km:**
  - UNet: 0.38 / 0.35 / 0.29 / 0.02
  - CorrDiff: 1.58 / 1.60 / 1.67 / 4.65
  - SI-200: 0.67 / 0.74 / 0.88 / 1.49
- **Smallest scales:** both generative models exceed HRRR below about 9 km. That is the speckle in c1.

**Caveats:** log x because wavelength spans 32×. Log y because this is a ratio over 0.015–4.7, where
over- and under-shoot by the same factor should look equally large.

## c7_rank_histogram.png: where HRRR falls among the 64 members

**Assertion:** SI's ensembles are too narrow: HRRR lies outside all 64 members 13% of the time, against an
ideal 3%. CorrDiff's are slightly too wide and biased high.

**Notes:**
- **Construction:** 4000 random pixels per time and component, with ranks grouped 5 to a bin. Flat at 1 is calibrated.
- **Outside all members:** SI 12.7% at 200 steps and 20.9% at 35 steps; CorrDiff 1.6%; 3.1% is ideal.

**Caveats:** pixels within a patch are correlated.
