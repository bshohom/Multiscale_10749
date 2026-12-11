# Stochastic-interpolant nowcaster: method figures

Produced by `python -m nowcast.si_path_figure`, which writes the figures and `numbers.json`.

The model is trained by `nowcast/si_train.py`. It is a stochastic interpolant (SI) that starts from the
frozen seed-0 hybrid U-Net's forecast. It does the same task as the hybrid, on the same windows, with the same
backbone, and on the 2 km grid. In VIL pixels, one unit of the SI's field is scale × 255 = 38.7.

## g1_si_coefficients.png: the interpolant's weights

**Assertion:** Halfway along the path the field is half hybrid, a quarter observation, plus noise with a
std of 0.35. That is about 14 VIL pixels.

**Notes:**
- **The interpolant:** I_t = (1 − t)·hybrid + t²·observed + ε(1 − t)√t·z, with ε = 1. This is Chen et al.'s choice.
- **Noise:** zero at both ends. It peaks at t = 1/3 with std 0.385, which is 14.9 VIL pixels.
- **At t = 0.5:** noise std 0.354 (13.7 VIL pixels).
- **Field dimming:** the two field weights sum to 1 − t + t². That is lowest at t = 0.5, where it equals 0.75,
  so mid-path states are dimmed as well as noisy (g2).
- **Sampler noise:** when sampling, the noise the sampler injects per unit time is ε(1 − t). It falls linearly
  to 0, so the last steps are almost deterministic.

## g2_si_path.png: one path from the hybrid forecast (t = 0) to a sample (t = 1)

Case: the deck's representative test window (2019-06-01, the case used in 1d and 1e), at +30 min.

**Assertion:** The sampler starts from the hybrid's smooth forecast, passes through a noisy, dimmed middle,
and ends at a sharper field. Training is meant to pull that end state towards the observed storm.

**Notes:**
- **Top row, interpolant:** the path the drift network is trained on. It is built from the hybrid and the
  observation with one fixed noise draw, so it needs the truth.
- **Bottom row, sampler:** the learned SDE, using only the inputs. It ran 200 Euler–Maruyama steps with the
  epoch-8 checkpoint (EMA weights), which is about 1/7 of the way through training.
- **Badges:** CSI-181 against the observed +30 min frame. Hybrid (t = 0) 0.18. Interpolant end 0.85.
  This sampler at t = 1 scores 0.12.
- **Ceiling at t = 1:** the interpolant's endpoint is the observation on the 2 km grid with the hybrid's 1 km
  detail added back. Its CSI-181 of 0.85, not 1, is the ceiling of the 2 km construction for this window: a
  perfect 2 km sampler couldn't do better.

**Caveats:**
- **Partial checkpoint:** the bottom row comes from an epoch-8 checkpoint. Rerun the script on `final.pt`
  after training for the real picture.
- **One sample:** the bottom row is one member. Other seeds give other end states.
