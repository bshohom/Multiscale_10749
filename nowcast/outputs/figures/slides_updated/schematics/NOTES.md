# Schematics

Regenerate with `python -m nowcast.hybrid_schematic`.

## hybrid_schematic.svg (and `_nolabels.svg`; `.png` is a preview)

**Assertion:** The hybrid moves the storm with optical flow and lets a U-Net learn only what advection gets wrong.

**Notes**
- **Storm:** the deck's representative window, 2019-06-01 `R19060101537740`, seed-0 hybrid.
- **Data flow (orange: optical flow; violet: learned):**
  1. Observed frames t₋₆₀ … t₀. The three most recent are drawn; all 13 are used.
  2. Lucas–Kanade motion field estimated from the last 4 frames. Arrows show the 30-min displacement in the image's
     own km.
  3. Semi-Lagrangian advection of t₀ gives the optical-flow forecast (12 frames; +30 min shown).
  4. The U-Net reads 25 channels: the 12 advected frames and the 13 observed frames.
  5. Its output is the correction at each lead: blue adds VIL, red removes it.
  6. Hybrid = advected + correction.
- **Panel scores:** CSI at VIL ≥ 181 for that frame. Advected 0.16, hybrid 0.18.
- **Talking points:**
  - The U-Net's output layer starts at zero, so before training the model is exactly optical flow.
  - The skip path (advected → +) is the "move" part; the U-Net learns growth, decay and motion errors.
  - The correction mostly removes small-scale peaks the advection carries forward (red) and fills in between
    them (blue). That is the smoothing story of slide 3: the hybrid's +30 min field is visibly blurrier than the
    observation.

**Caveats**
- The correction shown is hybrid − advected after the final clamp to 0–255, which equals the U-Net output wherever
  the forecast is not clipped.
- One case. The deck's aggregate numbers are in 1b/1c.
- SVG text is kept as editable text (`svg.fonttype = none`). The data panels are embedded raster images.
