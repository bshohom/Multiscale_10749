# Data-overview slide figures (SEVIR VIL): notes

These are candidates for the early "what the data looks like" slides. Pick a few; they overlap on purpose.
The figures carry only data: colour bars, axis labels and short panel labels outside the images. The slide
text lives here. Each entry has:

- **Assertion:** a one-sentence slide headline.
- **Notes:** what to say.
- **Caveats:** what not to over-claim.

**Regenerating:** `python -m nowcast.data_figures` (about 10 s, CPU only, reads the local cache). Numbers quoted
below are in `numbers.json`.

## Colour scales used throughout

- **Raw:** a continuous blue ramp on SEVIR's 0–255 VIL pixel values. White is 0 and the darkest blue is 255.
- **Thresholds:** six discrete classes bounded by the CSI-M thresholds 16, 74, 133, 160, 181 and 219. The colours
  are SEVIR's VIL colours at those levels (green → yellow → orange → red). Pixels below 16 are blank. These are the
  same thresholds as every CSI number in the results slides, so the audience sees exactly what "CSI-181" means.
- **Pixel values:** SEVIR's encoding is non-linear in physical VIL (kg m⁻²). Talk about classes such as "VIL ≥ 181
  (heavy rain)" rather than physical units, unless a conversion slide is added.

## Example events

- **Hero event (S852075):** used by 0a–0f and 0j.
  - Bow echo moving east over south-eastern Kansas, 2019-08-18 06:04 UTC, with a Thunderstorm Wind report.
  - It is from the test split.
  - The window shown is one of the evaluation windows: inputs are frames 12–24 (−60 to 0 min); targets are
    frames 25–36 (+5 to +60 min).
- **Gallery (0g):** 12 events picked by hand from a random scan of 800 cached events. They have large VIL ≥ 181
  area and a variety of storm shapes: lines, bows, clusters and scattered cells. They come from all three splits.
- **Modalities event (0k):** S851388, central Oklahoma, 2019-08-27 02:43 UTC. It has every modality cached and many
  lightning flashes.

---

### 0a_sequence_raw / 0a2_sequence_raw_rows: one sample, raw
- **Assertion:** Each sample is an hour of radar to forecast the next hour: 13 frames in, 12 frames out, at 5-minute
  spacing over 384 km × 384 km.
- **Notes:**
  - Every 10 minutes is shown (every other frame).
  - The gap (0a), or the second row (0a2), separates the inputs from the targets.
  - The bow advances north-east while the trailing cells to the south-east grow. Motion plus growth and decay is
    what the models have to learn.
- **Caveats:**
  - Half of the frames are omitted for space.
  - The labels under the panels are minutes relative to the last input frame.

### 0b_sequence_thresholds / 0b2_sequence_thresholds_rows: the same sample, as CSI sees it
- **Assertion:** Verification only looks at which pixels exceed each of six thresholds. The intense cores (orange
  and red) are a thin rim on a large light-rain shield.
- **Notes:**
  - Pair this with 0a, or use it alone if the slide is about the metric.
  - The orange and red rim is what CSI-181 and CSI-219 score.
- **Caveats:** The class colours are not equally spaced in pixel value; the thresholds are uneven.

### 0c_raw_vs_thresholds: one frame, both encodings
- **Assertion:** The same field as a continuous value (what MSE sees) and as threshold classes (what CSI sees).
- **Notes:**
  - This is the cleanest single slide for introducing both metrics.
  - The left panel looks smooth and broad. The right panel shows how little of it is above 181.
- **Caveats:** None beyond the colour-scale note above.

### 0d_threshold_masks (1 × 7) / 0d2_threshold_masks_grid (2 × 3, zoomed): the six binary maps
- **Assertion:** CSI-M is the mean of six yes/no problems. Each one shrinks to the storm's core as the threshold
  rises.
- **Notes:**
  - In the hero frame, the area above each threshold is:

    | Threshold | 16 | 74 | 133 | 160 | 181 | 219 |
    |---|---|---|---|---|---|---|
    | Area (%) | 43.5 | 25.2 | 8.8 | 6.1 | 4.3 | 1.6 |

  - 0d2 zooms to a 192 km box and draws each mask over the raw field in faint gray, so the shrinking is easier
    to see.
- **Caveats:**
  - These percentages are for one strong storm. The dataset averages are much lower (see 0i).

### 0e_contours_on_raw: nested threshold contours
- **Assertion:** The thresholds nest. The heaviest classes are small islands inside the lighter ones, packed against
  the storm's leading edge.
- **Notes:**
  - The 192 km box is zoomed on the bow.
  - The raw field is in gray, and the six contours use the class colours.
  - The tight spacing of contours at the leading edge is why small position errors cost so much CSI at high
    thresholds.
- **Caveats:** None.

### 0f_storm_motion: where the heavy-rain core goes in two hours
- **Assertion:** Over the two-hour window, the main VIL ≥ 181 core travels about 120 km north-east (about 60 km/h) and changes shape.
  Extrapolation gets the first part right; learning has to supply the second.
- **Notes:**
  - Outlines are drawn every 20 min from −60 to +60, with darker meaning later. The t = 0 outline is thicker.
  - They sit over the t = 0 field in gray, in a 288 km box.
  - The fields are smoothed (Gaussian, 1.5 px) before contouring, so the outlines show cores rather than pixel
    noise.
- **Caveats:**
  - The displacement is the centroid shift of the largest smoothed VIL ≥ 181 region from −60 to +60 min (67 px north, 100 px east at 1 km/px).

### 0g_gallery_raw / 0g2_gallery_thresholds / 0g3_gallery_paired: variety of storms
- **Assertion:** SEVIR events range from organised lines and bows to scattered cells, and every one has a small
  heavy-rain fraction.
- **Notes:**
  - Each panel is a frame at the event time (frame 24).
  - 0g3 puts raw above thresholds for six of them, if you want both encodings in one picture.
- **Caveats:**
  - The gallery was picked by hand for visual variety and large heavy-rain area, so it is not a random sample.
  - About 40% of frames have no VIL ≥ 219 at all (see 0i). Say so if the slide could be read as typical.

### 0h_pixel_histogram: pixel-value distribution
- **Assertion:** Most pixels are near zero. Every step up in threshold costs about an order of magnitude in
  frequency, which is why the heavy-rain classes are hard.
- **Notes:**
  - The sample is 500 random cached events × 5 frames each (frames 12, 18, 24, 30 and 36), 2,500 frames in all.
  - Bars are coloured by threshold class; below 16 is gray.
  - The spike at 255 is SEVIR's saturation value.
- **Caveats:**
  - **The y axis is log** because the frequencies span six decades. On a linear axis, every class above 74 would
    be invisible.
  - The sample covers all splits. The test split alone looks similar but has not been checked separately.

### 0i_exceedance: how rare each class is
- **Assertion:** Only 0.36% of pixels reach VIL ≥ 181 and 0.06% reach 219, yet 61% and 39% of frames contain some.
  Heavy rain is rare per pixel but common per scene.
- **Notes:**
  - Left panel: percentage of pixels at or above each threshold:

    | Threshold | 16 | 74 | 133 | 160 | 181 | 219 |
    |---|---|---|---|---|---|---|
    | Pixels (%) | 21.9 | 10.0 | 2.2 | 0.79 | 0.36 | 0.058 |

  - Right panel: percentage of frames with any such pixel:

    | Threshold | 16 | 74 | 133 | 160 | 181 | 219 |
    |---|---|---|---|---|---|---|
    | Frames (%) | 96 | 90 | 79 | 70 | 60 | 39 |

  - Together they explain why an MSE-trained model can ignore the cores at little cost to MSE, while CSI-181 and
    CSI-219 punish it.
- **Caveats:**
  - **The left axis is log** because the values span almost three decades. The right axis is linear.
  - The sample is the same one as 0h.

### 0j_area_by_time: area above each threshold through the hero window
- **Assertion:** Light-rain area keeps growing through the hour, while the heavy-rain area stays roughly constant.
  Storms evolve, not just move.
- **Notes:**
  - The shaded region (0 to +60 min) is the forecast period.
  - Area ≥ 16 grows from 44 to 83 thousand km². Area ≥ 181 stays near 5–7 thousand km².
- **Caveats:** This is a single event; use it as an illustration only.

### 0k_modalities: what else SEVIR has (and what we use)
- **Assertion:** SEVIR pairs radar VIL with GOES-16 infrared and lightning. We forecast from VIL alone.
- **Notes:**
  - Panels, left to right:
    1. VIL in threshold classes (1 km).
    2. IR 10.7 µm brightness temperature (2 km). Cold cloud tops are white.
    3. IR 6.9 µm water vapour (2 km).
    4. GLM lightning flashes in the 10 min up to the event time (8 km cells).
  - The cloud shield is far larger than the precipitating area. Lightning sits on the intense cores.
- **Caveats:**
  - Only about 3,000 events have the IR and lightning caches (from the earlier signature experiments).
  - The faint horizontal line across the 6.9 µm panel is an artefact in the data, not a feature.

### 0l_event_map: where the events are
- **Assertion:** Training, validation and test events cover the whole contiguous US. The split is by date, not
  location.
- **Notes:**
  - Each dot is the centre of one cached 384 km event patch:

    | Split | Train | Validation | Test |
    |---|---|---|---|
    | Events | 11,972 | 400 | 4,072 |

  - The split follows Earthformer's date boundaries.
- **Caveats:** Validation is a 400-event random subset (to keep evaluation cheap), so it looks sparse.

### 0m_events_by_month: when the events are
- **Assertion:** The test set is the summer and autumn of 2019, after all training data. This is a forward-in-time
  test.
- **Notes:**
  - The training data run from mid-2017 to the end of 2018.
  - Validation is January to May 2019, and test is June to November 2019.
  - The summer convective peak is visible in 2018.
- **Caveats:**
  - Validation is subsampled, so its bars are not comparable in height to the others.
  - The 2017 counts reflect when SEVIR's coverage starts.

### 0n_vil_class_table / 0n2_vil_class_table_units: the six classes and their thresholds
- **Assertion:** CSI-M scores six nested classes of VIL, from any precipitation (≥ 16) to the most intense cores
  (≥ 219).
- **Notes:**
  - Each row is a colour (as used in every threshold figure), the class's pixel-value range, and the CSI threshold
    that scores "this class or heavier".
  - 0n2 adds physical VIL, from SEVIR's documented decoding of pixel values:

    | Pixel value | Decoding |
    |---|---|
    | 0–5 | 0 |
    | 6–18 | (value − 2) / 90.66 |
    | above 18 | exp((value − 83.9) / 38.9) |

  - This gives the thresholds as about 0.15, 0.78, 3.5, 7.1, 12 and 32 kg m⁻².
  - The equal steps in pixel value are roughly exponential steps in kg m⁻². This is why the heaviest classes span
    so much physical range.
- **Caveats:**
  - CSI at a threshold counts every pixel at or above it, not only that class's band. The masks in 0d show this.
  - The kg m⁻² values come from SEVIR's published decoding formula. They were not re-derived from the raw radar.
