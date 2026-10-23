"""Level-prediction training targets.

Every sample is a window of `window` consecutive levels. The task picks the position in the window that
is hidden and must be predicted from the others:

    interlayer     the middle level, from the levels around it (vertical interpolation)
    next_layer     the top level, from the levels below it (vertical extrapolation: a "new layer")
    masked_layer   a random level in the window (masked-level modelling)
"""
TARGET_POSITION = {
    "interlayer": lambda window, rng: window // 2,
    "next_layer": lambda window, rng: window - 1,
    "masked_layer": lambda window, rng: int(rng.integers(window)),
}


def check_task(name, window):
    if name not in TARGET_POSITION:
        raise ValueError(f"unknown task {name!r}; choose from {list(TARGET_POSITION)}")
    if window < 2:
        raise ValueError("window must hold at least one input level and the target (>= 2)")
    if name == "interlayer" and window % 2 == 0:
        raise ValueError("interlayer needs an odd window so the target has levels on both sides")


def naive_fill(levels, pos):
    """No-learning baseline: the mean of the levels directly above and below pos (one side at the edge).

    levels: array or tensor [window, ...]. This is linear interpolation for interlayer and persistence
    (copy the level below) for next_layer; a model that cannot beat it has learned nothing.
    """
    neighbours = [i for i in (pos - 1, pos + 1) if 0 <= i < len(levels)]
    return levels[neighbours].mean(0)
