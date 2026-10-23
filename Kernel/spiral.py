"""Logarithmic-spiral kernel.

Geometry (the "mathematical idealization"): every kernel pixel is a closed
1x1 square on the plane, and the centre pixel's centre is the origin. For a
size-n kernel (n odd) pixel [row, col] covers

    x in [col - c - 1/2, col - c + 1/2],   y in [c - row - 1/2, c - row + 1/2],

with c = (n - 1) / 2, x pointing right and y pointing up (row 0 is the top).

The spiral is r(theta) = a * exp(b * theta), rotated by `rotation` and traced
counterclockwise (outward) unless `clockwise=True`. Its growth is set by
`growth`, read according to `growth_mode`:

    "per_quarter_turn": r multiplies by `growth` every quarter turn,
                        b = ln(growth) / (pi/2)   (default; growth=1.618 -> golden spiral)
    "per_turn":         r multiplies by `growth` every full turn, b = ln(growth) / 2pi
    "b":                `growth` is b itself, so r multiplies by e^(2pi*growth) per turn

A log spiral winds infinitely often as r -> 0, but all of that lies inside
the centre pixel, which the curve therefore always passes through.

A pixel is 1 if the curve passes through it, else 0. Pixels are found by
tracing the curve at a fixed arc-length step (default 1e-3 px), so a pixel
whose corner is clipped by less than about that much may be missed.
`spiral_arc_lengths` also returns how much of the curve falls in each pixel,
which shows which 1s are only barely touched.
"""

import math

import numpy as np
import torch

from kernel import validate_size

GROWTH_MODES = ("per_quarter_turn", "per_turn", "b")
PERIODS = {"per_quarter_turn": math.pi / 2, "per_turn": 2 * math.pi}


def spiral_b(growth: float, growth_mode: str = "per_quarter_turn") -> float:
    if growth_mode not in GROWTH_MODES:
        raise ValueError(f"growth_mode must be one of {GROWTH_MODES}, got {growth_mode!r}")
    if growth_mode in PERIODS:
        if growth <= 1:
            raise ValueError(f"{growth_mode} growth must be > 1, got {growth}")
        return math.log(growth) / PERIODS[growth_mode]
    if growth <= 0:
        raise ValueError(f"b must be > 0, got {growth}")
    return growth


def spiral_curve(size, growth=1.618, growth_mode="per_quarter_turn", a=1.0, rotation=0.0,
                 clockwise=False, step=1e-3):
    """Points (x, y) along the spiral, from the origin out past the kernel corners.

    Arc length measured from the origin is r * sqrt(1 + b^2) / b, i.e. linear
    in r, so sampling r uniformly gives points evenly spaced by `step` along
    the curve.
    """
    validate_size(size)
    b = spiral_b(growth, growth_mode)
    r_max = (size / 2) * math.sqrt(2) + step  # just past the kernel's corners
    dr = step * b / math.sqrt(1 + b * b)
    r = np.arange(dr, r_max + dr, dr)
    theta = np.log(r / a) / b + rotation
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    if clockwise:
        y = -y
    return x, y


def spiral_arc_lengths(size, step=1e-3, **spiral_kwargs) -> np.ndarray:
    """(size, size) array: length of spiral (in pixel units) inside each pixel."""
    x, y = spiral_curve(size, step=step, **spiral_kwargs)
    col = np.floor(x + size / 2).astype(np.int64)
    row = np.floor(size / 2 - y).astype(np.int64)
    inside = (row >= 0) & (row < size) & (col >= 0) & (col < size)
    lengths = np.zeros((size, size))
    np.add.at(lengths, (row[inside], col[inside]), step)
    return lengths


def log_spiral_kernel(size, growth=1.618, growth_mode="per_quarter_turn", a=1.0, rotation=0.0,
                      clockwise=False, step=1e-3) -> torch.Tensor:
    """One-hot (size, size) kernel: 1 where the spiral passes through a pixel."""
    lengths = spiral_arc_lengths(size, growth=growth, growth_mode=growth_mode, a=a,
                                 rotation=rotation, clockwise=clockwise, step=step)
    return torch.from_numpy((lengths > 0).astype(np.float32))


# ----------------------------------------------------------------------------
# Exponential decay away from the one-hot spiral
# ----------------------------------------------------------------------------

DECAYS = ("fixed", "scaled")


def distance_to_onehot(onehot) -> np.ndarray:
    """Euclidean distance (pixel centre to pixel centre) to the nearest 1-pixel."""
    from scipy.ndimage import distance_transform_edt

    mask = np.asarray(onehot) > 0
    if not mask.any():
        raise ValueError("one-hot kernel has no 1-pixels")
    return distance_transform_edt(~mask)


def radius_map(size) -> np.ndarray:
    """Distance of each pixel centre from the kernel centre (px)."""
    c = (size - 1) / 2
    i, j = np.indices((size, size))
    return np.hypot(i - c, j - c)


def decay_length(size, decay="fixed", length=2.0, alpha=0.25, min_radius=0.5) -> np.ndarray:
    """Per-pixel decay length lambda (px).

    "fixed":  lambda = `length` everywhere.
    "scaled": lambda = `alpha` * rho, rho = pixel's distance from the centre
              (floored at `min_radius` so the centre pixel is finite). The halo
              then widens with the spiral, so the kernel is self-similar: the
              part at radius rho looks like the part at radius g*rho shrunk by g.
    """
    if decay not in DECAYS:
        raise ValueError(f"decay must be one of {DECAYS}, got {decay!r}")
    if decay == "fixed":
        if length <= 0:
            raise ValueError(f"length must be > 0, got {length}")
        return np.full((size, size), float(length))
    if alpha <= 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    return alpha * np.maximum(radius_map(size), min_radius)


def exp_decay_kernel(size, decay="fixed", length=2.0, alpha=0.25, normalize=None,
                     dtype=torch.float32, **spiral_kwargs) -> torch.Tensor:
    """Each pixel = exp(-d / lambda), d = distance to the nearest spiral pixel.

    Spiral pixels are 1. See decay_length for `decay`, `length`, `alpha`.
    normalize: None (spiral pixels = 1), or "sum" (kernel sums to 1).
    spiral_kwargs: passed to log_spiral_kernel (growth, growth_mode, a, rotation, ...).
    """
    if normalize not in (None, "sum"):
        raise ValueError(f"normalize must be None or 'sum', got {normalize!r}")
    d = distance_to_onehot(log_spiral_kernel(size, **spiral_kwargs).numpy())
    k = np.exp(-d / decay_length(size, decay, length, alpha))
    if normalize == "sum":
        k = k / k.sum()
    return torch.from_numpy(k).to(dtype)


# ----------------------------------------------------------------------------
# Four-armed, mirror-subtracted ("chiral") kernel
# ----------------------------------------------------------------------------

def four_arm(k: torch.Tensor) -> torch.Tensor:
    """k + its rotations by 90, 180 and 270 degrees (exact on an odd square grid).

    Rotating a log spiral by a quarter turn equals scaling it by the
    quarter-turn growth factor, so the four arms are scaled copies of each
    other and the sum is self-similar under that single scale factor.

    Summed as s + rot90(s) with s = k + rot180(k) so the result is *exactly*
    rotation-invariant in floating point: each pixel and its rotations then
    add the same pairs of numbers, whereas a plain left-to-right sum adds
    them in a different order at each pixel and differs by rounding.
    """
    s = k + torch.rot90(k, 2, dims=(0, 1))
    return s + torch.rot90(s, 1, dims=(0, 1))


def chiral_kernel(size, decay="scaled", length=2.0, alpha=0.25, **spiral_kwargs) -> torch.Tensor:
    """mirror(four_arm(arm)) - four_arm(arm), divided by its max |value|.

    arm = exp_decay_kernel(size, decay, length, alpha, **spiral_kwargs).
    mirror = left-right flip about the centre column (the direction-reversed
    spiral). The result:
      * sums to exactly 0, so a uniform field gives 0 (with reflect padding);
      * is unchanged by 90-degree rotation and flips sign under reflection
        about the vertical, horizontal and diagonal axes;
      * gives 0 for every polynomial trend up to cubic;
      * has the opposite sign on clockwise vs counterclockwise spiral patterns;
      * has max |value| = 1.
    Built in float64; mirror pairs stay exact negatives after the float32 cast.
    """
    arm = exp_decay_kernel(size, decay=decay, length=length, alpha=alpha, dtype=torch.float64,
                           **spiral_kwargs)
    k4 = four_arm(arm)
    k = k4.flip(1) - k4
    return (k / k.abs().max()).float()


# ----------------------------------------------------------------------------
# Single-arm, mirror-subtracted kernel (no four-fold rotation sum)
# ----------------------------------------------------------------------------

def mirror_kernel(size, decay="scaled", length=2.0, alpha=0.25, **spiral_kwargs) -> torch.Tensor:
    """mirror(arm) - arm, divided by its max |value|; arm = exp_decay_kernel(...).

    Without the four-fold sum the kernel keeps every angular harmonic that is odd under the
    left-right mirror (cos m*theta for odd m, sin m*theta for even m >= 2, theta from the +x axis).
    It still sums to exactly 0 (uniform field -> 0) and is still blind to anything that equals its
    own mirror image, including every axisymmetric pattern. Unlike chiral_kernel it has a non-zero
    first moment in x, so it responds to linear trends along x.
    """
    arm = exp_decay_kernel(size, decay=decay, length=length, alpha=alpha, dtype=torch.float64,
                           **spiral_kwargs)
    k = arm.flip(1) - arm
    return (k / k.abs().max()).float()
