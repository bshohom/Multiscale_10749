"""Hand-designed convolutional filters for spiral patterns in the wind, as a model front end.

A front end appends its responses to the input channels; the backbone (CNN/FNO) then sees both, so a
run with and without one shows what the heuristic adds over the learned baseline.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


def spiral_kernels(pitches_deg, sigmas):
    """Templates [n_filters, 2 (u, v), k, k] of a log-spiral wind field under a Gaussian envelope.

    At offset (dx, dy) from the centre the template wind is
        exp(-r^2 / 2 sigma^2) / sigma * (cos(a) * (-dy, dx) + sin(a) * (dx, dy))
    i.e. a tangential (rotational) part plus a radial part. Pitch a = 0 is a cyclonic vortex (counter-
    clockwise on the south->north, west->east HRRR grid), 90 a source (outflow), 45 a cyclonic outflowing
    spiral, 135 an anticyclonic outflowing one. Pitch a + 180 is the negated template, so a negative
    response matches it (anticyclone, sink, inflowing spirals) and pitches in [0, 180) cover every case.
    Each kernel has unit L2 norm, so responses compare across sizes; one sigma per scale (px, 3 km each).
    """
    half = math.ceil(3 * max(sigmas))
    dy, dx = torch.meshgrid(torch.arange(-half, half + 1.0), torch.arange(-half, half + 1.0), indexing="ij")
    kernels = []
    for sigma in sigmas:
        env = torch.exp(-(dx ** 2 + dy ** 2) / (2 * sigma ** 2)) / sigma
        for a in map(math.radians, pitches_deg):
            k = torch.stack([env * (-math.cos(a) * dy + math.sin(a) * dx),
                             env * (math.cos(a) * dx + math.sin(a) * dy)])
            kernels.append(k / k.norm())
    return torch.stack(kernels)


class SpiralFilterBank(nn.Module):
    """Correlates every (u, v) channel pair with spiral_kernels and appends the responses.

    uv_pairs come from the dataset (LevelPatchDataset.uv_pairs). learnable=True starts from the templates
    and lets training adjust them.
    """

    def __init__(self, uv_pairs, pitches=(0, 45, 90, 135), sigmas=(2, 4, 8), learnable=False):
        super().__init__()
        if not uv_pairs:
            raise ValueError("spiral front end needs u and v in data.variables")
        self.register_buffer("uv_index", torch.tensor(uv_pairs))
        kernels = spiral_kernels(pitches, sigmas)
        if learnable:
            self.kernels = nn.Parameter(kernels)
        else:
            self.register_buffer("kernels", kernels)
        self.extra_channels = len(uv_pairs) * len(kernels)

    def forward(self, x):
        b, _, h, w = x.shape
        uv = x[:, self.uv_index].reshape(-1, 2, h, w)       # [b * pairs, 2, h, w]
        resp = F.conv2d(uv, self.kernels.to(x.dtype), padding=self.kernels.shape[-1] // 2)
        return torch.cat([x, resp.reshape(b, -1, h, w)], dim=1)
