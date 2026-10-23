"""Fourier neural operator baseline (Li et al. 2021), residual variant."""
import torch
import torch.nn.functional as F
from torch import nn

from .blocks import ACTIVATIONS, NORMS, ResidualStack


class SpectralConv2d(nn.Module):
    """Learned linear map on the lowest `modes` x `modes` Fourier modes (both signs of ky), zero elsewhere."""

    def __init__(self, channels, modes):
        super().__init__()
        self.modes = modes
        self.weight = nn.Parameter(torch.randn(2, channels, channels, modes, modes, dtype=torch.cfloat)
                                   / channels ** 2)

    @torch.autocast("cuda", enabled=False)  # FFTs and complex weights stay in float32
    def forward(self, x):
        h, w = x.shape[-2:]
        m1, m2 = min(self.modes, h // 2), min(self.modes, w // 2 + 1)
        xf = torch.fft.rfft2(x.float(), norm="ortho")
        out = torch.zeros_like(xf)
        out[..., :m1, :m2] = torch.einsum("bixy,ioxy->boxy", xf[..., :m1, :m2], self.weight[0, ..., :m1, :m2])
        out[..., -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", xf[..., -m1:, :m2], self.weight[1, ..., :m1, :m2])
        return torch.fft.irfft2(out, s=(h, w), norm="ortho")


class FourierBlock(nn.Module):
    def __init__(self, width, modes, norm, act):
        super().__init__()
        self.spectral, self.pointwise = SpectralConv2d(width, modes), nn.Conv2d(width, width, 1)
        self.norm, self.act = NORMS[norm](width), ACTIVATIONS[act]()

    def forward(self, h):
        return self.act(self.norm(self.spectral(h) + self.pointwise(h)))


class FNO(ResidualStack):
    """Residual FNO. `modes` sets the smallest resolved wavelength: patch_px * 3 km / modes.

    The FFT assumes a periodic field, so the hidden state is zero-padded by `padding` px before the
    Fourier blocks and cropped after them.
    """

    def __init__(self, in_channels, out_channels, width=32, depth=4, modes=16, padding=8, norm="none", act="gelu"):
        super().__init__(in_channels, out_channels, width, depth, lambda: FourierBlock(width, modes, norm, act), act)
        self.padding = padding

    def body(self, h):
        if not self.padding:
            return super().body(h)
        p = self.padding
        return super().body(F.pad(h, (0, p, 0, p)))[..., :-p, :-p]
