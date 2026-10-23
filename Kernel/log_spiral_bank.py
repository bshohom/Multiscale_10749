"""Differentiable bank of complex log-spiral wavelets.

Each kernel is

    psi_{m,k}(r, theta) = w(r) / r^2 * exp(i (m theta + k ln r))

in polar coordinates about the kernel centre (theta from +x, y up). Along a curve of constant phase,
m theta + k ln r = const, so each kernel is an m-armed logarithmic spiral:

    m        number of arms (fixed integer; m = 0 is rings / a centre-surround blob)
    k        log-radial frequency. For m >= 1 the arms have pitch angle atan(m / |k|) and the sign of
             k sets their handedness; for m = 0, k = 0 is a plain blob and k != 0 gives rings
             evenly spaced in ln r.
    w(r)     (1 - exp(-(r / r_in)^2)) * exp(-(r / r_out)^4): removes the r -> 0 singularity and
             fades out before the kernel edge.

Why this family: in (ln r, theta) coordinates a log spiral is a straight line, a rotation is a shift
in theta and a scaling is a shift in ln r. Rotating the input by phi multiplies a response by
exp(i m phi) and scaling it by s (within the window) by exp(i k ln s), so |response| does not change
under either. The 1/r^2 weight gives every octave of radius equal weight.

k, r_in and r_out are learnable (nn.Parameter); m is fixed. r_in="nyquist" starts each kernel at
the radius sqrt(m^2 + k^2) / pi where its spiral first becomes resolvable on the pixel grid. The kernels are generated on every
forward pass with even supersampling (anti-aliased; no sample sits on the undefined centre), made zero-sum with a radially symmetric correction
(so a uniform field gives 0) and scaled to unit L2 norm. Responses are computed with the FFT
correlation from kernel.py.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernel import fft_correlate2d, validate_size


def default_spec(arms=(0, 1, 2, 3, 4), pitch_deg=(20.0, 45.0), m0_k=(0.0, 3.0)):
    """[(m, k), ...]: two kernels per arm count.

    m >= 1: pitch angles pitch_deg (tight, loose), k = m / tan(pitch). m = 0: k in m0_k (a plain
    centre-surround blob and log-spaced rings).
    """
    spec = []
    for m in arms:
        ks = m0_k if m == 0 else [m / math.tan(math.radians(a)) for a in pitch_deg]
        spec += [(m, float(k)) for k in ks]
    return spec


class LogSpiralBank(nn.Module):
    """Correlates a single-channel field with a bank of log-spiral wavelets.

    forward(x) with x: (N, 1, H, W) returns complex responses (N, n_kernels, H, W). Use .abs() for
    rotation- and scale-insensitive magnitudes.
    """

    def __init__(self, size=65, spec=None, r_in=1.5, r_out=None, supersample=4, padding_mode="reflect"):
        super().__init__()
        validate_size(size)
        if supersample % 2:
            # an odd factor puts a sub-sample exactly on the centre, where theta is undefined and
            # exp(i m theta) would break the m-fold rotation symmetry for m not a multiple of 4
            raise ValueError(f"supersample must be even, got {supersample}")
        spec = spec or default_spec()
        self.size, self.supersample, self.padding_mode = size, supersample, padding_mode
        self.register_buffer("m", torch.tensor([m for m, _ in spec], dtype=torch.float64))
        self.k = nn.Parameter(torch.tensor([k for _, k in spec], dtype=torch.float64))
        r_out = r_out or 0.42 * size
        if r_in == "nyquist":
            # The phase m*theta + k*ln r has local wavenumber sqrt(m^2 + k^2) / r rad/px, which the
            # grid can only represent below pi: start each kernel where that holds (>= 1.5 px).
            r_in = [max(1.5, math.hypot(m, k) / math.pi) for m, k in spec]
        r_in = torch.as_tensor(r_in, dtype=torch.float64).expand(len(spec)).clone()
        self.log_r_in = nn.Parameter(r_in.log())
        self.log_r_out = nn.Parameter(torch.full((len(spec),), math.log(r_out), dtype=torch.float64))

        # Supersampled pixel offsets from the kernel centre: (size*s, size*s), y up
        s, c = supersample, (size - 1) / 2
        sub = (torch.arange(size * s, dtype=torch.float64) + 0.5) / s - 0.5 - c
        y, x = torch.meshgrid(-sub, sub, indexing="ij")
        self.register_buffer("r", torch.sqrt(x**2 + y**2 + 1e-6))
        self.register_buffer("theta", torch.atan2(y, x))

    @property
    def spec(self):
        return [(int(m), float(k)) for m, k in zip(self.m, self.k.detach())]

    def kernels(self) -> torch.Tensor:
        """Complex kernels (n_kernels, size, size), zero-sum, unit L2 norm."""
        r, th = self.r, self.theta
        r_in, r_out = self.log_r_in.exp()[:, None, None], self.log_r_out.exp()[:, None, None]
        w = (1 - torch.exp(-(r / r_in) ** 2)) * torch.exp(-((r / r_out) ** 4))
        phase = self.m[:, None, None] * th + self.k[:, None, None] * torch.log(r)
        psi = (w / r**2) * torch.exp(1j * phase)
        # average each supersampled block back to one pixel
        s = self.supersample
        psi = F.avg_pool2d(psi.real[:, None], s)[:, 0] + 1j * F.avg_pool2d(psi.imag[:, None], s)[:, 0]
        w = F.avg_pool2d(w[:, None], s)[:, 0]
        # zero-sum with a radially symmetric correction (keeps the m-fold structure intact)
        psi = psi - (psi.sum((-2, -1), keepdim=True) / w.sum((-2, -1), keepdim=True)) * w
        return psi / psi.abs().pow(2).sum((-2, -1), keepdim=True).sqrt()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"expected (N, 1, H, W), got {tuple(x.shape)}")
        p = self.size // 2
        if self.padding_mode == "reflect" and min(x.shape[-2:]) <= p:
            raise ValueError(f"reflect padding needs H, W > {p}")
        mode = "constant" if self.padding_mode == "zeros" else self.padding_mode
        xp = F.pad(x, (p, p, p, p), mode=mode)
        psi = self.kernels()  # built in float64; cast to the input's precision below
        psi = torch.complex(psi.real.to(x.dtype), psi.imag.to(x.dtype))
        n = psi.shape[0]
        xp = xp.expand(-1, n, -1, -1)  # one copy of the field per kernel (depthwise)
        real = fft_correlate2d(xp, psi.real[:, None])
        imag = fft_correlate2d(xp, psi.imag[:, None])
        return torch.complex(real, imag)
