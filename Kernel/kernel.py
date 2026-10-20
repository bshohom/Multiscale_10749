"""Custom fixed-kernel 2D convolution, reusable in the full PyTorch model.

Edit `build_kernel` to define your kernel. Everything else (the module, the
size checks, the padding) is meant to be imported unchanged later, e.g.

    from kernel import KernelConv2d
    layer = KernelConv2d.from_size(129, channels=3)
    y = layer(x)            # x: (N, C, H, W) -> y: (N, C, H, W)

Large kernels: direct convolution costs O(k^2) per pixel, which is
prohibitive at k ~ 128+. The layer therefore switches to FFT convolution
(O(log N) per pixel, independent of k) once k >= FFT_THRESHOLD. Both paths
compute exactly the same thing up to floating-point rounding; the test
harness checks this.

Note on terminology: torch.nn.functional.conv2d (and nn.Conv2d) actually
computes *cross-correlation* -- the kernel is not flipped. For a kernel that
is symmetric under 180-degree rotation this makes no difference. For an
asymmetric kernel, pass `flip=True` to get a true mathematical convolution.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

PADDING_MODES = ("zeros", "reflect", "replicate", "circular")
METHODS = ("auto", "direct", "fft")
FFT_THRESHOLD = 31  # "auto" uses FFT for kernels at least this large


def build_kernel(size: int) -> torch.Tensor:
    """Return the custom (size x size) kernel as a 2D float tensor.

    TODO: replace this body with your custom kernel. The placeholder below is
    a normalized Gaussian (sigma = size / 6) so the harness runs out of the box.
    """
    validate_size(size)
    sigma = size / 6.0
    ax = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(ax**2) / (2 * sigma**2))
    k = torch.outer(g, g)
    return k / k.sum()


def validate_size(size: int) -> None:
    if not isinstance(size, int) or size < 1 or size % 2 == 0:
        raise ValueError(f"Kernel size must be a positive odd integer, got {size!r}")


def validate_kernel(kernel: torch.Tensor) -> None:
    if not isinstance(kernel, torch.Tensor):
        raise TypeError(f"Kernel must be a torch.Tensor, got {type(kernel).__name__}")
    if kernel.ndim != 2:
        raise ValueError(f"Kernel must be 2D (k, k), got shape {tuple(kernel.shape)}")
    h, w = kernel.shape
    if h != w:
        raise ValueError(f"Kernel must be square, got {h}x{w}")
    validate_size(h)
    if not torch.isfinite(kernel).all():
        raise ValueError("Kernel contains NaN or Inf")


def fft_correlate2d(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Depthwise 'valid' cross-correlation via FFT.

    x: (N, C, Hp, Wp) already padded; weight: (C, 1, k, k).
    Returns (N, C, Hp - k + 1, Wp - k + 1), identical to
    F.conv2d(x, weight, groups=C) up to rounding.

    A circular correlation of size (Hp, Wp) is enough: for the valid output
    positions the kernel never wraps around the padded input.
    """
    k = weight.shape[-1]
    hp, wp = x.shape[-2:]
    compute_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
    X = torch.fft.rfft2(x.to(compute_dtype), s=(hp, wp))
    K = torch.fft.rfft2(weight[:, 0].to(compute_dtype), s=(hp, wp))  # (C, Hp, Wp//2+1)
    out = torch.fft.irfft2(X * K.conj(), s=(hp, wp))
    return out[..., : hp - k + 1, : wp - k + 1].to(x.dtype)


class KernelConv2d(nn.Module):
    """Applies one fixed 2D kernel to every channel independently.

    Stride is 1 and the input is padded by size // 2 on every side, so the
    output has the same H and W as the input ("same" convolution).

    Args:
        kernel: (k, k) tensor, k odd.
        channels: number of input channels; the kernel is applied depthwise,
            so channels never mix.
        padding_mode: one of "zeros", "reflect", "replicate", "circular".
            "reflect" needs H, W > k // 2; "circular" needs H, W >= k // 2.
        flip: if True, rotate the kernel 180 degrees so the op is a true
            convolution rather than PyTorch's cross-correlation.
        trainable: if True the kernel is an nn.Parameter (initialized from
            `kernel`, one copy per channel); otherwise a fixed buffer that still
            follows .to(device) and is saved in state_dict.
        method: "direct" (F.conv2d), "fft", or "auto" (FFT when
            k >= FFT_THRESHOLD).
    """

    def __init__(
        self,
        kernel: torch.Tensor,
        channels: int = 1,
        padding_mode: str = "zeros",
        flip: bool = False,
        trainable: bool = False,
        method: str = "auto",
    ):
        super().__init__()
        validate_kernel(kernel)
        if padding_mode not in PADDING_MODES:
            raise ValueError(f"padding_mode must be one of {PADDING_MODES}, got {padding_mode!r}")
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}")

        self.size = kernel.shape[0]
        self.channels = channels
        self.padding_mode = padding_mode
        self.flip = flip
        self.method = method

        k = kernel.detach().to(torch.float32)
        if flip:
            k = k.flip(-2, -1)
        weight = k.expand(channels, 1, self.size, self.size).clone()
        if trainable:
            self.weight = nn.Parameter(weight)
        else:
            self.register_buffer("weight", weight)

    @classmethod
    def from_size(cls, size: int, builder=build_kernel, **kwargs) -> "KernelConv2d":
        return cls(builder(size), **kwargs)

    @property
    def padding(self) -> int:
        return self.size // 2

    @property
    def uses_fft(self) -> bool:
        return self.method == "fft" or (self.method == "auto" and self.size >= FFT_THRESHOLD)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(
                f"Expected input of shape (N, {self.channels}, H, W), got {tuple(x.shape)}"
            )
        p = self.padding
        h, w = x.shape[-2:]
        if self.padding_mode == "reflect" and min(h, w) <= p:
            raise ValueError(f"reflect padding needs H, W > {p} for a {self.size}x{self.size} kernel, got {h}x{w}")
        if self.padding_mode == "circular" and min(h, w) < p:
            raise ValueError(f"circular padding needs H, W >= {p} for a {self.size}x{self.size} kernel, got {h}x{w}")

        mode = "constant" if self.padding_mode == "zeros" else self.padding_mode
        x = F.pad(x, (p, p, p, p), mode=mode)
        weight = self.weight.to(x.dtype)
        if self.uses_fft:
            return fft_correlate2d(x, weight)
        return F.conv2d(x, weight, stride=1, padding=0, groups=self.channels)

    def extra_repr(self) -> str:
        return (
            f"size={self.size}, channels={self.channels}, padding_mode={self.padding_mode!r}, "
            f"flip={self.flip}, trainable={isinstance(self.weight, nn.Parameter)}, "
            f"method={self.method!r} ({'fft' if self.uses_fft else 'direct'})"
        )
