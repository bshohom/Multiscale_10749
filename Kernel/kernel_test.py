"""Test harness for the custom kernel in kernel.py.

Runs two kinds of checks for each requested (odd) kernel size:

1. Correctness checks (pass/fail): kernel shape, "same" output shape,
   impulse response, agreement with a naive NumPy reference, FFT path ==
   direct path, linearity, translation equivariance, per-channel
   independence, gradient flow, and float32 precision.
2. Visual checks: a figure per size showing the kernel, its frequency
   response, and its effect on a set of synthetic test images (plus an
   optional real image), so you can confirm it "shows what you expect".

Test inputs scale with the kernel, so large kernels (129, 257, ...) are
exercised over their full support. Correctness checks run in float64 so the
tolerances are tight; check_float32_precision then reports what you actually
get in float32 training.

Usage:
    python kernel_test.py                    # sizes 129 257, figures -> outputs/
    python kernel_test.py --sizes 3 65 513   # pick sizes
    python kernel_test.py --flip             # true convolution instead of cross-correlation
    python kernel_test.py --padding reflect  # zeros | reflect | replicate | circular
    python kernel_test.py --method direct    # auto | direct | fft (path used for plots/precision)
    python kernel_test.py --device cpu       # default: cuda if available
    python kernel_test.py --benchmark        # time direct vs FFT forward+backward
    python kernel_test.py --image photo.png  # also filter a real image
    python kernel_test.py --show             # open figures in a window too
    python kernel_test.py --no-plots         # checks only
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from kernel import FFT_THRESHOLD, KernelConv2d, build_kernel, validate_kernel

HERE = Path(__file__).resolve().parent
F64_RTOL = 1e-9   # float64 checks: relative to the output scale
F32_RTOL = 1e-4   # float32 vs float64 result, relative to the output scale


# ----------------------------------------------------------------------------
# Helpers, reference implementation and test images
# ----------------------------------------------------------------------------

def rand(*shape, seed, device, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=dtype).to(device)


def assert_close(actual, expected, rtol, what):
    """max |actual - expected| <= rtol * max(|expected|), with a readable message."""
    scale = max(expected.abs().max().item(), 1e-30)
    err = (actual - expected).abs().max().item()
    assert err <= rtol * scale, f"{what}: max abs error {err:.2e} (output scale {scale:.2e}, rtol {rtol:.0e})"


def naive_filter2d(img: np.ndarray, kernel: np.ndarray, flip: bool) -> np.ndarray:
    """Slow, obviously-correct zero-padded 'same' filter used as ground truth."""
    k = kernel[::-1, ::-1] if flip else kernel
    n = k.shape[0]
    p = n // 2
    padded = np.pad(img, p, mode="constant")
    out = np.zeros_like(img, dtype=np.float64)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            out[i, j] = np.sum(padded[i : i + n, j : j + n] * k)
    return out


def make_test_images(n: int) -> dict[str, torch.Tensor]:
    """Synthetic (n, n) images that expose common kernel behaviours."""
    y, x = torch.meshgrid(torch.arange(n, dtype=torch.float32),
                          torch.arange(n, dtype=torch.float32), indexing="ij")
    c = n // 2
    imgs = {}

    impulse = torch.zeros(n, n)
    impulse[c, c] = 1.0
    imgs["impulse"] = impulse

    imgs["vertical edge"] = (x >= c).float()
    imgs["horizontal edge"] = (y >= c).float()
    sq = max(n // 8, 1)
    imgs["checkerboard"] = (((x // sq) + (y // sq)) % 2).float()
    imgs["disk"] = (((x - c) ** 2 + (y - c) ** 2) <= (n // 4) ** 2).float()

    # Chirp: spatial frequency rises from 0 to ~0.25 cycles/pixel left -> right.
    imgs["chirp"] = 0.5 + 0.5 * torch.sin(2 * np.pi * (x / n) ** 2 * (n / 8))

    g = torch.Generator().manual_seed(0)
    imgs["noisy disk"] = imgs["disk"] + 0.3 * torch.randn(n, n, generator=g)
    return imgs


def load_image(path: str) -> torch.Tensor:
    import matplotlib.image as mpimg

    img = np.asarray(mpimg.imread(path), dtype=np.float32)
    if img.ndim == 3:
        img = img[..., :3].mean(axis=-1)  # to grayscale, drop alpha
    if img.max() > 1.0:
        img = img / 255.0
    return torch.from_numpy(img)


def apply(layer: KernelConv2d, img: torch.Tensor, device) -> torch.Tensor:
    """Run a single-channel layer on an (H, W) image; returns a CPU tensor."""
    with torch.no_grad():
        return layer.to(device)(img[None, None].to(device))[0, 0].cpu()


def make_layer(ctx, **overrides):
    kw = dict(padding_mode=ctx["padding"], flip=ctx["flip"], method=ctx["method"])
    kw.update(overrides)
    layer = KernelConv2d(ctx["kernel"], **kw).to(ctx["device"])
    return layer.double() if kw.get("trainable") is not True else layer


# ----------------------------------------------------------------------------
# Correctness checks. Each takes the context dict and raises on failure.
# ----------------------------------------------------------------------------

def check_kernel_valid(ctx):
    validate_kernel(ctx["kernel"])
    shape = tuple(ctx["kernel"].shape)
    assert shape == (ctx["size"],) * 2, f"builder returned {shape} for size {ctx['size']}"


def check_same_shape(ctx):
    k, p = ctx["size"], ctx["size"] // 2
    layer = make_layer(ctx, channels=3)
    for shape in [(1, 3, p + 1, p + 1), (2, 3, k + 4, 2 * k + 3)]:
        out = layer(rand(*shape, seed=0, device=ctx["device"]))
        assert out.shape == shape, f"input {shape} -> output {tuple(out.shape)}"


def check_impulse_response(ctx):
    # True convolution of a delta reproduces the kernel; cross-correlation
    # reproduces the kernel rotated 180 degrees. Nothing may leak outside.
    kernel = ctx["kernel"].double()
    k, p = ctx["size"], ctx["size"] // 2
    n = 2 * k + 1
    c = n // 2
    impulse = torch.zeros(1, 1, n, n, dtype=torch.float64, device=ctx["device"])
    impulse[..., c, c] = 1.0
    with torch.no_grad():
        out = make_layer(ctx)(impulse)[0, 0].cpu()
    expected = torch.zeros(n, n, dtype=torch.float64)
    expected[c - p : c + p + 1, c - p : c + p + 1] = kernel if ctx["flip"] else kernel.flip(-2, -1)
    assert_close(out, expected, F64_RTOL, "impulse response vs kernel")


def check_matches_reference(ctx):
    # Small image keeps the pure-Python loop fast even for very large kernels.
    img = rand(24, 36, seed=1, device="cpu")
    layer = make_layer(ctx, padding_mode="zeros")
    with torch.no_grad():
        out = layer(img[None, None].to(ctx["device"]))[0, 0].cpu()
    ref = torch.from_numpy(naive_filter2d(img.numpy(), ctx["kernel"].double().numpy(), ctx["flip"]))
    assert_close(out, ref, F64_RTOL, "vs naive NumPy reference")


def check_fft_matches_direct(ctx):
    k = ctx["size"]
    x = rand(1, 2, k + 6, k + 10, seed=2, device=ctx["device"])
    with torch.no_grad():
        direct = make_layer(ctx, channels=2, method="direct")(x)
        fft = make_layer(ctx, channels=2, method="fft")(x)
    assert_close(fft, direct, F64_RTOL, "FFT path vs direct path")


def check_linearity(ctx):
    k = ctx["size"]
    layer = make_layer(ctx)
    a = rand(1, 1, k + 4, k + 4, seed=3, device=ctx["device"])
    b = rand(1, 1, k + 4, k + 4, seed=4, device=ctx["device"])
    with torch.no_grad():
        assert_close(layer(2.0 * a - 3.0 * b), 2.0 * layer(a) - 3.0 * layer(b), F64_RTOL,
                     "f(2a - 3b) vs 2 f(a) - 3 f(b)")


def check_translation_equivariance(ctx):
    # With circular padding, shifting the input must shift the output exactly.
    k = ctx["size"]
    layer = make_layer(ctx, padding_mode="circular")
    x = rand(1, 1, k + 9, k + 13, seed=5, device=ctx["device"])
    shift = (k // 3 + 1, -(k // 4) - 2)
    with torch.no_grad():
        assert_close(layer(torch.roll(x, shift, dims=(2, 3))), torch.roll(layer(x), shift, dims=(2, 3)),
                     F64_RTOL, "shift-then-filter vs filter-then-shift")


def check_channels_independent(ctx):
    k = ctx["size"]
    single = make_layer(ctx, channels=1)
    multi = make_layer(ctx, channels=4)
    x = rand(2, 4, k + 5, k + 5, seed=6, device=ctx["device"])
    with torch.no_grad():
        out = multi(x)
        for ch in range(4):
            assert_close(out[:, ch : ch + 1], single(x[:, ch : ch + 1]), F64_RTOL, f"channel {ch}")


def check_gradients(ctx):
    # The layer will sit inside a model, so gradients must reach the input
    # (fixed kernel) and the weights (trainable kernel).
    k = ctx["size"]
    for trainable in (False, True):
        layer = make_layer(ctx, channels=2, trainable=trainable)
        x = torch.randn(1, 2, k + 2, k + 2, device=ctx["device"], requires_grad=True)
        layer(x).pow(2).sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all(), "no/invalid grad w.r.t. input"
        if trainable:
            assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all(), \
                "no/invalid grad w.r.t. trainable kernel"
        else:
            assert len(list(layer.parameters())) == 0, "fixed kernel should have no parameters"


def check_float32_precision(ctx):
    # What you actually get when training in float32, vs the float64 result.
    k = ctx["size"]
    x64 = rand(1, 1, 2 * k, 2 * k, seed=7, device=ctx["device"])
    with torch.no_grad():
        ref = make_layer(ctx)(x64)
        out32 = make_layer(ctx).float()(x64.float()).double()
    assert_close(out32, ref, F32_RTOL, "float32 vs float64")
    scale = ref.abs().max().item()
    ctx["notes"].append(f"float32 rel. error: {(out32 - ref).abs().max().item() / scale:.1e}")


CHECKS = [
    check_kernel_valid,
    check_same_shape,
    check_impulse_response,
    check_matches_reference,
    check_fft_matches_direct,
    check_linearity,
    check_translation_equivariance,
    check_channels_independent,
    check_gradients,
    check_float32_precision,
]


# ----------------------------------------------------------------------------
# Design checks: properties the spiral kernel (spiral.chiral_kernel) is built
# to have. Update these if the kernel design changes.
# ----------------------------------------------------------------------------

def _xy(size):
    c = (size - 1) / 2
    y, x = torch.meshgrid(c - torch.arange(size, dtype=torch.float64),
                          torch.arange(size, dtype=torch.float64) - c, indexing="ij")
    return x, y


def check_design_max_abs_is_one(ctx):
    m = ctx["kernel"].abs().max().item()
    assert m == 1.0, f"max |value| = {m!r}, expected exactly 1"


def check_design_zero_sum(ctx):
    k = ctx["kernel"].double()
    s, scale = k.sum().item(), k.abs().sum().item()
    assert abs(s) <= 1e-12 * scale, f"sum = {s:.3e} (sum|K| = {scale:.3e})"


def check_design_symmetry(ctx):
    k = ctx["kernel"]
    assert torch.equal(torch.rot90(k), k), "not invariant under 90-degree rotation"
    for name, mirrored in [("left-right", k.flip(1)), ("up-down", k.flip(0)),
                           ("main diagonal", k.T), ("anti-diagonal", torch.rot90(k, 2).T)]:
        assert torch.equal(mirrored, -k), f"{name} mirror is not exactly -K"


def check_design_polynomials(ctx):
    # Zero response to every polynomial trend up to cubic; the first surviving
    # moment is the four-fold twist xy(x^2 - y^2).
    k = ctx["kernel"].double()
    x, y = _xy(ctx["size"])
    for p in range(4):
        for q in range(4 - p):
            m = (k * x**p * y**q).sum().item()
            scale = (k.abs() * x.abs() ** p * y.abs() ** q).sum().item()
            assert abs(m) <= 1e-9 * scale, f"moment x^{p} y^{q} = {m:.3e} (scale {scale:.3e})"
    twist = (k * x * y * (x**2 - y**2)).sum().item()
    assert twist != 0, "four-fold twist moment is 0: kernel is degenerate"
    ctx["notes"].append(f"twist moment sum K·xy(x²-y²) = {twist:+.4g}")


def check_design_uniform_field(ctx):
    # Uniform input -> zero output everywhere, borders included, with reflect padding.
    k = ctx["size"]
    layer = make_layer(ctx, padding_mode="reflect")
    x = torch.full((1, 1, k + 5, k + 9), 3.7, dtype=torch.float64, device=ctx["device"])
    with torch.no_grad():
        out = layer(x)
    bound = 1e-9 * 3.7 * ctx["kernel"].double().abs().sum().item()
    assert out.abs().max().item() <= bound, f"max |output| = {out.abs().max().item():.3e}"


def check_design_chirality(ctx):
    # Opposite-handed four-armed spirals give equal and opposite responses.
    from spiral import four_arm, log_spiral_kernel

    k = ctx["kernel"].double()
    arms = four_arm(log_spiral_kernel(ctx["size"]).double())
    a, b = (k * arms).sum().item(), (k * arms.flip(1)).sum().item()
    assert a < 0 < b and abs(a + b) <= 1e-9 * abs(a), f"responses {a:+.4g} / {b:+.4g}"
    ctx["notes"].append(f"response to one-hot spiral: original {a:+.4g}, mirrored {b:+.4g}")


DESIGN_CHECKS = [
    check_design_max_abs_is_one,
    check_design_zero_sum,
    check_design_symmetry,
    check_design_polynomials,
    check_design_uniform_field,
    check_design_chirality,
]


def describe_kernel(kernel: torch.Tensor) -> str:
    """Informational properties (not pass/fail) -- compare with what you expect."""
    k = kernel.double()
    tol = 1e-8 * max(k.abs().max().item(), 1e-30)
    sym = lambda a, b: "yes" if torch.allclose(a, b, rtol=0, atol=tol) else "no"
    c = k.shape[0] // 2
    lines = [
        f"    sum (DC gain)          : {k.sum().item():+.6g}",
        f"    min / max              : {k.min().item():+.6g} / {k.max().item():+.6g}",
        f"    centre value           : {k[c, c].item():+.6g}",
        f"    L1 / L2 norm           : {k.abs().sum().item():.6g} / {k.norm().item():.6g}",
        f"    left-right symmetric   : {sym(k, k.flip(1))}",
        f"    up-down symmetric      : {sym(k, k.flip(0))}",
        f"    180-deg symmetric      : {sym(k, k.flip(0, 1))}  (if no, --flip changes the result)",
        f"    transpose symmetric    : {sym(k, k.T)}",
    ]
    return "\n".join(lines)


def run_checks(size, flip, padding, method, device) -> bool:
    path = "fft" if method == "fft" or (method == "auto" and size >= FFT_THRESHOLD) else "direct"
    print(f"\n=== Kernel size {size}x{size}  (flip={flip}, padding={padding}, "
          f"method={method} -> {path}, device={device}) ===")
    try:
        kernel = build_kernel(size)
    except Exception as e:
        print(f"  [FAIL] build_kernel({size}) raised {type(e).__name__}: {e}")
        return False

    ctx = dict(kernel=kernel, size=size, flip=flip, padding=padding, method=method,
               device=device, notes=[])
    ok = True
    for check in CHECKS + DESIGN_CHECKS:
        name = check.__name__.removeprefix("check_")
        t0 = time.perf_counter()
        try:
            check(ctx)
            print(f"  [PASS] {name:<28} ({time.perf_counter() - t0:.2f}s)")
        except Exception as e:
            ok = False
            print(f"  [FAIL] {name}: {type(e).__name__}: {e}")
            if isinstance(e, (TypeError, ValueError)) and name == "kernel_valid":
                return False  # nothing else can run on an invalid kernel
    for note in ctx["notes"]:
        print(f"  note: {note}")
    print("  Kernel properties:")
    print(describe_kernel(kernel))
    if size <= 9:
        with np.printoptions(precision=4, suppress=True, linewidth=120):
            print("  Kernel values:\n" + "\n".join("    " + r for r in str(kernel.numpy()).splitlines()))
    return ok


# ----------------------------------------------------------------------------
# Benchmark
# ----------------------------------------------------------------------------

def _time(fn, device, reps=5):
    fn()  # warm-up (cuDNN autotune, FFT plans)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def benchmark(size, padding, device, batch, channels, hw):
    kernel = build_kernel(size)
    print(f"  benchmark: batch={batch} channels={channels} {hw}x{hw} float32, forward+backward")
    for method in ("direct", "fft"):
        layer = KernelConv2d(kernel, channels=channels, padding_mode=padding, method=method).to(device)
        x = torch.randn(batch, channels, hw, hw, device=device, requires_grad=True)

        def step():
            x.grad = None
            layer(x).sum().backward()

        try:
            print(f"    {method:<6}: {_time(step, device) * 1e3:9.1f} ms")
        except torch.OutOfMemoryError:
            print(f"    {method:<6}: out of memory")
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------------
# Visualization
# ----------------------------------------------------------------------------

def frequency_response(kernel: torch.Tensor) -> np.ndarray:
    """|FFT| of the zero-padded kernel, DC at the centre."""
    s = kernel.shape[0]
    n = 1 << max(8, (2 * s - 1).bit_length())  # power of 2, >= 256 and >= 2s
    padded = torch.zeros(n, n, dtype=torch.float64)
    padded[:s, :s] = kernel.double()
    return torch.fft.fftshift(torch.fft.fft2(padded)).abs().numpy()


def _signed_imshow(ax, data, title):
    """Diverging map centred on 0 so sign is readable (blue < 0 < red)."""
    lim = float(np.abs(data).max()) or 1.0
    im = ax.imshow(data, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    return im


def plot_size(size, flip, padding, method, device, extra_image, out_dir, show):
    import matplotlib.pyplot as plt

    kernel = build_kernel(size)
    layer = KernelConv2d(kernel, padding_mode=padding, flip=flip, method=method)
    n = max(256, 3 * size)  # test images comfortably larger than the kernel
    imgs = make_test_images(n)
    if extra_image is not None:
        imgs["your image"] = extra_image

    cols = len(imgs)
    fig, axes = plt.subplots(3, cols, figsize=(2.1 * cols, 6.6), constrained_layout=True)
    fig.suptitle(f"Kernel {size}x{size}  |  flip={flip}  padding={padding}  "
                 f"test images {n}x{n}", fontsize=11)

    # Row 0: the kernel itself, its frequency response, and its impulse response.
    k = kernel.numpy()
    im = _signed_imshow(axes[0, 0], k, "kernel")
    fig.colorbar(im, ax=axes[0, 0], shrink=0.8)
    if size <= 5:
        for (i, j), v in np.ndenumerate(k):
            axes[0, 0].text(j, i, f"{v:.2g}", ha="center", va="center", fontsize=6)

    fr = frequency_response(kernel)
    m = fr.shape[0]
    freqs = np.fft.fftshift(np.fft.fftfreq(m))
    # Zoom to the band holding the response (large smooth kernels are very low-pass).
    significant = np.abs(freqs)[(fr >= 0.01 * fr.max()).any(axis=0) | (fr >= 0.01 * fr.max()).any(axis=1)]
    fmax = min(0.5, max(2 * significant.max(), 8 / m)) if significant.size else 0.5
    im = axes[0, 1].imshow(fr, cmap="Blues", interpolation="nearest",
                           extent=(freqs[0], freqs[-1] + 1 / m, freqs[-1] + 1 / m, freqs[0]))
    axes[0, 1].set_xlim(-fmax, fmax); axes[0, 1].set_ylim(fmax, -fmax)
    zoom = "" if fmax >= 0.5 else f", zoomed to ±{fmax:.3g}"
    axes[0, 1].set_title(f"|frequency response|\n(cycles/pixel{zoom})", fontsize=9)
    axes[0, 1].tick_params(labelsize=6)
    fig.colorbar(im, ax=axes[0, 1], shrink=0.8)

    axes[0, 2].plot(freqs, fr[m // 2], color="#2a6fdb", lw=2, label="horizontal")
    axes[0, 2].plot(freqs, fr[:, m // 2], color="#d9622b", lw=2, ls="--", label="vertical")
    axes[0, 2].set_xlim(-fmax, fmax)
    axes[0, 2].set_title("freq. response slices", fontsize=9)
    axes[0, 2].set_xlabel("cycles / pixel", fontsize=7)
    axes[0, 2].legend(fontsize=7, frameon=False)
    axes[0, 2].grid(alpha=0.25)
    axes[0, 2].tick_params(labelsize=7)

    impulse_out = apply(layer, imgs["impulse"], device).numpy()
    c = n // 2
    r = size  # kernel support (radius size//2) plus an equal margin
    _signed_imshow(axes[0, 3], impulse_out[c - r : c + r + 1, c - r : c + r + 1], "impulse response (zoom)")
    for ax in axes[0, 4:]:
        ax.axis("off")

    # Rows 1-2: each test image and its filtered output.
    for col, (name, img) in enumerate(imgs.items()):
        axes[1, col].imshow(img.numpy(), cmap="gray", interpolation="nearest")
        axes[1, col].set_title(name, fontsize=9)
        out = apply(layer, img, device).numpy()
        if out.min() < -1e-6 * max(np.abs(out).max(), 1e-30):  # signed output -> diverging map
            _signed_imshow(axes[2, col], out, "output (signed)")
        else:
            axes[2, col].imshow(out, cmap="gray", interpolation="nearest")
            axes[2, col].set_title("output", fontsize=9)
        for ax in axes[1:, col]:
            ax.set_xticks([]); ax.set_yticks([])

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"kernel_{size}x{size}.png"
    fig.savefig(path, dpi=120)
    print(f"  figure saved: {path}")
    if not show:
        plt.close(fig)


# ----------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[129, 257], help="odd kernel sizes to test")
    parser.add_argument("--flip", action="store_true", help="true convolution (flip kernel 180 deg)")
    parser.add_argument("--padding", default="reflect", choices=["zeros", "reflect", "replicate", "circular"])
    parser.add_argument("--method", default="auto", choices=["auto", "direct", "fft"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--benchmark", action="store_true", help="time direct vs FFT")
    parser.add_argument("--bench-batch", type=int, default=8)
    parser.add_argument("--bench-channels", type=int, default=1)
    parser.add_argument("--bench-hw", type=int, default=512, help="benchmark image height = width")
    parser.add_argument("--image", help="optional path to a real image to filter")
    parser.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    parser.add_argument("--show", action="store_true", help="display figures interactively")
    parser.add_argument("--no-plots", action="store_true", help="run checks only")
    args = parser.parse_args(argv)

    bad = [s for s in args.sizes if s < 1 or s % 2 == 0]
    if bad:
        parser.error(f"kernel sizes must be positive and odd, got {bad}")
    device = torch.device(args.device)

    if not args.no_plots and not args.show:
        import matplotlib
        matplotlib.use("Agg")

    extra = load_image(args.image) if args.image else None
    all_ok = True
    for size in args.sizes:
        ok = run_checks(size, args.flip, args.padding, args.method, device)
        all_ok &= ok
        if ok and args.benchmark:
            benchmark(size, args.padding, device, args.bench_batch, args.bench_channels, args.bench_hw)
        if ok and not args.no_plots:
            plot_size(size, args.flip, args.padding, args.method, device, extra, args.out_dir, args.show)

    if args.show and not args.no_plots:
        import matplotlib.pyplot as plt
        plt.show()

    print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
