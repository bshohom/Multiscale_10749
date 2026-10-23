"""Scale diagnostics for 2-D fields."""
import numpy as np


def radial_spectrum(arr, dx_km):
    """Isotropic power spectrum of a 2-D field: mean removed, Hann-windowed, summed over wavenumber rings.

    Returns (wavenumber [cycles/km], power) at ring centres from the domain scale up to the grid limit 1/(2dx).
    """
    f = np.nan_to_num(np.asarray(arr, float) - np.nanmean(arr))
    ny, nx = f.shape
    win = np.outer(np.hanning(ny), np.hanning(nx))
    power = np.abs(np.fft.fft2(f * win)) ** 2 / (win ** 2).sum()
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(ny, dx_km), np.fft.fftfreq(nx, dx_km), indexing="ij"))
    dk = 1 / (dx_km * min(nx, ny))
    edges = np.arange(dk / 2, 1 / (2 * dx_km) + dk, dk)
    return 0.5 * (edges[1:] + edges[:-1]), np.histogram(k, edges, weights=power)[0]
