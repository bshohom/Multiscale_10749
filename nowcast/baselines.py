"""Classical nowcasting baselines.

persistence   the last observed frame, unchanged, at every lead time (Eulerian persistence)
optflow       Lagrangian persistence: estimate a motion field from the last frames with pyramidal
              Lucas-Kanade optical flow, then advect the last frame along it with a backward
              semi-Lagrangian scheme. This discretely solves the advection equation
              dpsi/dt + u . grad(psi) = 0 with a frozen velocity field u, i.e. it assumes storms move
              but neither grow, decay nor rotate (Germann & Zawadzki 2002). Implementation: pySTEPS
              (Pulkkinen et al. 2019), motion.LK + extrapolation.semilagrangian, default settings.

Both take (N, 13, H, W) and return (N, 12, H, W) in pixel units (0-255).
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

os.environ.setdefault("PYSTEPS_CONFIG", "")  # silence pySTEPS' config banner where possible

OPTFLOW_FRAMES = 4  # input frames used to estimate motion


def persistence(x, out_len=12):
    return x[:, -1:].expand(-1, out_len, -1, -1).clone()


def _optflow_one(args):
    frames, out_len = args
    from pysteps import extrapolation, motion
    frames = frames.astype(np.float64)
    if frames[-1].max() <= 0:
        return np.zeros((out_len,) + frames.shape[1:], np.float32)
    velocity = motion.get_method("LK")(frames, verbose=False)
    fc = extrapolation.get_method("semilagrangian")(frames[-1], velocity, out_len)
    return np.nan_to_num(fc, nan=0.0).clip(0, 255).astype(np.float32)  # nan: advected in from outside


class OpticalFlow:
    """Callable (N, 13, H, W) -> (N, 12, H, W) on the CPU, parallel over samples."""

    def __init__(self, out_len=12, workers=None):
        self.out_len = out_len
        self.pool = ProcessPoolExecutor(workers or max(1, (os.cpu_count() or 2) - 2))

    def __call__(self, x):
        frames = x[:, -OPTFLOW_FRAMES:].cpu().numpy()
        out = list(self.pool.map(_optflow_one, [(f, self.out_len) for f in frames]))
        return torch.from_numpy(np.stack(out))

    def close(self):
        self.pool.shutdown()
