"""Numerical kernels that run on NumPy (CPU) or CuPy (GPU).

Every function takes an array module `xp`, so the same code serves both
devices. CuPy is only imported when the GPU is requested.
"""

from __future__ import annotations

import math

import numpy as np

LN2 = math.log(2.0)


def get_xp(device: str = "cpu"):
    """Return the array module for a device: numpy for 'cpu', cupy for 'gpu'."""
    if device == "cpu":
        return np
    if device == "gpu":
        try:
            import cupy
        except ImportError as exc:
            raise RuntimeError(
                "device 'gpu' needs CuPy (pip install cupy-cuda12x) and an NVIDIA GPU"
            ) from exc
        return cupy
    raise ValueError("device must be 'cpu' or 'gpu'")


def to_numpy(array):
    """Copy a NumPy or CuPy array to a NumPy array."""
    return array.get() if hasattr(array, "get") else np.asarray(array)


def local_noise(power, block: int, xp=np):
    """Estimate the local mean noise power for every bin.

    The power is split into blocks of `block` bins (aligned to the start of
    the array). The median of each block, divided by ln 2, estimates the
    mean of exponentially distributed noise power and is robust against
    narrow lines. Block medians are interpolated linearly between block
    centres.
    """
    p = xp.asarray(power)
    n = int(p.shape[0])
    n_blocks = -(-n // block)
    padding = n_blocks * block - n
    if padding:
        p = xp.concatenate([p, xp.full(padding, xp.nan)])
    medians = xp.nanmedian(p.reshape(n_blocks, block), axis=1)

    starts = xp.arange(n_blocks) * block
    lengths = xp.minimum(block, n - starts)
    centres = starts + lengths / 2.0
    positions = xp.arange(n) + 0.5
    noise = xp.interp(positions, centres, medians) / LN2
    return xp.maximum(noise, 1e-300)


def normalised_power(power, block: int, xp=np):
    """Return (power / local noise, local noise) as NumPy arrays."""
    p = xp.asarray(power)
    noise = local_noise(p, block, xp)
    return to_numpy(p / noise), to_numpy(noise)
