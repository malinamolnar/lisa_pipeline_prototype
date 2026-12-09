"""Matched-filter refinement of a candidate over frequency and frequency drift.

The periodogram search finds where a signal is; this step fits it. For one
candidate the data are heterodyned to the candidate frequency, block-summed
(decimated), and a small grid of residual frequencies and frequency
derivatives is evaluated. The statistic is the squared modulus of the
demodulated sum, in units of the local noise power, so it is directly
comparable to the periodogram statistic.

The cost per candidate is O(N) in the number of samples, which makes this the
expensive, embarrassingly parallel part of the pipeline.
"""

from __future__ import annotations

import numpy as np

from .kernels import to_numpy


def demodulate(x, dt: float, f0: float, decim: int, window=None, xp=np):
    """Heterodyne x to f0 and sum blocks of `decim` samples.

    Returns the block sums z (complex) such that z.sum() is the Fourier
    amplitude of the (windowed) data at f0 and at t = k*dt.
    """
    n_use = (len(x) // decim) * decim
    segment = decim * 16384
    pieces = []
    for start in range(0, n_use, segment):
        stop = min(start + segment, n_use)
        chunk = xp.asarray(np.asarray(x[start:stop], dtype=float))
        if window is not None:
            chunk = chunk * xp.asarray(window[start:stop])
        t = xp.arange(start, stop) * dt
        y = chunk * xp.exp(-2j * np.pi * f0 * t)
        pieces.append(y.reshape(-1, decim).sum(axis=1))
    return xp.concatenate(pieces)


def refine_candidate(
    x,
    dt: float,
    f0: float,
    noise: float,
    *,
    half_width_hz: float,
    n_df: int,
    fdot_max: float,
    n_fdot: int,
    decim: int = 128,
    window=None,
    xp=np,
) -> dict:
    """Maximise the matched-filter statistic over a (df, fdot) grid.

    The model is exp(2*pi*i*(f*t + 0.5*fdot*t^2)) with t measured from the
    start of the series, so the returned frequency is that at t = 0.
    """
    z = demodulate(x, dt, f0, decim, window, xp)
    tau = (xp.arange(z.shape[0]) + 0.5) * decim * dt
    offsets = xp.linspace(-half_width_hz, half_width_hz, n_df)
    fdots = xp.linspace(-fdot_max, fdot_max, n_fdot)

    basis = xp.exp(-2j * np.pi * xp.outer(offsets, tau))
    best = (-1.0, 0.0, 0.0)
    for fdot in to_numpy(fdots):
        weights = z * xp.exp(-1j * np.pi * float(fdot) * tau**2)
        stat = xp.abs(basis @ weights) ** 2 / noise
        stat_np = to_numpy(stat)
        k = int(np.argmax(stat_np))
        if stat_np[k] > best[0]:
            best = (float(stat_np[k]), float(to_numpy(offsets)[k]), float(fdot))
    power, offset, fdot = best
    return {"f_refined": f0 + offset, "fdot": fdot, "power_refined": power}
