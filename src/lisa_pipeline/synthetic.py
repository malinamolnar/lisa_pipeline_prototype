"""Synthetic Sangria-like data: coloured Gaussian noise plus monochromatic sources.

This is a stand-in for the real LISA Data Challenge files so that the whole
pipeline can be developed, tested and benchmarked without a 3 GB download.
The noise shape and the sources are deliberately simplified.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

NOISE_KNEE_HZ = 1e-3  # noise PSD rises towards low frequency below this

TRUTH_COLUMNS = ("frequency", "fdot", "target_power", "amplitude", "phase")


def noise_shape(f):
    """Amplitude shape of the noise: PSD proportional to 1 + (knee/f)^2."""
    f = np.maximum(np.asarray(f, dtype=float), 1e-12)
    return np.sqrt(1.0 + (NOISE_KNEE_HZ / f) ** 2)


def coloured_noise(n: int, dt: float, sigma: float, rng) -> np.ndarray:
    """Gaussian noise whose PSD follows noise_shape() (white level sigma)."""
    spec = np.fft.rfft(rng.normal(0.0, sigma, n))
    freqs = np.fft.rfftfreq(n, dt)
    spec *= noise_shape(freqs)
    spec[0] = 0.0
    return np.fft.irfft(spec, n)


def make_catalog(
    n_sources: int,
    f_low: float,
    f_high: float,
    p_min: float,
    p_max: float,
    t_obs: float,
    fdot_range: float,
    rng,
) -> dict:
    """Draw a source catalogue with one source per equal-width frequency slot.

    target_power is the expected on-bin signal power in units of the local
    noise power (log-uniform between p_min and p_max). fdot is uniform in
    +-fdot_range in units of 1/t_obs^2.
    """
    edges = np.linspace(f_low, f_high, n_sources + 1)
    slot = edges[1] - edges[0]
    freq = edges[:-1] + slot * rng.uniform(0.1, 0.9, n_sources)
    power = np.exp(rng.uniform(np.log(p_min), np.log(p_max), n_sources))
    fdot = rng.uniform(-fdot_range, fdot_range, n_sources) / t_obs**2
    phase = rng.uniform(0, 2 * np.pi, n_sources)
    return {"frequency": freq, "fdot": fdot, "target_power": power, "phase": phase}


def amplitude_for_power(freq, power, n: int, sigma: float):
    """Sinusoid amplitude giving on-bin power `power` in local noise units."""
    return 2.0 * sigma * noise_shape(freq) * np.sqrt(power / n)


def simulate(
    n_samples: int = 2**19,
    dt: float = 5.0,
    n_sources: int = 60,
    f_low: float = 1e-3,
    f_high: float = 1e-2,
    p_min: float = 40.0,
    p_max: float = 400.0,
    fdot_range: float = 1.0,
    sigma: float = 1.0,
    seed: int = 0,
):
    """Return (t, x, truth) for coloured noise plus n_sources sinusoids."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) * dt
    t_obs = n_samples * dt
    x = coloured_noise(n_samples, dt, sigma, rng)

    truth = make_catalog(n_sources, f_low, f_high, p_min, p_max, t_obs, fdot_range, rng)
    amp = amplitude_for_power(
        truth["frequency"], truth["target_power"], n_samples, sigma
    )
    truth["amplitude"] = amp
    for f, fd, a, ph in zip(truth["frequency"], truth["fdot"], amp, truth["phase"]):
        x += a * np.sin(2 * np.pi * (f * t + 0.5 * fd * t**2) + ph)
    return t, x, truth


def save_simulation(path, t, x, truth, truth_path) -> None:
    """Write the series to .npz and the truth catalogue to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, t=t, X=x)
    save_truth(truth_path, truth)


def save_truth(path, truth) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(TRUTH_COLUMNS)
        for row in zip(*(truth[k] for k in TRUTH_COLUMNS)):
            writer.writerow([f"{v:.12e}" for v in row])


def load_truth(path) -> dict:
    """Read a truth CSV. Only the 'frequency' column is required."""
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "frequency" not in rows[0]:
        raise ValueError("truth CSV needs a 'frequency' column")
    out = {}
    for key in rows[0]:
        try:
            out[key] = np.array([float(r[key]) for r in rows])
        except ValueError:
            continue
    return out
