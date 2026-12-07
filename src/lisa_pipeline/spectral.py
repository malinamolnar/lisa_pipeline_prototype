"""Spectral estimates for evenly sampled time series."""

import numpy as np
from scipy import signal


def sample_rate(t):
    """Sampling frequency in Hz from a time array in seconds."""
    return 1.0 / np.median(np.diff(t))


def estimate_psd(x, fs, nperseg=2**18):
    """Welch power spectral density estimate."""
    return signal.welch(x, fs=fs, nperseg=nperseg, window="hann")


def time_frequency_map(x, fs, nperseg=2**14):
    """Spectrogram with 50% overlap. Returns (freqs, times, power)."""
    return signal.spectrogram(
        x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, window="hann"
    )
