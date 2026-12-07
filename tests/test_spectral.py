import numpy as np
from scipy import signal

from lisa_pipeline.spectral import estimate_psd, sample_rate, time_frequency_map

FS = 0.2


def test_sample_rate():
    assert sample_rate(np.arange(100) * 5.0) == 0.2


def test_psd_peak_at_sine_frequency():
    t = np.arange(2**16) / FS
    f0 = 0.0123
    f, pxx = estimate_psd(np.sin(2 * np.pi * f0 * t), FS, nperseg=2**12)
    assert abs(f[np.argmax(pxx)] - f0) < 2 * (f[1] - f[0])


def test_spectrogram_ridge_follows_chirp():
    t = np.arange(2**16) / FS
    x = signal.chirp(t, f0=0.01, t1=t[-1], f1=0.05)
    f, _, sxx = time_frequency_map(x, FS, nperseg=2**11)
    ridge = f[np.argmax(sxx, axis=0)]
    assert ridge[0] < ridge[len(ridge) // 2] < ridge[-1]
