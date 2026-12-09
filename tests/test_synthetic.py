import numpy as np
import pytest

from lisa_pipeline import synthetic
from lisa_pipeline.dataio import load_series, regular_step


def test_catalog_has_separated_sources_in_band():
    rng = np.random.default_rng(0)
    cat = synthetic.make_catalog(30, 1e-3, 1e-2, 40, 400, 1e6, 1.0, rng)
    f = cat["frequency"]
    assert np.all((f > 1e-3) & (f < 1e-2))
    assert np.min(np.diff(np.sort(f))) > 0.1 * (9e-3 / 30)
    assert np.all((cat["target_power"] >= 40) & (cat["target_power"] <= 400))


def test_noise_has_expected_colour():
    rng = np.random.default_rng(1)
    x = synthetic.coloured_noise(2**18, 5.0, 1.0, rng)
    freqs = np.fft.rfftfreq(len(x), 5.0)
    power = np.abs(np.fft.rfft(x)) ** 2
    low = power[(freqs > 2e-4) & (freqs < 4e-4)].mean()
    high = power[(freqs > 2e-2) & (freqs < 4e-2)].mean()
    assert low > 5 * high  # PSD rises towards low frequency


def test_injected_power_matches_target():
    """A noise-free source gives on-bin power of target_power x noise level."""
    n, dt, sigma = 2**16, 5.0, 1.0
    f = 100 / (n * dt)  # exactly on a Fourier bin
    amp = synthetic.amplitude_for_power(f, 100.0, n, sigma)
    t = np.arange(n) * dt
    x = amp * np.sin(2 * np.pi * f * t)
    power = np.abs(np.fft.rfft(x)) ** 2
    local_noise = n * sigma**2 * synthetic.noise_shape(f) ** 2
    assert power.max() / local_noise == pytest.approx(100.0, rel=1e-3)


def test_simulation_round_trip(tmp_path):
    t, x, truth = synthetic.simulate(n_samples=2**12, n_sources=4, seed=2)
    synthetic.save_simulation(tmp_path / "s.npz", t, x, truth, tmp_path / "t.csv")
    t2, x2 = load_series(tmp_path / "s.npz")
    np.testing.assert_allclose(x2, x)
    assert regular_step(t2) == pytest.approx(5.0)
    loaded = synthetic.load_truth(tmp_path / "t.csv")
    np.testing.assert_allclose(loaded["frequency"], truth["frequency"], rtol=1e-9)


def test_irregular_sampling_is_rejected():
    t = np.arange(100) * 5.0
    t[50] += 1.0
    with pytest.raises(ValueError):
        regular_step(t)
