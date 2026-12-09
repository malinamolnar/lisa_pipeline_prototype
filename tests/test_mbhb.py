import numpy as np

from lisa_pipeline import mbhb


def test_chirp_frequency_rises_towards_merger():
    tau = np.array([86400.0 * 3, 86400.0, 3600.0])
    f = mbhb.chirp_frequency(tau, 1e5)
    assert np.all(np.diff(f) > 0)
    assert 1e-3 < f[1] < 3e-3  # ~1.6 mHz a day before merger for Mc = 1e5


def test_time_to_frequency_inverts_chirp_frequency():
    tau = 50000.0
    f = mbhb.chirp_frequency(tau, 3e5)
    assert np.isclose(mbhb.time_to_frequency(f, 3e5), tau)


def test_simulated_chirp_has_requested_snr_and_stops_at_merger():
    n, dt = 2**15, 5.0
    s = mbhb.simulate_chirp(n, dt, t_merge=0.7 * n * dt, mchirp_msun=1e5, snr=12.0)
    assert np.isclose(np.sum(s**2), 144.0)
    assert np.all(s[int(0.75 * n) :] == 0.0)


def test_chirp_outside_window_gives_zero_signal():
    s = mbhb.simulate_chirp(1024, 5.0, t_merge=-100.0, mchirp_msun=1e5, snr=10.0)
    assert not s.any()


def test_track_statistic_separates_chirp_from_noise():
    n, dt = 2**17, 5.0
    rng = np.random.default_rng(4)
    noise_stats = [
        mbhb.track_statistic(mbhb.spectrogram_image(rng.normal(size=n), dt))
        for _ in range(6)
    ]
    sig = mbhb.simulate_chirp(n, dt, 0.8 * n * dt, 1e5, snr=35.0)
    with_signal = mbhb.track_statistic(
        mbhb.spectrogram_image(rng.normal(size=n) + sig, dt)
    )
    assert with_signal > max(noise_stats) + 3 * np.std(noise_stats)


def test_make_dataset_shapes_and_labels():
    images, labels, snr = mbhb.make_dataset(12, seed=1)
    assert images.shape[0] == labels.shape[0] == snr.shape[0] == 12
    assert images.ndim == 3 and images.dtype == np.float32
    assert np.all(snr[labels == 0] == 0) and np.all(snr[labels == 1] >= 5)


def test_roc_auc_extremes():
    labels = np.array([0, 0, 1, 1])
    assert mbhb.roc_auc(np.array([0.1, 0.2, 0.8, 0.9]), labels) == 1.0
    assert mbhb.roc_auc(np.array([0.9, 0.8, 0.2, 0.1]), labels) == 0.0
