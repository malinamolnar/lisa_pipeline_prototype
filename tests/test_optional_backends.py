"""Checks for the optional GPU and PyTorch paths (skipped when not installed)."""

import numpy as np
import pytest

from lisa_pipeline import kernels, mbhb


def test_gpu_device_without_cupy_gives_clear_error():
    try:
        import cupy  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="CuPy"):
            kernels.get_xp("gpu")
    else:
        assert kernels.get_xp("gpu") is cupy


def test_unknown_device_is_rejected():
    with pytest.raises(ValueError):
        kernels.get_xp("tpu")


def test_cpu_normalisation_matches_numpy_module():
    rng = np.random.default_rng(0)
    power = rng.exponential(1.0, 4096)
    a, _ = kernels.normalised_power(power, 256, np)
    b, _ = kernels.normalised_power(power, 256, kernels.get_xp("cpu"))
    np.testing.assert_array_equal(a, b)


def test_cnn_trains_and_predicts_on_tiny_dataset():
    pytest.importorskip("torch")
    from lisa_pipeline import mbhb_cnn

    images, labels, _ = mbhb.make_dataset(16, seed=0)
    model = mbhb_cnn.train_cnn(images, labels, epochs=1, batch=8)
    scores = mbhb_cnn.predict_cnn(model, images)
    assert scores.shape == (16,)
    assert np.all((scores >= 0) & (scores <= 1))
