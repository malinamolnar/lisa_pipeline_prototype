import h5py
import numpy as np
import pytest

from lisa_pipeline.loading import load_tdi, to_aet

DTYPE = [("t", "f8"), ("X", "f8"), ("Y", "f8"), ("Z", "f8")]


def _arrays(n=16):
    t = np.arange(n) * 5.0
    return t, np.sin(t), np.cos(t), t / 100


def test_load_compound_dataset(tmp_path):
    t, x, y, z = _arrays()
    data = np.zeros(len(t), dtype=DTYPE)
    data["t"], data["X"], data["Y"], data["Z"] = t, x, y, z
    path = tmp_path / "compound.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("obs/tdi", data=data)
    loaded = load_tdi(path)
    for got, want in zip(loaded, (t, x, y, z)):
        np.testing.assert_allclose(got, want)


def test_load_group_of_datasets(tmp_path):
    arrays = _arrays()
    path = tmp_path / "group.h5"
    with h5py.File(path, "w") as f:
        grp = f.create_group("obs/tdi")
        for name, arr in zip(("t", "X", "Y", "Z"), arrays):
            grp.create_dataset(name, data=arr)
    loaded = load_tdi(path)
    for got, want in zip(loaded, arrays):
        np.testing.assert_allclose(got, want)


def test_missing_group_raises(tmp_path):
    path = tmp_path / "empty.h5"
    with h5py.File(path, "w") as f:
        f.create_group("other")
    with pytest.raises(KeyError):
        load_tdi(path)


def test_aet_of_equal_channels():
    c = np.full(8, 2.0)
    a, e, t = to_aet(c, c, c)
    assert np.allclose(a, 0)
    assert np.allclose(e, 0)
    assert np.allclose(t, 2.0 * np.sqrt(3))
