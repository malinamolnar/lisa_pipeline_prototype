import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from lisa_pipeline.dataio import load_series  # noqa: E402
from lisa_pipeline.loading import find_tdi_groups, load_tdi, to_aet  # noqa: E402

DTYPE = [("t", "f8"), ("X", "f8"), ("Y", "f8"), ("Z", "f8")]


def _arrays(n=16):
    t = np.arange(n) * 5.0
    return t, np.sin(t), np.cos(t), t / 100


def _compound(arrays):
    t, x, y, z = arrays
    data = np.zeros(len(t), dtype=DTYPE)
    data["t"], data["X"], data["Y"], data["Z"] = t, x, y, z
    return data


def test_load_compound_dataset_explicit_group(tmp_path):
    arrays = _arrays()
    path = tmp_path / "compound.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("obs/tdi", data=_compound(arrays))
    for got, want in zip(load_tdi(path, "obs/tdi"), arrays):
        np.testing.assert_allclose(got, want)


def test_load_group_of_datasets(tmp_path):
    arrays = _arrays()
    path = tmp_path / "group.h5"
    with h5py.File(path, "w") as f:
        grp = f.create_group("obs/tdi")
        for name, arr in zip(("t", "X", "Y", "Z"), arrays):
            grp.create_dataset(name, data=arr)
    for got, want in zip(load_tdi(path), arrays):
        np.testing.assert_allclose(got, want)


def test_auto_detect_prefers_observed_data(tmp_path):
    observed = _arrays()
    other = tuple(2 * a for a in observed)
    path = tmp_path / "multi.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("clean/tdi", data=_compound(other))
        f.create_dataset("obs/tdi", data=_compound(observed))
    assert set(find_tdi_groups(path)) == {"clean/tdi", "obs/tdi"}
    for got, want in zip(load_tdi(path), observed):
        np.testing.assert_allclose(got, want)


def test_no_tdi_raises(tmp_path):
    path = tmp_path / "empty.h5"
    with h5py.File(path, "w") as f:
        f.create_group("other")
    with pytest.raises(KeyError):
        load_tdi(path)


def test_wrong_explicit_group_raises(tmp_path):
    path = tmp_path / "wrong.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("obs/tdi", data=_compound(_arrays()))
    with pytest.raises(KeyError):
        load_tdi(path, "does/not/exist")


def test_aet_of_equal_channels():
    c = np.full(8, 2.0)
    a, e, t = to_aet(c, c, c)
    assert np.allclose(a, 0)
    assert np.allclose(e, 0)
    assert np.allclose(t, 2.0 * np.sqrt(3))


def test_load_series_from_h5_channels(tmp_path):
    arrays = _arrays()
    path = tmp_path / "series.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("obs/tdi", data=_compound(arrays))
    t, x = load_series(path, "X")
    np.testing.assert_allclose(x, arrays[1])
    _, a = load_series(path, "A")
    np.testing.assert_allclose(a, (arrays[3] - arrays[1]) / np.sqrt(2))
