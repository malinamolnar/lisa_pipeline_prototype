"""Read evenly sampled time series from .npz (synthetic) or HDF5 (Sangria)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

CHANNELS = ("X", "Y", "Z", "A", "E", "T")


def load_series(path, channel: str = "X"):
    """Return (t, x) as float64 arrays for one channel.

    .npz files need a "t" array and a channel array ("X", ...). If the
    requested channel is absent but the file holds exactly one other array,
    that array is used. HDF5 files go through lisa_pipeline.loading.
    """
    path = Path(path)
    if channel not in CHANNELS:
        raise ValueError(f"channel must be one of {CHANNELS}")

    if path.suffix == ".npz":
        with np.load(path) as data:
            t = np.asarray(data["t"], dtype=float)
            if channel in data.files:
                x = data[channel]
            else:
                others = [k for k in data.files if k != "t"]
                if len(others) != 1:
                    raise KeyError(f"channel {channel!r} not in {data.files}")
                x = data[others[0]]
        return t, np.asarray(x, dtype=float)

    if path.suffix in {".h5", ".hdf5"}:
        from .loading import load_tdi, to_aet

        t, x, y, z = load_tdi(path)
        a, e, tt = to_aet(x, y, z)
        channels = {"X": x, "Y": y, "Z": z, "A": a, "E": e, "T": tt}
        return t, channels[channel]

    raise ValueError(f"unsupported file type: {path.suffix}")


def regular_step(t, rtol: float = 1e-3) -> float:
    """Return the sampling interval, raising if sampling is irregular."""
    steps = np.diff(t)
    dt = float(np.median(steps))
    if dt <= 0 or np.max(np.abs(steps - dt)) > rtol * dt:
        raise ValueError("time axis is not regularly sampled")
    return dt
