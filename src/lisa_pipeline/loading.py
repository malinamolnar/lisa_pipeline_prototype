"""Load LISA Data Challenge (Sangria) HDF5 files."""

import h5py
import numpy as np

FIELDS = ("t", "X", "Y", "Z")


def load_tdi(path, group="obs/tdi"):
    """Return (t, X, Y, Z) as float arrays.

    Handles a compound dataset with fields t, X, Y, Z, or a group holding
    separate datasets with those names.
    """
    with h5py.File(path, "r") as f:
        if group not in f:
            raise KeyError(f"{group!r} not found; top-level: {list(f)}")
        node = f[group]
        if isinstance(node, h5py.Dataset):
            data = node[()]
            return tuple(np.asarray(data[k], dtype=float).ravel() for k in FIELDS)
        return tuple(np.asarray(node[k][()], dtype=float).ravel() for k in FIELDS)


def to_aet(x, y, z):
    """Combine TDI X, Y, Z into the A, E, T channels."""
    a = (z - x) / np.sqrt(2)
    e = (x - 2 * y + z) / np.sqrt(6)
    t = (x + y + z) / np.sqrt(3)
    return a, e, t
