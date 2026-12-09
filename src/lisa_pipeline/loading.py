"""Load LISA Data Challenge (Sangria) HDF5 files."""

import h5py
import numpy as np

FIELDS = ("t", "X", "Y", "Z")


def _has_fields(obj):
    if isinstance(obj, h5py.Dataset):
        names = obj.dtype.names
        return names is not None and set(FIELDS) <= set(names)
    return set(FIELDS) <= set(obj.keys())


def find_tdi_groups(path):
    """Return names of all nodes holding t, X, Y, Z (as fields or members)."""
    found = []

    def visit(name, obj):
        if _has_fields(obj):
            found.append(name)

    with h5py.File(path, "r") as f:
        f.visititems(visit)
    return found


def load_tdi(path, group=None):
    """Return (t, X, Y, Z) as float arrays.

    If group is None, the node is auto-detected, preferring names that start
    with "obs". The node may be a compound dataset with fields t, X, Y, Z or
    a group holding separate datasets with those names.
    """
    if group is None:
        candidates = find_tdi_groups(path)
        if not candidates:
            raise KeyError("no node with fields t, X, Y, Z found in file")
        observed = [c for c in candidates if c.startswith("obs")]
        group = (observed or candidates)[0]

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
