"""Print the group/dataset structure of an HDF5 file."""

import sys

import h5py


def describe(name, obj):
    if isinstance(obj, h5py.Dataset):
        print(f"{name}  dataset  shape={obj.shape}  dtype={obj.dtype}")
    else:
        print(f"{name}/  group")


with h5py.File(sys.argv[1], "r") as f:
    f.visititems(describe)
