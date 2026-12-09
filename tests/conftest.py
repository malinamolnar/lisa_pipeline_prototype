"""Shared fixtures: a small synthetic dataset, preprocessed once per session."""

import pytest

from lisa_pipeline import synthetic
from lisa_pipeline.search import preprocess

N_SAMPLES = 2**16
BLOCK = 256


@pytest.fixture(scope="session")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("lisa")
    t, x, truth = synthetic.simulate(
        n_samples=N_SAMPLES,
        n_sources=8,
        p_min=80.0,
        p_max=300.0,
        fdot_range=1.0,
        seed=3,
    )
    data = root / "synthetic.npz"
    truth_csv = root / "truth.csv"
    synthetic.save_simulation(data, t, x, truth, truth_csv)
    work = root / "work"
    meta = preprocess(data, work, 1e-3, 1e-2, block=BLOCK)
    return {
        "root": root,
        "data": data,
        "truth_csv": truth_csv,
        "truth": synthetic.load_truth(truth_csv),
        "work": work,
        "meta": meta,
    }
