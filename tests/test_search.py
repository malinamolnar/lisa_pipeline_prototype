import numpy as np
import pytest

from lisa_pipeline import kernels
from lisa_pipeline.evaluate import evaluate
from lisa_pipeline.parallel import clean_results, run_serial
from lisa_pipeline.search import SearchParams, preprocess


def _frequencies(results, key="frequency"):
    return sorted(c[key] for r in results for c in r["candidates"])


def test_local_noise_is_robust_to_a_line():
    rng = np.random.default_rng(0)
    power = rng.exponential(2.0, 4096)
    power[1000] = 1e6
    noise = kernels.local_noise(power, 256)
    assert noise[1000] == pytest.approx(2.0, rel=0.3)
    assert np.median(noise) == pytest.approx(2.0, rel=0.1)


def test_normalised_power_of_noise_has_unit_mean():
    rng = np.random.default_rng(1)
    norm, _ = kernels.normalised_power(rng.exponential(5.0, 2**15), 512)
    assert norm.mean() == pytest.approx(1.0, rel=0.05)


def test_search_recovers_injected_sources(workspace):
    clean_results(workspace["work"])
    results = run_serial(workspace["work"], SearchParams(n_chunks=1))
    freqs = _frequencies(results)
    metrics, _ = evaluate(freqs, workspace["truth"], 2 * workspace["meta"]["df_res"])
    assert metrics["recall"] == 1.0
    assert metrics["n_false"] == 0


def test_chunking_does_not_change_results(workspace):
    """Guard regions make chunked and unchunked searches identical."""
    found = {}
    for n_chunks in (1, 7, 16):
        clean_results(workspace["work"])
        results = run_serial(workspace["work"], SearchParams(n_chunks=n_chunks))
        found[n_chunks] = _frequencies(results)
    assert len(found[1]) >= 8
    np.testing.assert_allclose(found[7], found[1])
    np.testing.assert_allclose(found[16], found[1])


def test_refinement_improves_frequency_and_finds_drift(workspace):
    clean_results(workspace["work"])
    results = run_serial(workspace["work"], SearchParams(n_chunks=4, refine=True))
    truth, meta = workspace["truth"], workspace["meta"]
    unit = 1.0 / meta["t_obs"] ** 2
    cands = [c for r in results for c in r["candidates"]]
    assert len(cands) >= 8
    for f, fdot in zip(truth["frequency"], truth["fdot"]):
        best = min(cands, key=lambda c: abs(c["f_refined"] - f))
        assert abs(best["f_refined"] - f) < 0.5 * meta["df_res"]
        assert abs(best["fdot"] - fdot) <= 1.0 * unit
        assert best["power_refined"] >= 0.8 * best["power"]


def test_hann_window_search_runs(workspace, tmp_path):
    work = tmp_path / "hann"
    preprocess(workspace["data"], work, 1e-3, 1e-2, window="hann", block=256)
    results = run_serial(work, SearchParams(n_chunks=2, refine=True))
    metrics, _ = evaluate(
        _frequencies(results, "frequency"),
        workspace["truth"],
        3 * workspace["meta"]["df_res"],
    )
    assert metrics["recall"] >= 0.75


def test_preprocess_rejects_band_above_nyquist(workspace, tmp_path):
    with pytest.raises(ValueError):
        preprocess(workspace["data"], tmp_path / "w", 1e-3, 0.2)
