import json

import numpy as np
import pytest

from lisa_pipeline.benchmark import append_row, plot_benchmark, summarise
from lisa_pipeline.evaluate import evaluate, match, recall_by_power
from lisa_pipeline.merge import (
    IncompleteResultsError,
    load_candidates_csv,
    merge,
)
from lisa_pipeline.parallel import clean_results, run_serial
from lisa_pipeline.provenance import build_provenance, sha256_file
from lisa_pipeline.search import SearchParams, chunk_file


def test_merge_writes_sorted_catalogue_and_provenance(workspace, tmp_path):
    clean_results(workspace["work"])
    run_serial(workspace["work"], SearchParams(n_chunks=4, refine=True))
    rows = merge(workspace["work"], tmp_path / "c.csv", tmp_path / "prov.json")
    freqs = [r["frequency_best"] for r in rows]
    assert freqs == sorted(freqs)
    loaded = load_candidates_csv(tmp_path / "c.csv")
    assert len(loaded) == len(rows) >= 8
    prov = json.loads((tmp_path / "prov.json").read_text())
    assert prov["input"]["input_sha256"] == sha256_file(workspace["data"])
    assert prov["search_params"]["n_chunks"] == 4
    assert "commit" in prov["git"]


def test_merge_detects_missing_chunk(workspace, tmp_path):
    clean_results(workspace["work"])
    run_serial(workspace["work"], SearchParams(n_chunks=4))
    chunk_file(workspace["work"], 2).unlink()
    with pytest.raises(IncompleteResultsError, match=r"\[2\]"):
        merge(workspace["work"], tmp_path / "c.csv")


def test_merge_detects_stale_chunks_from_another_run(workspace, tmp_path):
    clean_results(workspace["work"])
    run_serial(workspace["work"], SearchParams(n_chunks=4))
    run_serial(workspace["work"], SearchParams(n_chunks=2))  # overwrites 0, 1
    with pytest.raises(IncompleteResultsError, match="different runs"):
        merge(workspace["work"], tmp_path / "c.csv")


def test_merge_without_results_raises(tmp_path, workspace):
    clean_results(workspace["work"])
    with pytest.raises(IncompleteResultsError):
        merge(workspace["work"], tmp_path / "c.csv")


def test_match_and_metrics_on_handmade_example():
    truth = {
        "frequency": np.array([1.0, 2.0, 3.0, 4.0]),
        "target_power": np.array([20.0, 50.0, 100.0, 300.0]),
    }
    candidates = [1.001, 2.5, 3.0005, 9.0]  # 2.0 and 4.0 missed; two false
    metrics, recovered = evaluate(candidates, truth, tol_hz=0.01)
    assert recovered.tolist() == [True, False, True, False]
    assert metrics["n_recovered"] == 2
    assert metrics["n_false"] == 2
    assert metrics["recall"] == 0.5
    by_power = {row["power_low"]: row["recall"] for row in metrics["recall_by_power"]}
    assert by_power[0.0] == 1.0 and by_power[240.0] == 0.0


def test_match_handles_empty_inputs():
    recovered, matched = match([], [1.0, 2.0], 0.1)
    assert not recovered.any() and matched.size == 0
    assert recall_by_power(np.array([10.0]), np.array([True]))[0]["recall"] == 1.0


def test_provenance_contains_environment():
    record = build_provenance(stage="test")
    assert record["stage"] == "test"
    assert {"python", "numpy", "scipy"} <= set(record["environment"])


def test_benchmark_summary_and_plot(tmp_path):
    csv_path = tmp_path / "b.csv"
    for backend, workers, secs in [
        ("serial", 1, 10.0),
        ("serial", 1, 10.0),
        ("processes", 2, 5.5),
        ("processes", 4, 3.0),
    ]:
        append_row(csv_path, backend, workers, 0, secs)
    rows = {(r["backend"], r["workers"]): r for r in summarise(csv_path)}
    assert rows[("processes", 2)]["speedup"] == pytest.approx(10 / 5.5)
    assert rows[("processes", 4)]["efficiency"] == pytest.approx(10 / 3 / 4)
    plot_benchmark(csv_path, tmp_path / "scaling.png")
    assert (tmp_path / "scaling.png").stat().st_size > 0
