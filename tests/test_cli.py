import json

from lisa_pipeline.cli import build_parser, main, resolve_n_chunks


def test_demo_runs_end_to_end(tmp_path):
    out = tmp_path / "demo"
    code = main(
        ["demo", "--out", str(out), "--n-samples", "65536", "--n-sources", "10",
         "--block", "256", "--workers", "2", "--p-min", "80"]
    )  # fmt: skip
    assert code == 0
    metrics = json.loads((out / "results" / "metrics.json").read_text())
    assert metrics["n_truth"] == 10
    assert metrics["recall"] >= 0.9
    assert (out / "results" / "recovery.png").exists()
    assert (out / "results" / "provenance.json").exists()


def test_step_by_step_cli_matches_slurm_style_usage(tmp_path, monkeypatch):
    data, truth = tmp_path / "s.npz", tmp_path / "t.csv"
    work, results = tmp_path / "work", tmp_path / "res"
    main(["simulate", "--out", str(data), "--truth", str(truth),
          "--n-samples", "65536", "--n-sources", "6", "--p-min", "80"])  # fmt: skip
    main(["preprocess", "--input", str(data), "--work", str(work), "--block", "256"])
    # one "array task" per chunk, chunk index from the environment
    monkeypatch.setenv("SLURM_ARRAY_TASK_COUNT", "3")
    for task in range(3):
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", str(task))
        main(["search-chunk", "--work", str(work), "--refine"])
    main(["merge", "--work", str(work), "--out", str(results / "c.csv"),
          "--provenance", str(results / "p.json")])  # fmt: skip
    main(["evaluate", "--work", str(work), "--candidates", str(results / "c.csv"),
          "--truth", str(truth), "--out", str(results)])  # fmt: skip
    metrics = json.loads((results / "metrics.json").read_text())
    assert metrics["recall"] == 1.0
    prov = json.loads((results / "p.json").read_text())
    assert prov["search_params"]["n_chunks"] == 3


def test_n_chunks_defaults(monkeypatch):
    args = build_parser().parse_args(["search"])
    monkeypatch.delenv("SLURM_ARRAY_TASK_COUNT", raising=False)
    assert resolve_n_chunks(args) == 16
    monkeypatch.setenv("SLURM_ARRAY_TASK_COUNT", "32")
    assert resolve_n_chunks(args) == 32
    args = build_parser().parse_args(["search", "--n-chunks", "5"])
    assert resolve_n_chunks(args) == 5
