"""Merge per-chunk results into one candidate catalogue."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .provenance import build_provenance, write_json
from .search import RESULTS_DIR, load_meta

CANDIDATE_COLUMNS = (
    "chunk",
    "frequency_best",
    "frequency",
    "power",
    "snr",
    "noise",
    "f_refined",
    "fdot",
    "power_refined",
)


class IncompleteResultsError(RuntimeError):
    """Raised when chunk files are missing or come from different runs."""


def load_chunk_results(work_dir) -> list[dict]:
    files = sorted((Path(work_dir) / RESULTS_DIR).glob("chunk_*.json"))
    return sorted((json.loads(f.read_text()) for f in files), key=lambda r: r["chunk"])


def check_complete(results: list[dict]) -> None:
    """Every chunk of one run must be present, with identical parameters."""
    if not results:
        raise IncompleteResultsError("no chunk results found")
    n_chunks = results[0]["n_chunks"]
    first_params = results[0]["params"]
    for r in results:
        if r["n_chunks"] != n_chunks or r["params"] != first_params:
            raise IncompleteResultsError(
                "chunk files come from different runs; delete work/results "
                "and search again"
            )
    missing = sorted(set(range(n_chunks)) - {r["chunk"] for r in results})
    if missing:
        raise IncompleteResultsError(f"missing chunks: {missing}")


def merge(work_dir, out_csv, provenance_path=None) -> list[dict]:
    """Write the merged candidate CSV (and provenance JSON) and return rows."""
    results = load_chunk_results(work_dir)
    check_complete(results)

    rows = []
    for result in results:
        for cand in result["candidates"]:
            row = dict(cand)
            row["frequency_best"] = cand.get("f_refined", cand["frequency"])
            rows.append(row)
    rows.sort(key=lambda r: r["frequency_best"])

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CANDIDATE_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: ("" if row.get(k) is None else row[k]) for k in CANDIDATE_COLUMNS}
            )

    if provenance_path is not None:
        meta = load_meta(work_dir)
        runtimes = [r["runtime_s"] for r in results]
        write_json(
            provenance_path,
            build_provenance(
                stage="merge",
                input={k: meta[k] for k in ("input", "input_sha256", "channel")},
                preprocessing={
                    k: meta[k]
                    for k in ("pad", "window", "block", "f_low", "f_high", "dt")
                },
                search_params=results[0]["params"],
                devices=sorted({r["device"] for r in results}),
                nodes=sorted({r["node"] for r in results}),
                n_candidates=len(rows),
                chunk_runtime_total_s=sum(runtimes),
                chunk_runtime_max_s=max(runtimes),
            ),
        )
    return rows


def load_candidates_csv(path) -> list[dict]:
    """Read a candidate CSV, converting numeric fields to floats."""
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            row[key] = float(value) if value not in ("", None) else None
    return rows
