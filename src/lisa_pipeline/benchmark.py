"""Strong-scaling benchmark of the chunked search."""

from __future__ import annotations

import csv
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .parallel import clean_results, run_processes, run_serial
from .provenance import write_json
from .search import SearchParams

FIELDS = ("backend", "workers", "repeat", "seconds")


def append_row(csv_path, backend: str, workers: int, repeat: int, seconds: float):
    """Append one timing row (used by MPI and Slurm runs, one size per call)."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(FIELDS)
        writer.writerow([backend, workers, repeat, f"{seconds:.6f}"])


def run_benchmark(
    work_dir,
    params: SearchParams,
    workers: list[int],
    repeats: int,
    out_csv,
    device: str = "cpu",
):
    """Time the serial backend and the process pool for each worker count."""
    out_csv = Path(out_csv)
    if out_csv.exists():
        out_csv.unlink()

    plan = [("serial", 1)] + [("processes", w) for w in workers]
    for backend, w in plan:
        for repeat in range(repeats):
            clean_results(work_dir)
            start = time.perf_counter()
            if backend == "serial":
                run_serial(work_dir, params, device)
            else:
                run_processes(work_dir, params, w, device)
            append_row(out_csv, backend, w, repeat, time.perf_counter() - start)

    write_json(
        out_csv.with_suffix(".json"),
        {
            "cpu_count": os.cpu_count(),
            "device": device,
            "workers": workers,
            "repeats": repeats,
            "n_chunks": params.n_chunks,
            "refine": params.refine,
        },
    )


def summarise(csv_path) -> list[dict]:
    """Mean time, speedup and efficiency per (backend, workers)."""
    groups = defaultdict(list)
    with open(csv_path, newline="") as handle:
        for row in csv.DictReader(handle):
            groups[(row["backend"], int(row["workers"]))].append(float(row["seconds"]))
    if ("serial", 1) in groups:
        base = float(np.mean(groups[("serial", 1)]))
    else:
        base = float(np.mean(next(iter(groups.values()))))

    rows = []
    for (backend, workers), times in sorted(groups.items()):
        mean = float(np.mean(times))
        rows.append(
            {
                "backend": backend,
                "workers": workers,
                "n": len(times),
                "mean_s": mean,
                "std_s": float(np.std(times)),
                "speedup": base / mean,
                "efficiency": base / mean / workers,
            }
        )
    return rows


def plot_benchmark(csv_path, out_png) -> list[dict]:
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    rows = summarise(csv_path)
    backends = sorted({r["backend"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    max_workers = max(r["workers"] for r in rows)
    for backend in backends:
        sel = [r for r in rows if r["backend"] == backend]
        w = [r["workers"] for r in sel]
        axes[0].errorbar(
            w,
            [r["speedup"] for r in sel],
            yerr=[r["std_s"] / r["mean_s"] * r["speedup"] for r in sel],
            marker="o",
            label=backend,
        )
        axes[1].plot(w, [r["efficiency"] for r in sel], marker="o", label=backend)
    axes[0].plot([1, max_workers], [1, max_workers], "k--", lw=0.8, label="ideal")
    axes[0].set(xlabel="workers", ylabel="speedup vs serial", title="Strong scaling")
    axes[1].axhline(1.0, color="k", ls="--", lw=0.8)
    axes[1].set(xlabel="workers", ylabel="parallel efficiency", ylim=(0, 1.3))
    axes[1].set_title("Efficiency")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return rows
