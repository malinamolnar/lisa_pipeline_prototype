"""Execution backends for the chunked search.

serial     one process, chunks one after another
processes  a local pool of worker processes
mpi        chunks distributed round-robin over MPI ranks (mpi4py)

Slurm job arrays do not need a backend here: each array task runs
`lisa-pipeline search-chunk`, which calls search_and_save() for one chunk.
"""

from __future__ import annotations

import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .search import RESULTS_DIR, SearchParams, search_and_save


def clean_results(work_dir) -> None:
    """Remove stale chunk files from a previous run."""
    shutil.rmtree(Path(work_dir) / RESULTS_DIR, ignore_errors=True)


def run_serial(work_dir, params: SearchParams, device: str = "cpu"):
    return [
        search_and_save(work_dir, chunk, params, device)
        for chunk in range(params.n_chunks)
    ]


def run_processes(work_dir, params: SearchParams, workers: int, device="cpu"):
    if workers < 1:
        raise ValueError("workers must be at least 1")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(search_and_save, work_dir, chunk, params, device)
            for chunk in range(params.n_chunks)
        ]
        return [future.result() for future in futures]


def chunks_for_rank(n_chunks: int, rank: int, size: int) -> list[int]:
    """Round-robin assignment of chunks to an MPI rank."""
    if size < 1 or not 0 <= rank < size:
        raise ValueError("need size >= 1 and 0 <= rank < size")
    return list(range(rank, n_chunks, size))


def run_mpi(work_dir, params: SearchParams, device: str = "cpu", comm=None):
    """Run this rank's chunks; rank 0 returns all results, others return None."""
    if comm is None:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    local = [
        search_and_save(work_dir, chunk, params, device)
        for chunk in chunks_for_rank(params.n_chunks, rank, size)
    ]
    gathered = comm.gather(local, root=0)
    if rank != 0:
        return None
    flat = [result for part in gathered for result in part]
    return sorted(flat, key=lambda r: r["chunk"])
