import numpy as np
import pytest

from lisa_pipeline.parallel import (
    chunks_for_rank,
    clean_results,
    run_mpi,
    run_processes,
    run_serial,
)
from lisa_pipeline.search import SearchParams


def _key(results):
    return [
        (r["chunk"], [round(c["frequency"], 12) for c in r["candidates"]])
        for r in sorted(results, key=lambda r: r["chunk"])
    ]


def test_processes_match_serial(workspace):
    params = SearchParams(n_chunks=6, refine=True)
    clean_results(workspace["work"])
    serial = run_serial(workspace["work"], params)
    clean_results(workspace["work"])
    parallel = run_processes(workspace["work"], params, workers=2)
    assert _key(parallel) == _key(serial)


def test_processes_reject_zero_workers(workspace):
    with pytest.raises(ValueError):
        run_processes(workspace["work"], SearchParams(n_chunks=2), workers=0)


@pytest.mark.parametrize("n_chunks,size", [(8, 3), (5, 8), (16, 4), (1, 1)])
def test_rank_assignment_partitions_chunks(n_chunks, size):
    parts = [chunks_for_rank(n_chunks, rank, size) for rank in range(size)]
    flat = sorted(c for part in parts for c in part)
    assert flat == list(range(n_chunks))


def test_rank_assignment_validates_input():
    with pytest.raises(ValueError):
        chunks_for_rank(8, 3, 3)


class _FakeComm:
    """Single-rank stand-in for an MPI communicator."""

    def Get_rank(self):
        return 0

    def Get_size(self):
        return 1

    def gather(self, obj, root=0):
        return [obj]


def test_mpi_backend_logic_with_fake_communicator(workspace):
    params = SearchParams(n_chunks=4)
    clean_results(workspace["work"])
    expected = run_serial(workspace["work"], params)
    clean_results(workspace["work"])
    got = run_mpi(workspace["work"], params, comm=_FakeComm())
    assert _key(got) == _key(expected)
    assert np.isfinite([r["runtime_s"] for r in got]).all()
