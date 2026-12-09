import pytest

from lisa_pipeline.chunking import chunk_bounds


def test_single_chunk_covers_whole_band():
    assert chunk_bounds(1.0, 2.0, 1, 0) == (1.0, 2.0)


def test_chunks_are_contiguous_and_cover_band():
    n = 10
    bounds = [chunk_bounds(1e-4, 1e-2, n, i) for i in range(n)]
    assert bounds[0][0] == pytest.approx(1e-4)
    assert bounds[-1][1] == 1e-2
    for (_, prev_high), (next_low, _) in zip(bounds, bounds[1:]):
        assert next_low == pytest.approx(prev_high)


def test_chunks_have_equal_width():
    bounds = [chunk_bounds(0.0, 1.0, 8, i) for i in range(8)]
    widths = [high - low for low, high in bounds]
    assert widths == pytest.approx([0.125] * 8)


@pytest.mark.parametrize(
    "args",
    [
        (2.0, 1.0, 4, 0),  # f_high < f_low
        (1.0, 1.0, 4, 0),  # empty band
        (0.0, 1.0, 0, 0),  # no chunks
        (0.0, 1.0, 4, 4),  # chunk index too large
        (0.0, 1.0, 4, -1),  # negative chunk index
    ],
)
def test_invalid_arguments_raise(args):
    with pytest.raises(ValueError):
        chunk_bounds(*args)
