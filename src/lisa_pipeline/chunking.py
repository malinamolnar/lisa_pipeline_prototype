"""Split a frequency band into equal chunks for parallel processing."""


def chunk_bounds(
    f_low: float, f_high: float, n_chunks: int, chunk: int
) -> tuple[float, float]:
    """Return the (low, high) frequency bounds of one chunk.

    The band [f_low, f_high] is split into n_chunks equal-width, contiguous
    pieces. The last chunk ends exactly at f_high to avoid rounding gaps.
    """
    if f_high <= f_low:
        raise ValueError("f_high must be greater than f_low")
    if n_chunks < 1:
        raise ValueError("n_chunks must be at least 1")
    if not 0 <= chunk < n_chunks:
        raise ValueError("chunk must satisfy 0 <= chunk < n_chunks")

    width = (f_high - f_low) / n_chunks
    low = f_low + chunk * width
    high = f_high if chunk == n_chunks - 1 else f_low + (chunk + 1) * width
    return low, high
