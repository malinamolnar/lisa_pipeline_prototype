"""Frequency-chunked search for nearly monochromatic sources.

Stages
------
preprocess    one FFT of the whole series, stored as band-limited power
search_chunk  normalise by the local noise, find peaks in one frequency chunk,
              optionally refine each peak with a matched filter

A galactic binary is almost monochromatic over the observation, so for a
sinusoid of unknown amplitude and phase the periodogram power is the
maximum-likelihood statistic. Dividing by the local noise level (block
median) turns it into a unit-noise-mean statistic: noise gives an
exponential distribution, so a threshold p corresponds to a false-alarm
probability of exp(-p) per independent bin.

Chunks are independent, so the search parallelises over frequency. Each chunk
reads a guard region on both sides so that noise estimates and peak finding
near chunk edges are identical to an unchunked run.
"""

from __future__ import annotations

import math
import os
import socket
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import fft as sp_fft
from scipy import signal

from .chunking import chunk_bounds
from .dataio import load_series, regular_step
from .kernels import get_xp, normalised_power
from .provenance import read_json, sha256_file, write_json
from .refine import refine_candidate

META_FILE = "meta.json"
POWER_FILE = "power.npy"
SERIES_FILE = "series.npy"
RESULTS_DIR = "results"


@dataclass(frozen=True)
class SearchParams:
    """Parameters of the search stage (identical for all chunks of a run)."""

    n_chunks: int = 16
    threshold: float = 25.0
    min_sep_bins: int = 16
    refine: bool = False
    half_width_bins: float = 2.0  # refinement range, in unpadded FFT bins
    n_df: int = 41
    n_fdot: int = 9
    fdot_units: float = 2.0  # refinement range, in units of 1/T^2
    decim: int = 128


def make_window(name: str, n: int):
    if name == "none":
        return None
    if name == "hann":
        return signal.windows.hann(n, sym=False)
    raise ValueError("window must be 'none' or 'hann'")


def preprocess(
    input_path,
    work_dir,
    f_low: float,
    f_high: float,
    channel: str = "X",
    pad: int = 2,
    window: str = "none",
    block: int = 2048,
) -> dict:
    """FFT the series once and store the band [f_low, f_high] plus guard bins."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)

    t, x = load_series(input_path, channel)
    dt = regular_step(t)
    n = len(x)
    if not 0 < f_low < f_high < 0.5 / dt:
        raise ValueError("need 0 < f_low < f_high < Nyquist")
    x = x - x.mean()

    w = make_window(window, n)
    xw = x if w is None else x * w
    n_fft = sp_fft.next_fast_len(pad * n, real=True)
    spectrum = sp_fft.rfft(xw, n=n_fft)
    df = 1.0 / (n_fft * dt)

    i_low = int(math.floor(f_low / df))
    i_high = int(math.ceil(f_high / df))
    guard = 3 * block
    i_start = max(0, i_low - guard)
    i_stop = min(len(spectrum), i_high + guard)
    power = np.abs(spectrum[i_start:i_stop]) ** 2

    np.save(work / POWER_FILE, power)
    np.save(work / SERIES_FILE, x)
    meta = {
        "input": str(input_path),
        "input_sha256": sha256_file(input_path),
        "channel": channel,
        "n_samples": n,
        "dt": dt,
        "t_obs": n * dt,
        "pad": pad,
        "window": window,
        "block": block,
        "n_fft": n_fft,
        "df": df,
        "df_res": 1.0 / (n * dt),
        "i_start": i_start,
        "n_stored": int(power.shape[0]),
        "f_low": f_low,
        "f_high": f_high,
    }
    write_json(work / META_FILE, meta)
    return meta


def load_meta(work_dir) -> dict:
    return read_json(Path(work_dir) / META_FILE)


def _peak_candidates(norm, noise, a, j_low, j_high, meta, params):
    """Peaks of the normalised power that fall inside [j_low, j_high)."""
    peaks, _ = signal.find_peaks(
        norm, height=params.threshold, distance=params.min_sep_bins
    )
    out = []
    for k in peaks:
        j = int(k) + a
        if not j_low <= j < j_high:
            continue
        power = float(norm[k])
        out.append(
            {
                "frequency": (meta["i_start"] + j) * meta["df"],
                "power": power,
                "snr": math.sqrt(max(power - 1.0, 0.0)),
                "noise": float(noise[k]),
            }
        )
    return out


def search_chunk(work_dir, chunk: int, params: SearchParams, device: str = "cpu"):
    """Search one frequency chunk and return its result dictionary."""
    start_time = time.perf_counter()
    xp = get_xp(device)
    work = Path(work_dir)
    meta = load_meta(work)
    power = np.load(work / POWER_FILE, mmap_mode="r")
    n_stored = power.shape[0]
    df, block = meta["df"], meta["block"]

    low, high = chunk_bounds(meta["f_low"], meta["f_high"], params.n_chunks, chunk)
    j_low = max(0, math.ceil(low / df) - meta["i_start"])
    j_high = min(n_stored, math.ceil(high / df) - meta["i_start"])

    candidates = []
    if j_high > j_low:
        guard = 2 * block
        a = max(0, ((j_low - guard) // block) * block)
        b = min(n_stored, -(-(j_high + guard) // block) * block)
        norm, noise = normalised_power(np.asarray(power[a:b]), block, xp)
        candidates = _peak_candidates(norm, noise, a, j_low, j_high, meta, params)

    if params.refine and candidates:
        x = np.load(work / SERIES_FILE, mmap_mode="r")
        window = make_window(meta["window"], len(x))
        half_width = params.half_width_bins * meta["df_res"]
        fdot_max = params.fdot_units / meta["t_obs"] ** 2
        for cand in candidates:
            cand.update(
                refine_candidate(
                    x,
                    meta["dt"],
                    cand["frequency"],
                    cand["noise"],
                    half_width_hz=half_width,
                    n_df=params.n_df,
                    fdot_max=fdot_max,
                    n_fdot=params.n_fdot,
                    decim=params.decim,
                    window=window,
                    xp=xp,
                )
            )

    for cand in candidates:
        cand["chunk"] = chunk

    return {
        "chunk": chunk,
        "n_chunks": params.n_chunks,
        "f_low": low,
        "f_high": high,
        "params": asdict(params),
        "device": device,
        "candidates": candidates,
        "runtime_s": time.perf_counter() - start_time,
        "node": socket.gethostname(),
        "pid": os.getpid(),
    }


def chunk_file(work_dir, chunk: int) -> Path:
    return Path(work_dir) / RESULTS_DIR / f"chunk_{chunk:04d}.json"


def search_and_save(work_dir, chunk: int, params: SearchParams, device="cpu"):
    """search_chunk() plus writing results/chunk_XXXX.json."""
    result = search_chunk(work_dir, chunk, params, device)
    write_json(chunk_file(work_dir, chunk), result)
    return result
