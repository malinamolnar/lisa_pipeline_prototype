"""First look at a Sangria file: summary statistics and three figures."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from lisa_pipeline.loading import load_tdi, to_aet
from lisa_pipeline.spectral import estimate_psd, sample_rate, time_frequency_map

plt.switch_backend("Agg")


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--group", default=None, help="HDF5 node (default: auto)")
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t, x, y, z = load_tdi(args.path, args.group)
    fs = sample_rate(t)
    days = (t - t[0]) / 86400
    print(f"samples={len(t)}  dt={1 / fs:.3g} s  duration={days[-1]:.1f} days")
    for name, ch in zip("XYZ", (x, y, z)):
        print(f"{name}: mean={ch.mean():.3e}  std={ch.std():.3e}")

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(days[::100], x[::100], lw=0.4)
    ax.set(xlabel="time [days]", ylabel="TDI X", title="X (every 100th sample)")
    save(fig, args.out / "timeseries.png")

    a, e, tt = to_aet(x, y, z)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, ch in (("A", a), ("E", e), ("T", tt)):
        freqs, pxx = estimate_psd(ch, fs)
        ax.loglog(freqs[1:], pxx[1:], lw=0.7, label=name)
    ax.set(xlim=(1e-5, 0.1), xlabel="frequency [Hz]", ylabel="PSD [1/Hz]")
    ax.legend()
    save(fig, args.out / "psd_aet.png")

    freqs, times, sxx = time_frequency_map(x, fs)
    band = (freqs >= 1e-4) & (freqs <= 1e-2)
    vals = sxx[band]
    norm = LogNorm(vmin=np.percentile(vals, 5), vmax=np.percentile(vals, 99.9))
    fig, ax = plt.subplots(figsize=(10, 5))
    mesh = ax.pcolormesh(
        times / 86400, freqs[band], vals, norm=norm, shading="auto", rasterized=True
    )
    ax.set(yscale="log", xlabel="time [days]", ylabel="frequency [Hz]")
    fig.colorbar(mesh, ax=ax, label="power")
    save(fig, args.out / "spectrogram_x.png")


if __name__ == "__main__":
    main()
