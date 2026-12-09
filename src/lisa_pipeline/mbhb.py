"""Prototype detection of massive black-hole binary chirps.

A massive black-hole binary sweeps upwards in frequency until it merges, so it
appears as a rising track in a spectrogram. This module provides

* a toy Newtonian-inspiral chirp (NOT a realistic waveform model such as
  IMRPhenomD: no spins, no merger/ringdown, no LISA response),
* a labelled dataset of spectrogram images (white noise +/- one chirp),
* a non-ML baseline: the best rising path through the spectrogram,
* an experiment comparing detection efficiency of the baseline (and an
  optional CNN, see mbhb_cnn.py) at a fixed false-alarm rate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal, stats

from .provenance import write_json

G_MSUN_S = 4.925491e-6  # G * M_sun / c^3 in seconds


def chirp_frequency(tau, mchirp_msun: float):
    """Newtonian GW frequency [Hz] a time tau [s] before merger."""
    mc = mchirp_msun * G_MSUN_S
    return (1.0 / np.pi) * (5.0 / (256.0 * np.asarray(tau))) ** 0.375 * mc**-0.625


def time_to_frequency(f: float, mchirp_msun: float) -> float:
    """Inverse of chirp_frequency: time to merger [s] at frequency f."""
    mc = mchirp_msun * G_MSUN_S
    return (5.0 / 256.0) * (np.pi * f) ** (-8.0 / 3.0) * mc ** (-5.0 / 3.0)


def f_cut_for(mchirp_msun: float) -> float:
    """Approximate ISCO frequency for an equal-mass binary, capped at 0.05 Hz."""
    total_mass = mchirp_msun / 0.435
    return min(1.0 / (6**1.5 * np.pi * total_mass * G_MSUN_S), 0.05)


def simulate_chirp(
    n: int, dt: float, t_merge: float, mchirp_msun: float, snr: float
) -> np.ndarray:
    """Toy inspiral signal scaled so that sum(s^2) = snr^2 (unit white noise)."""
    t = np.arange(n) * dt
    tau_end = time_to_frequency(f_cut_for(mchirp_msun), mchirp_msun)
    tau = t_merge - t
    valid = tau > tau_end
    signal_out = np.zeros(n)
    if valid.sum() < 16:
        return signal_out
    freq = chirp_frequency(tau[valid], mchirp_msun)
    phase = 2 * np.pi * np.cumsum(freq) * dt
    wave = freq ** (2.0 / 3.0) * np.cos(phase)
    ramp = min(200, len(wave) // 4)
    wave[-ramp:] *= 0.5 * (1 + np.cos(np.linspace(0, np.pi, ramp)))
    signal_out[valid] = wave
    return signal_out * (snr / np.sqrt(np.sum(signal_out**2)))


def spectrogram_image(
    x, dt: float, nperseg: int = 1024, f_min: float = 3e-4, f_max: float = 1e-2
) -> np.ndarray:
    """Noise-normalised spectrogram, shape (n_freq, n_time), noise mean ~ 1."""
    freqs, _, power = signal.spectrogram(
        x,
        fs=1.0 / dt,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        window="hann",
        mode="psd",
    )
    band = (freqs >= f_min) & (freqs <= f_max)
    image = power[band]
    row_noise = np.median(image, axis=1, keepdims=True) / np.log(2.0)
    return (image / row_noise).astype(np.float32)


def track_statistic(image: np.ndarray, max_step: int = 2) -> float:
    """Largest sum of (power - 1) along a rising path through the image.

    The path moves one time bin at a time and may stay at the same frequency
    or rise by up to max_step bins; it can start and end anywhere (negative
    running sums are reset). Pure noise gives small values.
    """
    score = image - 1.0
    best = score[:, 0].copy()
    peak = float(best.max())
    for k in range(1, score.shape[1]):
        reach = best.copy()
        for step in range(1, max_step + 1):
            reach[step:] = np.maximum(reach[step:], best[:-step])
        best = score[:, k] + np.maximum(reach, 0.0)
        peak = max(peak, float(best.max()))
    return peak


def make_dataset(
    n: int,
    n_samples: int = 2**17,
    dt: float = 5.0,
    snr_range: tuple[float, float] = (5.0, 30.0),
    signal_fraction: float = 0.5,
    seed: int = 0,
):
    """Return (images, labels, snr) for white noise with or without a chirp."""
    rng = np.random.default_rng(seed)
    t_total = n_samples * dt
    images, labels, snrs = [], [], []
    for _ in range(n):
        x = rng.normal(0.0, 1.0, n_samples)
        has_signal = rng.random() < signal_fraction
        snr = 0.0
        if has_signal:
            snr = rng.uniform(*snr_range)
            mchirp = np.exp(rng.uniform(np.log(2e4), np.log(1e6)))
            t_merge = rng.uniform(0.4, 0.95) * t_total
            x += simulate_chirp(n_samples, dt, t_merge, mchirp, snr)
        images.append(spectrogram_image(x, dt))
        labels.append(int(has_signal))
        snrs.append(snr)
    return np.stack(images), np.array(labels), np.array(snrs)


def roc_auc(scores, labels) -> float:
    """Area under the ROC curve (Mann-Whitney U statistic)."""
    scores, labels = np.asarray(scores), np.asarray(labels)
    ranks = stats.rankdata(scores)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def detection_by_snr(scores, labels, snr, threshold, edges=(5, 10, 15, 20, 25, 30)):
    """Fraction of signals above threshold in SNR bins."""
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        sel = (labels == 1) & (snr >= low) & (snr < high + (high == edges[-1]))
        if sel.any():
            rows.append(
                {
                    "snr_low": low,
                    "snr_high": high,
                    "n": int(sel.sum()),
                    "detected": float((scores[sel] > threshold).mean()),
                }
            )
    return rows


def run_experiment(
    out_dir,
    n_train: int = 600,
    n_test: int = 400,
    n_calibration: int = 400,
    seed: int = 0,
    use_cnn: bool = False,
    far: float = 0.01,
    epochs: int = 8,
) -> dict:
    """Compare the track baseline (and optionally a CNN) on simulated data."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    test_x, test_y, test_snr = make_dataset(n_test, seed=seed + 1)
    cal_x, _, _ = make_dataset(n_calibration, signal_fraction=0.0, seed=seed + 2)

    base_test = np.array([track_statistic(img) for img in test_x])
    base_cal = np.array([track_statistic(img) for img in cal_x])
    threshold = float(np.quantile(base_cal, 1.0 - far))
    results = {
        "far": far,
        "n_test": n_test,
        "snr_range": [5.0, 30.0],
        "baseline": {
            "auc": roc_auc(base_test, test_y),
            "threshold": threshold,
            "detection_by_snr": detection_by_snr(
                base_test, test_y, test_snr, threshold
            ),
        },
        "note": "toy Newtonian chirp in white noise; not a realistic LISA signal",
    }

    cnn_scores = None
    if use_cnn:
        from . import mbhb_cnn

        train_x, train_y, _ = make_dataset(n_train, seed=seed + 3)
        model = mbhb_cnn.train_cnn(train_x, train_y, epochs=epochs, seed=seed)
        cnn_test = mbhb_cnn.predict_cnn(model, test_x)
        cnn_cal = mbhb_cnn.predict_cnn(model, cal_x)
        cnn_thr = float(np.quantile(cnn_cal, 1.0 - far))
        cnn_scores = cnn_test
        results["cnn"] = {
            "auc": roc_auc(cnn_test, test_y),
            "threshold": cnn_thr,
            "detection_by_snr": detection_by_snr(cnn_test, test_y, test_snr, cnn_thr),
        }

    write_json(out / "mbhb_results.json", results)
    _plot(out / "mbhb_detection.png", results, base_test, cnn_scores, test_y)
    return results


def _plot(path, results, base_scores, cnn_scores, labels):
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, scores in (("track baseline", base_scores), ("CNN", cnn_scores)):
        if scores is None:
            continue
        key = "baseline" if name == "track baseline" else "cnn"
        rows = results[key]["detection_by_snr"]
        centres = [(r["snr_low"] + r["snr_high"]) / 2 for r in rows]
        axes[0].plot(centres, [r["detected"] for r in rows], marker="o", label=name)
        order = np.argsort(-scores)
        tpr = np.cumsum(labels[order]) / labels.sum()
        fpr = np.cumsum(1 - labels[order]) / (len(labels) - labels.sum())
        axes[1].plot(fpr, tpr, label=f"{name} (AUC {results[key]['auc']:.3f})")
    axes[0].set(
        xlabel="injected SNR",
        ylabel=f"detection rate at {results['far']:.0%} false alarm",
        title="Detection efficiency",
        ylim=(0, 1.05),
    )
    axes[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[1].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
