"""Compare a candidate catalogue with the known sources."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .provenance import write_json

POWER_EDGES = (0.0, 30.0, 60.0, 120.0, 240.0, np.inf)


def match(cand_freq, truth_freq, tol_hz: float):
    """Match each truth source to its nearest candidate within tol_hz.

    Returns (recovered, matched_candidates): a boolean array over truth
    sources and a boolean array over candidates.
    """
    cand = np.asarray(cand_freq, dtype=float)
    truth = np.asarray(truth_freq, dtype=float)
    recovered = np.zeros(len(truth), dtype=bool)
    matched = np.zeros(len(cand), dtype=bool)
    if len(cand) == 0 or len(truth) == 0:
        return recovered, matched

    order = np.argsort(cand)
    sorted_cand = cand[order]
    pos = np.searchsorted(sorted_cand, truth)
    for i, (f, p) in enumerate(zip(truth, pos)):
        options = [q for q in (p - 1, p) if 0 <= q < len(sorted_cand)]
        best = min(options, key=lambda q: abs(sorted_cand[q] - f))
        if abs(sorted_cand[best] - f) <= tol_hz:
            recovered[i] = True
            matched[order[best]] = True
    return recovered, matched


def recall_by_power(target_power, recovered, edges=POWER_EDGES):
    """Recovery fraction in bins of injected power."""
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        sel = (target_power >= low) & (target_power < high)
        if sel.any():
            rows.append(
                {
                    "power_low": float(low),
                    "power_high": None if np.isinf(high) else float(high),
                    "n": int(sel.sum()),
                    "recall": float(recovered[sel].mean()),
                }
            )
    return rows


def evaluate(cand_freq, truth: dict, tol_hz: float):
    """Return (metrics dict, recovered mask): recall, false alarms, per-power recall."""
    truth_freq = truth["frequency"]
    recovered, matched = match(cand_freq, truth_freq, tol_hz)
    n_cand = len(cand_freq)
    metrics = {
        "tol_hz": tol_hz,
        "n_truth": int(len(truth_freq)),
        "n_candidates": int(n_cand),
        "n_recovered": int(recovered.sum()),
        "recall": float(recovered.mean()) if len(truth_freq) else None,
        "n_false": int(n_cand - matched.sum()),
        "precision": float(matched.sum() / n_cand) if n_cand else None,
    }
    if "target_power" in truth:
        metrics["recall_by_power"] = recall_by_power(truth["target_power"], recovered)
    return metrics, recovered


def plot_evaluation(truth, recovered, cand_freq, out_png, tol_hz) -> None:
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    if "target_power" in truth:
        axes[0].scatter(
            truth["target_power"],
            recovered.astype(int),
            c=np.where(recovered, "tab:green", "tab:red"),
            s=14,
            alpha=0.7,
        )
        axes[0].set_xscale("log")
        axes[0].set_yticks([0, 1], ["missed", "found"])
        axes[0].set_xlabel("injected power (local-noise units)")
        axes[0].set_title("Recovery vs injected power")
    else:
        axes[0].axis("off")

    cand = np.sort(np.asarray(cand_freq, dtype=float))
    residuals = []
    for f in truth["frequency"][recovered]:
        k = int(np.argmin(np.abs(cand - f)))
        residuals.append(cand[k] - f)
    if residuals:
        axes[1].hist(np.array(residuals) / tol_hz, bins=20)
    axes[1].set_xlabel("frequency error / match tolerance")
    axes[1].set_title("Frequency residuals (recovered)")
    fig.tight_layout()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def run_evaluation(candidates, truth, tol_hz, out_dir) -> dict:
    """Evaluate, write metrics.json and recovery.png, return the metrics."""
    out = Path(out_dir)
    freqs = [c["frequency_best"] for c in candidates]
    metrics, recovered = evaluate(freqs, truth, tol_hz)
    write_json(out / "metrics.json", metrics)
    plot_evaluation(truth, recovered, freqs, out / "recovery.png", tol_hz)
    return metrics
