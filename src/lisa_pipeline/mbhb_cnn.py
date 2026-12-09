"""Small CNN that classifies spectrogram images as noise or chirp.

PyTorch is imported lazily: install it with `pip install torch` (extra: ml).
"""

from __future__ import annotations

import numpy as np


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("the CNN needs PyTorch (pip install torch)") from exc
    return torch


def _prepare(images):
    """Log-compress and standardise each image; shape (n, 1, n_freq, n_time)."""
    x = np.log1p(np.asarray(images, dtype=np.float32))
    mean = x.mean(axis=(1, 2), keepdims=True)
    std = x.std(axis=(1, 2), keepdims=True) + 1e-6
    return ((x - mean) / std)[:, None, :, :]


def build_model():
    torch = _torch()
    nn = torch.nn
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, 1),
    )


def train_cnn(images, labels, epochs: int = 8, lr: float = 1e-3, batch=32, seed=0):
    """Train on (images, labels) and return the model (on CPU, eval mode)."""
    torch = _torch()
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.tensor(_prepare(images))
    y = torch.tensor(np.asarray(labels, dtype=np.float32))[:, None]
    model = build_model().to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        order = torch.randperm(len(x))
        total = 0.0
        model.train()
        for i in range(0, len(x), batch):
            idx = order[i : i + batch]
            optimiser.zero_grad()
            loss = loss_fn(model(x[idx].to(device)), y[idx].to(device))
            loss.backward()
            optimiser.step()
            total += float(loss) * len(idx)
        print(f"epoch {epoch + 1}/{epochs}  loss {total / len(x):.4f}")
    return model.cpu().eval()


def predict_cnn(model, images):
    """Return the probability that each image contains a chirp."""
    torch = _torch()
    x = torch.tensor(_prepare(images))
    with torch.no_grad():
        return torch.sigmoid(model(x)).numpy().ravel()
