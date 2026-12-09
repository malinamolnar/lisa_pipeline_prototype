"""Provenance records: what data, code and parameters produced a result."""

from __future__ import annotations

import json
import platform
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path, block_size: int = 1 << 20) -> str:
    """Streaming SHA-256 of a file."""
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(*args):
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_info() -> dict:
    """Current commit and whether the working tree has uncommitted changes."""
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def environment_info() -> dict:
    import numpy
    import scipy

    from . import __version__

    return {
        "lisa_pipeline": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "host": socket.gethostname(),
    }


def build_provenance(**extra) -> dict:
    """Timestamp, code version and environment, plus any extra fields."""
    record = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_info(),
        "environment": environment_info(),
    }
    record.update(extra)
    return record


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())
