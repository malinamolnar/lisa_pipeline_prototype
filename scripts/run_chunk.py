"""Process one frequency chunk (placeholder: records the assigned band)."""

import argparse
import json
import os
import socket
import time
from pathlib import Path

from lisa_pipeline.chunking import chunk_bounds


def main():
    parser = argparse.ArgumentParser()
    default_chunk = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    parser.add_argument("--chunk", type=int, default=default_chunk)
    parser.add_argument("--n-chunks", type=int, default=8)
    parser.add_argument("--f-low", type=float, default=1e-4)
    parser.add_argument("--f-high", type=float, default=1e-2)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    start = time.time()
    low, high = chunk_bounds(args.f_low, args.f_high, args.n_chunks, args.chunk)
    # Day 3 onwards: load data and search inside [low, high] here.

    result = {
        "chunk": args.chunk,
        "f_low": low,
        "f_high": high,
        "node": socket.gethostname(),
        "runtime_s": time.time() - start,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / f"chunk_{args.chunk:04d}.json"
    out_file.write_text(json.dumps(result, indent=2))
    print(f"chunk {args.chunk}: {low:.6g}-{high:.6g} Hz on {result['node']}")


if __name__ == "__main__":
    main()
