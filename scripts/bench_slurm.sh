#!/bin/bash
# Usage (inside slurmctld): bash /project/scripts/bench_slurm.sh 1 2 4
set -euo pipefail

PROJECT=${PROJECT:-/project}
cd "$PROJECT"
CSV=results/benchmark.csv
mkdir -p results logs
[ -f "$CSV" ] || echo "backend,workers,repeat,seconds" > "$CSV"

for k in "$@"; do
    rm -rf work/results
    start=$(date +%s.%N)
    sbatch --wait --array="0-31%${k}" scripts/slurm_search.sh > /dev/null
    end=$(date +%s.%N)
    secs=$(python3 -c "print(${end} - ${start})")
    echo "slurm,${k},0,${secs}" >> "$CSV"
    echo "concurrency ${k}: ${secs} s"
done
