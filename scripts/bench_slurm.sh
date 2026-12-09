#!/bin/bash
# Strong-scaling benchmark of the Slurm job array.
#
# Runs the same 32-task array with different concurrency limits (the "%K" in
# --array) and records the wall time from submission to completion in
# results/benchmark.csv, in the same format as `lisa-pipeline benchmark`.
# Prepare data first (simulate + preprocess), then from inside slurmctld:
#
#   bash /project/scripts/bench_slurm.sh 1 2 4
#
# Concurrency is limited by the cores the cluster really has, so check
# `sinfo -o "%n %c"` and keep K at or below the total CPU count.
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
    secs=$(echo "$end - $start" | bc -l)
    echo "slurm,${k},0,${secs}" >> "$CSV"
    echo "concurrency ${k}: ${secs} s"
done
