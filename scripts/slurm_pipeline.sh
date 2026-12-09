#!/bin/bash
# Whole pipeline on the Slurm cluster, run from inside the slurmctld container:
#
#   docker exec -it slurmctld bash
#   bash /project/scripts/slurm_pipeline.sh
#
# simulate -> preprocess -> Slurm array (waits for completion) -> merge -> evaluate
set -euo pipefail

PROJECT=${PROJECT:-/project}
export PYTHONPATH="$PROJECT/src"
CLI="python3 -m lisa_pipeline.cli"
cd "$PROJECT"

mkdir -p logs data results
$CLI simulate --out data/synthetic.npz --truth data/synthetic_truth.csv \
    --n-samples 524288 --n-sources 60
$CLI preprocess --input data/synthetic.npz --work work --block 1024

rm -rf work/results   # remove stale chunk files from earlier runs
sbatch --wait scripts/slurm_search.sh

$CLI merge --work work --out results/candidates.csv \
    --provenance results/provenance.json
$CLI evaluate --work work --candidates results/candidates.csv \
    --truth data/synthetic_truth.csv --out results
