#!/bin/bash
# Slurm job array: one array task searches one frequency chunk.
# The number of chunks equals the number of array tasks (SLURM_ARRAY_TASK_COUNT).
# Override the work directory and the search options through the environment:
#   WORK=/project/work_real SEARCH_ARGS="--threshold 25" sbatch scripts/slurm_search.sh
#
#SBATCH --job-name=lisa-search
#SBATCH --partition=cpu
#SBATCH --array=0-31%4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=/project/logs/%x_%A_%a.out

export PYTHONPATH=/project/src
WORK="${WORK:-/project/work}"
SEARCH_ARGS="${SEARCH_ARGS:---refine}"
python3 -m lisa_pipeline.cli search-chunk --work "$WORK" $SEARCH_ARGS
