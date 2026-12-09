#!/bin/bash
# Slurm job array: one array task searches one frequency chunk.
#
# The number of chunks equals the number of array tasks (SLURM_ARRAY_TASK_COUNT),
# so change --array to change the chunking. "%4" limits how many run at once.
# Paths assume the repo is mounted at /project (see cluster/).
#
#   sbatch scripts/slurm_search.sh
#
#SBATCH --job-name=lisa-search
#SBATCH --partition=cpu
#SBATCH --array=0-31%4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=/project/logs/%x_%A_%a.out

export PYTHONPATH=/project/src
python3 -m lisa_pipeline.cli search-chunk --work /project/work --refine
