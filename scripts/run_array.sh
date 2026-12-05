#!/bin/bash
#SBATCH --job-name=chunks
#SBATCH --partition=cpu
#SBATCH --array=0-7
#SBATCH --ntasks=1
#SBATCH --output=/project/logs/%x_%A_%a.out

export PYTHONPATH=/project/src
python3 /project/scripts/run_chunk.py --n-chunks 8 --out /project/results
