#!/bin/bash
# Usage: ./cluster/up.sh <path-to-slurm-docker-cluster>
set -euo pipefail
export LISA_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SLURM_DIR="${1:?path to slurm-docker-cluster required}"

docker build -f "$LISA_DIR/cluster/Dockerfile.project" -t slurm-project:latest "$LISA_DIR/cluster"
cd "$SLURM_DIR"
docker compose -f docker-compose.yml \
  -f "$LISA_DIR/cluster/docker-compose.override.yml" up -d
docker compose ps
