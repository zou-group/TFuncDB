#!/usr/bin/env bash
# Full discovery sweep across all enabled sources with the complete query plan.
#
# On Sherlock, run this inside a Slurm job (sbatch / sh_dev), not on the login node, and keep
# outputs on $SCRATCH. Network access from compute nodes may require the right partition.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"

exec discovery-agent run "$@"
