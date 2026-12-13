#!/usr/bin/env bash
#SBATCH --job-name=ValueLearningInGenAI
#SBATCH --chdir=/home/aholg/ValueLearningInGenAI
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
# GPU allocations should pass --gpus and --mem-per-gpu at submission time.
# CPU allocations should pass --mem and --cpus-per-task instead.
#SBATCH --time=100:00:00

set -euo pipefail

config_file="oasst_vsl_ctx_complete_eval.json"
exec python vsl-rm/analyze.py --json_file "analysis_config/${config_file}"
