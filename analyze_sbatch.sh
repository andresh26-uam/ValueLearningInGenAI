#!/usr/bin/env bash
#SBATCH --job-name=ValueLearningInGenAI
#SBATCH --chdir=/home/aholg/ValueLearningInGenAI
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
# GPU allocations should pass --gpus and --mem-per-gpu at submission time.
# CPU allocations should pass --mem and --cpus-per-task instead.
#SBATCH --time=100:00:00

set -euo pipefail
# retrieve --dataset argument:
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset)
      dataset="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1"
      exit 1
      ;;
  esac
done
if [[ -z "${dataset:-}" ]]; then
  echo "Error: --dataset argument is required."
  exit 1
fi
if [[ "$dataset" == "pku" ]]; then
  config_file="wandb_groups_pku_llama.json"
elif [[ "$dataset" == "aiesgrext" ]]; then
  config_file="wandb_groups_aiesgrext_llama.json"
elif [[ "$dataset" == "oasstfl" ]]; then
  config_file="wandb_groups_oasstfl_llama.json"
elif [[ "$dataset" == "oasst_" ]]; then
  config_file="wandb_groups_oasst__llama.json"
else
  echo "Error: Unknown dataset '$dataset'. Supported datasets are: pku, aiesgrext, oasstfl, oasst_.  Warning: write oasst_ instead of oasst."
  exit 1
fi
exec python vsl-rm/analyze.py --json_file "analysis_config/${config_file}"
