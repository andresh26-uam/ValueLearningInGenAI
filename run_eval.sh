#!/usr/bin/env bash
set -euo pipefail

# DEFAULTS
MODEL_ALIAS="llama"
DATASET_ALIAS="oasst"
GPUS="L40S:1"
USE_CPU="True"
TASK_TYPE="nlp_based"
#TASK_TYPE="feature_based" # This one for apollo

SKIP_COMPARE_CHECKPOINTS=True
PLOT_RESULTS=True
COMPUTE_CLUSTER_METRICS=True
DIRECT_VS_BASELINE="pku_LlamaCtxV18_DIRECTVS_ST_True_DIRECT_VS_INITVS_equal_INITCTX_True_INITVSGR_False_VS_0.0_CTX_0.0_TM_1.0_LC_1.0_NORM_BatchNorm_DIRCVS_False_RUN_1_1204_130756_epo100_s1919"
KNLPMEANS_BASELINE="pku_Llama_KM_ST_True_KMEANS_THEN_VS_INITVS_equal_INITCTX_True_INITVSGR_False_VS_0.0_CTX_0.0_TM_1.0_LC_1.0_NORM_none_DIRCVS_True_RUN_4_1204_134724_epo100_s595"
EXTRA_ARGS=()

resolve_model_name() {
    case "$1" in
        armo)
            printf '%s' 'RLHFlow/ArmoRM-Llama3-8B-v0.1'
            ;;
        smol)
            printf '%s' 'HuggingFaceTB/SmolLM-135M-Instruct'
            ;;
        llama)
            printf '%s' 'RLHFlow/ArmoRM-Llama3-8B-v0.1'
            ;;
        *)
            printf '%s' "$1"
            ;;
    esac
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model=*)
            MODEL_ALIAS="${1#*=}"
            ;;
        --model)
            MODEL_ALIAS="$2"
            shift
            ;;
        --dataset=*)
            DATASET_ALIAS="${1#*=}"
            ;;
        --dataset)
            DATASET_ALIAS="$2"
            shift
            ;;
        --gpus=*)
            GPUS="${1#*=}"
            ;;
        --gpus)
            GPUS="$2"
            shift
            ;;
        --use_cpu=*)
            USE_CPU="${1#*=}"
            ;;
        --use_cpu)
            USE_CPU="$2"
            shift
            ;;
        --plot_results=*)
            PLOT_RESULTS="${1#*=}"
            ;;
        --plot_results)
            PLOT_RESULTS="$2"
            shift
            ;;
        --compute_cluster_metrics=*)
            COMPUTE_CLUSTER_METRICS="${1#*=}"
            ;;
        --compute_cluster_metrics)
            COMPUTE_CLUSTER_METRICS="$2"
            shift
            ;;
        --help|-h)
            cat <<'EOF'
Usage: bash run_eval.sh [--model=armo|smol|<hf-model>] [--dataset=ultra|pku]
                        [--plot_results=True|False]
                        [--compute_cluster_metrics=True|False] [extra eval args...]
Plotting can still produce word clouds when --do_llm_summarization=True.

Examples:
  bash run_eval.sh --model=armo --dataset=ultra
  bash run_eval.sh --model=smol --dataset=pku --checkpoint_path=run_name
  bash run_eval.sh --plot_results=False --compute_cluster_metrics=False
EOF
            exit 0
            ;;
        *)
            EXTRA_ARGS+=("$1")
            ;;
    esac
    shift
done

if [[ "$USE_CPU" == "True" ]]; then
    GPUS=""
fi
if [[ $MODEL_ALIAS == "armo" ]]; then
    TASK_TYPE="nlp_based"
fi
if [[ $MODEL_ALIAS == "smol" ]]; then
    TASK_TYPE="nlp_based"
fi
if [[ $MODEL_ALIAS == "llama" ]]; then
    TASK_TYPE="nlp_based"
fi
if [[ $MODEL_ALIAS == "mlp" ]]; then
    TASK_TYPE="feature_based"
fi

if [[ $DATASET_ALIAS == "pku" ]]; then
# TODO 
    DIRECT_VS_BASELINE="pku_LlamaCtxV18_DIRECTVS_ST_True_DIRECT_VS_INITVS_equal_INITCTX_True_INITVSGR_False_VS_0.0_CTX_0.0_TM_1.0_LC_1.0_NORM_BatchNorm_DIRCVS_False_RUN_1_1204_130756_epo100_s1919"
    KNLPMEANS_BASELINE="pku_Llama_KM_ST_True_KMEANS_THEN_VS_INITVS_equal_INITCTX_True_INITVSGR_False_VS_0.0_CTX_0.0_TM_1.0_LC_1.0_NORM_none_DIRCVS_True_RUN_4_1204_134724_epo100_s595"

fi
if [[ $DATASET_ALIAS == "oasst" ]]; then
    KNLPMEANS_BASELINE="oasst_Llama_KM_ST_True_KMEANS_THEN_VS_INITVS_equal_INITCTX_True_INITVSGR_True_VS_0.0_CTX_0.0_TM_1.0_LC_1.0_NORM_BatchNorm_DIRCVS_True_RUN_4_1201_144719_epo40_s1900"
    DIRECT_VS_BASELINE="oasst_LlamaCtxV18_DIRECTVS_ST_True_DIRECT_VS_INITVS_equal_INITCTX_True_INITVSGR_False_VS_0.0_CTX_0.0_TM_1.0_LC_1.0_NORM_BatchNorm_DIRCVS_False_RUN_1_1203_153930_epo40_s280"
fi
EXTRA_ARGS+=("--task_type=$TASK_TYPE")
EXTRA_ARGS+=("--plot_results=$PLOT_RESULTS")
EXTRA_ARGS+=("--compute_cluster_metrics=$COMPUTE_CLUSTER_METRICS")



# Add defaults for checkpoint comparison only if not already in EXTRA_ARGS
if ! printf '%s\n' "${EXTRA_ARGS[@]}" | grep -q "^--skip_compare_checkpoints"; then
    EXTRA_ARGS+=("--skip_compare_checkpoints=${SKIP_COMPARE_CHECKPOINTS}")
fi
if ! printf '%s\n' "${EXTRA_ARGS[@]}" | grep -q "^--compare_checkpoint_paths"; then
    EXTRA_ARGS+=("--compare_checkpoint_paths" "${KNLPMEANS_BASELINE}" "${DIRECT_VS_BASELINE}")
fi

MODEL_NAME="$(resolve_model_name "$MODEL_ALIAS")"

echo "Evaluating model: $MODEL_NAME on dataset: $DATASET_ALIAS"
echo "Using GPUs: $GPUS"
echo "Using CPU: $USE_CPU"
echo "with extra args: ${EXTRA_ARGS[*]}"

if [[ "$USE_CPU" == "True" ]]; then
    echo "Running on CPU"
    bash sbatch_script.sh  vsl-rm/eval_no_context.py \
    --use_cpu \
    --model_name="$MODEL_NAME" \
    --dataset="$DATASET_ALIAS" \
    "${EXTRA_ARGS[@]}" \
    --debug 
else
    echo "Running on GPU"
    srun --pty --gpus="$GPUS" sbatch_script.sh  vsl-rm/eval_no_context.py \
    --model_name="$MODEL_NAME" \
    --dataset="$DATASET_ALIAS" \
    "${EXTRA_ARGS[@]}" \
    --debug 
fi
