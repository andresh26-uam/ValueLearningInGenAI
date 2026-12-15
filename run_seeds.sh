#!/bin/bash


GPUS="H100:1"
CPU=True
DO_TRAIN=True

CONFIG="run_configs/llama_ctx_linear_baseline_directvs.json"
DATASET="ultra"
DISCORDANCE_EPSILON=""
NUM_TRAIN_EPOCHS_OVERRIDE=""
SEEDS=(44)
RUN_INDEX=""
RUN_NAME_FILE=""
MODEL_ALIAS="llama"
SKIP_COMPARE_CHECKPOINTS=True
#KNLPMEANS_BASELINE="oasst_test_ST_True_KMEANS_THEN_VS_INITVS_equal_INITCTX_True_INITVSGR_True_VS_0.0_CTX_1.0_TM_1.0_LC_1.0_NORM_BatchNorm_DIRCVS_True_1002_170032_epo25_s42"
#DIRECT_VS_BASELINE="oasst_test_ST_True_DIRECT_VS_INITVS_equal_INITCTX_True_INITVSGR_True_VS_0.0_CTX_0.0_TM_0.0_LC_0.0_NORM_BatchNorm_DIRCVS_False_1001_154922_epo10_s42"

DEBUG=()
SAVE=(--do_save=True --do_checkpointing=False)
REPORT_TO=wandb

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift
      ;;
    --config=*)
      CONFIG="${1#*=}"
      ;;
    --dataset)
      DATASET="$2"
      shift
      ;;
    --dataset=*)
      DATASET="${1#*=}"
      ;;
    --gpus)
      GPUS="$2"
      shift
      ;;
    --gpus=*)
      GPUS="${1#*=}"
      ;;
    --discordance_epsilon)
      DISCORDANCE_EPSILON="$2"
      shift
      ;;
    --discordance_epsilon=*)
      DISCORDANCE_EPSILON="${1#*=}"
      ;;
    --num_train_epochs)
      NUM_TRAIN_EPOCHS_OVERRIDE="$2"
      shift
      ;;
    --num_train_epochs=*)
      NUM_TRAIN_EPOCHS_OVERRIDE="${1#*=}"
      ;;
    --seed)
      SEEDS=()
      shift
      while [[ $# -gt 0 && "$1" != --* ]]; do
        SEEDS+=("$1")
        shift
      done
      continue
      ;;
    --seed=*)
      SEEDS=("${1#*=}")
      ;;
    --run_index)
      RUN_INDEX="$2"
      shift
      ;;
    --run_index=*)
      RUN_INDEX="${1#*=}"
      ;;
    --run_name_file)
      RUN_NAME_FILE="$2"
      shift
      ;;
    --run_name_file=*)
      RUN_NAME_FILE="${1#*=}"
      ;;
    --model)
      MODEL_ALIAS="$2"
      shift
      ;;
    --model=*)
      MODEL_ALIAS="${1#*=}"
      ;;
    --skip_compare_checkpoints)
      SKIP_COMPARE_CHECKPOINTS=True
      ;;
    --use_gpu)
      if [[ -z "$GPUS" ]]; then
        echo "Error: --use_gpu requires a non-empty --gpus value" >&2
        exit 2
      fi
      CPU=False
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
  shift
done


if [[ "$CPU" == "True" ]]; then
    GPUS=""
    GPUDIRECTIVE=()
    SCRIPT=cpu_from_json.sh
else
    GPUDIRECTIVE=(--gpus="$GPUS")
    SCRIPT=sbatch_from_json.sh
fi

CTX_IMPLEMENTATION=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["context_implementation"])' "$CONFIG")
DOINIT=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("do_initialization", False))' "$CONFIG")
CTX_COEFF=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("ctx_coefficient", 0.0))' "$CONFIG")
VS_COEFF=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("vs_selection_coefficient", 0.0))' "$CONFIG")
DIRCVS=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("direct_context_to_vs_relation", False))' "$CONFIG")
LAMBDA=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("vae_lambda_clustering", 1.0))' "$CONFIG")
TEMP=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("vae_initial_temperature", 1.0))' "$CONFIG")
SENTENCE_TRANS=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("use_sentence_transformer", True))' "$CONFIG")
DOINIT_VS=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("do_vs_initialization", False))' "$CONFIG")
NORM=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("layer_normalization", "none"))' "$CONFIG")
VS_WEIGHT_INIT=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("vs_weight_initialization", "equal"))' "$CONFIG")

SCRIPT_PYTHON="vsl-rm/no_context_vsl.py"

if [[ "$DATASET" == "ultra" ]]; then

  [[ -n "$DISCORDANCE_EPSILON" ]] || DISCORDANCE_EPSILON=0.25
  training_initialization_data_size=5000
  NUM_TRAIN_EPOCHS=10
  if [[ "$CONFIG" == *"llama_linear_firstgr_thenvs.json"* ]]; then
    NUM_TRAIN_EPOCHS=15
    fi
elif [[ "$DATASET" == "pku" ]]; then
  [[ -n "$DISCORDANCE_EPSILON" ]] || DISCORDANCE_EPSILON=0.5
  #KNLPMEANS_BASELINE="pku_test_ST_True_KMEANS_THEN_VS_INITVS_equal_INITCTX_True_INITVSGR_True_VS_0.0_CTX_1.0_TM_1.0_LC_1.0_NORM_BatchNorm_DIRCVS_True_0917_155257_epo100_s42"
  #DIRECT_VS_BASELINE="pku_test_ST_True_DIRECT_VS_INITVS_equal_INITCTX_True_INITVSGR_True_VS_0.0_CTX_0.0_TM_0.0_LC_0.0_NORM_BatchNorm_DIRCVS_False_0916_165014_epo100_s42"
  DIRECT_VS_BASELINE="pku_LlamaCtxV18_DIRECTVS_ST_True_DIRECT_VS_INITVS_equal_INITCTX_True_INITVSGR_False_VS_0.0_CTX_0.0_TM_1.0_LC_1.0_NORM_BatchNorm_DIRCVS_False_RUN_1_1204_130756_epo100_s1919"
  KNLPMEANS_BASELINE="pku_Llama_KM_ST_True_KMEANS_THEN_VS_INITVS_equal_INITCTX_True_INITVSGR_False_VS_0.0_CTX_0.0_TM_1.0_LC_1.0_NORM_none_DIRCVS_True_RUN_4_1204_134724_epo100_s595"
  training_initialization_data_size=10000
  NUM_TRAIN_EPOCHS=100
  if [[ "$CONFIG" == *"llama_linear_firstgr_thenvs.json"* ]]; then
    NUM_TRAIN_EPOCHS=150
  fi
elif [[ "$DATASET" == "apollo" ]]; then
  [[ -n "$DISCORDANCE_EPSILON" ]] || DISCORDANCE_EPSILON=0.04
  training_initialization_data_size=2000
  NUM_TRAIN_EPOCHS=5000
elif [[ "$DATASET" == "synth" ]]; then
  [[ -n "$DISCORDANCE_EPSILON" ]] || DISCORDANCE_EPSILON=-1
  training_initialization_data_size=1000
  NUM_TRAIN_EPOCHS=500
elif [[ "$DATASET" == "oasst" ]]; then
  [[ -n "$DISCORDANCE_EPSILON" ]] || DISCORDANCE_EPSILON=0.1
  training_initialization_data_size=10000
  KNLPMEANS_BASELINE="oasst_Llama_KM_ST_True_KMEANS_THEN_VS_INITVS_equal_INITCTX_True_INITVSGR_True_VS_0.0_CTX_0.0_TM_1.0_LC_1.0_NORM_BatchNorm_DIRCVS_True_RUN_4_1201_144719_epo40_s1900"
  DIRECT_VS_BASELINE="oasst_LlamaCtxV18_DIRECTVS_ST_True_DIRECT_VS_INITVS_equal_INITCTX_True_INITVSGR_False_VS_0.0_CTX_0.0_TM_1.0_LC_1.0_NORM_BatchNorm_DIRCVS_False_RUN_1_1203_153930_epo40_s280"
  #KNLPMEANS_BASELINE="oasst_test_ST_True_KMEANS_THEN_VS_INITVS_equal_INITCTX_False_INITVSGR_True_VS_0.0_CTX_0.0_TM_1.0_LC_1.0_NORM_BatchNorm_DIRCVS_True_RUN_5_1017_162413_epo75_s1730"
  #DIRECT_VS_BASELINE="oasst_test_ST_True_DIRECT_VS_INITVS_equal_INITCTX_False_INITVSGR_True_VS_0.0_CTX_0.0_TM_0.0_LC_0.0_NORM_BatchNorm_DIRCVS_False_RUN_1_1016_162211_epo75_s102"
  NUM_TRAIN_EPOCHS=40
elif [[ "$DATASET" == "oasstfl" ]]; then
  [[ -n "$DISCORDANCE_EPSILON" ]] || DISCORDANCE_EPSILON=0.1
  training_initialization_data_size=10000
  KNLPMEANS_BASELINE="oasst_Llama_KM_ST_True_KMEANS_THEN_VS_INITVS_equal_INITCTX_True_INITVSGR_True_VS_0.0_CTX_0.0_TM_1.0_LC_1.0_NORM_BatchNorm_DIRCVS_True_RUN_4_1201_144719_epo40_s1900"
  DIRECT_VS_BASELINE="oasst_LlamaCtxV18_DIRECTVS_ST_True_DIRECT_VS_INITVS_equal_INITCTX_True_INITVSGR_False_VS_0.0_CTX_0.0_TM_1.0_LC_1.0_NORM_BatchNorm_DIRCVS_False_RUN_1_1203_153930_epo40_s280"
  #KNLPMEANS_BASELINE="oasst_test_ST_True_KMEANS_THEN_VS_INITVS_equal_INITCTX_False_INITVSGR_True_VS_0.0_CTX_0.0_TM_1.0_LC_1.0_NORM_BatchNorm_DIRCVS_True_RUN_5_1017_162413_epo75_s1730"
  #DIRECT_VS_BASELINE="oasst_test_ST_True_DIRECT_VS_INITVS_equal_INITCTX_False_INITVSGR_True_VS_0.0_CTX_0.0_TM_0.0_LC_0.0_NORM_BatchNorm_DIRCVS_False_RUN_1_1016_162211_epo75_s102"
  NUM_TRAIN_EPOCHS=40
elif [[ "$DATASET" == "prism" ]]; then
  [[ -n "$DISCORDANCE_EPSILON" ]] || DISCORDANCE_EPSILON=0.01
  training_initialization_data_size=5000
  #KNLPMEANS_BASELINE="oasst_test_ST_True_KMEANS_THEN_VS_INITVS_equal_INITCTX_False_INITVSGR_True_VS_0.0_CTX_0.0_TM_1.0_LC_1.0_NORM_BatchNorm_DIRCVS_True_RUN_5_1017_162413_epo75_s1730"
  #DIRECT_VS_BASELINE="oasst_test_ST_True_DIRECT_VS_INITVS_equal_INITCTX_False_INITVSGR_True_VS_0.0_CTX_0.0_TM_0.0_LC_0.0_NORM_BatchNorm_DIRCVS_False_RUN_1_1016_162211_epo75_s102"
  NUM_TRAIN_EPOCHS=50
elif [[ "$DATASET" == "aiesgr" ]]; then
  [[ -n "$DISCORDANCE_EPSILON" ]] || DISCORDANCE_EPSILON=0.2
  training_initialization_data_size="all"
  #KNLPMEANS_BASELINE="oasst_test_ST_True_KMEANS_THEN_VS_INITVS_equal_INITCTX_False_INITVSGR_True_VS_0.0_CTX_0.0_TM_1.0_LC_1.0_NORM_BatchNorm_DIRCVS_True_RUN_5_1017_162413_epo75_s1730"
  #DIRECT_VS_BASELINE="oasst_test_ST_True_DIRECT_VS_INITVS_equal_INITCTX_False_INITVSGR_True_VS_0.0_CTX_0.0_TM_0.0_LC_0.0_NORM_BatchNorm_DIRCVS_False_RUN_1_1016_162211_epo75_s102"
  NUM_TRAIN_EPOCHS=1000
elif [[ "$DATASET" == "aiesgrext" ]]; then
  [[ -n "$DISCORDANCE_EPSILON" ]] || DISCORDANCE_EPSILON=0.2
  training_initialization_data_size=10000
  #KNLPMEANS_BASELINE="oasst_test_ST_True_KMEANS_THEN_VS_INITVS_equal_INITCTX_False_INITVSGR_True_VS_0.0_CTX_0.0_TM_1.0_LC_1.0_NORM_BatchNorm_DIRCVS_True_RUN_5_1017_162413_epo75_s1730"
  #DIRECT_VS_BASELINE="oasst_test_ST_True_DIRECT_VS_INITVS_equal_INITCTX_False_INITVSGR_True_VS_0.0_CTX_0.0_TM_0.0_LC_0.0_NORM_BatchNorm_DIRCVS_False_RUN_1_1016_162211_epo75_s102"
  NUM_TRAIN_EPOCHS=100
else
  echo "Unknown dataset: $DATASET"
  exit 1
fi

if [[ -n "$NUM_TRAIN_EPOCHS_OVERRIDE" ]]; then
  NUM_TRAIN_EPOCHS="$NUM_TRAIN_EPOCHS_OVERRIDE"
fi


if [[ "$CTX_IMPLEMENTATION" == "KMEANS_THEN_VS" ]]; then
        training_initialization_data_size="all"
    if [[ "$DATASET" == "ultra" ]]; then
        training_initialization_data_size=10000
    fi
else
    training_initialization_data_size=10000
fi

echo $CONFIG
if [[ "$CONFIG" == *"features_apollo_ctx.json"* ]]; then
    NAME=ApolloVSLRMv17
elif [[ "$CONFIG" == *"features_synth_ctx.json"* ]]; then
    NAME=SynthV17_savetest
elif [[ "$CONFIG" == *"llama_ctx_linear.json"* ]]; then
    NAME=LlamaCtxVSLRMv5
elif [[ "$CONFIG" == *"llama_rlhf_linear.json"* ]]; then
  NAME=LlamaBTRMv2
elif [[ "$CONFIG" == *"llama_linear_firstgr_thenvs.json"* ]]; then
  NAME=LlamaSEQ-RMv2
elif [[ "$CONFIG" == *"llama_linear.json"* ]]; then
  NAME=LlamaVSLRMv2
elif [[ "$CONFIG" == *"llama_grounding_linear.json"* ]]; then
  NAME=LlamaGRRMv2
elif [[ "$CONFIG" == *"llama_nolag_linear.json"* ]]; then
  NAME=LlamaVSL-NL-RMv2
elif [[ "$CONFIG" == *"smol_rlhf_linear.json"* ]]; then
  NAME=SmolBTRMv2
elif [[ "$CONFIG" == *"smol_linear.json"* ]]; then
  NAME=SmolVSLRMv2
elif [[ "$CONFIG" == *"smol_ctx_linear.json"* ]]; then
  NAME=SmolCtxVSLRMv17_AEDET
elif [[ "$CONFIG" == *"smol_ctx_linear_ae_kmeans.json"* ]]; then
  NAME=SmolCtxVSLRMv18_AE
elif [[ "$CONFIG" == *"llama_ctx_linear_ae_kmeans.json"* ]]; then
  NAME=LlamaCtxV18_AE
elif [[ "$CONFIG" == *"smol_ctx_linear_gmm_and_classifier.json"* ]]; then
  NAME=SmolCtxVSLRMv17_GMMC
elif [[ "$CONFIG" == *"llama_ctx_linear_gmm_and_classifier.json"* ]]; then
  NAME=LlamaCtxV18_GMMC
elif [[ "$CONFIG" == *"smol_ctx_linear_baseline_directvs.json"* ]]; then
  NAME=SmolCtxVSLRMv18_DIRECTVS
elif [[ "$CONFIG" == *"llama_ctx_linear_baseline_directvs.json"* ]]; then
  NAME=LlamaCtxV18_DIRECTVS
elif [[ "$CONFIG" == *"smol_ctx_linear_baseline.json"* ]]; then
  NAME=SmolCtxVSLRMv18_NC
elif [[ "$CONFIG" == *"llama_ctx_linear_baseline.json"* ]]; then
  NAME=LlamaCtxV18_NC
elif [[ "$CONFIG" == *"smol_ctx_linear_baseline_smooth.json"* ]]; then
  NAME=SmolCtxVSLRMv18_BS
elif [[ "$CONFIG" == *"llama_ctx_linear_baseline_smooth.json"* ]]; then
  NAME=LlamaCtxV18_BS
elif [[ "$CONFIG" == *"smol_ctx_linear_baseline_user_id.json"* ]]; then
  NAME=Smol_USERID
elif [[ "$CONFIG" == *"llama_ctx_linear_baseline_user_id.json"* ]]; then
  NAME=Llama_USERID
elif [[ "$CONFIG" == *"smol_ctx_linear_kmeans.json"* ]]; then
  NAME=Smol_KM
elif [[ "$CONFIG" == *"llama_ctx_linear_kmeans.json"* ]]; then
  NAME=Llama_KM
elif [[ "$CONFIG" == *"pythia.json"* ]]; then
  NAME=Pythia
else
  echo "Unknown config file: $CONFIG"
  exit 1
fi

NAME="${NAME}_ST_${SENTENCE_TRANS}_${CTX_IMPLEMENTATION}_INITVS_${VS_WEIGHT_INIT}_INITCTX_${DOINIT}_INITVSGR_${DOINIT_VS}_VS_${VS_COEFF}_CTX_${CTX_COEFF}_TM_${TEMP}_LC_${LAMBDA}_NORM_${NORM}_DIRCVS_${DIRCVS}"
if [[ -n "$RUN_INDEX" ]]; then
  NAME="${NAME}_RUN_${RUN_INDEX}"
fi
if [[ -n "$RUN_NAME_FILE" ]]; then
  printf '%s\n' "$NAME" > "$RUN_NAME_FILE"
fi

echo "GPUs: $GPUS"
echo "Training with config $CONFIG"
echo "On dataset: $DATASET with discordance_epsilon: $DISCORDANCE_EPSILON"
echo "and num_train_epochs: $NUM_TRAIN_EPOCHS"
echo "Run name: ${GPUS}${NAME}"

CHECKPOINT_NAME=wait
for seed in "${SEEDS[@]}"; do
    # Create a unique temp file for this run to write its wandb run name
    RUN_NAME_TEMP_FILE=$(mktemp)

    args=(
        "$SCRIPT_PYTHON"
        "$CONFIG"
        "--dataset=$DATASET"
        "--run_name=${GPUS}${NAME}"
        "--seed=$seed"
        "--run_name_file=$RUN_NAME_TEMP_FILE"
        #"--recalculate_features"
        #"--repostprocess"
        "--do_train=$DO_TRAIN"
        "--num_train_epochs=$NUM_TRAIN_EPOCHS"
        "--discordance_epsilon=$DISCORDANCE_EPSILON"
        "--training_initialization_data_size=$training_initialization_data_size"
        "--report_to=$REPORT_TO"
    )

    args+=("${GPUDIRECTIVE[@]}")
    args+=("${DEBUG[@]}")
    args+=("${SAVE[@]}")

    printf 'Running:'
    printf ' %q' bash "$SCRIPT" "${args[@]}"
    printf '\n'
    #echo $training_initialization_data_size

    #exit
    bash "$SCRIPT" "${args[@]}"

    # Read the run name that was written by the training process
    if [[ -f "$RUN_NAME_TEMP_FILE" ]]; then
        CHECKPOINT_NAME=$(cat "$RUN_NAME_TEMP_FILE")
        rm "$RUN_NAME_TEMP_FILE"
    else
        echo "Error: Run name file was not created by training script" >&2
        exit 1
    fi
done

if [[ "$DO_TRAIN" == "True" ]]; then
    if [[ -z "$CHECKPOINT_NAME" || "$CHECKPOINT_NAME" == "wait" ]]; then
        echo "Error: Checkpoint name was not set by training script. Omitting eval" >&2
        exit 0
    fi
    echo "Training completed. Checkpoint name: $CHECKPOINT_NAME"
    
    echo "EXECUTING EVAL" 

    bash run_eval.sh \
    --use_cpu="$CPU" \
    --gpus="$GPUS" \
    --model "$MODEL_ALIAS" \
    --dataset "$DATASET" \
    "--checkpoint_path=${CHECKPOINT_NAME}" \
    --do_llm_summarization=False \
    --tsne_perplexity=30 \
    --tsne_seed=0 \
    "--skip_compare_checkpoints=${SKIP_COMPARE_CHECKPOINTS}" \
    --compare_checkpoint_paths "${KNLPMEANS_BASELINE}" "${DIRECT_VS_BASELINE}"


else
    echo "Training was skipped. Using checkpoint name: $CHECKPOINT_NAME"
fi
