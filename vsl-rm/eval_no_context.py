#!/usr/bin/env python3
import os
default_n_threads = 8
os.environ['OPENBLAS_NUM_THREADS'] = f"{default_n_threads}"
os.environ['MKL_NUM_THREADS'] = f"{default_n_threads}"
os.environ['OMP_NUM_THREADS'] = f"{default_n_threads}"

from dataclasses import dataclass, field
from functools import partial
import csv
from pathlib import Path
from pprint import pprint
import sys
import re
from typing import Any, Dict, List, Optional
from enum import Enum
import json
from dotenv import load_dotenv
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import torch
from transformers import (
    HfArgumentParser,
    TrainingArguments,
)

# Make local package imports robust when launched from different working directories.
for candidate in (
    Path(__file__).resolve().parent,
    Path.cwd() / "vsl-rm",
    Path(os.getenv("HOME", "")) / "ValueLearningInGenAI" / "vsl-rm",
):
    if (candidate / "vsllib").exists():
        sys.path.insert(0, str(candidate))
        break

from vsllib.training_utils import (
    MORewardDataCollator,
    MORewardDataCollatorWithPadding,
    build_user_id_mapping,
)
from vsllib.training import CtxMORewardTrainer, MORewardTrainer

from vsllib.dataset_processing import FeatureBasedPreferenceDataset, PairwisePreferenceDataset
from vsllib.defines import (
    EXTRA_KEYS,
    MODEL_DIR,
    RESULTS_DIR,
    REWARD_HEADS_INDICES,
    REWARD_HEADS_OUTPUT,
    PROCESSED_DATASET_PATHS,
    VALUE_SYSTEM_OUTPUT,
    ContextImplementations,
    get_test_indices,
    get_validation_indices,
)
from vsllib.reward_models import (
    CtxData,
    MORMForClassification,
    MORMForSequenceClassification,
    mo_compute_loss_func,
)
from vsllib.model_utils import (
    MORMForClassificationConfig,
)
from vsllib.utils import  ScriptArguments, analyze_clustering, argument_parser, compare_clusterings, kmeans_clustering, compute_lrgr_to_gtvs_agreement, compute_lrgr_to_gtvs_agreement_per_cluster, compute_lrgr_to_lrvs_agreement, compute_lrgr_to_lrvs_agreement_per_cluster, compute_response_token_lengths, compute_value_outcome_agreement, compute_value_outcome_agreement_per_cluster, flatten_metrics_for_csv, obtain_tokenizer, plot_grounding_differences_violin, plot_grounding_differences_violin_by_overall_score, plot_groundings_violin, plot_label_differences_violin, seed_everything, write_metrics_csv

""" TODO: np.seterr(
    divide="raise",
    over="raise",
    invalid="raise",
    under="raise",
)"""


load_dotenv()

@dataclass
class EvalArguments(ScriptArguments):

    checkpoint_paths: List[str] = field(
        default_factory=list,
        metadata={"help": "run name in the directory saved by no_context_vsl.py. If not supplied, will ask the user to select from the available runs in the output directory."},
    )
    checkpoint_path: Optional[str] = field(
        default=None,
        metadata={"help": "run name in the directory saved by no_context_vsl.py. If not supplied, will ask the user to select from the available runs in the output directory."},
    )
    compare_checkpoint_paths: List[str] = field(
        default_factory=list,
        metadata={"help": "Alternative checkpoints whose value-system clustering is compared against that of each evaluated checkpoint (on the evaluated checkpoint's data split). If not supplied, will ask the user to select them (OK to skip)."},
    )
    compare_feature_clusterings: List[str] = field(
        default_factory=list,
        metadata={"help": "Dataset columns to use as additional clustering comparisons, formatted FEATURE_<column>_TYPE_<value_system|context>."},
    )
    skip_compare_checkpoints: bool = field(
        default=True,
        metadata={"help": "If True, do not analyze alternative checkpoints: ignores compare_checkpoint_paths and never prompts for them."},
    )
    plot_results: bool = field(
        default=True,
        metadata={"help": "If True, write evaluation plots. Word clouds are still written when do_llm_summarization is True."},
    )
    compute_cluster_metrics: bool = field(
        default=True,
        metadata={"help": "If True, compute and save cluster-specific metrics and clustering-comparison tables."},
    )
    results_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Path to output CSV file. (Normally saved under .results/script_args.output_dir/script_args.run_name/metrics.csv)"},
    )
    push_to_hub: bool = field(
        default=False,
        metadata={"help": "Whether to push the results to Hugging Face Hub. Requires HF_CLI_TOKEN env variable to be set."},
    )
    weights_only: bool = field(
        default=False,
        metadata={"help": "If True, only extract and save value system weights without running full evaluation."},
    )
    do_llm_summarization: bool = field(
        default=True,
        metadata={"help": "Whether to generate LLM-based context cluster summaries."},
    )

    tsne_perplexity: int = field(
        default=-1,
        metadata={"help": "Perplexity parameter for t-SNE visualization of value system weights."},
    )

    tsne_seed: int = field(
        default=-1,
        metadata={"help": "Random seed for t-SNE visualization of value system weights."},
    )


def _is_valid_checkpoint_dir(path: Path) -> bool:
    if path is None:
        return False
    return (
        path.exists()
        and path.is_dir()
        and (path / "config.json").exists()
    )


def _auto_solve_candidate_checkpoint_path(path: str, output_path: str) -> Path:

    path_obj = Path(path).expanduser()
    if not path_obj.is_absolute():
        path_obj = Path(output_path) / path_obj
    if not _is_valid_checkpoint_dir(path_obj):
        print(f"Warning: The selected checkpoint path does not contain expected files (config.json): {path_obj}")
        # Attempt to resolve nested checkpoint path
        try:
            sub_dirs = [item for item in os.listdir(path_obj) if os.path.isdir(os.path.join(path_obj, item))]
        except FileNotFoundError:
            return None
        if len(sub_dirs) == 1:
            path_obj = path_obj / sub_dirs[0]
        else:
            # Try to select last_checkpoint if in the subdirs
            if "last_checkpoint" in sub_dirs:
                path_obj = path_obj / "last_checkpoint"
            else:
                # get the latest checkpoint, format checkpoint-number (highest is the latest)
                checkpoint_dirs = [d for d in sub_dirs if d.startswith("checkpoint-")]
                if checkpoint_dirs:
                    latest_checkpoint = max(checkpoint_dirs, key=lambda d: int(d.split("-")[1]))
                    path_obj = path_obj / latest_checkpoint
                

        
    return path_obj.resolve()


def _resolve_nested_checkpoint_path(start_path: Path, *, allow_finish: bool) -> Optional[Path]:
    current_path = start_path
    while True:
        if _is_valid_checkpoint_dir(current_path):
            return current_path

        print(
            f"Warning: The selected checkpoint path does not contain expected files "
            f"(config.json): {current_path}"
        )

        subdirs = [item for item in os.listdir(current_path) if os.path.isdir(os.path.join(current_path, item))]
        if not subdirs:
            print(f"No subfolders found in {current_path}.")
            return None

        # Auto-select if only one checkpoint available
        if len(subdirs) == 1:
            print(f"Only one checkpoint available: {subdirs[0]}. Auto-selecting.")
            current_path = current_path / subdirs[0]
            continue

        for i, item in enumerate(subdirs):
            print(f"  - ({i}) {item}")

        prompt = "Please enter the index of the valid checkpoint path from the above list"
        if allow_finish:
            prompt += " or OK to finish"
        prompt += ": "
        print(prompt)
        index_ = input().strip()
        if allow_finish and index_.upper() == "OK":
            return None

        try:
            current_path = current_path / subdirs[int(index_)]
        except (ValueError, IndexError):
            print(f"Invalid index entered: {index_}")
        print("trying...")


def _prompt_for_checkpoint_path(output_path: Path, *, allow_finish: bool, dataset: Optional[str] = None, already_selected: Optional[List[Path]] = None) -> Optional[Path]:
    already_selected = already_selected or []
    
    # Extract top-level checkpoint names from already selected paths
    already_selected_names = set()
    for p in already_selected:
        try:
            # Get the relative path from output_path and extract the top-level name
            rel_path = p.relative_to(output_path)
            top_level_name = rel_path.parts[0]
            already_selected_names.add(top_level_name)
        except ValueError:
            # If p is not relative to output_path, use the name
            already_selected_names.add(p.name)
    
    all_runs = [item for item in os.listdir(output_path) if os.path.isdir(os.path.join(output_path, item)) and len(os.listdir(os.path.join(output_path, item))) > 0]
    
    # Filter: exclude already selected and those not matching dataset
    available_runs = []
    if isinstance(dataset, Enum):
        dataset_str = dataset.value.lower()
    else:   
        dataset_str = dataset.lower() if dataset else None
    for item in all_runs:
        if item in already_selected_names:
            continue
        if dataset_str and dataset_str not in item.lower():
            continue
        available_runs.append(item)
    
    if not available_runs:
        print(f"No available runs found in {output_path}" + (f" matching dataset '{dataset}'" if dataset else "") + ".")
        return None

    while True:
        print(f"Available runs in {output_path}" + (f" (matching dataset '{dataset}')" if dataset else "") + ":")
        for i, item in enumerate(available_runs):
            print(f"  - ({i}) {item}")

        prompt = "Please enter the index of the valid checkpoint path from the above list"
        if allow_finish:
            prompt += " or OK to finish"
        prompt += ": "
        print(prompt)
        index_ = input().strip()
        if allow_finish and index_.upper() == "OK":
            return None

        try:
            checkpoint_path = output_path / available_runs[int(index_)]
        except (ValueError, IndexError):
            print(f"Invalid index entered: {index_}")
            continue

        resolved_checkpoint_path = _resolve_nested_checkpoint_path(
            checkpoint_path,
            allow_finish=allow_finish,
        )
        if resolved_checkpoint_path is not None:
            return resolved_checkpoint_path
        print("trying... 2")

def _resolve_compare_checkpoint_paths(script_args: EvalArguments, output_path: Path, main_checkpoint_paths: List[Path], ask=True) -> List[Path]:
    """Alternative checkpoints for the clustering comparison; prompts (OK to finish) for
    invalid supplied paths, or repeatedly when none were supplied."""
    resolved: List[Path] = []
    for raw_checkpoint_path in script_args.compare_checkpoint_paths:
        candidate_path = _auto_solve_candidate_checkpoint_path(raw_checkpoint_path, str(output_path))
        if _is_valid_checkpoint_dir(candidate_path):
            resolved.append(candidate_path)
            continue
        print(f"Alternative checkpoint path does not exist: {candidate_path}")
        if ask:
            prompted_path = _prompt_for_checkpoint_path(
                output_path,
                allow_finish=True,
                dataset=script_args.dataset,
                already_selected=main_checkpoint_paths + resolved,
            )
            if prompted_path is not None:
                resolved.append(prompted_path)
    if len(script_args.compare_checkpoint_paths) == 0:
        print("Select alternative checkpoints to compare clusterings against (OK to skip/finish).")
        while True and ask:
            prompted_path = _prompt_for_checkpoint_path(
                output_path,
                allow_finish=True,
                dataset=script_args.dataset,
                already_selected=main_checkpoint_paths + resolved,
            )
            if prompted_path is None:
                break
            resolved.append(prompted_path)
    return resolved


def _build_eval_arguments(script_args: EvalArguments, checkpoint_path: Path, results_dir: Path) -> EvalArguments:
    arg_values = vars(script_args).copy()
    arg_values["checkpoint_paths"] = [str(checkpoint_path)]
    arg_values["checkpoint_path"] = str(checkpoint_path)
    arg_values["results_dir"] = str(results_dir)
    return EvalArguments(**arg_values)
def removed_model_path_segment(path: str) -> str:
        path_obj = Path(path).resolve()
        models_root = Path(MODEL_DIR).resolve()
        try:
            return path_obj.relative_to(models_root).as_posix()
        except ValueError:
            return path_obj.name
        
def parse_eval_args() -> tuple[List[EvalArguments], Dict[str, Any]]:
    parser1 = HfArgumentParser(EvalArguments)
    args = parser1.parse_args_into_dataclasses()[0]

    script_args, preset = argument_parser(args)
    script_args: EvalArguments

    

    raw_checkpoint_paths: List[str] = []
    checkpoint_paths_value = getattr(script_args, "checkpoint_paths", None)
    if checkpoint_paths_value:
        if isinstance(checkpoint_paths_value, str):
            raw_checkpoint_paths.append(checkpoint_paths_value)
        else:
            raw_checkpoint_paths.extend(str(path) for path in checkpoint_paths_value)
    elif getattr(script_args, "checkpoint_path", None):
        raw_checkpoint_paths.append(str(script_args.checkpoint_path))

    output_path = Path(script_args.output_path)
    resolved_checkpoint_paths: List[Path] = []

    for raw_checkpoint_path in raw_checkpoint_paths:
        candidate_path = _auto_solve_candidate_checkpoint_path(raw_checkpoint_path, str(output_path))
        if _is_valid_checkpoint_dir(candidate_path):
            resolved_checkpoint_paths.append(candidate_path)
            continue
        else:
            print(f"Checkpoint path does not exist: {candidate_path}")
            prompted_path = _prompt_for_checkpoint_path(
                output_path,
                allow_finish=len(resolved_checkpoint_paths) > 0,
                dataset=script_args.dataset,
                already_selected=resolved_checkpoint_paths,
            )
            if prompted_path is not None:
                resolved_checkpoint_paths.append(prompted_path)
    if len(resolved_checkpoint_paths) == 0:
        while True:
            prompted_path = _prompt_for_checkpoint_path(
                output_path,
                allow_finish=len(resolved_checkpoint_paths) > 0,
                dataset=script_args.dataset,
                already_selected=resolved_checkpoint_paths,
            )
            if prompted_path is None:
                if len(resolved_checkpoint_paths) == 0:
                    print(f"There are no valid checkpoint paths available for model type: {script_args.model_name}. Revise the folders in {output_path}")
                    
                assert len(resolved_checkpoint_paths) > 0, "At least one valid checkpoint path must be provided."
                break
            else:
                resolved_checkpoint_paths.append(prompted_path)

    if script_args.skip_compare_checkpoints:
        script_args.compare_checkpoint_paths = []
    elif not script_args.weights_only:
        script_args.compare_checkpoint_paths = [
            str(path) for path in _resolve_compare_checkpoint_paths(script_args, output_path, resolved_checkpoint_paths, ask=False) if "TODO" not in str(path)
        ]
        
    results_root = Path(script_args.results_dir) if script_args.results_dir is not None and os.path.exists(script_args.results_dir) else Path(RESULTS_DIR)

    eval_script_args_all: List[EvalArguments] = []
    for checkpoint_path in resolved_checkpoint_paths:
        results_dir = results_root / removed_model_path_segment(str(checkpoint_path))
        eval_script_args_all.append(_build_eval_arguments(script_args, checkpoint_path, results_dir))

    return eval_script_args_all, preset




def load_training_args_from_checkpoint(checkpoint_path: str, default_batch_size: int = 8) -> tuple[int, int]:
    """
    Try to load per_device_train_batch_size from checkpoint's training_args.
    Supports both training_args.json and training_args.bin formats.
    Falls back to default if file doesn't exist or is missing the key.
    Returns (per_device_train_batch_size, per_device_eval_batch_size)
    """
    checkpoint_dir = Path(checkpoint_path)
    

    
    # Try BIN format with torch.load (transformers uses torch.save for .bin files)
    training_args_bin = checkpoint_dir / "training_args.bin"
    if training_args_bin.exists():
        try:
            training_args_obj = torch.load(training_args_bin, weights_only=False)
            batch_size = getattr(training_args_obj, "per_device_train_batch_size", default_batch_size)
            eval_batch_size = getattr(training_args_obj, "per_device_eval_batch_size", batch_size)
            print(f"Loaded training batch size from checkpoint (BIN): {batch_size}")
            return batch_size, eval_batch_size
        except Exception as e:
            print(f"Warning: Failed to load training_args.bin: {e}")
    
    print(f"Using default batch size: {default_batch_size}")
    return default_batch_size, default_batch_size


def extract_and_save_value_system_weights( model: MORMForClassification, results_dir: Path) -> None:
    """
    Extract value system weights from model and save to CSV.
    """
    os.makedirs(results_dir, exist_ok=True)
    
    weights = model.value_system_layer.get_value_system_info()
    if isinstance(weights, dict):
        weights = np.array([[weights[key][f"vs_w{i}"] for i in range(model.num_values)] for key in weights.keys() if str(key).startswith("vs")])
    else:
        # Convert weights to numpy if needed
        if isinstance(weights, torch.Tensor):
            weights = weights.cpu().detach().numpy()
        
        weights = np.asarray(weights).flatten()
        
    # Create CSV with weights for each value dimension
    csv_path = results_dir / "value_system_weights.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # Write header
        writer.writerow([f"value_{i}" for i in range(model.num_values)])
        # Write weights row
        if len(weights.shape) > 1:
            for w in weights:
                writer.writerow(w.tolist())
        else:
            writer.writerow(weights.tolist())
    
    print(f"Value system weights saved to: {csv_path.resolve()}")


def load_model(script_args: EvalArguments) -> MORMForClassification:
    model_class = MORMForSequenceClassification if script_args.task_type == "nlp_based" else MORMForClassification
    device = torch.device(
        "cpu" if script_args.use_cpu else
        ("cuda" if torch.cuda.is_available() else "cpu")
    )
    return model_class.from_pretrained(
        str(script_args.checkpoint_path),
    ).to(device=device)


def build_dataset(script_args: EvalArguments, model: MORMForClassification, tokenizer) -> tuple[FeatureBasedPreferenceDataset | PairwisePreferenceDataset, MORewardDataCollator, Optional[torch.nn.Module]]:
    """Load the processed dataset, split with script_args.data_seed, and its collator."""
    torch_dtype = model.config.dtype
    embed_model = None
    train_path = PROCESSED_DATASET_PATHS[script_args.dataset]
    extra_keep_keys = EXTRA_KEYS[script_args.dataset]
    test_proportion_or_indices = get_test_indices(script_args.dataset)
    eval_proportion_or_indices = get_validation_indices(script_args.dataset)

    if script_args.task_type == "nlp_based":
        dc = MORewardDataCollatorWithPadding(
            tokenizer=tokenizer,
            max_length=int(script_args.max_length),
            dtype=torch_dtype,
            use_embeddings=bool(script_args.use_extracted_features),
        )
        embed_model = model.full_model if script_args.use_extracted_features else None
        print("EMBED MODEL:", embed_model)
        print("FEATURES:", script_args.use_extracted_features)

        sentence_model = None
        if model.config.use_sentence_transformer:
            sentence_model = SentenceTransformer(f'sentence-transformers/{model.config.sentence_transformer_name}')

        dataset = PairwisePreferenceDataset(
                        train_path,
                        tokenizer,
                        from_disk=True,
                        use_sentence_transformer=model.config.use_sentence_transformer,
                        sentence_model=sentence_model,
                        normalize_context=script_args.normalize_context_features,
                        extra_keep_keys=extra_keep_keys,
                        retokenize=False,
                        recalculate_embeddings=False,
                        use_embeddings=bool(script_args.use_extracted_features),
                        model_reference=embed_model,
                        collator=dc,
                        split_seed=int(script_args.data_seed),
                        eval_proportion_or_indices=eval_proportion_or_indices,
                        test_proportion_or_indices=test_proportion_or_indices,
                        cleanup_cache_files=False,
                    )
    else:
        dc = MORewardDataCollator(dtype=torch_dtype)
        dataset = FeatureBasedPreferenceDataset(train_path,
                                                from_disk=True,
                                                normalize_context=script_args.normalize_context_features,
                                                extra_keep_keys=extra_keep_keys,
                                                repostprocess=False,
                                                recalculate_features=False,
                                                use_extracted_features=script_args.use_extracted_features,
                                                collator=dc,
                                                split_seed=int(script_args.data_seed),
                                                eval_proportion_or_indices=eval_proportion_or_indices,
                                                test_proportion_or_indices=test_proportion_or_indices,
                                                cleanup_cache_files=False,
                                                )
    if ContextImplementations(model.config.context_implementation) == ContextImplementations.USER_ID:
        existing_mapping = getattr(model.config, "user_id_to_index", None)
        user_id_to_index = build_user_id_mapping(dataset.train_dataset, existing_mapping=existing_mapping)
        dc.user_id_to_index = user_id_to_index

    if model.num_values != len(dataset.value_keys):
        raise ValueError(
            f"Model num_values ({model.num_values}) does not match dataset value key count ({len(dataset.value_keys)}). Perhaps you have loaded a model that is not compatible with the dataset? Check your checkpoint path and dataset choice."
        )
    return dataset, dc, embed_model


def build_trainer(script_args: EvalArguments, model: MORMForClassification, dataset, dc) -> MORewardTrainer:
    """Evaluation-only trainer using the exact same metric and loss functions as training."""
    model_name_for_maps = getattr(model.config, "base_model_name_or_path", script_args.model_name)
    reward_heads_module_name = REWARD_HEADS_OUTPUT.get(model_name_for_maps, None)
    value_system_module_name = VALUE_SYSTEM_OUTPUT.get(model_name_for_maps, None)
    reward_head_indices = REWARD_HEADS_INDICES.get(model_name_for_maps, {}).get(script_args.dataset, None)

    if bool(script_args.use_frozen_base_model):
        if reward_head_indices is not None:
            if len(dataset.value_keys) != len(reward_head_indices):
                raise ValueError(
                    "Mismatch between dataset value key count and reward head indices: "
                    f"{len(dataset.value_keys)} vs {len(reward_head_indices)}"
                )

    # Read-only eval args; MORewardTrainer still needs TrainingArguments.
    per_device_train_batch_size, per_device_eval_batch_size = load_training_args_from_checkpoint(
        str(script_args.checkpoint_path)
    )
    bf16 = bool(script_args.bf16) if script_args.task_type != "feature_based" else False
    eval_args = TrainingArguments(
        output_dir=str(script_args.results_dir),
        seed=int(script_args.seed),
        data_seed=int(script_args.data_seed),
        per_device_eval_batch_size=per_device_eval_batch_size,
        per_device_train_batch_size=per_device_train_batch_size,
        remove_unused_columns=False,
        bf16=bf16,
        logging_strategy="steps",
        logging_steps=1,
        report_to="none",
        label_names=["labels"],
        use_cpu=script_args.use_cpu,
        do_train=False,
        do_eval=True,
        save_strategy="no",
    )

    # Keep these in sync with model config if base-model reward heads are active.
    model.config.base_model_reward_heads_module_name = reward_heads_module_name if bool(script_args.use_frozen_base_model) else model.config.base_model_reward_heads_module_name
    model.config.base_model_value_system_module_name = value_system_module_name if bool(script_args.use_frozen_base_model) else model.config.base_model_value_system_module_name

    if ContextImplementations(model.config.context_implementation) == ContextImplementations.NO_CONTEXT:
        trainer_class = MORewardTrainer
    else:
        trainer_class = CtxMORewardTrainer
    trainer_extra_kwargs = dict(
        compute_loss_func=partial(
            mo_compute_loss_func, config=model.config, training_variables=model.training_variables),
    )

    print("TR", trainer_extra_kwargs)
    pprint(trainer_extra_kwargs)
    pprint(eval_args.__dict__)
    return trainer_class(
        model=model,
        args=eval_args,
        eval_dataset=dataset.test_dataset,
        compute_metrics=partial(trainer_class.compute_metrics_custom,
                                config=model.config, training_variables=model.training_variables),
        data_collator=dc,
        **trainer_extra_kwargs
    )


# ---------------------------------------------------------------------------
# Clustering analysis and cross-checkpoint clustering comparison
# ---------------------------------------------------------------------------

# (split name, trainer metric prefix); split names match the evaluate_contexts output files.
CLUSTERING_SPLITS = (("validation", "eval"), ("test", "test"))
# Clusterings compared across checkpoints. Every available clustering is analyzed per checkpoint.
COMPARED_CLUSTERINGS = ("value_system", "context")


@dataclass
class ModelClusterings:
    """Per-pair cluster labels of one checkpoint, {split: {clustering: (n_pairs,) labels}},
    and the number of clusters each clustering was configured with."""
    name: str
    labels: Dict[str, Dict[str, np.ndarray]]
    configured_k: Dict[str, int]


@dataclass(frozen=True)
class FeatureClustering:
    reference: str
    feature: str
    clustering: str


def _parse_feature_clustering(reference: str) -> FeatureClustering:
    match = re.fullmatch(
        r"FEATURE_(.+)_TYPE_(value_system|context)", reference, re.IGNORECASE
    )
    if match is None:
        raise ValueError(
            f"Invalid feature clustering '{reference}'; expected "
            "FEATURE_<column>_TYPE_<value_system|context>."
        )
    clustering = match.group(2).casefold()
    return FeatureClustering(
        f"FEATURE_{match.group(1)}_TYPE_{clustering}",
        match.group(1),
        clustering,
    )


def _feature_value_payload(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, dict):
        return {str(key): _feature_value_payload(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_feature_value_payload(item) for item in value]
    return value


def _feature_cluster_labels(
    split_dataset,
    feature_clustering: FeatureClustering,
) -> tuple[np.ndarray, Dict[int, Any]]:
    if feature_clustering.feature not in split_dataset.column_names:
        raise ValueError(
            f"Dataset split does not contain feature column "
            f"'{feature_clustering.feature}' required by "
            f"{feature_clustering.reference}."
        )
    feature_values = split_dataset[feature_clustering.feature]
    encoded_values = [
        json.dumps(
            _feature_value_payload(value),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        for value in feature_values
    ]
    ordered_values = sorted(set(encoded_values))
    cluster_by_value = {
        value: cluster for cluster, value in enumerate(ordered_values)
    }
    labels = np.asarray(
        [cluster_by_value[value] for value in encoded_values], dtype=np.int64
    )
    values_by_cluster = {
        cluster: json.loads(value)
        for cluster, value in enumerate(ordered_values)
    }
    return labels, values_by_cluster


def _feature_cluster_detail_rows(
    split_dataset,
    others: Dict[str, Any],
    feature_clustering: FeatureClustering,
) -> List[Dict[str, Any]]:
    labels, values_by_cluster = _feature_cluster_labels(
        split_dataset, feature_clustering
    )
    ctx = others.get("ctx")
    if not isinstance(ctx, dict) or ctx.get("vs_predicted") is None:
        raise ValueError(
            "Feature-cluster summaries require model-predicted value systems."
        )
    predicted = ctx["vs_predicted"]
    if isinstance(predicted, torch.Tensor):
        predicted = predicted.detach().cpu().numpy()
    predicted = np.asarray(predicted)
    if len(predicted) == 2 * len(labels):
        predicted = _per_pair(predicted, "vs_predicted")
    if len(predicted) != len(labels):
        raise ValueError(
            f"Feature labels ({len(labels)}) and predicted value systems "
            f"({len(predicted)}) must align one-per-pair."
        )

    rows = []
    for cluster, feature_value in values_by_cluster.items():
        cluster_mask = labels == cluster
        rows.append(
            {
                "feature": feature_clustering.feature,
                "clustering": feature_clustering.reference,
                "cluster": cluster,
                "size": int(cluster_mask.sum()),
                "feature_value": json.dumps(
                    feature_value, sort_keys=True, allow_nan=False
                ),
                "mean_value_system": json.dumps(
                    np.mean(predicted[cluster_mask], axis=0).tolist(),
                    allow_nan=False,
                ),
            }
        )
    return rows


def _configured_k(config: MORMForClassificationConfig) -> Dict[str, int]:
    return {"value_system": int(config.max_value_systems), "context": int(config.max_contexts)}


def _per_pair(x, name: str) -> np.ndarray:
    """Collapse interleaved (option1, option2) rows to one row per pair. Both options
    share the pair's prompt, hence its context features and cluster assignments."""
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu()
        x = (x.float() if x.is_floating_point() else x).numpy()
    x = np.asarray(x)
    if len(x) % 2 != 0:
        raise ValueError(f"{name}: expected interleaved option1/option2 rows, got an odd number ({len(x)}).")
    mismatched = ~np.isclose(x[0::2], x[1::2]).reshape(len(x) // 2, -1).all(axis=1)
    if mismatched.any():
        print(f"Warning: {name} differs between option1 and option2 in {mismatched.mean():.2%} of pairs; using option1's.")
    return x[0::2]


def extract_pair_clusterings(others: Dict[str, Any]) -> tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Per-pair context features and cluster labels from a CtxMORewardTrainer.evaluate() "others" output."""
    ctx = others["ctx"]
    features = _per_pair(ctx["context_features"], "context_features")
    clusterings = {"value_system": _per_pair(ctx["vs_assignments"], "vs_assignments")}
    if ctx.get("ctx_assignments") is not None:
        clusterings["context"] = _per_pair(ctx["ctx_assignments"], "ctx_assignments")
    return features, clusterings


def collect_alternative_clusterings(checkpoint_path: str, main_args: EvalArguments, tokenizer, main_dataset) -> Optional[ModelClusterings]:
    """Inference-only evaluation of an alternative checkpoint on the main checkpoint's
    split (main_args.data_seed), returning its per-pair cluster labels."""
    alt_args = _build_eval_arguments(main_args, Path(checkpoint_path), Path(main_args.results_dir))
    print(f"CLUSTERING INFERENCE FOR ALTERNATIVE CHECKPOINT: {checkpoint_path}")
    model = load_model(alt_args)
    model.eval()
    if ContextImplementations(model.config.context_implementation) == ContextImplementations.NO_CONTEXT:
        print(f"Warning: {checkpoint_path} is a NO_CONTEXT model (no clustering); skipping it.")
        del model
        torch.cuda.empty_cache()
        return None

    dataset, dc, embed_model = build_dataset(alt_args, model, tokenizer)
    trainer = build_trainer(alt_args, model, dataset, dc)
    labels = {}
    for (split_name, metric_prefix), split_dataset, main_split_dataset in zip(
        CLUSTERING_SPLITS,
        (dataset.eval_dataset, dataset.test_dataset),
        (main_dataset.eval_dataset, main_dataset.test_dataset),
    ):
        split_contexts = np.array(split_dataset.select_columns(["context"])["context"])
        main_contexts = np.array(main_split_dataset.select_columns(["context"])["context"])
        if not np.array_equal(split_contexts, main_contexts):
            print(f"Warning: the {split_name} split of {checkpoint_path} does not match the main checkpoint's; skipping it.")
            labels = None
            break
        metrics = trainer.evaluate(eval_dataset=split_dataset, metric_key_prefix=metric_prefix)
        _, labels[split_name] = extract_pair_clusterings(metrics.pop("others"))

    configured_k = _configured_k(model.config)
    model.to(device="cpu")
    del trainer, dataset, model, dc, embed_model
    torch.cuda.empty_cache()
    if labels is None:
        return None
    return ModelClusterings(removed_model_path_segment(checkpoint_path), labels, configured_k)


def _save_clustering_table(rows: List[Dict[str, Any]], output_dir: str, name: str) -> None:
    table = pd.DataFrame(rows)
    path = Path(output_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(f"{name}:\n{table.to_string(index=False)}\nSaved to: {path.resolve()}")


def evaluate_clusterings(script_args: EvalArguments, model: MORMForClassification, tokenizer, dataset,
                         split_outputs: Dict[str, Dict[str, Any]],
                         alternatives_cache: Dict[tuple, Optional[ModelClusterings]]) -> None:
    """Writes, per split in `split_outputs` ({split: evaluate() "others"}):
    - <split>_clustering_analysis.csv: internal quality (utils.CLUSTERING_QUALITY_METRICS)
      and accuracy against KMeans (KMeans as ground truth) of every clustering of the
      main checkpoint and of each alternative in script_args.compare_checkpoint_paths,
      plus the KMeans reference itself.
    - <split>_clustering_similarity.csv: similarity (utils.CLUSTERING_SIMILARITY_METRICS)
      between the main checkpoint's and each alternative's COMPARED_CLUSTERINGS.
    All clusterings are scored in the main checkpoint's context-feature space. KMeans is
    fit on its train split with each clustering's configured number of clusters."""
    features, main_labels = {}, {}
    for split_name, others in split_outputs.items():
        features[split_name], main_labels[split_name] = extract_pair_clusterings(others)
    main = ModelClusterings(removed_model_path_segment(str(script_args.checkpoint_path)), main_labels, _configured_k(model.config))
    train_features = np.asarray(
        dataset.train_dataset.select_columns([model.vs_features_name])[model.vs_features_name], dtype=np.float32)
    feature_clusterings = [
        _parse_feature_clustering(reference)
        for reference in script_args.compare_feature_clusterings
    ]
    train_feature_labels = {
        feature.reference: _feature_cluster_labels(dataset.train_dataset, feature)[0]
        for feature in feature_clusterings
    }
    feature_cluster_counts = {
        reference: len(np.unique(labels))
        for reference, labels in train_feature_labels.items()
    }

    # Free the GPU for the alternative checkpoints; only numpy outputs are needed from here on.
    model.to(device="cpu")
    torch.cuda.empty_cache()
    alternatives: List[ModelClusterings] = []
    if not script_args.skip_compare_checkpoints:
        for checkpoint_path in script_args.compare_checkpoint_paths:
            cache_key = (checkpoint_path, int(script_args.data_seed))
            if cache_key not in alternatives_cache:
                alternatives_cache[cache_key] = collect_alternative_clusterings(checkpoint_path, script_args, tokenizer, dataset)
            if alternatives_cache[cache_key] is not None:
                alternatives.append(alternatives_cache[cache_key])

    all_ks = sorted(
        {
            k
            for clusterings in (main, *alternatives)
            for k in clusterings.configured_k.values()
        }
        | set(feature_cluster_counts.values())
    )
    kmeans_by_k = {k: kmeans_clustering(train_features, K=k) for k in all_ks}
    feature_cluster_detail_rows = []
    for split_name in split_outputs:
        split_features = features[split_name].astype(np.float32)
        split_dataset = (
            dataset.eval_dataset if split_name == "validation" else dataset.test_dataset
        )
        kmeans_labels = {k: kmeans.predict(split_features) for k, kmeans in kmeans_by_k.items()}

        analysis_rows = [
            {"model": f"KMeans(K={k})", "clustering": "kmeans", **analyze_clustering(split_features, labels)}
            for k, labels in kmeans_labels.items()
        ]
        for clusterings in (main, *alternatives):
            for clustering_name, labels in clusterings.labels[split_name].items():
                reference = {"kmeans": kmeans_labels[clusterings.configured_k[clustering_name]]}
                analysis_rows.append({"model": clusterings.name, "clustering": clustering_name,
                                      **analyze_clustering(split_features, labels, reference_labels=reference)})
        for feature in feature_clusterings:
            feature_labels, _ = _feature_cluster_labels(split_dataset, feature)
            feature_kmeans_labels = kmeans_labels[feature_cluster_counts[feature.reference]]
            analysis_rows.append(
                {
                    "model": main.name,
                    "clustering": feature.reference,
                    **analyze_clustering(
                        split_features,
                        feature_labels,
                        reference_labels={"kmeans": feature_kmeans_labels},
                    ),
                }
            )
            if split_name == "test":
                feature_cluster_detail_rows.extend(
                    _feature_cluster_detail_rows(
                        split_dataset,
                        split_outputs[split_name],
                        feature,
                    )
                )
        _save_clustering_table(analysis_rows, script_args.results_dir, f"{split_name}_clustering_analysis.csv")
        _save_clustering_table(analysis_rows, script_args.results_dir, f"{split_name}_cluster_analysis.csv")
        
        similarity_rows = []
        if not script_args.skip_compare_checkpoints:
            for alternative in alternatives:
                for clustering_name in COMPARED_CLUSTERINGS:
                    if clustering_name in main.labels[split_name] and clustering_name in alternative.labels[split_name]:
                        similarity_rows.append({
                            "main": main.name, "other": alternative.name, "clustering": clustering_name,
                            **compare_clusterings(main.labels[split_name][clustering_name],
                                                alternative.labels[split_name][clustering_name], "main", "other"),
                        })
            for feature in feature_clusterings:
                if feature.clustering not in main.labels[split_name]:
                    raise ValueError(
                        f"{main.name} does not expose a '{feature.clustering}' "
                        f"clustering required to compare against {feature.reference}."
                    )
                feature_labels, _ = _feature_cluster_labels(split_dataset, feature)
                similarity_rows.append(
                    {
                        "main": main.name,
                        "other": feature.reference,
                        "clustering": feature.clustering,
                        **compare_clusterings(
                            main.labels[split_name][feature.clustering],
                            feature_labels,
                            "main",
                            "feature",
                        ),
                    }
                )
            if similarity_rows:
                _save_clustering_table(similarity_rows, script_args.results_dir, f"{split_name}_clustering_similarity.csv")
                _save_clustering_table(similarity_rows, script_args.results_dir, f"{split_name}_similarity.csv")
    if feature_cluster_detail_rows:
        _save_clustering_table(
            feature_cluster_detail_rows,
            script_args.results_dir,
            "test_feature_clusters.csv",
        )


def main() -> None:
    script_args_all, preset = parse_eval_args()
    script_args_all: List[EvalArguments]
    
    print("EVAL ARGUMENTS PARSED")
    # Alternative checkpoints' clusterings, keyed (checkpoint_path, data_seed), reused across main checkpoints.
    alternatives_cache: Dict[tuple, Optional[ModelClusterings]] = {}
    for script_args in script_args_all:
        if not os.path.exists(os.path.join(str(script_args.checkpoint_path), "seed_info.json")):
            print(f"Warning: seed_info.json not found in checkpoint path: {script_args.checkpoint_path}. Using default seeds.")
            script_args.seed = 42
            script_args.data_seed = 42
        else:
            with open(os.path.join(str(script_args.checkpoint_path), "seed_info.json"), "r", encoding="utf-8") as fp:
                seed_info = json.load(fp)
            script_args.seed = seed_info.get("seed", script_args.seed)
            script_args.data_seed = seed_info.get("dataseed", script_args.data_seed)
        
        seed_everything(int(script_args.seed))
        
        #torch_dtype = torch.bfloat16 if script_args.bf16 else torch.float32
        #print("TORCH DTYPE:", torch_dtype )
        print("LOADING TOKENIZER...")
        if script_args.task_type == "nlp_based":
            tokenizer = obtain_tokenizer(script_args, preset)
        else: 
            tokenizer= None
            
        #tokenizer = obtain_tokenizer(script_args, preset=preset, checkpoint_path=script_args.checkpoint_path)
        print("LOADED TOKENIZER")
        print(f"LOADING MODEL... ({script_args.checkpoint_path})")
        import subprocess

        def du(path: str) -> str:
            """disk usage in human readable format (e.g. '2,1GB')"""
            return subprocess.check_output(['du','-sh', path]).split()[0].decode('utf-8')
        checkpoint_size = du(script_args.checkpoint_path)
        print(f"Checkpoint size: {checkpoint_size}")

        model = load_model(script_args)

        torch_dtype = model.config.dtype
        #print("VS", model.value_system_layer.get_value_system_info())
        print("MODEL DETAILS:", model, "MODEL DTYPE:", model.dtype, "MODEL CONFIG DTYPE:", torch_dtype)
        print("MODEL DTYPE", list(model.value_system_layer.parameters())[0].dtype)
        print("FIRST PARAMETER:", next(model.parameters()), next(model.parameters()).dtype)
        print("TRAINING VARIABLES:", model.training_variables.state_dict(), model.training_variables.lagrange_multipliers.dtype)
        
        if script_args.push_to_hub:
            from transformers import AutoConfig, AutoModelForSequenceClassification
            print("Pushing model to Hugging Face Hub...?")
            input("")
            AutoConfig.register("morm_for_sequence_classification", MORMForClassificationConfig)
            AutoModelForSequenceClassification.register(MORMForClassificationConfig, MORMForSequenceClassification)
            
            mo_1 = AutoModelForSequenceClassification.from_pretrained(
                    str(script_args.checkpoint_path),
                )
            print("MODEL DETAILS:", model)
            print("MODEL DTYPE", model.value_system_layer.weight.dtype)
            print("FIRST PARAMETER:", next(model.parameters()))
            print("TRAINING VARIABLES:", model.training_variables.state_dict())
            

        model.eval()
        embed_model = None
        dataset = None
        dc = None
         # Extract and save value system weights if requested
        
        results_path = Path(script_args.results_dir)
    
        extract_and_save_value_system_weights(
            model,
            results_path
        )
        print(f"Weight extraction complete for checkpoint: {script_args.checkpoint_path}")
        model = model.to(device="cpu")
        embed_model = embed_model.to(device="cpu") if embed_model is not None else None
        
        if bool(script_args.weights_only):
            del model, tokenizer, dc, embed_model, dataset
            torch.cuda.empty_cache()
            continue

        dataset, dc, embed_model = build_dataset(script_args, model, tokenizer)
        trainer = build_trainer(script_args, model, dataset, dc)

        print(f"Starting test evaluation... {len(dataset.test_dataset)} examples")
        pprint(vars(dataset))
        
        metrics_test = trainer.evaluate(eval_dataset=dataset.test_dataset, metric_key_prefix="test")
        
        if "others" in metrics_test.keys():
            others_test = metrics_test.pop("others")
        flat_metrics_test = flatten_metrics_for_csv(metrics_test)
        write_metrics_csv(flat_metrics_test, script_args.results_dir, name="test_metrics.csv")

        print("Test evaluation complete.")
        print(f"Checkpoint: {script_args.checkpoint_path}")
        print(f"CSV saved to: {Path(script_args.results_dir).resolve()}")
        print("Starting eval evaluation...")
        metrics_eval = trainer.evaluate(eval_dataset=dataset.eval_dataset, metric_key_prefix="eval")
        
        if "others" in metrics_eval.keys():
            
            others_eval = metrics_eval.pop("others")
        flat_metrics_eval = flatten_metrics_for_csv(metrics_eval)
        write_metrics_csv(flat_metrics_eval, script_args.results_dir, name="eval_metrics.csv")

        print("Eval evaluation complete.")
        print(f"Checkpoint: {script_args.checkpoint_path}")
        print(f"CSV saved to: {Path(script_args.results_dir).resolve()}")
        print("IF IS INSTANCE---")
        if isinstance(trainer, CtxMORewardTrainer):
            trainer: CtxMORewardTrainer

            value_names = list(dataset.value_keys)
            if script_args.compute_cluster_metrics and script_args.task_type == "nlp_based":
                eval_response_lengths = compute_response_token_lengths(dataset.eval_dataset)
                test_response_lengths = compute_response_token_lengths(dataset.test_dataset)
            else:
                eval_response_lengths = None
                test_response_lengths = None
            for split_name, others_split, split_dataset in (
                ("eval", others_eval, dataset.eval_dataset),
                ("test", others_test, dataset.test_dataset),
            ):
                groundings = others_split.get("groundings")
                ctx_dict = others_split.get("ctx")
                cluster_labels = ctx_dict.get("vs_assignments") if isinstance(ctx_dict, dict) else None
                pairwise_labels = others_split.get("pairwise_labels")
                pairwise_predictions = others_split.get("pairwise_predictions")
                if groundings is not None:
                    groundings = np.asarray(groundings)
                    cluster_labels = np.asarray(cluster_labels) if cluster_labels is not None else None
                    if cluster_labels is not None and len(cluster_labels) != len(groundings):
                        raise RuntimeError(
                            f"Evaluation output alignment failure for {split_name}: "
                            f"groundings has {len(groundings)} rows but cluster labels "
                            f"has {len(cluster_labels)} rows."
                        )

                    # Ground-truth dataset labels, one (option1, option2) pair per row,
                    # aligned to the same pairs/clusters via the split dataset's
                    # original order. NOTE: option1 is NOT guaranteed to be the
                    # preferred response (score1/score2 -- the last column of labels --
                    # determine that independently per pair); that's why the diff plots
                    # below reorder explicitly rather than assuming index 0 is preferred.
                    n_pairs = len(groundings) // 2
                    pair_cluster_labels = cluster_labels[0:2 * n_pairs:2] if cluster_labels is not None else None

                    # Grounding-to-outcome sign-agreement diagnostics -- GTGR-To-GTVS
                    # (dataset-only/model-independent), LRGR-To-GTVS and LRGR-To-LRVS
                    # (involve the model's own predictions) -- shown above every violin
                    # plot below, both dataset-wide and per value-system cluster.
                    gtgr_to_gtvs_agreement = None
                    lrgr_to_gtvs_agreement = None
                    lrgr_to_lrvs_agreement = None
                    gtgr_to_gtvs_agreement_per_cluster = None
                    lrgr_to_gtvs_agreement_per_cluster = None
                    lrgr_to_lrvs_agreement_per_cluster = None
                    if script_args.compute_cluster_metrics and pairwise_labels is not None:
                        pairwise_labels_arr = np.asarray(pairwise_labels)
                        m = min(len(pairwise_labels_arr), n_pairs)
                        gtgr_to_gtvs_agreement = compute_value_outcome_agreement(pairwise_labels_arr[:m])
                        if pair_cluster_labels is not None:
                            gtgr_to_gtvs_agreement_per_cluster = compute_value_outcome_agreement_per_cluster(
                                pairwise_labels_arr[:m], pair_cluster_labels[:m])
                        if pairwise_predictions is not None:
                            pairwise_predictions_arr = np.asarray(pairwise_predictions)
                            m = min(m, len(pairwise_predictions_arr))
                            lrgr_to_gtvs_agreement = compute_lrgr_to_gtvs_agreement(
                                pairwise_predictions_arr[:m], pairwise_labels_arr[:m])
                            if pair_cluster_labels is not None:
                                lrgr_to_gtvs_agreement_per_cluster = compute_lrgr_to_gtvs_agreement_per_cluster(
                                    pairwise_predictions_arr[:m], pairwise_labels_arr[:m], pair_cluster_labels[:m])
                    if script_args.compute_cluster_metrics and pairwise_predictions is not None:
                        pairwise_predictions_arr = np.asarray(pairwise_predictions)
                        m = min(len(pairwise_predictions_arr), n_pairs)
                        lrgr_to_lrvs_agreement = compute_lrgr_to_lrvs_agreement(pairwise_predictions_arr[:m])
                        if pair_cluster_labels is not None:
                            lrgr_to_lrvs_agreement_per_cluster = compute_lrgr_to_lrvs_agreement_per_cluster(
                                pairwise_predictions_arr[:m], pair_cluster_labels[:m])

                    value_outcome_agreements = {
                        "GTGR-To-GTVS": gtgr_to_gtvs_agreement,
                        "LRGR-To-GTVS": lrgr_to_gtvs_agreement,
                        "LRGR-To-LRVS": lrgr_to_lrvs_agreement,
                    }
                    value_outcome_agreements_per_cluster = {
                        "GTGR-To-GTVS": gtgr_to_gtvs_agreement_per_cluster,
                        "LRGR-To-GTVS": lrgr_to_gtvs_agreement_per_cluster,
                        "LRGR-To-LRVS": lrgr_to_lrvs_agreement_per_cluster,
                    }

                    if script_args.plot_results:
                        plot_groundings_violin(
                            groundings,
                            value_names,
                            os.path.join(script_args.results_dir, f"{split_name}_groundings_violin.png"),
                            cluster_labels=cluster_labels,
                            title=f"Grounding predictions ({split_name} set)"
                            + (" by value-system cluster" if cluster_labels is not None else ""),
                            value_outcome_agreements=value_outcome_agreements,
                            value_outcome_agreements_per_cluster=value_outcome_agreements_per_cluster,
                        )

                    labels_array = np.asarray(split_dataset["labels"])  # (N_pairs, 2, num_values + 1)
                    value_labels = labels_array[:, :, :-1]  # (N_pairs, 2, num_values)
                    overall_scores = labels_array[:, :, -1]  # (N_pairs, 2)
                    n_label_pairs = min(n_pairs, len(value_labels))
                    if pair_cluster_labels is not None:
                        pair_cluster_labels = pair_cluster_labels[:n_label_pairs]

                    if script_args.plot_results:
                        plot_grounding_differences_violin(
                            groundings,
                            value_labels,
                            value_names,
                            os.path.join(script_args.results_dir, f"{split_name}_groundings_diff_violin.png"),
                            cluster_labels=cluster_labels,
                            title=f"Grounding differences, higher-labeled - lower-labeled per value ({split_name} set)"
                            + (" by value-system cluster" if cluster_labels is not None else ""),
                            value_outcome_agreements=value_outcome_agreements,
                            value_outcome_agreements_per_cluster=value_outcome_agreements_per_cluster,
                        )
                        plot_grounding_differences_violin_by_overall_score(
                            groundings,
                            overall_scores,
                            value_names,
                            os.path.join(script_args.results_dir, f"{split_name}_groundings_diff_by_overall_score_violin.png"),
                            cluster_labels=cluster_labels,
                            title=f"Grounding differences, preferred - non-preferred by overall score ({split_name} set)"
                            + (" by value-system cluster" if cluster_labels is not None else ""),
                            value_outcome_agreements=value_outcome_agreements,
                            value_outcome_agreements_per_cluster=value_outcome_agreements_per_cluster,
                        )

                        plot_label_differences_violin(
                            value_labels[:n_label_pairs],
                            overall_scores[:n_label_pairs],
                            value_names,
                            os.path.join(script_args.results_dir, f"{split_name}_label_diff_violin.png"),
                            cluster_labels=pair_cluster_labels,
                            title=f"Ground-truth value label differences, preferred - non-preferred by overall score ({split_name} set)"
                            + (" by value-system cluster" if pair_cluster_labels is not None else ""),
                            value_outcome_agreements=value_outcome_agreements,
                            value_outcome_agreements_per_cluster=value_outcome_agreements_per_cluster,
                        )
            print("Starting context evaluation...")
            output = trainer.evaluate_contexts(eval_dataset=dataset.eval_dataset,
                                                test_dataset=dataset.test_dataset,
                                                train_dataset=dataset.train_dataset,
                                                validation_output=others_eval, test_output=others_test, output_dir=script_args.results_dir,
                                               reducer_kwargs={
                                                   "tsne_perplexity": script_args.tsne_perplexity,
                                                   "tsne_seed": script_args.tsne_seed},
                                               value_names=value_names,
                                               eval_response_lengths=eval_response_lengths,
                                               test_response_lengths=test_response_lengths,
                                               plot_results=script_args.plot_results,
                                               compute_cluster_metrics=script_args.compute_cluster_metrics,
                                               do_llm_summarization=script_args.do_llm_summarization,
                                               llm_provider=script_args.llm_provider)
            print("Saving context evaluation...")
            save_context_evaluation(output, output_dir=script_args.results_dir)
            print("DOING CLUSTER METRICS", script_args.compute_cluster_metrics)
            
            if script_args.compute_cluster_metrics:

                evaluate_clusterings(script_args, model, tokenizer, dataset,
                                     {"validation": others_eval, "test": others_test},
                                     alternatives_cache)
        
        elif script_args.compare_checkpoint_paths:
            print(f"Warning: {script_args.checkpoint_path} is a NO_CONTEXT model (no clustering); skipping the clustering comparison.")
        else:
            print("IT IS NOT INSTANCE---")
        model = model.to(device="cpu")
        embed_model = embed_model.to(device="cpu") if embed_model is not None else None
        del trainer, dataset, model, tokenizer, dc, embed_model
        torch.cuda.empty_cache()

def denumpify_detensorize(metrics: dict|list|tuple|np.generic|torch.Tensor) -> dict|list|tuple|float:
    """
    Recursively calls `.item()` on the element of the dictionary passed
    """
    if isinstance(metrics, (list, tuple)):
        return type(metrics)(denumpify_detensorize(m) for m in metrics)
    elif isinstance(metrics, dict):
        return type(metrics)({k: denumpify_detensorize(v) for k, v in metrics.items()})
    elif isinstance(metrics, np.generic):
        return float(metrics.item())
    elif isinstance(metrics, torch.Tensor):
        if metrics.numel() == 1:
            return float(metrics.item())
        else:
            return [denumpify_detensorize(m) for m in metrics.detach().cpu().tolist()]
    return metrics

def save_context_evaluation(output: dict, output_dir="") -> None:
    print("CONTEXT OUTPUT")
    pprint(output)
    
    for c,d in output.items():
        if "feature" in c:
            output.pop(c)
    output = denumpify_detensorize(output)
    with open(os.path.join(output_dir, "context_evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4) 
    
if __name__ == "__main__":
    main()
