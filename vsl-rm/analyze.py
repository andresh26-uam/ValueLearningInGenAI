#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind


DEFAULT_RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"
LLAMA_OR_SMOL = "llama"  # TODO: make this configurable
TEST_OR_EVAL = "eval"  # TODO: make this configurable
RUN_EVAL_PLOT_RESULTS = False
SKIP_COMPARE_CHECKPOINTS = True
RUN_EVAL_COMPUTE_CLUSTER_METRICS = True
RUN_EVAL_DO_LLM_SUMMARIZATION = False
LINE_PLOT_TRANSFORMS: dict[str, Callable[[float], float]] = {
    "none": lambda value: value,
    "negative": lambda value: -value,
}

@dataclass
class GroupDefinition:
    label: str
    folders: list[Path]
    metric_sources: dict[str, str] = field(default_factory=dict)


@dataclass
class GroupMetrics:
    definition: GroupDefinition
    frame: pd.DataFrame
    weights_frame: pd.DataFrame = field(default_factory=pd.DataFrame)
    metrics_files: list[Path] = field(default_factory=list)


@dataclass(frozen=True)
class MetricDefinition:
    source: str
    label: str


@dataclass(frozen=True)
class ClusterMetricDefinition:
    source: str
    label: str
    clustering: str


@dataclass(frozen=True)
class SimilarityColumn:
    against_group: str
    metric: ClusterMetricDefinition

    @property
    def label(self) -> str:
        return f"{self.against_group}: {self.metric.label}"


@dataclass(frozen=True)
class SimilarityObservation:
    source_group: str
    source_folder: Path
    against_group: str
    against_folder: Optional[Path]
    metric: ClusterMetricDefinition
    value: float


@dataclass(frozen=True)
class FeatureClusteringDefinition:
    reference: str
    feature: str
    clustering: str


def _latex_escape(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    escaped = value
    for key, replacement in replacements.items():
        escaped = escaped.replace(key, replacement)
    return escaped


def _latex_row(cells: list[str]) -> str:
    return " & ".join(cells) + r" \\"


def _has_todo_folder(path: Path) -> bool:
    return any("TODO" in part for part in path.parts)


def _resolve_metrics_folder(path: Path, test_or_eval="test") -> Optional[Path]:
    folder = path.parent if path.is_file() else path
    if _has_todo_folder(folder):
        return None
    if path.is_file() and path.name == f"{test_or_eval}_metrics.csv":
        return path.parent
    if path.is_dir() and (path / f"{test_or_eval}_metrics.csv").is_file():
        return path
    if path.is_dir():
        matches = [
            csv_path.parent
            for csv_path in path.rglob(f"{test_or_eval}_metrics.csv")
            if not _has_todo_folder(csv_path.parent)
        ]
        if len(matches) == 1:
            return matches[0]
    return None


def _config_groups(payload: object) -> list[dict]:
    if isinstance(payload, dict):
        groups = payload.get("groups", payload.get("group", []))
    else:
        groups = payload
    if not isinstance(groups, list):
        raise ValueError("The analysis config must define groups as a list.")
    return [group for group in groups if isinstance(group, dict)]


def _group_label(item: dict) -> str:
    folders = item.get("folders") or item.get("paths") or item.get("folder") or []
    if isinstance(folders, (str, Path)):
        folders = [folders]
    return str(item.get("name") or item.get("label") or (Path(folders[0]).name if folders else ""))


def _group_reference_name(reference: object) -> Optional[str]:
    if isinstance(reference, dict):
        reference = reference.get("group") or reference.get("name")
    if reference is None:
        return None
    return str(reference)


def _folder_reference_key(folder: str | Path, results_root: Optional[Path] = None) -> str:
    path = Path(folder).expanduser()
    if path.is_absolute() and results_root is not None:
        try:
            path = path.relative_to(results_root)
        except ValueError:
            pass
    return path.as_posix().removeprefix("./")


def _matching_group_labels(reference: str, labels: list[str]) -> list[str]:
    exact_matches = [label for label in labels if label.casefold() == reference.casefold()]
    if exact_matches:
        return exact_matches
    prefix = reference.casefold()
    return [
        label for label in labels
        if label.casefold().startswith(prefix + "-")
        or label.casefold().startswith(prefix + "_")
    ]


def _feature_clustering_definition(reference: str) -> Optional[FeatureClusteringDefinition]:
    match = re.fullmatch(r"FEATURE_(.+)_TYPE_(value_system|context)", reference, re.IGNORECASE)
    if match is None:
        return None
    clustering = match.group(2).casefold()
    canonical_reference = f"FEATURE_{match.group(1)}_TYPE_{clustering}"
    return FeatureClusteringDefinition(canonical_reference, match.group(1), clustering)


def _feature_clustering_definitions(payload: object) -> list[FeatureClusteringDefinition]:
    if not isinstance(payload, dict):
        return []
    definitions = []
    seen = set()
    for comparison in payload.get("clustering_similarity", []):
        if not isinstance(comparison, dict):
            continue
        references = comparison.get("against", [])
        if isinstance(references, (str, dict)):
            references = [references]
        for reference in references:
            name = _group_reference_name(reference)
            definition = (
                _feature_clustering_definition(name)
                if name is not None
                else None
            )
            if definition is not None and definition.reference not in seen:
                seen.add(definition.reference)
                definitions.append(definition)
    return definitions


def _feature_cluster_metric_definitions(
    metric_definitions: list[ClusterMetricDefinition],
    feature_definitions: list[FeatureClusteringDefinition],
) -> list[ClusterMetricDefinition]:
    derived = [
        ClusterMetricDefinition(
            metric.source,
            f"{metric.label} ({feature.feature})",
            feature.reference,
        )
        for feature in feature_definitions
        for metric in metric_definitions
        if metric.clustering == feature.clustering
    ]
    return [*metric_definitions, *derived]


def _cluster_metric_definitions(payload: object, key: str) -> list[ClusterMetricDefinition]:
    if not isinstance(payload, dict):
        return []
    raw_metrics = payload.get(key, [])
    if not isinstance(raw_metrics, list):
        raise ValueError(f"'{key}' must be a list of metric definitions")

    definitions = []
    for index, item in enumerate(raw_metrics):
        if not isinstance(item, dict):
            raise ValueError(f"Invalid {key} entry at index {index}: expected an object")
        source = item.get("id")
        label = item.get("name")
        clustering = item.get("clustering")
        if source is None or label is None or clustering is None:
            raise ValueError(
                f"{key} entry {index} must define 'id', 'name', and 'clustering'"
            )
        clustering = str(clustering)
        if clustering not in {"value_system", "context"}:
            raise ValueError(
                f"Unsupported clustering type '{clustering}' in {key} entry {index}"
            )
        definitions.append(
            ClusterMetricDefinition(str(source), str(label), clustering)
        )

    label_counts: dict[str, int] = {}
    for definition in definitions:
        label_counts[definition.label] = label_counts.get(definition.label, 0) + 1
    return [
        ClusterMetricDefinition(
            definition.source,
            (
                f"{definition.label} ({definition.clustering.replace('_', ' ')})"
                if label_counts[definition.label] > 1
                else definition.label
            ),
            definition.clustering,
        )
        for definition in definitions
    ]


def _comparison_targets_by_source(payload: object) -> dict[str, list[str]]:
    config_groups = _config_groups(payload)
    labels = [_group_label(item) for item in config_groups]
    groups_by_label = dict(zip(labels, config_groups))
    target_paths_by_source: dict[str, list[str]] = {}
    if not isinstance(payload, dict):
        return target_paths_by_source

    for comparison in payload.get("clustering_similarity", []):
        if not isinstance(comparison, dict):
            continue
        raw_from = comparison.get("from", [])
        if isinstance(raw_from, (str, dict)):
            raw_from = [raw_from]
        source_labels = []
        for reference in raw_from:
            name = _group_reference_name(reference)
            if name is None or name.casefold().startswith("feature_"):
                continue
            source_labels.extend(_matching_group_labels(name, labels))

        raw_against = comparison.get("against", [])
        if isinstance(raw_against, (str, dict)):
            raw_against = [raw_against]
        target_labels: list[str] = []
        for reference in raw_against:
            name = _group_reference_name(reference)
            if name is None or name.casefold().startswith("feature_"):
                continue
            target_labels.extend(_matching_group_labels(name, labels))
        target_paths = []
        for label in target_labels:
            folders = groups_by_label[label].get("folders") or groups_by_label[label].get("paths") or groups_by_label[label].get("folder") or []
            if isinstance(folders, (str, Path)):
                folders = [folders]
            target_paths.extend(str(folder) for folder in folders)

        for label in source_labels:
            folders = groups_by_label[label].get("folders") or groups_by_label[label].get("paths") or groups_by_label[label].get("folder") or []
            if isinstance(folders, (str, Path)):
                folders = [folders]
            for folder in folders:
                paths = target_paths_by_source.setdefault(_folder_reference_key(folder), [])
                for target_path in target_paths:
                    if target_path not in paths:
                        paths.append(target_path)

    return target_paths_by_source


def _feature_targets_by_source(
    payload: object,
    results_root: Optional[Path] = None,
) -> dict[str, list[FeatureClusteringDefinition]]:
    config_groups = _config_groups(payload)
    labels = [_group_label(item) for item in config_groups]
    groups_by_label = dict(zip(labels, config_groups))
    feature_targets_by_source: dict[str, list[FeatureClusteringDefinition]] = {}
    if not isinstance(payload, dict):
        return feature_targets_by_source

    for comparison in payload.get("clustering_similarity", []):
        if not isinstance(comparison, dict):
            continue
        raw_from = comparison.get("from", [])
        if isinstance(raw_from, (str, dict)):
            raw_from = [raw_from]
        source_labels = []
        for reference in raw_from:
            name = _group_reference_name(reference)
            if name is not None and not name.casefold().startswith("feature_"):
                source_labels.extend(_matching_group_labels(name, labels))

        raw_against = comparison.get("against", [])
        if isinstance(raw_against, (str, dict)):
            raw_against = [raw_against]
        feature_targets = []
        for reference in raw_against:
            name = _group_reference_name(reference)
            definition = (
                _feature_clustering_definition(name)
                if name is not None
                else None
            )
            if definition is not None and definition not in feature_targets:
                feature_targets.append(definition)

        for source_label in source_labels:
            folders = (
                groups_by_label[source_label].get("folders")
                or groups_by_label[source_label].get("paths")
                or groups_by_label[source_label].get("folder")
                or []
            )
            if isinstance(folders, (str, Path)):
                folders = [folders]
            for folder in folders:
                source_key = _folder_reference_key(folder, results_root)
                targets = feature_targets_by_source.setdefault(source_key, [])
                for feature_target in feature_targets:
                    if feature_target not in targets:
                        targets.append(feature_target)

    return feature_targets_by_source


def _similarity_comparisons(
    payload: object,
    groups: list[GroupDefinition],
) -> list[
    tuple[
        GroupDefinition,
        GroupDefinition | FeatureClusteringDefinition,
        list[ClusterMetricDefinition],
    ]
]:
    if not isinstance(payload, dict):
        return []
    labels = [group.label for group in groups if "NG" not in group.label]
    groups_by_label = {group.label: group for group in groups if "NG" not in group.label}
    comparisons = []
    for comparison in payload.get("clustering_similarity", []):
        if not isinstance(comparison, dict):
            raise ValueError("Each 'clustering_similarity' entry must be an object")
        raw_from = comparison.get("from", [])
        if isinstance(raw_from, (str, dict)):
            raw_from = [raw_from]
        source_labels = []
        for reference in raw_from:
            name = _group_reference_name(reference)
            if name is None or name.casefold().startswith("feature_"):
                continue
            matches = _matching_group_labels(name, labels)
            if not matches:
                print(f"Skipping similarity source group not present in the config: {name}")
            source_labels.extend(matches)

        raw_against = comparison.get("against", [])
        if isinstance(raw_against, (str, dict)):
            raw_against = [raw_against]
        target_labels = []
        for reference in raw_against:
            name = _group_reference_name(reference)
            if name is None:
                continue
            feature_target = _feature_clustering_definition(name)
            if feature_target is not None:
                target_labels.append(feature_target)
                continue
            matches = _matching_group_labels(name, labels)
            if not matches:
                print(f"Skipping similarity target group not present in the config: {name}")
            target_labels.extend(matches)

        raw_metric_payload = {"clustering_similarity": comparison.get("metrics", [])}
        metrics = _cluster_metric_definitions(raw_metric_payload, "clustering_similarity")
        for source_label in source_labels:
            for target_label in target_labels:
                if isinstance(target_label, FeatureClusteringDefinition):
                    if any(
                        metric.clustering != target_label.clustering
                        for metric in metrics
                    ):
                        raise ValueError(
                            f"Similarity metrics for {target_label.reference} "
                            f"must use clustering='{target_label.clustering}'."
                        )
                    comparisons.append(
                        (groups_by_label[source_label], target_label, metrics)
                    )
                elif source_label != target_label:
                    comparisons.append(
                        (groups_by_label[source_label], groups_by_label[target_label], metrics)
                    )
    return comparisons


def _checkpoint_argument(folder: str | Path) -> str:
    parts = Path(folder).expanduser().parts
    model_root_index = next(
        (index for index, part in enumerate(parts) if part.startswith("no_context_vsl-")),
        None,
    )
    if model_root_index is not None and len(parts) > model_root_index + 2:
        return Path(*parts[model_root_index + 1 : -1]).as_posix()
    if len(parts) >= 3:
        return Path(*parts[1:-1]).as_posix()
    return Path(folder).as_posix()


def _run_evaluation(
    raw_folder: str,
    comparing_folders: object = None,
    comparing_features: Optional[list[FeatureClusteringDefinition]] = None,
) -> None:
    project_root = Path(__file__).resolve().parents[1]
    checkpoint_path = _checkpoint_argument(raw_folder)
    namemodel = "llama" if "llama" in checkpoint_path.lower() else "smol" if "smol" in checkpoint_path.lower() else None
    if namemodel is None:
        raise ValueError(f"Could not determine model type from checkpoint path: {checkpoint_path}")
    command = [
        "bash",
        str(project_root / "run_eval.sh"),
        f"--checkpoint_path={checkpoint_path}",
        f"--model={namemodel}", # TODO!!!!
        f"--dataset={str(checkpoint_path).split('_')[0]}",
        f"--plot_results={RUN_EVAL_PLOT_RESULTS}",
        f"--compute_cluster_metrics={RUN_EVAL_COMPUTE_CLUSTER_METRICS}",
        f"--do_llm_summarization={RUN_EVAL_DO_LLM_SUMMARIZATION}",
    ]
    if isinstance(comparing_folders, dict):
        comparing_paths = [str(path) for path in comparing_folders.values()]
    elif comparing_folders is None:
        comparing_paths = []
    else:
        comparing_paths = [_checkpoint_argument(path) for path in comparing_folders]
    if comparing_paths:
        command.extend(["--compare_checkpoint_paths", *comparing_paths])
        command.extend([f"--skip_compare_checkpoints={SKIP_COMPARE_CHECKPOINTS}"])
    else:
        command.extend([f"--skip_compare_checkpoints=True"])
    
    if comparing_features:
        command.extend(
            [
                "--compare_feature_clusterings",
                *(feature.reference for feature in comparing_features),
            ]
        )
        
    subprocess.run(command, cwd=project_root, check=True)


def _load_metrics_frame(folder: Path, test_or_eval) -> pd.DataFrame:
    csv_path = folder / f"{test_or_eval}_metrics.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing {test_or_eval}_metrics.csv in {folder}")

    frame = pd.read_csv(csv_path)
    if frame.empty:
        raise ValueError(f"Empty metrics CSV: {csv_path}")

    numeric_frame = frame.apply(pd.to_numeric, errors="coerce")
    numeric_frame = numeric_frame.dropna(axis=1, how="all")
    return numeric_frame


def _load_value_system_weights_frame(folder: Path) -> pd.DataFrame:
    csv_path = folder / "value_system_weights.csv"
    if not csv_path.is_file():
        return pd.DataFrame()

    frame = pd.read_csv(csv_path)
    if frame.empty:
        return pd.DataFrame()

    numeric_frame = frame.apply(pd.to_numeric, errors="coerce")
    numeric_frame = numeric_frame.dropna(axis=1, how="all")
    return numeric_frame


def _load_group_from_folders(group: GroupDefinition, test_or_eval) -> GroupMetrics:
    frames = []
    weight_frames = []
    metrics_files = []
    for folder in group.folders:
        resolved_folder = _resolve_metrics_folder(folder, test_or_eval)
        if resolved_folder is None:
            raise FileNotFoundError(f"Could not locate {test_or_eval}_metrics.csv for folder: {folder}")
        frames.append(_load_metrics_frame(resolved_folder, test_or_eval))
        metrics_files.append((resolved_folder / f"{test_or_eval}_metrics.csv").resolve())
        weights_frame = _load_value_system_weights_frame(resolved_folder)
        if not weights_frame.empty:
            weight_frames.append(weights_frame)

    combined = pd.concat(frames, ignore_index=True, sort=True)
    combined = combined.select_dtypes(include=[np.number])
    combined_weights = pd.concat(weight_frames, ignore_index=True, sort=True) if weight_frames else pd.DataFrame()
    combined_weights = combined_weights.select_dtypes(include=[np.number]) if not combined_weights.empty else combined_weights
    return GroupMetrics(group, combined, combined_weights, metrics_files)


def _load_groups_from_json(
    json_file: Path,
    results_root: Path,
    comparison_targets_by_source: Optional[dict[str, list[str]]] = None,
    feature_targets_by_source: Optional[
        dict[str, list[FeatureClusteringDefinition]]
    ] = None,
    test_or_eval: str = "test",
) -> list[GroupDefinition]:
    payload = json.loads(json_file.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        groups_payload = payload.get("groups", payload.get("group", []))
    else:
        groups_payload = payload

    groups: list[GroupDefinition] = []
    for index, item in enumerate(groups_payload):
        if not isinstance(item, dict):
            raise ValueError(f"Invalid group entry at index {index}: expected an object")

        raw_folders = item.get("folders") or item.get("paths") or item.get("folder")
        if raw_folders is None:
            raise ValueError(f"Group entry {index} does not define folders")
        if isinstance(raw_folders, (str, Path)):
            raw_folders = [raw_folders]

        resolved_folders: list[Path] = []
        for raw_folder in raw_folders:
            candidate = Path(raw_folder).expanduser()
            if not candidate.is_absolute():
                candidate = (results_root / candidate).resolve()
            if _has_todo_folder(candidate):
                print(f"Skipping TODO folder: {candidate}")
                continue
            print(f"Resolving metrics folder for group {index}, candidate: {candidate}")
            resolved = _resolve_metrics_folder(candidate, test_or_eval=test_or_eval)
            if resolved is None:
                matching_checkpoints = [
                    folder.parent
                    for folder in results_root.rglob(f"{test_or_eval}_metrics.csv")
                    if raw_folder.casefold() in folder.parent.as_posix().casefold()
                    and not _has_todo_folder(folder.parent)
                ]
                
                if len(matching_checkpoints) == 1:
                    resolved = matching_checkpoints[0]
                else:
                    source_key = _folder_reference_key(raw_folder)
                    if comparison_targets_by_source and source_key in comparison_targets_by_source:
                        comparison_folders = comparison_targets_by_source[source_key]
                    else:
                        comparison_folders = item.get("comparing_folders")
                    feature_targets = (
                        feature_targets_by_source.get(source_key, [])
                        if feature_targets_by_source
                        else []
                    )
                    _run_evaluation(
                        str(raw_folder), comparison_folders, feature_targets
                    )
                    resolved = _resolve_metrics_folder(candidate, test_or_eval)
                    if resolved is None:
                        matching_checkpoints = [
                            folder.parent
                            for folder in results_root.rglob(f"{test_or_eval}_metrics.csv")
                            if raw_folder.casefold() in folder.parent.as_posix().casefold()
                            and not _has_todo_folder(folder.parent)
                        ]
                        if len(matching_checkpoints) == 1:
                            resolved = matching_checkpoints[0]
                    if resolved is None:
                        raise FileNotFoundError(
                            f"Could not resolve a metrics folder for '{raw_folder}' in group {index} "
                            "after running evaluation"
                        )
            resolved_folders.append(resolved)

        if not resolved_folders:
            print(f"Skipping group {index}: no eligible folders remain.")
            continue

        metric_sources: dict[str, str] = {}
        raw_metrics = item.get("metrics") or item.get("metric_mapping") or item.get("metric_map")
        if isinstance(raw_metrics, dict):
            for label, source_name in raw_metrics.items():
                metric_sources[str(label)] = str(source_name)
        elif isinstance(raw_metrics, list):
            for metric_index, metric_item in enumerate(raw_metrics):
                if isinstance(metric_item, str):
                    metric_sources[metric_item] = metric_item
                    continue
                if isinstance(metric_item, dict):
                    source_name = metric_item.get("source") or metric_item.get("name") or metric_item.get("metric")
                    if source_name is None:
                        raise ValueError(f"Metric entry {metric_index} in group {index} does not define a source field")
                    label = metric_item.get("label") or metric_item.get("display") or metric_item.get("latex") or source_name
                    metric_sources[str(label)] = str(source_name)
                    continue
                raise ValueError(f"Invalid metric entry at index {metric_index} in group {index}: expected a string or object")

        label = item.get("name") or item.get("label") or resolved_folders[0].name
        groups.append(GroupDefinition(label=label, folders=resolved_folders, metric_sources=metric_sources))

    return groups


def _ensure_cluster_analysis_outputs(
    groups: list[GroupDefinition],
    results_root: Path,
    comparison_targets_by_source: dict[str, list[str]],
    feature_targets_by_source: dict[str, list[FeatureClusteringDefinition]],
    cluster_metric_definitions: list[ClusterMetricDefinition],
    similarity_comparisons: list[
        tuple[
            GroupDefinition,
            GroupDefinition | FeatureClusteringDefinition,
            list[ClusterMetricDefinition],
        ]
    ],
    test_or_eval="test"
) -> None:
    if not RUN_EVAL_COMPUTE_CLUSTER_METRICS:
        return

    similarity_requirements: dict[
        str, list[tuple[str | FeatureClusteringDefinition, ClusterMetricDefinition]]
    ] = {}
    if similarity_comparisons is not None:
        for source_group, against_group, metrics in similarity_comparisons:
            for source_folder in source_group.folders:
                source_key = _folder_reference_key(source_folder, results_root)
                requirements = similarity_requirements.setdefault(source_key, [])
                targets = (
                    [against_group]
                    if isinstance(against_group, FeatureClusteringDefinition)
                    else against_group.folders
                )
                for against_target in targets:
                    for metric in metrics:
                        requirement = (
                            against_target
                            if isinstance(against_target, FeatureClusteringDefinition)
                            else str(against_target),
                            metric,
                        )
                        if requirement not in requirements:
                            requirements.append(requirement)

    evaluated_folders = set()
    for group in groups:
        for folder in group.folders:
            folder_key = _folder_reference_key(folder, results_root)
            if folder_key in evaluated_folders:
                continue
            evaluated_folders.add(folder_key)
            cluster_analysis_csv = folder / "test_clustering_analysis.csv"
            legacy_cluster_analysis_csv = folder / "test_cluster_analysis.csv"
            similarity_csv = folder / "test_similarity.csv"
            legacy_similarity_csv = folder / "test_clustering_similarity.csv"
            compare_paths = comparison_targets_by_source.get(folder_key, [])
            compare_features = feature_targets_by_source.get(folder_key, [])
            analysis_csv = next(
                (
                    path
                    for path in (cluster_analysis_csv, legacy_cluster_analysis_csv)
                    if path.is_file()
                ),
                None,
            )
            needs_cluster_analysis = bool(cluster_metric_definitions) and (
                analysis_csv is None
                or not _cluster_analysis_csv_is_complete(
                    analysis_csv, cluster_metric_definitions, folder, results_root
                )
            ) 
            
            if "NO_CONTEXT" in str(folder):
                needs_cluster_analysis = False
                needs_similarity = False
            existing_similarity_csv = next(
                (
                    path
                    for path in (similarity_csv, legacy_similarity_csv)
                    if path.is_file()
                ),
                None,
            )
            needs_similarity = bool(compare_paths or compare_features) and (
                existing_similarity_csv is None
                or not _similarity_csv_is_complete(
                    existing_similarity_csv,
                    similarity_requirements.get(folder_key, []),
                    folder,
                    results_root,
                )
            )
            needs_feature_values = bool(compare_features) and not (
                _feature_cluster_values_complete(
                    folder / f"{test_or_eval}_feature_clusters.csv", compare_features
                )
            )
            if needs_cluster_analysis or (needs_similarity and not SKIP_COMPARE_CHECKPOINTS) or needs_feature_values:
                _run_evaluation(folder_key, compare_paths, compare_features)


def _cluster_analysis_csv_is_complete(
    csv_path: Path,
    metric_definitions: list[ClusterMetricDefinition],
    source_folder: Path,
    results_root: Path,
) -> bool:
    frame = pd.read_csv(csv_path)
    if "clustering" not in frame.columns:
        return False
    source_rows = _source_model_rows(frame, source_folder, results_root)
    for metric in metric_definitions:
        metric_rows = source_rows.loc[
            source_rows["clustering"].astype(str) == metric.clustering
        ]
        column = _metric_column(metric_rows, metric.source)
        if column is None or pd.to_numeric(
            metric_rows[column], errors="coerce"
        ).notna().sum() == 0:
            return False
    return True


def _similarity_csv_is_complete(
    csv_path: Path,
    requirements: list[
        tuple[str | FeatureClusteringDefinition, ClusterMetricDefinition]
    ],
    source_folder: Path,
    results_root: Path,
) -> bool:
    if not requirements:
        return True
    frame = pd.read_csv(csv_path)
    if not {"main", "other", "clustering"}.issubset(frame.columns):
        return False
    source_rows = _source_model_rows(
        frame.rename(columns={"main": "model"}), source_folder, results_root
    )
    for target, metric in requirements:
        column = _metric_column(source_rows, metric.source)
        if column is None:
            return False
        if isinstance(target, FeatureClusteringDefinition):
            target_rows = source_rows.loc[
                (source_rows["other"].astype(str) == target.reference)
                & (source_rows["clustering"].astype(str) == target.clustering)
            ]
            if pd.to_numeric(target_rows[column], errors="coerce").notna().sum() == 0:
                return False
            continue
        target_rows = source_rows.loc[
            source_rows["other"].astype(str).map(
                lambda other: _path_suffix_score(other, target) >= 2
            )
            & (source_rows["clustering"].astype(str) == metric.clustering)
        ]
        if pd.to_numeric(target_rows[column], errors="coerce").notna().sum() == 0:
            return False
    return True


def _load_metric_definitions(json_file: Path) -> list[MetricDefinition]:
    payload = json.loads(json_file.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return []

    raw_metrics = payload.get("metrics") or payload.get("metric_mapping") or payload.get("metric_map")
    if raw_metrics is None:
        return []

    metric_definitions: list[MetricDefinition] = []
    if isinstance(raw_metrics, dict):
        for source_name, display_name in raw_metrics.items():
            metric_definitions.append(MetricDefinition(source=str(source_name), label=str(display_name)))
        return metric_definitions

    if isinstance(raw_metrics, list):
        print("RAW METRICS LIST???,", raw_metrics)
        for index, item in enumerate(raw_metrics):
            if isinstance(item, str):
                metric_definitions.append(MetricDefinition(source=item, label=item))
                continue
            if isinstance(item, dict):
                print("ITEM???,", item)
                source_name = item.get("source") or item.get("name") or item.get("metric")
                if source_name is None:
                    raise ValueError(f"Metric entry {index} does not define a source field")
                display_name = item.get("label") or item.get("latex") or item.get("display") or source_name
                metric_definitions.append(MetricDefinition(source=str(source_name), label=str(display_name)))
                continue
            raise ValueError(f"Invalid metric entry at index {index}: expected a string or object")
        return metric_definitions

    raise ValueError("'metrics' must be a mapping or a list")


def _collect_group_metrics(groups: list[GroupDefinition], test_or_eval) -> list[GroupMetrics]:
    return [_load_group_from_folders(group, test_or_eval) for group in groups]


def _selected_metric_definitions(groups: list[GroupMetrics], metric_definitions: list[MetricDefinition]) -> list[MetricDefinition]:
    if metric_definitions:
        return metric_definitions

    metric_set: set[str] = set()
    for group in groups:
        metric_set.update(group.definition.metric_sources.keys())

    if metric_set:
        return [MetricDefinition(source=metric_name, label=metric_name) for metric_name in sorted(metric_set)]

    for group in groups:
        metric_set.update(column for column in group.frame.columns if column != "__source_folder__")

    return [MetricDefinition(source=metric_name, label=metric_name) for metric_name in sorted(metric_set)]


def _selected_weight_definitions(groups: list[GroupMetrics]) -> list[MetricDefinition]:
    weight_columns: set[str] = set()
    for group in groups:
        weight_columns.update(column for column in group.weights_frame.columns if column != "__source_folder__")

    return [MetricDefinition(source=weight_column, label=weight_column) for weight_column in sorted(weight_columns)]


def _path_components(path: str | Path) -> tuple[str, ...]:
    return tuple(
        part.casefold()
        for part in str(path).replace("\\", "/").split("/")
        if part and part != "."
    )


def _path_suffix_score(candidate: str, expected: str | Path) -> int:
    candidate_parts = _path_components(candidate)
    expected_parts = _path_components(expected)
    score = 0
    for candidate_part, expected_part in zip(
        reversed(candidate_parts), reversed(expected_parts)
    ):
        if candidate_part != expected_part:
            break
        score += 1
    return score


def _source_model_rows(frame: pd.DataFrame, folder: Path, results_root: Path) -> pd.DataFrame:
    if "model" not in frame.columns:
        return frame.iloc[0:0]
    try:
        expected = folder.resolve().relative_to(results_root.resolve()).as_posix()
    except ValueError:
        expected = folder.as_posix()
    scores = frame["model"].astype(str).map(
        lambda value: _path_suffix_score(value, expected)
    )
    if scores.empty or scores.max() < 2:
        return frame.iloc[0:0]
    return frame.loc[scores == scores.max()]


def _metric_column(frame: pd.DataFrame, source: str) -> Optional[str]:
    for candidate in (source, source.replace("-", "_")):
        if candidate in frame.columns:
            return candidate
    return None


def _cluster_analysis_groups(
    groups: list[GroupDefinition],
    metric_definitions: list[ClusterMetricDefinition],
    results_root: Path,
) -> list[GroupMetrics]:
    cluster_groups = []
    for group in groups:
        run_rows = []
        for folder in group.folders:
            csv_path = folder / "test_clustering_analysis.csv"
            if not csv_path.is_file():
                csv_path = folder / "test_cluster_analysis.csv"
            if not csv_path.is_file():
                continue
            frame = pd.read_csv(csv_path)
            source_rows = _source_model_rows(frame, folder, results_root)
            run_row = {metric.label: np.nan for metric in metric_definitions}
            if "clustering" in source_rows.columns:
                for metric in metric_definitions:
                    metric_rows = source_rows.loc[
                        source_rows["clustering"].astype(str) == metric.clustering
                    ]
                    column = _metric_column(metric_rows, metric.source)
                    if column is not None and not metric_rows.empty:
                        values = pd.to_numeric(metric_rows[column], errors="coerce").dropna()
                        if not values.empty:
                            run_row[metric.label] = float(values.iloc[0])
            run_rows.append(run_row)
        frame = pd.DataFrame(run_rows, columns=[metric.label for metric in metric_definitions])
        cluster_groups.append(GroupMetrics(group, frame))
    return cluster_groups


def _similarity_csv(folder: Path) -> Optional[Path]:
    for filename in ("test_similarity.csv", "test_clustering_similarity.csv"):
        csv_path = folder / filename
        if csv_path.is_file():
            return csv_path
    return None


def _collect_similarity_values(
    comparisons: list[
        tuple[
            GroupDefinition,
            GroupDefinition | FeatureClusteringDefinition,
            list[ClusterMetricDefinition],
        ]
    ],
    results_root: Path,
) -> tuple[
    list[SimilarityColumn],
    dict[tuple[str, Path], dict[SimilarityColumn, list[float]]],
    list[SimilarityObservation],
]:
    columns = []
    values_by_run: dict[tuple[str, Path], dict[SimilarityColumn, list[float]]] = {}
    observations = []
    for source_group, against_group, metrics in comparisons:
        for metric in metrics:
            against_label = (
                against_group.reference
                if isinstance(against_group, FeatureClusteringDefinition)
                else against_group.label
            )
            column = SimilarityColumn(against_label, metric)
            if column not in columns:
                columns.append(column)
        for source_folder in source_group.folders:
            values_by_run.setdefault((source_group.label, source_folder), {})
        for source_folder in source_group.folders:
            csv_path = _similarity_csv(source_folder)
            if csv_path is None:
                continue
            frame = pd.read_csv(csv_path)
            if "main" not in frame.columns or "other" not in frame.columns:
                continue
            source_rows = _source_model_rows(
                frame.rename(columns={"main": "model"}),
                source_folder,
                results_root,
            )
            for metric in metrics:
                column_name = _metric_column(source_rows, metric.source)
                if column_name is None or "clustering" not in source_rows.columns:
                    continue
                if isinstance(against_group, FeatureClusteringDefinition):
                    feature_rows = source_rows.loc[
                        (source_rows["other"].astype(str) == against_group.reference)
                        & (
                            source_rows["clustering"].astype(str)
                            == against_group.clustering
                        )
                    ]
                    numeric_values = pd.to_numeric(
                        feature_rows[column_name], errors="coerce"
                    ).dropna()
                    if numeric_values.empty:
                        continue
                    key = (source_group.label, source_folder)
                    run_values = values_by_run.setdefault(key, {})
                    run_values.setdefault(column, []).extend(
                        float(value) for value in numeric_values
                    )
                    observations.extend(
                        SimilarityObservation(
                            source_group.label,
                            source_folder,
                            against_label,
                            None,
                            metric,
                            float(value),
                        )
                        for value in numeric_values
                    )
                    continue
                metric_rows = source_rows.loc[
                    source_rows["clustering"].astype(str) == metric.clustering
                ]
                for against_folder in against_group.folders:
                    try:
                        against_ref = against_folder.resolve().relative_to(
                            results_root.resolve()
                        ).as_posix()
                    except ValueError:
                        against_ref = against_folder.as_posix()
                    target_scores = metric_rows["other"].astype(str).map(
                        lambda model_ref: _path_suffix_score(model_ref, against_ref)
                    )
                    if target_scores.empty or target_scores.max() < 2:
                        continue
                    against_rows = metric_rows.loc[
                        target_scores == target_scores.max()
                    ]
                    numeric_values = pd.to_numeric(
                        against_rows[column_name], errors="coerce"
                    ).dropna()
                    if numeric_values.empty:
                        continue
                    key = (source_group.label, source_folder)
                    run_values = values_by_run.setdefault(key, {})
                    run_values.setdefault(column, []).extend(
                        float(value) for value in numeric_values
                    )
                    observations.extend(
                        SimilarityObservation(
                            source_group.label,
                            source_folder,
                            against_label,
                            against_folder,
                            metric,
                            float(value),
                        )
                        for value in numeric_values
                    )
    return columns, values_by_run, observations


def _group_column(group: GroupMetrics, source_name: str) -> Optional[pd.Series]:
    if source_name in group.frame.columns:
        return group.frame[source_name]
    if source_name in group.weights_frame.columns:
        return group.weights_frame[source_name]
    return None


def _normalize_group_metrics(group: GroupMetrics, metric_definitions: list[MetricDefinition]) -> GroupMetrics:
    normalized_columns: dict[str, pd.Series] = {}
    for metric in metric_definitions:
        source_name = group.definition.metric_sources.get(metric.label, metric.source)
        column = _group_column(group, source_name)
        if column is not None:
            normalized_columns[metric.label] = column

    normalized_frame = pd.DataFrame(normalized_columns)
    return GroupMetrics(group.definition, normalized_frame, group.weights_frame, group.metrics_files)


def _write_metrics_file_list(groups: list[GroupMetrics], json_file: Path) -> None:
    metrics_files = [
        (group.definition.label, metrics_file)
        for group in groups
        for metrics_file in group.metrics_files
    ]

    print("\nMetrics files used for each checkpoint:")
    for group_label, metrics_file in metrics_files:
        print(f"{group_label}: {metrics_file}")

    output_path = Path.cwd() / f"___last_analye_{json_file.stem}.txt"
    output_path.write_text(
        "".join(f"{metrics_file}\n" for _, metrics_file in metrics_files),
        encoding="utf-8",
    )
    print(f"Metrics file paths written to: {output_path.resolve()}")


def _format_mean_std(values: pd.Series, missing_marker: str = "--") -> str:
    clean = values.dropna()
    if clean.empty:
        return missing_marker
    mean = clean.mean()
    std = clean.std(ddof=1) if len(clean) > 1 else 0.0
    return f"\\makecell[r]{{{mean:.3f} \\\\ $\\pm${std:.4f}}}"


def _format_mean_std_weights(values: pd.Series) -> str:
    clean = values.dropna()
    if clean.empty:
        return "--"
    mean = clean.mean()
    std = clean.std(ddof=1) if len(clean) > 1 else 0.0
    return f"\\makecell[r]{{{mean:.3f} \\\\ $\\pm${std:.3f}}}"


def _format_number(
    value: float | int | np.floating | np.integer | None,
    decimals: int = 4,
) -> str:
    if value is None or pd.isna(value):
        return "--"
    return f"{float(value):.{decimals}f}"


def _format_metric_values(values: list[float], missing_marker: str = "---") -> str:
    if not values:
        return missing_marker
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return f"\\makecell[r]{{{mean:.3f} \\\\ $\\pm${std:.4f}}}"


def _pooled_mean_std(run_values: list[list[float]]) -> tuple[float, float] | None:
    samples = [np.asarray(values, dtype=float) for values in run_values if values]
    if not samples:
        return None
    counts = [len(values) for values in samples]
    means = [float(np.mean(values)) for values in samples]
    total_count = sum(counts)
    pooled_mean = sum(count * mean for count, mean in zip(counts, means)) / total_count
    sum_squares = 0.0
    for values, count, mean in zip(samples, counts, means):
        within_sum_squares = float(np.var(values, ddof=1)) * (count - 1) if count > 1 else 0.0
        sum_squares += within_sum_squares + count * (mean - pooled_mean) ** 2
    pooled_std = float(np.sqrt(sum_squares / (total_count - 1))) if total_count > 1 else 0.0
    return pooled_mean, pooled_std


def _format_pooled_summary(run_values: list[list[float]]) -> str:
    summary = _pooled_mean_std(run_values)
    if summary is None:
        return "---"
    mean, std = summary
    return f"\\makecell[r]{{{mean:.3f} \\\\ $\\pm${std:.4f}}}"


def _summary_table(
    groups: list[GroupMetrics],
    metric_definitions: list[MetricDefinition],
    missing_marker: str = "--",
) -> str:
    metric_labels = [_latex_escape(metric.label) for metric in metric_definitions]
    lines = [
        r"\begin{table}[p]",
        r"\centering",
        r"\small",
        r"\caption{Average and standard deviation of each metric and value system weight per group.}",
        r"\label{tab:group-summary}",
        rf"\begin{{tabular}}{{{'l' + 'r' * len(metric_definitions)}}}",
        r"\toprule",
        _latex_row(["Group"] + metric_labels),
        r"\midrule",
    ]

    if groups:
        for group in groups:
            row = [_latex_escape(group.definition.label)]
            for metric in metric_definitions:
                column = _group_column(group, metric.label)
                if column is not None:
                    row.append(_format_mean_std(column, missing_marker))
                else:
                    row.append("--")
            lines.append(_latex_row(row))
    else:
        lines.append(r"\multicolumn{1}{l}{No data available} \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def _cluster_analysis_summary_table(
    groups: list[GroupMetrics],
    metric_definitions: list[ClusterMetricDefinition],
) -> str:
    definitions = [
        MetricDefinition(metric.source, metric.label)
        for metric in metric_definitions
    ]
    table = _summary_table(groups, definitions, missing_marker="---")
    return table.replace(
        "Average and standard deviation of each metric and value system weight per group.",
        "Average and standard deviation of clustering-analysis metrics per method.",
    ).replace("tab:group-summary", "tab:cluster-analysis-summary")


def _similarity_tables(
    columns: list[SimilarityColumn],
    values_by_run: dict[tuple[str, Path], dict[SimilarityColumn, list[float]]],
    observations: list[SimilarityObservation],
) -> tuple[str, str, str]:
    group_names = list(dict.fromkeys(group_name for group_name, _ in values_by_run))
    rendered_column_labels = {column: column.label for column in columns}
    label_counts: dict[str, int] = {}
    for label in rendered_column_labels.values():
        label_counts[label] = label_counts.get(label, 0) + 1
    for column in columns:
        if label_counts[column.label] > 1:
            rendered_column_labels[column] = (
                f"{column.label} ({column.metric.clustering.replace('_', ' ')})"
            )
    pair_lines = [
        r"\begin{longtable}{llllllr}",
        r"\caption{Pairwise clustering similarity for each source--target checkpoint pair.}\label{tab:clustering-similarity-pairs}\\",
        r"\toprule",
        r"From method & Source run & Against method & Target run & Clustering & Metric & Value \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"From method & Source run & Against method & Target run & Clustering & Metric & Value \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]
    for observation in observations:
        pair_lines.append(
            _latex_row(
                [
                    _latex_escape(observation.source_group),
                    _latex_escape(observation.source_folder.parent.name),
                    _latex_escape(observation.against_group),
                    _latex_escape(
                        observation.against_folder.parent.name
                        if observation.against_folder is not None
                        else "feature partition"
                    ),
                    _latex_escape(observation.metric.clustering.replace("_", " ")),
                    _latex_escape(observation.metric.label),
                    _format_number(observation.value, decimals=6),
                ]
            )
        )
    if not observations:
        pair_lines.append(
            r"\multicolumn{7}{l}{No pairwise similarity data available} \\"
        )
    pair_lines.append(r"\end{longtable}")

    global_lines = [
        r"\begin{table}[p]",
        r"\centering",
        r"\small",
        r"\caption{Group-level clustering similarity. The mean and sample SD summarize all available source-run-to-target-run and source-run-to-feature-partition comparisons. The SD uses the within-source-run and between-source-run sums-of-squares decomposition.}",
        r"\label{tab:clustering-similarity-summary}",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{{'l' + 'r' * len(columns)}}}",
        r"\toprule",
        _latex_row(["From method"] + [_latex_escape(rendered_column_labels[column]) for column in columns]),
        r"\midrule",
    ]
    if group_names:
        for group_name in group_names:
            row = [_latex_escape(group_name)]
            for column in columns:
                run_samples = [
                    metrics.get(column, [])
                    for (source_group, _), metrics in values_by_run.items()
                    if source_group == group_name
                ]
                row.append(_format_pooled_summary(run_samples))
            global_lines.append(_latex_row(row))
    else:
        global_lines.append(r"\multicolumn{1}{l}{No similarity data available} \\")
    global_lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        r"\noindent\footnotesize Pooled SD: $s=\sqrt{\frac{\sum_i[(n_i-1)s_i^2+n_i(\bar{x}_i-\bar{x})^2]}{N-1}}$, where each $i$ is a source run and its observations are comparisons against target runs or feature partitions. This is the total-sum-of-squares decomposition (within-run plus between-run variation).",
    ])

    auxiliary_lines = [
        r"\begin{longtable}{ll" + "r" * len(columns) + "}",
        r"\caption{Auxiliary per-source-run clustering similarity averages and standard deviations across target runs or feature partitions.}\label{tab:clustering-similarity-per-run}\\",
        r"\toprule",
        _latex_row(["From method", "Source run"] + [_latex_escape(rendered_column_labels[column]) for column in columns]),
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        _latex_row(["From method", "Source run"] + [_latex_escape(rendered_column_labels[column]) for column in columns]),
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]
    for (group_name, source_folder), metrics in values_by_run.items():
        row = [
            _latex_escape(group_name),
            _latex_escape(source_folder.parent.name),
        ]
        row.extend(
            _format_metric_values(metrics.get(column, []))
            for column in columns
        )
        auxiliary_lines.append(_latex_row(row))
    if not values_by_run:
        auxiliary_lines.append(
            r"\multicolumn{" + str(len(columns) + 2) + r"}{l}{No per-run similarity data available} \\"
        )
    auxiliary_lines.append(r"\end{longtable}")
    return (
        "\n".join(pair_lines),
        "\n".join(auxiliary_lines),
        "\n".join(global_lines),
    )


def _feature_cluster_table(groups: list[GroupDefinition], test_or_eval) -> str:
    lines = [
        r"\begin{longtable}{llllrl}",
        r"\caption{Feature-defined clusters and mean learned value systems on the test split.}\label{tab:feature-cluster-values}\\",
        r"\toprule",
        r"Method & Run & Feature & Feature value & $n$ & Mean learned value system \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"Method & Run & Feature & Feature value & $n$ & Mean learned value system \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]
    row_count = 0
    for group in groups:
        for folder in group.folders:
            csv_path = folder / f"{test_or_eval}_feature_clusters.csv"
            if not csv_path.is_file():
                continue
            frame = pd.read_csv(csv_path)
            for _, record in frame.iterrows():
                try:
                    feature_value = json.loads(str(record["feature_value"]))
                except (KeyError, json.JSONDecodeError):
                    feature_value = record.get("feature_value", "---")
                try:
                    mean_value_system = json.loads(
                        str(record["mean_value_system"])
                    )
                except (KeyError, json.JSONDecodeError):
                    mean_value_system = record.get("mean_value_system", "---")
                if isinstance(feature_value, list):
                    feature_value = "[" + ", ".join(map(str, feature_value)) + "]"
                if isinstance(mean_value_system, list):
                    mean_value_system = "[" + ", ".join(
                        f"{float(value):.3f}" for value in mean_value_system
                    ) + "]"
                lines.append(
                    _latex_row(
                        [
                            _latex_escape(group.label),
                            _latex_escape(folder.parent.name),
                            _latex_escape(str(record.get("feature", "---"))),
                            _latex_escape(str(feature_value)),
                            _format_number(record.get("size"), decimals=0),
                            _latex_escape(str(mean_value_system)),
                        ]
                    )
                )
                row_count += 1
    if row_count == 0:
        lines.append(r"\multicolumn{6}{l}{No feature-cluster values available.} \\")
    lines.append(r"\end{longtable}")
    return "\n".join(lines)


def _feature_cluster_values_complete(
    csv_path: Path,
    feature_definitions: list[FeatureClusteringDefinition],
) -> bool:
    if not csv_path.is_file():
        return False
    frame = pd.read_csv(csv_path)
    if not {"feature", "clustering", "feature_value", "mean_value_system"}.issubset(
        frame.columns
    ):
        return False
    return all(
        (
            (frame["feature"].astype(str) == feature.feature)
            & (frame["clustering"].astype(str) == feature.reference)
        ).any()
        for feature in feature_definitions
    )


def _weights_table(groups: list[GroupMetrics], weight_definitions: list[MetricDefinition]) -> str:
    weight_labels = [_latex_escape(weight.label) for weight in weight_definitions]
    lines = [
        r"\begin{table}[p]",
        r"\centering",
        r"\small",
        r"\caption{Average and standard deviation of value system weights per group.}",
        r"\label{tab:group-weights}",
        rf"\begin{{tabular}}{{{'l' + 'r' * len(weight_definitions)}}}",
        r"\toprule",
        _latex_row(["Group"] + weight_labels),
        r"\midrule",
    ]

    if groups:
        for group in groups:
            row = [_latex_escape(group.definition.label)]
            for weight in weight_definitions:
                column = _group_column(group, weight.label)
                if column is not None:
                    row.append(_format_mean_std_weights(column))
                else:
                    row.append("--")
            lines.append(_latex_row(row))
    else:
        lines.append(r"\multicolumn{1}{l}{No data available} \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def _welch_test_adaptive(a: pd.Series, b: pd.Series) -> tuple[float, float, str]:
    a_values = a.dropna().to_numpy(dtype=float)
    b_values = b.dropna().to_numpy(dtype=float)
    if len(a_values) < 2 or len(b_values) < 2:
        return float("nan"), float("nan"), "--"

    mean_a = float(np.mean(a_values))
    mean_b = float(np.mean(b_values))
    if mean_a > mean_b:
        alternative = "A>B"
    elif mean_a < mean_b:
        alternative = "A<B"
    else:
        alternative = "A=B"

    result = ttest_ind(a_values, b_values, equal_var=False, nan_policy="omit")
    statistic = float(result.statistic)
    p_two_sided = float(result.pvalue)

    if pd.isna(statistic) or pd.isna(p_two_sided):
        return statistic, float("nan"), alternative

    # Choose one-tailed p-value based on observed mean ordering.
    if alternative == "A>B":
        if statistic > 0:
            p_one_tailed = p_two_sided / 2.0
        elif statistic < 0:
            p_one_tailed = 1.0 - (p_two_sided / 2.0)
        else:
            p_one_tailed = 0.5
    elif alternative == "A<B":
        if statistic < 0:
            p_one_tailed = p_two_sided / 2.0
        elif statistic > 0:
            p_one_tailed = 1.0 - (p_two_sided / 2.0)
        else:
            p_one_tailed = 0.5
    else:
        p_one_tailed = 1.0

    return statistic, p_one_tailed, alternative


def _significance_marker(p_value: float) -> str:
    if pd.isna(p_value):
        return "--"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def _pairwise_table(groups: list[GroupMetrics], metric_definitions: list[MetricDefinition]) -> str:
    lines = [
        r"\begin{longtable}{llllrrl}",
        r"\caption{Pairwise one-tailed Welch t-tests with data-adaptive direction per metric: test $H_1: \mu_{A} > \mu_{B}$ when Group A's sample mean exceeds Group B's, otherwise test $H_1: \mu_{A} < \mu_{B}$.}\label{tab:pairwise-tests}\\",
        r"\toprule",
        r"Group A & Group B & Metric & Test & $t$ & One-tailed $p$-value & Sig. \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"Group A & Group B & Metric & Test & $t$ & One-tailed $p$-value & Sig. \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]

    rows: list[str] = []
    for left, right in combinations(groups, 2):
        for metric in metric_definitions:
            if metric.label in left.frame.columns and metric.label in right.frame.columns:
                
                statistic, p_value, alternative = _welch_test_adaptive(
                    left.frame[metric.label], right.frame[metric.label]
                )
            else:
                statistic, p_value, alternative = float("nan"), float("nan"), "--"

            rows.append(
                _latex_row(
                    [
                        _latex_escape(left.definition.label),
                        _latex_escape(right.definition.label),
                        _latex_escape(metric.label),
                        f"Welch t-test ({alternative})",
                        _format_number(statistic, decimals=2),
                        _format_number(p_value),
                        _significance_marker(p_value),
                    ]
                )
            )

    if rows:
        lines.extend(rows)
    else:
        lines.append(r"\multicolumn{7}{l}{No statistical tests were run.} \\")

    lines.append(r"\end{longtable}")
    return "\n".join(lines)


def _build_document(
    groups: list[GroupMetrics],
    metric_definitions: list[MetricDefinition],
    weight_definitions: list[MetricDefinition],
    cluster_groups: Optional[list[GroupMetrics]] = None,
    cluster_metric_definitions: Optional[list[ClusterMetricDefinition]] = None,
    similarity_columns: Optional[list[SimilarityColumn]] = None,
    similarity_values_by_run: Optional[
        dict[tuple[str, Path], dict[SimilarityColumn, list[float]]]
    ] = None,
    similarity_observations: Optional[list[SimilarityObservation]] = None,
    feature_cluster_groups: Optional[list[GroupDefinition]] = None,
    test_or_eval = "test"
) -> str:
    sections = [
        r"\section*{Summary}",
        _summary_table(groups, metric_definitions),
        r"\section*{Value System Weights}",
        _weights_table(groups, weight_definitions),
    ]

    if len(groups) > 1:
        sections.extend([
            r"\section*{Pairwise statistical tests}",
            _pairwise_table(groups, metric_definitions),
        ])
    else:
        sections.append(r"\paragraph{} Only one group was provided, so no statistical tests were run.")

    if cluster_groups is not None and cluster_metric_definitions:
        sections.extend([
            r"\section*{Cluster analysis metrics}",
            _cluster_analysis_summary_table(cluster_groups, cluster_metric_definitions),
        ])
        if len(cluster_groups) > 1:
            cluster_metric_labels = [
                MetricDefinition(metric.source, metric.label)
                for metric in cluster_metric_definitions
            ]
            sections.extend([
                r"\subsection*{Cluster analysis statistical tests}",
                _pairwise_table(cluster_groups, cluster_metric_labels),
            ])

    if similarity_columns:
        (
            pairwise_similarity_table,
            per_run_similarity_table,
            global_similarity_table,
        ) = _similarity_tables(
            similarity_columns,
            similarity_values_by_run or {},
            similarity_observations or [],
        )
        sections.extend([
            r"\section*{Clustering similarity}",
            pairwise_similarity_table,
            per_run_similarity_table,
            global_similarity_table,
        ])

    if feature_cluster_groups:
        sections.extend([
            r"\section*{Feature-based cluster values}",
            _feature_cluster_table(feature_cluster_groups, test_or_eval),
        ])

    body = "\n\n".join(sections)
    lines = [
        r"\documentclass{article}",
        r"\usepackage{booktabs}",
        r"\usepackage{longtable}",
        r"\usepackage{array}",
        r"\usepackage{makecell}",
        r"\usepackage{graphicx}",
        r"\usepackage[margin=1in]{geometry}",
        r"\begin{document}",
        r"\title{Analyzed Results}",
        r"\date{}",
        r"\maketitle",
        body,
        r"\end{document}",
    ]
    return "\n\n".join(lines)


def _write_output(tex_content: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(tex_content, encoding="utf-8")
    print(f"LaTeX results written to: {output_path.resolve()}")


def _line_plot_axis_label(value: object) -> str:
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{value:g}"
    return str(value)


def _line_plot_axis_sort_key(label: str) -> tuple[int, float | str]:
    try:
        return 0, float(label)
    except ValueError:
        return 1, label.casefold()


def _line_plot_metric_sources(group_config: dict) -> set[str]:
    raw_metrics = group_config.get("metric")
    if raw_metrics is None:
        return set()
    if not isinstance(raw_metrics, list):
        raw_metrics = [raw_metrics]
    sources = set()
    for metric in raw_metrics:
        if isinstance(metric, str):
            sources.add(metric)
        elif isinstance(metric, dict):
            source = metric.get("id") or metric.get("source") or metric.get("metric")
            if source is None:
                raise ValueError("Each line-plot metric entry must define an 'id' or 'source'.")
            sources.add(str(source))
        else:
            raise ValueError("Line-plot metrics must be strings or objects.")
    return sources


def _line_plot_values(
    group_name: str,
    metric_source: str,
    groups_by_label: dict[str, GroupMetrics],
    cluster_groups_by_label: dict[str, GroupMetrics],
    cluster_metric_definitions: list[ClusterMetricDefinition],
    clustering: Optional[str] = None,
) -> list[float]:
    values = []
    labels = _matching_group_labels(group_name, list(groups_by_label))
    for label in labels:
        group = groups_by_label[label]
        column_name = _metric_column(group.frame, metric_source)
        if column_name is not None:
            column = group.frame[column_name]
        else:
            matching_cluster_metrics = [
                definition
                for definition in cluster_metric_definitions
                if definition.source == metric_source
                and (clustering is None or definition.clustering == clustering)
            ]
            if len(matching_cluster_metrics) > 1:
                raise ValueError(
                    f"Line-plot metric '{metric_source}' is ambiguous for "
                    f"'{group_name}'; specify its clustering."
                )
            cluster_group = cluster_groups_by_label.get(label)
            if not matching_cluster_metrics or cluster_group is None:
                continue
            column_name = matching_cluster_metrics[0].label
            if column_name not in cluster_group.frame.columns:
                continue
            column = cluster_group.frame[column_name]
        values.extend(pd.to_numeric(column, errors="coerce").dropna().tolist())
    return values


def _apply_line_plot_transform(values: list[float], transform: object) -> list[float]:
    transform_name = str(transform or "none").casefold()
    transform_function = LINE_PLOT_TRANSFORMS.get(transform_name)
    if transform_function is None:
        available_transforms = ", ".join(sorted(LINE_PLOT_TRANSFORMS))
        raise ValueError(
            f"Unsupported line-plot transform '{transform_name}'. "
            f"Available transforms: {available_transforms}."
        )
    return [float(transform_function(value)) for value in values]


def _line_plot_summary(values: list[float]) -> dict[str, float]:
    samples = np.asarray(values, dtype=float)
    mean = float(np.mean(samples))
    standard_deviation = float(np.std(samples, ddof=1)) if len(samples) > 1 else 0.0
    below_mean = samples[samples < mean]
    above_mean = samples[samples > mean]
    lower_deviation = (
        float(np.sqrt(np.mean((mean - below_mean) ** 2)))
        if len(below_mean)
        else 0.0
    )
    upper_deviation = (
        float(np.sqrt(np.mean((above_mean - mean) ** 2)))
        if len(above_mean)
        else 0.0
    )
    return {
        "mean": mean,
        "standard_deviation": standard_deviation,
        "standard_error": standard_deviation / np.sqrt(len(samples)),
        "lower_deviation": lower_deviation,
        "upper_deviation": upper_deviation,
    }


def _line_plot_axis_limits(
    axis_config: dict,
    values: list[float],
) -> tuple[Optional[float], Optional[float]]:
    lower_limit = None
    upper_limit = None
    if values:
        data_minimum = min(values)
        data_maximum = max(values)
        padding = (data_maximum - data_minimum) * 0.25
        if padding == 0:
            padding = max(abs(data_minimum) * 0.25, 0.25)
        lower_limit = data_minimum - padding
        upper_limit = data_maximum + padding

    for attribute, current_value in (
        ("minimum", lower_limit),
        ("maximum", upper_limit),
    ):
        if axis_config.get(attribute) is not None:
            try:
                configured_value = float(axis_config[attribute])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Y-axis {attribute} must be a finite number."
                ) from error
            if not np.isfinite(configured_value):
                raise ValueError(f"Y-axis {attribute} must be a finite number.")
            if attribute == "minimum":
                lower_limit = max(configured_value, current_value)
            else:
                upper_limit = min(configured_value, current_value)

    if (
        lower_limit is not None
        and upper_limit is not None
        and lower_limit >= upper_limit
    ):
        print(
            f"Warning: Y-axis minimum ({lower_limit}) is not less than maximum ({upper_limit}). Adjusting limits to fit the data."
        )
        raise ValueError("Y-axis minimum must be less than its maximum.")
    return lower_limit, upper_limit


def _line_plot_line_style(line_type: object) -> str:
    styles = {
        "normal": "-",
        "solid": "-",
        "dashed": "--",
        "dotted": ":",
        "dashdot": "-.",
    }
    return styles.get(str(line_type).casefold(), str(line_type))


def _write_line_plots(
    payload: object,
    groups: list[GroupMetrics],
    cluster_groups: list[GroupMetrics],
    cluster_metric_definitions: list[ClusterMetricDefinition],
    output_path: Path,
) -> None:
    if not isinstance(payload, dict):
        return
    plot_definitions = payload.get("line_plots", [])
    if not plot_definitions:
        return
    if not isinstance(plot_definitions, list):
        raise ValueError("'line_plots' must be a list.")

    import matplotlib.pyplot as plt

    groups_by_label = {group.definition.label: group for group in groups}
    cluster_groups_by_label = {
        group.definition.label: group for group in cluster_groups
    }
    for plot_index, plot_definition in enumerate(plot_definitions, start=1):
        if not isinstance(plot_definition, dict):
            raise ValueError(f"Line plot {plot_index} must be an object.")
        x_config = plot_definition.get("x")
        plot_groups = plot_definition.get("plot_groups")
        if not isinstance(x_config, dict) or not isinstance(x_config.get("groups"), list):
            raise ValueError(f"Line plot {plot_index} must define x.groups as a list.")
        if not isinstance(plot_groups, list) or not plot_groups:
            raise ValueError(f"Line plot {plot_index} must define plot_groups.")

        left_config = plot_definition.get("ylelft", plot_definition.get("yleft"))
        right_config = plot_definition.get("yright")
        if not isinstance(left_config, dict) or not isinstance(right_config, dict):
            raise ValueError(
                f"Line plot {plot_index} must define ylelft/yleft and yright."
            )
        axis_configs = [
            (left_config, "left"),
            (right_config, "right"),
        ]
        for axis_config, _ in axis_configs:
            if not axis_config.get("metric"):
                raise ValueError(f"Line plot {plot_index} has a y-axis without a metric.")

        points_by_plot_group: dict[int, list[dict]] = {}
        values_by_axis: dict[str, list[float]] = {"left": [], "right": []}
        axis_labels = set()
        for point_index, point in enumerate(x_config["groups"]):
            if not isinstance(point, dict) or not point.get("group"):
                raise ValueError(
                    f"Line plot {plot_index} x.groups entry {point_index} "
                    "must define a group."
                )
            plot_group_index = point.get("plot_group")
            if (
                not isinstance(plot_group_index, int)
                or plot_group_index < 0
                or plot_group_index >= len(plot_groups)
            ):
                raise ValueError(
                    f"Line plot {plot_index} x.groups entry {point_index} "
                    "has an invalid plot_group index."
                )
            axis_label = _line_plot_axis_label(point.get("axis_label", ""))
            if not axis_label:
                raise ValueError(
                    f"Line plot {plot_index} x.groups entry {point_index} "
                    "must define axis_label."
                )
            configured_sources = _line_plot_metric_sources(point)
            point_data = {
                "label": axis_label,
                "group": str(point["group"]),
                "spans_x_axis": axis_label.casefold() == "all",
            }
            for axis_config, axis_key in axis_configs:
                metric_source = str(axis_config["metric"])
                if configured_sources and metric_source not in configured_sources:
                    raise ValueError(
                        f"Line plot {plot_index} group '{point['group']}' does not "
                        f"declare y-axis metric '{metric_source}' in its metric list."
                    )
                values = _line_plot_values(
                    str(point["group"]),
                    metric_source,
                    groups_by_label,
                    cluster_groups_by_label,
                    cluster_metric_definitions,
                    str(axis_config["clustering"])
                    if axis_config.get("clustering") is not None
                    else None,
                )
                values = _apply_line_plot_transform(
                    values, axis_config.get("transform", "none")
                )
                values_by_axis[axis_key].extend(values)
                point_data[axis_key] = _line_plot_summary(values) if values else None
                if not values:
                    print(
                        f"Warning: no values for line-plot group '{point['group']}' "
                        f"and metric '{metric_source}'."
                    )
            if not point_data["spans_x_axis"]:
                axis_labels.add(axis_label)
            points_by_plot_group.setdefault(plot_group_index, []).append(point_data)

        if not axis_labels:
            raise ValueError(
                f"Line plot {plot_index} needs at least one x.groups axis_label "
                "other than 'all' to define the x-axis."
            )
        ordered_labels = sorted(axis_labels, key=_line_plot_axis_sort_key)
        positions = {label: index for index, label in enumerate(ordered_labels)}
        output_stem = output_path.with_suffix("")
        plot_variants = (
            #("standard_deviation", "standard_deviation", "standard_deviation"),
            #("standard_error", "standard_error", "standard_error"),
            ("one_sided_deviation", "lower_deviation", "upper_deviation"),
        )
        for variant_name, lower_key, upper_key in plot_variants:
            figure, left_axis = plt.subplots(figsize=(10, 6))
            right_axis = left_axis.twinx()
            y_axes = {"left": left_axis, "right": right_axis}
            for axis_config, axis_key in axis_configs:
                axis = y_axes[axis_key]
                for plot_group_index, group_points in points_by_plot_group.items():
                    plotted_points = [
                        point for point in group_points if point[axis_key] is not None
                    ]
                    if not plotted_points:
                        continue
                    x_values = []
                    means = []
                    lower_deviations = []
                    upper_deviations = []
                    for point in plotted_points:
                        point_positions = (
                            range(len(ordered_labels))
                            if point["spans_x_axis"]
                            else [positions[point["label"]]]
                        )
                        for x_position in point_positions:
                            summary = point[axis_key]
                            x_values.append(x_position)
                            means.append(summary["mean"])
                            lower_deviations.append(summary[lower_key])
                            upper_deviations.append(summary[upper_key])
                    ordered_data = sorted(
                        zip(
                            x_values,
                            means,
                            lower_deviations,
                            upper_deviations,
                        ),
                        key=lambda values: values[0],
                    )
                    x_values, means, lower_deviations, upper_deviations = map(
                        list, zip(*ordered_data)
                    )
                    plot_group = plot_groups[plot_group_index]
                    if not isinstance(plot_group, dict) or not plot_group.get("color"):
                        raise ValueError(
                            f"Line plot {plot_index} plot_groups[{plot_group_index}] "
                            "must define a color."
                        )
                    color = plot_group["color"]
                    line_style = _line_plot_line_style(
                        axis_config.get("line_type", "normal")
                    )
                    plot_label = str(
                        plot_group.get("label") or f"Plot group {plot_group_index + 1}"
                    )
                    axis.fill_between(
                        x_values,
                        np.asarray(means) - np.asarray(lower_deviations),
                        np.asarray(means) + np.asarray(upper_deviations),
                        color=color,
                        alpha=0.16,
                    )
                    axis.plot(
                        x_values,
                        np.asarray(means) - np.asarray(lower_deviations),
                        color=color,
                        linestyle=line_style,
                        alpha=0.7,
                        label="_nolegend_",
                    )
                    axis.plot(
                        x_values,
                        np.asarray(means) + np.asarray(upper_deviations),
                        color=color,
                        linestyle=line_style,
                        alpha=0.7,
                        label="_nolegend_",
                    )
                    y_error = (
                        np.asarray([lower_deviations, upper_deviations])
                        if variant_name == "one_sided_deviation"
                        else lower_deviations
                    )
                    axis.errorbar(
                        x_values,
                        means,
                        yerr=y_error,
                        fmt="none",
                        ecolor=color,
                        capsize=3,
                    )
                    axis.plot(
                        x_values,
                        means,
                        color=color,
                        linestyle=line_style,
                        marker="o",
                        label=f"{plot_label} - {axis_config.get('label', axis_config['metric'])}",
                    )

                lower_limit, upper_limit = _line_plot_axis_limits(
                    axis_config, values_by_axis[axis_key]
                )
                axis.set_ylim(bottom=lower_limit, top=upper_limit)
            FONT_SIZE = 16
            left_axis.set_xlabel(str(x_config.get("label", "")), fontsize=FONT_SIZE)
            left_axis.set_ylabel(str(left_config.get("label", left_config["metric"])), fontsize=FONT_SIZE)
            right_axis.set_ylabel(str(right_config.get("label", right_config["metric"])), fontsize=FONT_SIZE)
            left_axis.set_xticks(range(len(ordered_labels)), ordered_labels)
            left_axis.tick_params(axis="both", labelsize=FONT_SIZE)
            right_axis.tick_params(axis="both", labelsize=FONT_SIZE)

            title = str(plot_definition.get("name") or f"Line plot {plot_index}")
            left_axis.set_title(f"{title} ({variant_name.replace('_', ' ')})", fontsize = FONT_SIZE )
            left_axis.grid(True, axis="y", alpha=0.25)
            handles, labels = left_axis.get_legend_handles_labels()
            right_handles, right_labels = right_axis.get_legend_handles_labels()
            if handles or right_handles:
                left_axis.legend(
                    handles + right_handles,
                    labels + right_labels,
                    loc="best",
                    fontsize=FONT_SIZE,
                )
            figure.tight_layout()
            suffix = "" if variant_name == "standard_deviation" else f"_{variant_name}"
            for extension in ("pdf", ):
                figure_path = output_stem.parent / (
                    f"{output_stem.name}_lineplot_{plot_index:02d}{suffix}.{extension}"
                )
                figure.savefig(figure_path, dpi=300, bbox_inches="tight")
                print(f"Line plot written to: {figure_path.resolve()}")
            plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze test_metrics.csv files and write a LaTeX report.")
    parser.add_argument(
        "--results_root",
        type=Path,
        default=DEFAULT_RESULTS_ROOT,
        help="Root directory that contains the results folders.",
    )
    parser.add_argument(
            "--test_or_eval",
            type=str,
            default=TEST_OR_EVAL,
            help="Use test data or eval data for analysis. Options: 'test' or 'eval'. Default is 'test'.",
        )
    parser.add_argument(
        "--json_file",
        type=Path,
        required=True,
        help="JSON file that defines the groups and folders to analyze.",
    )
    parser.add_argument(
        "--output_tex",
        type=Path,
        default=None,
        help="Optional explicit output path for the generated .tex file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_root = args.results_root.resolve()
    json_file = args.json_file.resolve()
    if "eval_representativeness" in Path(json_file).read_text(): # TODO improve this
        args.test_or_eval = "eval"
    else:
        args.test_or_eval = "test"
    

    config_payload = json.loads(json_file.read_text(encoding="utf-8"))
    comparison_targets = _comparison_targets_by_source(config_payload)
    feature_targets = _feature_targets_by_source(config_payload, results_root)
    feature_clustering_definitions = _feature_clustering_definitions(config_payload)
    
    groups = _load_groups_from_json(
        json_file, results_root, comparison_targets, feature_targets, test_or_eval=args.test_or_eval
    )
    
    if not groups:
        raise SystemExit("No groups were defined in the JSON file.")

    base_cluster_metric_definitions = _cluster_metric_definitions(
        config_payload, "clustering_analysis"
    )
    cluster_metric_definitions = _feature_cluster_metric_definitions(
        base_cluster_metric_definitions, feature_clustering_definitions
    )
    if not SKIP_COMPARE_CHECKPOINTS:
        similarity_comparisons = _similarity_comparisons(config_payload, groups)
    else:
        similarity_comparisons = None
    _ensure_cluster_analysis_outputs(
        groups,
        results_root,
        comparison_targets,
        feature_targets,
        cluster_metric_definitions,
        similarity_comparisons,
        test_or_eval=args.test_or_eval
    )

    raw_group_metrics = _collect_group_metrics(groups, test_or_eval=args.test_or_eval)
    metric_definitions = _selected_metric_definitions(raw_group_metrics, _load_metric_definitions(json_file))
    weight_definitions = _selected_weight_definitions(raw_group_metrics)
    group_metrics = [_normalize_group_metrics(group, metric_definitions) for group in raw_group_metrics]
    cluster_groups = _cluster_analysis_groups(
        groups,
        cluster_metric_definitions,
        results_root,
    )
    (
        similarity_columns,
        similarity_values_by_run,
        similarity_observations,
    ) = _collect_similarity_values(
        similarity_comparisons,
        results_root,
    ) if not SKIP_COMPARE_CHECKPOINTS else ([], {}, [])
    document = _build_document(
        group_metrics,
        metric_definitions,
        weight_definitions,
        cluster_groups,
        cluster_metric_definitions,
        similarity_columns,
        similarity_values_by_run,
        similarity_observations,
        groups if feature_clustering_definitions else None,
        test_or_eval=args.test_or_eval
    )

    output_path = args.output_tex
    if output_path is None:
        output_path = Path.cwd() / f"analyzed_results_{json_file.stem}_{datetime.now().strftime('%Y%m%d')}.tex"
    _write_output(document, output_path)
    _write_metrics_file_list(raw_group_metrics, json_file)
    _write_line_plots(
        config_payload,
        raw_group_metrics,
        cluster_groups,
        cluster_metric_definitions,
        output_path,
    )


if __name__ == "__main__":
    main()
