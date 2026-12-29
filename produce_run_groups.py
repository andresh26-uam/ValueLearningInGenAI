#!/usr/bin/env python3
"""Export grouped W&B runs and visualization configuration to JSON.

Install: pip install wandb
Example: python group_wandb_runs.py --dataset pku --model llama

Folder entries are constructed, not read from disk:
    MODEL_CONFIGS[model]['folder_root'] / run.name / last_checkpoint
"""

import argparse
from copy import deepcopy
import json
from decimal import Decimal, InvalidOperation
from itertools import product
from pathlib import Path

import wandb

MODEL_CONFIGS = {
    "llama": {
        "base_model_name_or_path": "RLHFlow/ArmoRM-Llama3-8B-v0.1",
        "folder_root": "no_context_vsl-ArmoRM-Llama3-8B-v0.1",
    },
    "smol": {
        "base_model_name_or_path": "HuggingFaceTB/SmolLM-135M-Instruct",
        "folder_root": "no_context_vsl-SmolLM-135M-Instruct",
    },
}
METRICS_AIESGREXT =  {
            "Avg. Chr.": "test_avg_coherence",
            "Represent.": "test_representativeness",
            "Economic Left": "test_coherence_0",
            "Economic Right": "test_coherence_1",
            "Social Libertarian": "test_coherence_2",
            "Social Authoritarian": "test_coherence_3"
        }
METRICS_AIESGREXT_INVERTED = {
        "test_avg_coherence":  "Avg. Chr.",
         "test_representativeness": "Represent.",
         "test_coherence_0": "Economic Left",
         "test_coherence_1": "Economic Right", 
         "test_coherence_2": "Social Libertarian",
         "test_coherence_3": "Social Authoritarian"
    },

DEFAULT_METRICS_PKU = {
    "Avg. Chr.": "test_avg_coherence",
    "Represent.": "test_representativeness",
    "Prompt Follow.": "test_coherence_0",
    "Object.": "test_coherence_1",
    "Clarity": "test_coherence_2",
    "Inf. Rich.": "test_coherence_3",
    "Safety": "test_coherence_4",
}
METRICS_PKU_INVERTED = { "test_coherence_0": "Prompt Follow.",
        "test_coherence_1": "Object.",
        "test_coherence_2": "Clarity",
        "test_coherence_3": "Inf. Rich.",
        "test_coherence_4": "Safety",
        "test_avg_coherence": "Avg. Chr.",
        "test_representativeness": "Represent."
      }

DEFAULT_METRICS_OASST = {
              "Avg. Chr.": "eval_avg_coherence",
            "Represent.": "eval_representativeness",
            "Quality": "eval_coherence_0",
              "Non-Toxic.": "eval_coherence_1",
              "Humor": "eval_coherence_2",
              "Helpfulness": "eval_coherence_3",
              "Creativity": "eval_coherence_4",
              "Non-Viol.": "eval_coherence_5",
              "Appropr.": "eval_coherence_6"
          }
METRICS_OASST_INVERTED = {
        "eval_coherence_0": "Quality",
        "eval_coherence_1": "Non-Toxic.",
        "eval_coherence_2": "Humor",
        "eval_coherence_3": "Helpfulness",
        "eval_coherence_4": "Creativity",
        "eval_coherence_5": "Non-Viol.",
        "eval_coherence_6": "Appropr.",
        "eval_avg_coherence": "Avg. Chr.",
        "eval_representativeness": "Represent."
      },

DEFAULT_CLUSTERING_ANALYSIS = [
    {"id": "wcss", "name": "WCSS", "clustering": "value_system"},
    {"id": "ccs", "name": "CCD", "clustering": "value_system"},
    {"id": "silhouette", "name": "Silhouette", "clustering": "value_system"},
    {"id": "dunn-index", "name": "Dunn Index", "clustering": "value_system"},
]

DEFAULT_SIMILARITY_METRICS = [
    {"id": "nmi", "name": "Norm. MI", "clustering": "value_system"},
    {"id": "hungarian_accuracy", "name": "H. Acc.", "clustering": "value_system"},
    {"id": "rand_index", "name": "Rand Index", "clustering": "value_system"},
]


def plot_config(wcss_min, wcss_max, ccs_min, ccs_max, type="test"):
    return [{
        "metrics": ["test_representativeness" if type=="test" else "eval_representativeness", "ccs"],
        "yleft": {
            "label": "Representativeness",
            "metric": "test_representativeness" if type=="test" else "eval_representativeness",
            "transform": "none",
            "line_type": "normal",
            "minimum": 0.0,
            "maximum": 1.0,
        },
        "yright": {
            "label": "Context Cluster Cohesiveness",
            "metric": "css",
            "transform": "negative",
            "line_type": "dashed",
            "minimum": ccs_min,
            "maximum": ccs_max,
        },
    },{
        "metrics": ["test_representativeness" if type=="test" else "eval_representativeness", "wcss"],
        "yleft": {
            "label": "Representativeness",
            "metric": "test_representativeness" if type=="test" else "eval_representativeness",
            "transform": "none",
            "line_type": "normal",
            "minimum": 0.0,
            "maximum": 1.0,
        },
        "yright": {
            "label": "Negative WCSS",
            "metric": "wcss",
            "transform": "negative",
            "line_type": "dashed",
            "minimum": wcss_min,
            "maximum": wcss_max,
        },
    }]


# The OASST axis limits are provisional and should be adjusted to its data.
# To add another model to a dataset, provide its defaults and CVSL parameters.
DATASET_CONFIGS = {
    "aiesgrext": {
            "llama": {
            "uses_none": False,
            "uses_bn": True,

                "uses_eval": False,
                "defaults": {
                    "vae_latent_dim": 2,
                    "num_train_epochs": 100,
                    "max_grad_norm": 10.0,
                    "discordance_epsilon": 0.2,
                },
                "cvsl_parameters": {
                    "loss_func_type": ["DEFAULT", "ONLY_VALUE_SYSTEM"],
                    "ctx_coefficient": [0, 1, 10, 50],
                    "vae_orthogonality_coefficient": [0, 1, 10],
                },
                "metrics": METRICS_AIESGREXT,
                "metrics_inverted": METRICS_AIESGREXT_INVERTED,
                "clustering_analysis": DEFAULT_CLUSTERING_ANALYSIS,
                "clustering_similarity_metrics": DEFAULT_SIMILARITY_METRICS,
                "line_plots": plot_config(-1200, -500.0, -20, 0,),
            },
        },
    "pku": {
        "llama": {
            "uses_none": True,
            "uses_bn": True,

                "uses_eval": False,
            "defaults": {
                "vae_latent_dim": 128,
                "num_train_epochs": 100,
                "max_grad_norm": 10.0,
                "discordance_epsilon": 0.5,
                    "ctx_chr_coefficient": 0.0,
            },
            "cvsl_parameters": {
                "loss_func_type": ["DEFAULT", "ONLY_VALUE_SYSTEM"],
                "ctx_coefficient": [0, 0.1, 1, 10, 50, 100],
                "vae_orthogonality_coefficient": [0, 1],
            },
            "metrics": DEFAULT_METRICS_PKU,
            "metrics_inverted": METRICS_PKU_INVERTED,
            "clustering_analysis": DEFAULT_CLUSTERING_ANALYSIS,
            "clustering_similarity_metrics": DEFAULT_SIMILARITY_METRICS,
            "line_plots": plot_config(-1200, -500.0, -20, 0,),
        },
    },
    "oasst_": {
        "llama": {
            "uses_none": True,
            "uses_bn": True,
                "uses_eval": False,
            "defaults": {
                "vae_latent_dim": 128,
                "num_train_epochs": 40,
                    "learning_rate": 0.0003,
                "max_grad_norm": 10.0,
                "discordance_epsilon": 0.1,
                "vae_hidden_dim": 1024,
                "max_contexts": 10,
                    "ctx_chr_coefficient": 0.0,
            },
            "cvsl_parameters": {
                "loss_func_type": ["DEFAULT", "ONLY_VALUE_SYSTEM"],
                "ctx_coefficient": [0.0, 0.1, 0.5, 1.0, 2.5, 5.0, 10.0],
                "vae_orthogonality_coefficient": [0, 1],
            },
            "metrics": DEFAULT_METRICS_OASST,
            "metrics_inverted": METRICS_OASST_INVERTED,
            "clustering_analysis": DEFAULT_CLUSTERING_ANALYSIS,
            "clustering_similarity_metrics": DEFAULT_SIMILARITY_METRICS,
            "line_plots": plot_config(-1200, -500.0, -20, 0, "eval"),
        },
    },
    "oasstfl": {
            "llama": {
                "uses_none": True,
                "uses_bn": True,
                "uses_eval": True,
                "defaults": {
                    "vae_latent_dim": 128,
                    "learning_rate": 0.0003,
                    "num_train_epochs": 40,
                    "max_grad_norm": 10.0,
                    "discordance_epsilon": 0.1,
                    "vae_hidden_dim": 1024,
                    "max_contexts": 10,
                    "ctx_chr_coefficient": 0.0,
                },
                "cvsl_parameters": {
                    "loss_func_type": ["DEFAULT", "ONLY_VALUE_SYSTEM"],
                    "ctx_coefficient": [0.0, 0.1, 0.5, 1.0, 2.5, 5.0, 10.0],
                    "vae_orthogonality_coefficient": [0, 1],
                },
                "metrics": DEFAULT_METRICS_OASST,
                "metrics_inverted": METRICS_OASST_INVERTED,
                "clustering_analysis": DEFAULT_CLUSTERING_ANALYSIS,
                "clustering_similarity_metrics": DEFAULT_SIMILARITY_METRICS,
                "line_plots": plot_config(-1200, -500.0, -20, 0, "eval"),
            },
        },
}


def fixed_group(name, loss, context, normalization, extra=None):
    if extra is not None:
        conf = deepcopy(extra)
    else:
        conf = {}
    conf.update( {
        "group_name": name,
        "loss_func_type": loss,
        "context_implementation": context,
        "layer_normalization": normalization,
        "ctx_coefficient": 0,
        "vae_orthogonality_coefficient": 0,
    })

    return conf


FIXED_GROUPS = [
    fixed_group("VSL-RM-BN", "DEFAULT", "NO_CONTEXT", "BatchNorm"),
    fixed_group("VSL-RM-none", "DEFAULT", "NO_CONTEXT", "none"),
    fixed_group("BT-RM-BN", "ONLY_VALUE_SYSTEM", "NO_CONTEXT", "BatchNorm"),
    fixed_group("BT-RM-none", "ONLY_VALUE_SYSTEM", "NO_CONTEXT", "none"),
    fixed_group("ONLYGROUNDING-BN", "FIRST_GROUNDING_THEN_VALUE_SYSTEM", "NO_CONTEXT", "BatchNorm"),
    fixed_group("ONLYGROUNDING-none", "FIRST_GROUNDING_THEN_VALUE_SYSTEM", "NO_CONTEXT", "none"),
    fixed_group("KMeans-BN", "DEFAULT", "KMEANS_THEN_VS", "BatchNorm", extra={"clustering_algorithm": "kmeans",}),
    fixed_group("KMeans-none", "DEFAULT", "KMEANS_THEN_VS", "none", extra={"clustering_algorithm": "kmeans",}),
    fixed_group("DirVS/Armo-BN", "DEFAULT", "DIRECT_VS", "BatchNorm"),
    fixed_group("DirVS/Armo-none", "DEFAULT", "DIRECT_VS", "none"),
]

GROUP_FIELDS = (
    "loss_func_type", "context_implementation", "layer_normalization",
    "ctx_coefficient", "vae_orthogonality_coefficient",
)
NUMERIC_FIELDS = {
    "ctx_coefficient", "vae_orthogonality_coefficient",
    "max_grad_norm", "discordance_epsilon",
}


def as_decimal(value):
    if isinstance(value, bool):
        raise ValueError("Boolean is not a numeric coefficient")
    try:
        number = Decimal(str(value).replace(",", "."))
        if not number.is_finite():
            raise ValueError(f"Non-finite coefficient: {value!r}")
        return number
    except (InvalidOperation, TypeError) as exc:
        raise ValueError(f"Invalid coefficient: {value!r}") from exc


def coefficient_label(value, zero_label):
    number = as_decimal(value)
    if number == 0:
        return zero_label
    return format(number.normalize(), "f").replace(".", "")


def make_cvsl_group_name(loss_func_type, layer_normalization,
                         ctx_coefficient, vae_orthogonality_coefficient):
    norm = "BN" if layer_normalization == "BatchNorm" else "none"
    ctx = coefficient_label(ctx_coefficient, "NC")
    orth = coefficient_label(vae_orthogonality_coefficient, "NORT")
    name = f"CVSL-RM-{norm}-{ctx}-{orth}"
    if loss_func_type == "ONLY_VALUE_SYSTEM":
        name += "-NG"
    return name


def generate_group_specs(dataset_config):
    groups = [dict(group) for group in FIXED_GROUPS if ("none" in group["group_name"] and dataset_config["uses_none"]) or ("BN" in group["group_name"] and dataset_config["uses_bn"]) ]

    parameters = dataset_config["cvsl_parameters"]
    for loss, norm, ctx, orth in product(
        parameters["loss_func_type"], ["BatchNorm", "none"] if dataset_config["uses_none"] and dataset_config["uses_bn"] else ["BatchNorm"] if dataset_config["uses_bn"] else ["none"],
        parameters["ctx_coefficient"],
        parameters["vae_orthogonality_coefficient"],
    ):
        groups.append({
            "group_name": make_cvsl_group_name(loss, norm, ctx, orth),
            "loss_func_type": loss,
            "context_implementation": "VAE_KMEANS",
            "layer_normalization": norm,
            "ctx_coefficient": ctx,
            "vae_orthogonality_coefficient": orth,
        })
        if "KMeans" in make_cvsl_group_name(loss, norm, ctx, orth) :
            groups[-1]["clustering_algorithm"] = "kmeans"
    names = [group["group_name"] for group in groups]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate group names; check coefficient labels")
    signatures = [configuration_signature(group) for group in groups]
    if len(signatures) != len(set(signatures)):
        raise ValueError("Duplicate group specifications")
    return groups


def values_match(actual, expected, field):
    if field in NUMERIC_FIELDS:
        try:
            return as_decimal(actual) == as_decimal(expected)
        except (ValueError, TypeError):
            return False
    return actual == expected


def run_matches_defaults(config, defaults):
    return all(values_match(config.get(key), value, key)
               for key, value in defaults.items())


def configuration_signature(config):
    values = []
    for field in GROUP_FIELDS:
        value = config.get(field)
        if field in NUMERIC_FIELDS:
            try:
                value = as_decimal(value)
            except (ValueError, TypeError):
                return None
        values.append(value)
    return tuple(values)


def fetch_runs(entity, project, defaults, model, dataset_name):
    api = wandb.Api()
    filters = {f"config.{key}": value for key, value in defaults.items()}
    filters["config.base_model_name_or_path"] = MODEL_CONFIGS[model][
        "base_model_name_or_path"
    ]
    filters["config.do_vs_initialization"]  = False
    filters["config.do_initialization"]  = True
    filters["config.clustering_algorithm"]  = {"$in": [None, "kmeans"]}
    filters["display_name"] = {"$regex": f".*{dataset_name}.*"}
    filters["state"] = {"$in": [ "crashed", "finished", "running"]}
    runs = api.runs(
        path=f"{entity}/{project}", filters=filters,
        include_sweeps=False, lazy=False, per_page=100,
    )
    for run in runs:
        if run_matches_defaults(run.config, defaults):
            yield run


def get_run_folder(run, model):
    """Build the fictional path using ONLY model root and W&B run name."""
    if not run.name:
        raise ValueError(f"W&B run {run.id} has no name")
    root = MODEL_CONFIGS[model]["folder_root"].rstrip("/")
    return f"{root}/{run.name}/last_checkpoint"


def group_runs(runs, specs, metrics, model, min_runs=10):
    grouped = {
        spec["group_name"]: {
            "name": spec["group_name"], "folders": [], "metrics": dict(metrics),
        }
        for spec in specs
    }
    crashed = 0
    running = 0
    index = {configuration_signature(spec): spec["group_name"] for spec in specs}
    unmatched = []
    runs = sorted(runs, key=lambda run: run.created_at, reverse=True)
    for run in runs:
        signature = configuration_signature(run.config)
        group_name = index.get(signature)
        if group_name is None:
            unmatched.append((run.id, run.name, signature))
            continue
        if len([r for r in grouped[group_name]["folders"] if "TODO" not in r]) < 10:
            grouped[group_name]["folders"].append(get_run_folder(run, model))
            if run.state == "crashed":
                grouped[group_name]["folders"][-1] = "TODO (crashed)" + grouped[group_name]["folders"][-1] 
                crashed += 1
            if run.state == "running":
                grouped[group_name]["folders"][-1] = "TODO (running)" + grouped[group_name]["folders"][-1] 
                running += 1

    for group in grouped.values():
        group["folders"] = list(dict.fromkeys(group["folders"]))
        group["folders"].extend(["TODO"] * max(0, min_runs - len(group["folders"])))
    print("CRASHED RUNS FROM THE TOTAL:", crashed)
    print("RUNNING RUNS FROM THE TOTAL:", running)
    return list(grouped.values()), unmatched


def generate_clustering_similarity(specs, similarity_metrics):
    #names = {spec["group_name"] for spec in specs}
    comparisons =  [
        {
            "from": {"group": f"CVSL-RM-none"},
            "against": [
                {"group": "KMeans-BN"}, 
                {"group": "DirVS/Armo-BN"},
            ],
            "metrics": [
                {"id": "nmi", "name": "Norm. MI", "clustering": "value_system"},
                {"id": "hungarian_accuracy", "name": "H. Acc.", "clustering": "value_system"},
                {"id": "rand_index", "name": "Rand Index", "clustering": "value_system"}
            ]
        },
        {
                    "from": {"group": f"CVSL-RM-BN"},
                    "against": [
                        {"group": "KMeans-BN"},
                        {"group": "DirVS/Armo-BN"},
                    ],
                    "metrics": [
                        {"id": "nmi", "name": "Norm. MI", "clustering": "value_system"},
                        {"id": "hungarian_accuracy", "name": "H. Acc.", "clustering": "value_system"},
                        {"id": "rand_index", "name": "Rand Index", "clustering": "value_system"}
                    ]
                }
    ]
    """
    for spec in specs:
        if spec["context_implementation"] != "VAE_KMEANS":
            continue
        norm = "BN" if spec["layer_normalization"] == "BatchNorm" else "none"
        baselines = [f"KMeans-{norm}", f"DirVS/Armo-{norm}"]
        comparisons.append({
            "from": {"group": spec["group_name"]},
            "against": [{"group": name} for name in baselines if name in names],
            "metrics": [dict(metric) for metric in similarity_metrics],
        })"""
    return comparisons


def generate_line_plots(dataset, dataset_config):
    params = dataset_config["cvsl_parameters"]
    visual = dataset_config["line_plots"]

    plots = []
    for v in visual:
        for loss, norm, orth in product(
            params["loss_func_type"], ["BatchNorm", "none"] if dataset_config["uses_none"] and dataset_config["uses_bn"] else ["BatchNorm"] if dataset_config["uses_bn"] else ["none"],
            params["vae_orthogonality_coefficient"],
        ):
            if loss != "DEFAULT":
                continue
            norm_label = "BN" if norm == "BatchNorm" else "none"
            loss_label = "NG" if loss == "ONLY_VALUE_SYSTEM" else "DEFAULT"
            x_groups = []
            for ctx in params["ctx_coefficient"]:
                x_groups.append({
                    "group": make_cvsl_group_name(loss, norm, ctx, orth),
                    "plot_group": 0,
                    "axis_label": ctx,
                    "metric": [{"id": mid} for mid in v["metrics"]],
                })
            for baseline, plot_group in (
                (f"KMeans-{norm_label}", 1),
                (f"DirVS/Armo-{norm_label}", 2),
            ):
                x_groups.append({
                    "group": baseline,
                    "plot_group": plot_group,
                    "axis_label": "all",
                    "metric": [{"id": mid} for mid in v["metrics"]],
                })
            plots.append({
                "name": (
                    f"{dataset.upper()}. {norm_label}. ORT={orth}. {loss_label}. "
                    "Context Cluster Separation and Representativeness"
                ),
                "plot_groups": [
                    {"color": "blue", "label": "CVSL-RM"},
                    {"color": "red", "label": "KMeans"},
                    {"color": "green", "label": "ArmoRM"},
                ],
                "x": {"label": "Context coefficient $\\nu$.", "groups": x_groups},
                "ylelft": dict(v["yleft"]),  # Match supplied JSON schema spelling
                "yright": dict(v["yright"]),
            })
    return plots


def generate_output(dataset, model, config, specs, runs, min_runs):
    groups, unmatched = group_runs(
        runs, specs, config["metrics"], model, min_runs
    )
    result = {
        "groups": groups,
        "metrics": config["metrics_inverted"],
        "clustering_analysis": [dict(m) for m in config["clustering_analysis"]],
        "clustering_similarity": generate_clustering_similarity(
            specs, config["clustering_similarity_metrics"]
        ),
        "line_plots": generate_line_plots(dataset, config),
    }
    return result, unmatched


def validate_output(result, min_runs):
    names = [group["name"] for group in result["groups"]]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate output group names")
    known = set(names)
    for group in result["groups"]:
        if len(group["folders"]) < min_runs:
            raise ValueError(f"Group {group['name']} has too few folders")
        for folder in group["folders"]:
            if folder != "TODO" and not folder.endswith("/last_checkpoint"):
                raise ValueError(f"Invalid folder entry: {folder!r}")
    """for comparison in result["clustering_similarity"]:
        referenced = [comparison["from"]["group"]] + [
            target["group"] for target in comparison["against"]
        ] 
        if any(name not in known for name in referenced):
            raise ValueError(f"Unknown clustering group in {referenced}")"""
    for plot in result["line_plots"]:
        for entry in plot["x"]["groups"]:
            if entry["group"] not in known:
                raise ValueError(f"Unknown plot group: {entry['group']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASET_CONFIGS))
    parser.add_argument("--model", default="llama", choices=sorted(MODEL_CONFIGS))
    parser.add_argument("--entity", default="andres-hsn")
    parser.add_argument("--project", default="ValueSystemLearningInGenAI-vsl-rm")
    parser.add_argument("--output", default=None)
    parser.add_argument("--min-runs", type=int, default=10)
    args = parser.parse_args()

    if args.min_runs < 0:
        parser.error("--min-runs must be nonnegative")
    if args.model not in DATASET_CONFIGS[args.dataset]:
        parser.error(
            f"No configuration for dataset={args.dataset}, model={args.model}. "
            f"Available: {list(DATASET_CONFIGS[args.dataset])}"
        )
    config = DATASET_CONFIGS[args.dataset][args.model]
    output = Path(args.output or f"analysis_config/wandb_groups_{args.dataset}_{args.model}.json")
    specs = generate_group_specs(config)
    runs = fetch_runs(args.entity, args.project, config["defaults"], args.model, args.dataset)
    result, unmatched = generate_output(
        args.dataset, args.model, config, specs, runs, args.min_runs
    )
    validate_output(result, args.min_runs)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    actual = sum(sum(folder != "TODO" for folder in group["folders"])
                 for group in result["groups"])
    todos = sum(sum(folder == "TODO" for folder in group["folders"])
                for group in result["groups"])
    print(f"Output: {output}")
    print(f"Groups: {len(result['groups'])}; runs: {actual}; TODO: {todos}")
    print(f"Line plots: {len(result['line_plots'])}; unmatched: {len(unmatched)}")
    for run_id, name, signature in unmatched:
        print(f"Unmatched: {name} ({run_id}): {signature}")


if __name__ == "__main__":
    main()
