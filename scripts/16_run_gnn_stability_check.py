from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


"""
Run a small reproducible stability check for the current best debug GNN setup.

The default sweep evaluates the widened 4-day debug export using:

- `self_loops_only`
- raw source/target node features in the head
- the tuned 1-layer / 64-hidden configuration
- a fixed sampling seed with varying model seeds

Each model seed gets its own artifact directory, and the suite writes:

- `suite_manifest.json`
- `suite_summary.json`
- `suite_summary.csv`

This is intended as a confidence check before redesigning the graph contract
or scaling the first GNN beyond the debug benchmark.
"""


DEFAULT_EXPORT_DIR = Path("data/8_graph_export/graph_export_v1_debug_train_validation_test")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/gnn_stability_check_self_loops_raw_node_head_fixed_sampling_seed")
TRAINING_SCRIPT = Path("scripts/15_train_gnn_baseline_v1.py")


@dataclass(frozen=True)
class SeedRun:
    model_seed: int
    output_subdir: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a reproducible GNN debug stability check.")
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=DEFAULT_EXPORT_DIR,
        help="Path to the widened debug graph_export_v1 directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where suite artifacts should be written.",
    )
    parser.add_argument(
        "--sampling-seed",
        type=int,
        default=2026,
        help="Fixed sampling seed shared across all runs in the suite.",
    )
    parser.add_argument(
        "--model-seeds",
        "--seeds",
        type=int,
        nargs="+",
        dest="model_seeds",
        default=[2026, 2027, 2028],
        help="Model seeds to evaluate while keeping the sampling seed fixed.",
    )
    parser.add_argument(
        "--train-limit",
        type=int,
        default=40_000,
        help="Train row cap per run.",
    )
    parser.add_argument(
        "--validation-limit",
        type=int,
        default=20_000,
        help="Validation row cap per run.",
    )
    parser.add_argument(
        "--test-limit",
        type=int,
        default=20_000,
        help="Test row cap per run.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=12,
        help="Maximum epochs per run.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Early stopping patience per run.",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=1,
        help="GraphSAGE layer count.",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=64,
        help="GraphSAGE hidden width.",
    )
    parser.add_argument(
        "--classifier-hidden-dim",
        type=int,
        default=64,
        help="Classifier hidden width.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.0,
        help="Dropout value.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
        help="Adam learning rate.",
    )
    parser.add_argument(
        "--positive-class-weight",
        type=float,
        default=100.0,
        help="Positive class weight.",
    )
    parser.add_argument(
        "--edge-mode",
        type=str,
        default="self_loops_only",
        choices=("real", "self_loops_only", "shuffled"),
        help="Edge mode to evaluate.",
    )
    parser.add_argument(
        "--include-raw-node-features-in-head",
        action="store_true",
        default=True,
        help="Include raw node features in the transaction head. Enabled by default for this suite.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun seeds even if artifacts already exist.",
    )
    return parser.parse_args()


def seed_runs(model_seeds: list[int]) -> list[SeedRun]:
    width = max(2, len(str(max(model_seeds))))
    return [
        SeedRun(model_seed=model_seed, output_subdir=f"{index:02d}_model_seed_{model_seed:0{width}d}")
        for index, model_seed in enumerate(model_seeds, start=1)
    ]


def metrics_paths_exist(output_dir: Path) -> bool:
    return (
        (output_dir / "metrics.json").is_file()
        and (output_dir / "model.json").is_file()
        and (output_dir / "run_summary.json").is_file()
    )


def exact_command(args: argparse.Namespace, run: SeedRun, output_dir: Path) -> list[str]:
    command = [
        sys.executable,
        str(TRAINING_SCRIPT),
        "--export-dir",
        str(args.export_dir),
        "--output-dir",
        str(output_dir),
        "--train-limit",
        str(args.train_limit),
        "--validation-limit",
        str(args.validation_limit),
        "--test-limit",
        str(args.test_limit),
        "--epochs",
        str(args.epochs),
        "--patience",
        str(args.patience),
        "--num-layers",
        str(args.num_layers),
        "--hidden-dim",
        str(args.hidden_dim),
        "--classifier-hidden-dim",
        str(args.classifier_hidden_dim),
        "--dropout",
        str(args.dropout),
        "--learning-rate",
        str(args.learning_rate),
        "--positive-class-weight",
        str(args.positive_class_weight),
        "--edge-mode",
        args.edge_mode,
        "--sampling-seed",
        str(args.sampling_seed),
        "--model-seed",
        str(run.model_seed),
    ]
    if args.include_raw_node_features_in_head:
        command.append("--include-raw-node-features-in-head")
    return command


def run_seed(args: argparse.Namespace, run: SeedRun, suite_output_dir: Path) -> dict[str, object]:
    run_output_dir = suite_output_dir / run.output_subdir
    command = exact_command(args, run, run_output_dir)
    rerun = args.force or not metrics_paths_exist(run_output_dir)

    if rerun:
        print("")
        print(f"Running model seed {run.model_seed} with sampling seed {args.sampling_seed}...")
        subprocess.run(command, check=True)
    else:
        print("")
        print(f"Reusing existing artifacts for model seed {run.model_seed}...")

    metrics = json.loads((run_output_dir / "metrics.json").read_text(encoding="utf-8"))
    model = json.loads((run_output_dir / "model.json").read_text(encoding="utf-8"))
    run_summary = json.loads((run_output_dir / "run_summary.json").read_text(encoding="utf-8"))

    return {
        "model_seed": run.model_seed,
        "sampling_seed": args.sampling_seed,
        "output_dir": str(run_output_dir),
        "command": command,
        "metrics": metrics,
        "model": {
            "params": model.get("params", {}),
            "best_epoch": model.get("best_epoch"),
            "selection_metric": model.get("selection_metric"),
        },
        "run_summary": {
            "best_epoch": run_summary.get("best_epoch"),
            "node_count": run_summary.get("node_count"),
            "snapshot_count": run_summary.get("snapshot_count"),
            "train_row_count": run_summary.get("train_row_count"),
            "train_positive_count": run_summary.get("train_positive_count"),
            "split_row_counts_after_limits": run_summary.get("split_row_counts_after_limits", {}),
            "split_positive_counts_after_limits": run_summary.get("split_positive_counts_after_limits", {}),
        },
    }


def metric_values(results: list[dict[str, object]], split_name: str, metric_name: str) -> list[float]:
    values: list[float] = []
    for result in results:
        split_metrics = result["metrics"].get(split_name, {})
        value = split_metrics.get(metric_name)
        if value is not None:
            values.append(float(value))
    return values


def build_summary_statistics(results: list[dict[str, object]]) -> dict[str, object]:
    summary: dict[str, object] = {
        "seed_count": len(results),
        "validation": {},
        "test": {},
    }

    for split_name in ("validation", "test"):
        for metric_name in ("average_precision", "roc_auc"):
            values = metric_values(results, split_name, metric_name)
            if not values:
                summary[split_name][metric_name] = None
                continue
            summary[split_name][metric_name] = {
                "mean": statistics.fmean(values),
                "median": statistics.median(values),
                "min": min(values),
                "max": max(values),
                "stdev": statistics.stdev(values) if len(values) >= 2 else 0.0,
            }
    return summary


def write_suite_summary_csv(results: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(
            [
                "model_seed",
                "best_epoch",
                "validation_ap",
                "validation_roc_auc",
                "validation_rows",
                "validation_positives",
                "test_ap",
                "test_roc_auc",
                "test_rows",
                "test_positives",
                "output_dir",
            ]
        )
        for result in results:
            validation = result["metrics"].get("validation", {})
            test = result["metrics"].get("test", {})
            writer.writerow(
                [
                    result["model_seed"],
                    result["run_summary"].get("best_epoch"),
                    validation.get("average_precision"),
                    validation.get("roc_auc"),
                    validation.get("row_count"),
                    validation.get("positive_count"),
                    test.get("average_precision"),
                    test.get("roc_auc"),
                    test.get("row_count"),
                    test.get("positive_count"),
                    result["output_dir"],
                ]
            )


def main() -> None:
    args = parse_args()
    if not args.model_seeds:
        raise ValueError("At least one model seed must be provided.")

    suite_output_dir: Path = args.output_dir
    suite_output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, object]] = []

    for run in seed_runs(args.model_seeds):
        results.append(run_seed(args, run, suite_output_dir))

    summary_statistics = build_summary_statistics(results)
    suite_manifest = {
        "script": "scripts/16_run_gnn_stability_check.py",
        "training_script": str(TRAINING_SCRIPT),
        "export_dir": str(args.export_dir),
        "output_dir": str(suite_output_dir),
        "shared_params": {
            "train_limit": args.train_limit,
            "validation_limit": args.validation_limit,
            "test_limit": args.test_limit,
            "epochs": args.epochs,
            "patience": args.patience,
            "num_layers": args.num_layers,
            "hidden_dim": args.hidden_dim,
            "classifier_hidden_dim": args.classifier_hidden_dim,
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "positive_class_weight": args.positive_class_weight,
            "edge_mode": args.edge_mode,
            "include_raw_node_features_in_head": args.include_raw_node_features_in_head,
            "sampling_seed": args.sampling_seed,
        },
        "model_seeds": args.model_seeds,
        "runs": [
            {
                "model_seed": result["model_seed"],
                "sampling_seed": result["sampling_seed"],
                "output_dir": result["output_dir"],
                "command": result["command"],
            }
            for result in results
        ],
    }

    (suite_output_dir / "suite_manifest.json").write_text(
        json.dumps(suite_manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    (suite_output_dir / "suite_summary.json").write_text(
        json.dumps(
            {
                "runs": results,
                "summary_statistics": summary_statistics,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_suite_summary_csv(results, suite_output_dir / "suite_summary.csv")

    print("")
    print("GNN stability check completed.")
    print(f"Output directory: {suite_output_dir}")
    print(f"Fixed sampling seed: {args.sampling_seed}")
    for split_name in ("validation", "test"):
        split_summary = summary_statistics[split_name]
        ap_summary = split_summary.get("average_precision")
        roc_summary = split_summary.get("roc_auc")
        print(f"{split_name}:")
        print(f"  AP summary: {ap_summary}")
        print(f"  ROC-AUC summary: {roc_summary}")


if __name__ == "__main__":
    main()
