from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


"""
Run the first reproducible baseline ablation suite.

The suite intentionally keeps one full engineered run and two comparisons:

1. engineered full
2. engineered table without payment/currency categorical inputs
3. extracted transaction table comparison

Each experiment is just a fully specified invocation of
`scripts/8_train_gbdt_baseline.py`. The suite writes:

- `suite_manifest.json`: exact commands and shared parameters
- `suite_summary.json`: structured metrics per experiment and split
- `suite_summary.csv`: flat comparison table for quick inspection
"""


DEFAULT_OUTPUT_DIR = Path("data/7_modeling/gbdt_ablation_suite")
TRAINING_SCRIPT = Path("scripts/8_train_gbdt_baseline.py")
ENGINEERED_INPUT = Path("data/6_engineered_features/transaction_features_engineered.csv")
EXTRACTED_INPUT = Path("data/5_features/transaction_features.csv")


@dataclass(frozen=True)
class Experiment:
    name: str
    description: str
    input_path: Path
    output_subdir: str
    drop_features: tuple[str, ...] = ()
    keep_sentinel_recency: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the reproducible GBDT ablation suite.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where all suite outputs should be written.",
    )
    parser.add_argument(
        "--num-estimators",
        type=int,
        default=20,
        help="Shared boosting round count for all experiments.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=2,
        help="Shared tree depth for all experiments.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.2,
        help="Shared learning rate for all experiments.",
    )
    parser.add_argument(
        "--l2-regularization",
        type=float,
        default=1.0,
        help="Shared L2 regularization for all experiments.",
    )
    parser.add_argument(
        "--num-bins",
        type=int,
        default=32,
        help="Shared numeric histogram bin cap for all experiments.",
    )
    parser.add_argument(
        "--bin-sample-rows",
        type=int,
        default=50_000,
        help="Shared number of early training rows used to derive numeric thresholds.",
    )
    parser.add_argument(
        "--train-subsample-size",
        type=int,
        default=250_000,
        help="Shared row subsample size per boosting round.",
    )
    parser.add_argument(
        "--feature-subsample-size",
        type=int,
        default=None,
        help=(
            "Shared feature subsample size per boosting round. "
            "Defaults to all allowed features so comparisons stay fair across wider and narrower tables."
        ),
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=2026,
        help="Shared random seed for all experiments.",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Save per-split prediction CSVs for each experiment.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun experiments even if their artifact files already exist.",
    )
    return parser.parse_args()


def experiments() -> tuple[Experiment, ...]:
    return (
        Experiment(
            name="engineered_full",
            description="Full engineered run on the engineered transaction feature table.",
            input_path=ENGINEERED_INPUT,
            output_subdir="01_engineered_full",
        ),
        Experiment(
            name="engineered_no_transaction_categories",
            description="Engineered table without payment_format, payment_currency, or receiving_currency.",
            input_path=ENGINEERED_INPUT,
            output_subdir="02_engineered_no_transaction_categories",
            drop_features=("payment_format", "payment_currency", "receiving_currency"),
        ),
        Experiment(
            name="extracted_table_comparison",
            description="Comparison run on the extracted transaction feature table, keeping its native sentinel recency columns.",
            input_path=EXTRACTED_INPUT,
            output_subdir="03_extracted_table_comparison",
            keep_sentinel_recency=True,
        ),
    )


def exact_command(args: argparse.Namespace, experiment: Experiment, output_dir: Path) -> list[str]:
    command = [
        sys.executable,
        str(TRAINING_SCRIPT),
        "--input",
        str(experiment.input_path),
        "--output-dir",
        str(output_dir),
        "--num-estimators",
        str(args.num_estimators),
        "--max-depth",
        str(args.max_depth),
        "--learning-rate",
        str(args.learning_rate),
        "--l2-regularization",
        str(args.l2_regularization),
        "--num-bins",
        str(args.num_bins),
        "--bin-sample-rows",
        str(args.bin_sample_rows),
        "--train-subsample-size",
        str(args.train_subsample_size),
        "--random-seed",
        str(args.random_seed),
    ]
    if args.feature_subsample_size is not None:
        command.extend(["--feature-subsample-size", str(args.feature_subsample_size)])
    if args.save_predictions:
        command.append("--save-predictions")
    if experiment.keep_sentinel_recency:
        command.append("--keep-sentinel-recency")
    for feature_name in experiment.drop_features:
        command.extend(["--drop-feature", feature_name])
    return command


def metrics_paths_exist(output_dir: Path) -> bool:
    return (
        (output_dir / "metrics.json").is_file()
        and (output_dir / "model.json").is_file()
        and (output_dir / "run_summary.json").is_file()
    )


def run_experiment(args: argparse.Namespace, experiment: Experiment, suite_output_dir: Path) -> dict[str, object]:
    experiment_output_dir = suite_output_dir / experiment.output_subdir
    command = exact_command(args, experiment, experiment_output_dir)
    rerun = args.force or not metrics_paths_exist(experiment_output_dir)

    if rerun:
        print("")
        print(f"Running experiment: {experiment.name}")
        print(f"Description: {experiment.description}")
        subprocess.run(command, check=True)
    else:
        print("")
        print(f"Reusing existing artifacts for: {experiment.name}")

    metrics = json.loads((experiment_output_dir / "metrics.json").read_text(encoding="utf-8"))
    model = json.loads((experiment_output_dir / "model.json").read_text(encoding="utf-8"))
    run_summary = json.loads((experiment_output_dir / "run_summary.json").read_text(encoding="utf-8"))

    return {
        "name": experiment.name,
        "description": experiment.description,
        "input_path": str(experiment.input_path),
        "output_dir": str(experiment_output_dir),
        "drop_features": list(experiment.drop_features),
        "keep_sentinel_recency": experiment.keep_sentinel_recency,
        "command": command,
        "metrics": metrics,
        "model": {
            "feature_count": len(model["feature_names"]),
            "feature_names": model["feature_names"],
            "numeric_feature_count": len(model["numeric_features"]),
            "categorical_feature_count": len(model["categorical_features"]),
            "params": model["params"],
        },
        "run_summary": run_summary,
    }


def add_relative_columns(summary: list[dict[str, object]]) -> None:
    engineered_full_lookup = {
        row["split_name"]: row for row in summary if row["experiment_name"] == "engineered_full"
    }
    for row in summary:
        engineered_full = engineered_full_lookup.get(row["split_name"])
        if engineered_full is None:
            row["average_precision_delta_vs_engineered_full"] = None
            row["roc_auc_delta_vs_engineered_full"] = None
            continue

        current_ap = row["average_precision"]
        engineered_full_ap = engineered_full["average_precision"]
        row["average_precision_delta_vs_engineered_full"] = (
            None if current_ap is None or engineered_full_ap is None else current_ap - engineered_full_ap
        )

        current_roc = row["roc_auc"]
        engineered_full_roc = engineered_full["roc_auc"]
        row["roc_auc_delta_vs_engineered_full"] = (
            None if current_roc is None or engineered_full_roc is None else current_roc - engineered_full_roc
        )


def suite_summary_rows(results: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for result in results:
        metrics = result["metrics"]
        for split_name in ("validation", "test", "anomaly_holdout"):
            split_metrics = metrics[split_name]
            positive_rate = split_metrics["positive_rate"]
            average_precision = split_metrics["average_precision"]
            top_slices = split_metrics["top_slices"]
            classification_metrics = split_metrics.get("classification_metrics", {})
            f1_at_05 = classification_metrics.get("probability_threshold_0_5", {}).get("f1")
            validation_best_threshold = classification_metrics.get("validation_best_f1_threshold", {}).get("threshold")
            f1_at_validation_best = classification_metrics.get("validation_best_f1_threshold", {}).get("f1")

            rows.append(
                {
                    "experiment_name": result["name"],
                    "description": result["description"],
                    "input_path": result["input_path"],
                    "split_name": split_name,
                    "feature_count": result["model"]["feature_count"],
                    "numeric_feature_count": result["model"]["numeric_feature_count"],
                    "categorical_feature_count": result["model"]["categorical_feature_count"],
                    "drop_features": ",".join(result["drop_features"]),
                    "keep_sentinel_recency": result["keep_sentinel_recency"],
                    "row_count": split_metrics["row_count"],
                    "positive_count": split_metrics["positive_count"],
                    "positive_rate": positive_rate,
                    "average_precision": average_precision,
                    "average_precision_vs_base_rate": (
                        None if average_precision is None or positive_rate in (None, 0) else average_precision / positive_rate
                    ),
                    "roc_auc": split_metrics["roc_auc"],
                    "f1_at_0.5": f1_at_05,
                    "validation_best_f1_threshold": validation_best_threshold,
                    "f1_at_validation_best_threshold": f1_at_validation_best,
                    "top_0.1pct_precision": top_slices["top_0.1pct"]["precision"],
                    "top_0.1pct_recall": top_slices["top_0.1pct"]["recall"],
                    "top_0.5pct_precision": top_slices["top_0.5pct"]["precision"],
                    "top_0.5pct_recall": top_slices["top_0.5pct"]["recall"],
                    "top_1.0pct_precision": top_slices["top_1.0pct"]["precision"],
                    "top_1.0pct_recall": top_slices["top_1.0pct"]["recall"],
                }
            )

    add_relative_columns(rows)
    return rows


def write_summary_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return

    fieldnames = [
        "experiment_name",
        "description",
        "input_path",
        "split_name",
        "feature_count",
        "numeric_feature_count",
        "categorical_feature_count",
        "drop_features",
        "keep_sentinel_recency",
        "row_count",
        "positive_count",
        "positive_rate",
        "average_precision",
        "average_precision_vs_base_rate",
        "average_precision_delta_vs_engineered_full",
        "roc_auc",
        "roc_auc_delta_vs_engineered_full",
        "f1_at_0.5",
        "validation_best_f1_threshold",
        "f1_at_validation_best_threshold",
        "top_0.1pct_precision",
        "top_0.1pct_recall",
        "top_0.5pct_precision",
        "top_0.5pct_recall",
        "top_1.0pct_precision",
        "top_1.0pct_recall",
    ]

    with output_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    suite_output_dir: Path = args.output_dir

    if args.feature_subsample_size is not None and args.feature_subsample_size <= 0:
        raise ValueError("--feature-subsample-size must be positive when provided.")
    if args.max_depth <= 0:
        raise ValueError("--max-depth must be positive.")

    suite_output_dir.mkdir(parents=True, exist_ok=True)

    planned_experiments = experiments()
    manifest = {
        "training_script": str(TRAINING_SCRIPT),
        "shared_args": {
            "num_estimators": args.num_estimators,
            "max_depth": args.max_depth,
            "learning_rate": args.learning_rate,
            "l2_regularization": args.l2_regularization,
            "num_bins": args.num_bins,
            "bin_sample_rows": args.bin_sample_rows,
            "train_subsample_size": args.train_subsample_size,
            "feature_subsample_size": args.feature_subsample_size,
            "random_seed": args.random_seed,
            "save_predictions": args.save_predictions,
            "force": args.force,
        },
        "experiments": [
            {
                "name": experiment.name,
                "description": experiment.description,
                "input_path": str(experiment.input_path),
                "output_subdir": experiment.output_subdir,
                "drop_features": list(experiment.drop_features),
                "keep_sentinel_recency": experiment.keep_sentinel_recency,
                "command": exact_command(args, experiment, suite_output_dir / experiment.output_subdir),
            }
            for experiment in planned_experiments
        ],
    }
    (suite_output_dir / "suite_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    results = [run_experiment(args, experiment, suite_output_dir) for experiment in planned_experiments]
    summary_rows = suite_summary_rows(results)

    summary_payload = {
        "manifest_path": str(suite_output_dir / "suite_manifest.json"),
        "experiments": results,
        "summary_rows": summary_rows,
    }
    (suite_output_dir / "suite_summary.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    write_summary_csv(summary_rows, suite_output_dir / "suite_summary.csv")

    print("")
    print("Suite complete.")
    print(f"Output directory: {suite_output_dir}")
    for row in summary_rows:
        if row["split_name"] != "test":
            continue
        print(
            f"- {row['experiment_name']} test AP={row['average_precision']:.6f} "
            f"ROC-AUC={row['roc_auc']:.6f} "
            f"F1@0.5={row['f1_at_0.5']:.6f} "
            f"top0.1% precision={row['top_0.1pct_precision']:.6f}"
        )


if __name__ == "__main__":
    main()
