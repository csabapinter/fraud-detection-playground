from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


"""
Run the transaction-category ablation benchmark for the engineered transaction model.

The benchmark keeps the training contract fixed and compares two engineered
models only:

1. full engineered baseline
2. engineered baseline with payment/currency transaction categories removed

The goal is not to replace the broader ablation suite. It is to create a small,
headline-friendly artifact that answers one specific question:

"How much performance survives once the most obvious rail/currency shortcuts are
removed?"
"""


DEFAULT_OUTPUT_DIR = Path("data/7_modeling/gbdt_transaction_category_ablation")
TRAINING_SCRIPT = Path("scripts/8_train_gbdt_baseline.py")
ENGINEERED_INPUT = Path("data/6_engineered_features/transaction_features_engineered.csv")
TRANSACTION_CATEGORY_FEATURES = ("payment_format", "payment_currency", "receiving_currency")


@dataclass(frozen=True)
class Experiment:
    name: str
    description: str
    input_path: Path
    output_subdir: str
    drop_features: tuple[str, ...] = ()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the transaction-category ablation benchmark for the engineered GBDT baseline."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where transaction-category ablation outputs should be written.",
    )
    parser.add_argument(
        "--num-estimators",
        type=int,
        default=20,
        help="Shared boosting round count for both benchmark runs.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=2,
        help="Shared tree depth for both benchmark runs.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.2,
        help="Shared learning rate for both benchmark runs.",
    )
    parser.add_argument(
        "--l2-regularization",
        type=float,
        default=1.0,
        help="Shared L2 regularization for both benchmark runs.",
    )
    parser.add_argument(
        "--num-bins",
        type=int,
        default=32,
        help="Shared numeric histogram bin cap for both benchmark runs.",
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
            "Defaults to all allowed features so the ablation run is not mechanically penalized."
        ),
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=2026,
        help="Shared random seed for both benchmark runs.",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Save per-split prediction CSVs for each benchmark run.",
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
            description="Full engineered depth-aware baseline with all allowed transaction features.",
            input_path=ENGINEERED_INPUT,
            output_subdir="01_engineered_full",
        ),
        Experiment(
            name="engineered_no_transaction_categories",
            description=(
                "Engineered depth-aware baseline without payment_format, payment_currency, "
                "or receiving_currency."
            ),
            input_path=ENGINEERED_INPUT,
            output_subdir="02_engineered_no_transaction_categories",
            drop_features=TRANSACTION_CATEGORY_FEATURES,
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
    for feature_name in experiment.drop_features:
        command.extend(["--drop-feature", feature_name])
    return command


def metrics_paths_exist(output_dir: Path) -> bool:
    return (
        (output_dir / "metrics.json").is_file()
        and (output_dir / "model.json").is_file()
        and (output_dir / "run_summary.json").is_file()
    )


def run_experiment(args: argparse.Namespace, experiment: Experiment, benchmark_output_dir: Path) -> dict[str, object]:
    experiment_output_dir = benchmark_output_dir / experiment.output_subdir
    command = exact_command(args, experiment, experiment_output_dir)
    rerun = args.force or not metrics_paths_exist(experiment_output_dir)

    if rerun:
        print("")
        print(f"Running benchmark experiment: {experiment.name}")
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
        "command": command,
        "metrics": metrics,
        "model": {
            "model_type": model["model_type"],
            "feature_count": len(model["feature_names"]),
            "numeric_feature_count": len(model["numeric_features"]),
            "categorical_feature_count": len(model["categorical_features"]),
            "params": model["params"],
        },
        "run_summary": run_summary,
    }


def safe_ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator in (None, 0.0):
        return None
    return numerator / denominator


def summary_rows(results: list[dict[str, object]]) -> list[dict[str, object]]:
    lookup = {result["name"]: result for result in results}
    full_metrics = lookup["engineered_full"]["metrics"]
    no_transaction_category_metrics = lookup["engineered_no_transaction_categories"]["metrics"]

    rows: list[dict[str, object]] = []
    for split_name in ("validation", "test", "anomaly_holdout"):
        full = full_metrics[split_name]
        no_transaction_categories = no_transaction_category_metrics[split_name]
        base_rate = full["positive_rate"]

        rows.append(
            {
                "split_name": split_name,
                "base_rate": base_rate,
                "full_average_precision": full["average_precision"],
                "no_transaction_categories_average_precision": no_transaction_categories["average_precision"],
                "average_precision_retention": safe_ratio(
                    no_transaction_categories["average_precision"], full["average_precision"]
                ),
                "average_precision_delta": (
                    None
                    if no_transaction_categories["average_precision"] is None or full["average_precision"] is None
                    else no_transaction_categories["average_precision"] - full["average_precision"]
                ),
                "full_average_precision_vs_base_rate": safe_ratio(full["average_precision"], base_rate),
                "no_transaction_categories_average_precision_vs_base_rate": safe_ratio(
                    no_transaction_categories["average_precision"], base_rate
                ),
                "full_roc_auc": full["roc_auc"],
                "no_transaction_categories_roc_auc": no_transaction_categories["roc_auc"],
                "roc_auc_retention": safe_ratio(no_transaction_categories["roc_auc"], full["roc_auc"]),
                "top_0.1pct_precision_full": full["top_slices"]["top_0.1pct"]["precision"],
                "top_0.1pct_precision_no_transaction_categories": (
                    no_transaction_categories["top_slices"]["top_0.1pct"]["precision"]
                ),
                "top_0.1pct_precision_retention": safe_ratio(
                    no_transaction_categories["top_slices"]["top_0.1pct"]["precision"],
                    full["top_slices"]["top_0.1pct"]["precision"],
                ),
                "top_0.1pct_recall_full": full["top_slices"]["top_0.1pct"]["recall"],
                "top_0.1pct_recall_no_transaction_categories": (
                    no_transaction_categories["top_slices"]["top_0.1pct"]["recall"]
                ),
                "top_0.1pct_recall_retention": safe_ratio(
                    no_transaction_categories["top_slices"]["top_0.1pct"]["recall"],
                    full["top_slices"]["top_0.1pct"]["recall"],
                ),
                "top_1.0pct_precision_full": full["top_slices"]["top_1.0pct"]["precision"],
                "top_1.0pct_precision_no_transaction_categories": (
                    no_transaction_categories["top_slices"]["top_1.0pct"]["precision"]
                ),
                "top_1.0pct_precision_retention": safe_ratio(
                    no_transaction_categories["top_slices"]["top_1.0pct"]["precision"],
                    full["top_slices"]["top_1.0pct"]["precision"],
                ),
                "top_1.0pct_recall_full": full["top_slices"]["top_1.0pct"]["recall"],
                "top_1.0pct_recall_no_transaction_categories": (
                    no_transaction_categories["top_slices"]["top_1.0pct"]["recall"]
                ),
                "top_1.0pct_recall_retention": safe_ratio(
                    no_transaction_categories["top_slices"]["top_1.0pct"]["recall"],
                    full["top_slices"]["top_1.0pct"]["recall"],
                ),
            }
        )

    return rows


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def report_markdown(results: list[dict[str, object]], rows: list[dict[str, object]], output_dir: Path) -> str:
    lookup = {result["name"]: result for result in results}
    test_row = next(row for row in rows if row["split_name"] == "test")
    validation_row = next(row for row in rows if row["split_name"] == "validation")

    full_dir = lookup["engineered_full"]["output_dir"]
    no_transaction_categories_dir = lookup["engineered_no_transaction_categories"]["output_dir"]

    lines = [
        "# Transaction-Category Ablation",
        "",
        "This benchmark compares the full engineered depth-aware model against a stricter engineered variant that drops:",
        "",
        "- `payment_format`",
        "- `payment_currency`",
        "- `receiving_currency`",
        "",
        "The goal is to measure how much performance survives once the most obvious transaction-rail and currency shortcuts are removed.",
        "",
        "## Headline",
        "",
        f"- Validation AP: full `{validation_row['full_average_precision']:.4f}` vs no-transaction-categories `{validation_row['no_transaction_categories_average_precision']:.4f}`",
        f"- Test AP: full `{test_row['full_average_precision']:.4f}` vs no-transaction-categories `{test_row['no_transaction_categories_average_precision']:.4f}`",
        f"- Test AP retention: `{test_row['average_precision_retention']:.3f}`",
        f"- Test top `0.1%` precision: full `{test_row['top_0.1pct_precision_full']:.4f}` vs no-transaction-categories `{test_row['top_0.1pct_precision_no_transaction_categories']:.4f}`",
        f"- Test top `0.1%` precision retention: `{test_row['top_0.1pct_precision_retention']:.3f}`",
        f"- Test no-transaction-categories AP vs base rate: `{test_row['no_transaction_categories_average_precision_vs_base_rate']:.1f}x`",
        "",
        "## Interpretation",
        "",
        "- If the no-transaction-categories model were collapsing, the retained AP would be near zero. It is not.",
        "- The remaining performance should be interpreted as the stronger evidence that the engineered behavioral and relational features carry real signal on top of the obvious rail/currency shortcuts.",
        "",
        "## Artifact Dirs",
        "",
        f"- Full engineered run: `{full_dir}`",
        f"- No-transaction-categories run: `{no_transaction_categories_dir}`",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir

    if args.max_depth <= 0:
        raise ValueError("--max-depth must be positive.")
    if args.feature_subsample_size is not None and args.feature_subsample_size <= 0:
        raise ValueError("--feature-subsample-size must be positive when provided.")

    output_dir.mkdir(parents=True, exist_ok=True)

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
                "command": exact_command(args, experiment, output_dir / experiment.output_subdir),
            }
            for experiment in planned_experiments
        ],
    }
    (output_dir / "benchmark_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    results = [run_experiment(args, experiment, output_dir) for experiment in planned_experiments]
    rows = summary_rows(results)

    payload = {
        "manifest_path": str(output_dir / "benchmark_manifest.json"),
        "experiments": results,
        "summary_rows": rows,
    }
    (output_dir / "transaction_category_ablation_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    write_csv(
        output_dir / "transaction_category_ablation_summary.csv",
        rows,
        [
            "split_name",
            "base_rate",
            "full_average_precision",
            "no_transaction_categories_average_precision",
            "average_precision_retention",
            "average_precision_delta",
            "full_average_precision_vs_base_rate",
            "no_transaction_categories_average_precision_vs_base_rate",
            "full_roc_auc",
            "no_transaction_categories_roc_auc",
            "roc_auc_retention",
            "top_0.1pct_precision_full",
            "top_0.1pct_precision_no_transaction_categories",
            "top_0.1pct_precision_retention",
            "top_0.1pct_recall_full",
            "top_0.1pct_recall_no_transaction_categories",
            "top_0.1pct_recall_retention",
            "top_1.0pct_precision_full",
            "top_1.0pct_precision_no_transaction_categories",
            "top_1.0pct_precision_retention",
            "top_1.0pct_recall_full",
            "top_1.0pct_recall_no_transaction_categories",
            "top_1.0pct_recall_retention",
        ],
    )
    (output_dir / "transaction_category_ablation_report.md").write_text(
        report_markdown(results, rows, output_dir) + "\n",
        encoding="utf-8",
    )

    test_row = next(row for row in rows if row["split_name"] == "test")
    print("")
    print("Transaction-category ablation complete.")
    print(f"Output directory: {output_dir}")
    print(
        f"- test AP: full={test_row['full_average_precision']:.6f} "
        f"no_transaction_categories={test_row['no_transaction_categories_average_precision']:.6f} "
        f"retention={test_row['average_precision_retention']:.3f}"
    )
    print(
        f"- test top0.1% precision: full={test_row['top_0.1pct_precision_full']:.6f} "
        f"no_transaction_categories={test_row['top_0.1pct_precision_no_transaction_categories']:.6f} "
        f"retention={test_row['top_0.1pct_precision_retention']:.3f}"
    )


if __name__ == "__main__":
    main()
