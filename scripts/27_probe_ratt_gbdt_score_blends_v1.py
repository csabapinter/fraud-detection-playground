from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType


DEFAULT_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probe_iter1")
RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
SCRIPT_NAME = "scripts/27_probe_ratt_gbdt_score_blends_v1.py"


@dataclass(frozen=True)
class JoinedPrediction:
    tx_id: str
    timestamp: str
    date: str
    label: int
    stacker_score: float
    stacker_probability: float
    ratt_score: float
    ratt_probability: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Probe validation-selected blends between final RATT-GBDT stacker scores and direct RATT scores."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="RATT-GBDT model directory containing final_* and *_ratt prediction CSVs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for blend probe artifacts.",
    )
    parser.add_argument(
        "--weight-step",
        type=float,
        default=0.05,
        help="Inclusive grid step for the direct-RATT blend weight.",
    )
    parser.add_argument(
        "--min-weight",
        type=float,
        default=0.0,
        help="Minimum direct-RATT blend weight to evaluate.",
    )
    parser.add_argument(
        "--max-weight",
        type=float,
        default=1.0,
        help="Maximum direct-RATT blend weight to evaluate.",
    )
    parser.add_argument(
        "--blend-type",
        action="append",
        choices=("probability_blend", "rank_blend", "zscore_blend", "frozen_zscore_blend"),
        default=[],
        help="Blend type to evaluate. Repeat to evaluate multiple types. Defaults to all.",
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file is missing: {path}")


def load_module(path: Path, module_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def clamp_probability(value: float) -> float:
    return min(max(value, 1e-15), 1.0 - 1e-15)


def sigmoid(score: float) -> float:
    if score >= 0.0:
        exp_term = math.exp(-score)
        return 1.0 / (1.0 + exp_term)
    exp_term = math.exp(score)
    return exp_term / (1.0 + exp_term)


def logit(probability: float) -> float:
    probability = clamp_probability(probability)
    return math.log(probability / (1.0 - probability))


def blend_weights(step: float, min_weight: float, max_weight: float) -> list[float]:
    if step <= 0.0 or step > 1.0:
        raise ValueError("--weight-step must be in (0, 1].")
    if min_weight < 0.0 or max_weight > 1.0 or min_weight > max_weight:
        raise ValueError("Expected 0 <= --min-weight <= --max-weight <= 1.")
    values: list[float] = []
    value = min_weight
    while value < max_weight:
        values.append(round(value, 10))
        value += step
    if not values or values[-1] != max_weight:
        values.append(round(max_weight, 10))
    return values


def load_csv_by_tx_id(path: Path) -> dict[str, dict[str, str]]:
    require_file(path)
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        return {str(row["tx_id"]): row for row in reader}


def load_joined_split(model_dir: Path, split_name: str) -> list[JoinedPrediction]:
    final_rows = load_csv_by_tx_id(model_dir / f"final_{split_name}_predictions.csv")
    ratt_rows = load_csv_by_tx_id(model_dir / f"{split_name}_ratt_predictions.csv")
    missing_in_ratt = sorted(set(final_rows) - set(ratt_rows))
    missing_in_final = sorted(set(ratt_rows) - set(final_rows))
    if missing_in_ratt or missing_in_final:
        raise ValueError(
            f"Prediction tx_id mismatch for {split_name}: "
            f"{len(missing_in_ratt)} missing in RATT, {len(missing_in_final)} missing in final."
        )

    joined: list[JoinedPrediction] = []
    for tx_id, final_row in final_rows.items():
        ratt_row = ratt_rows[tx_id]
        final_label = int(final_row["label"])
        ratt_label = int(ratt_row["label"])
        if final_label != ratt_label:
            raise ValueError(f"Label mismatch for {tx_id}: final={final_label}, ratt={ratt_label}")
        timestamp = str(final_row["timestamp"])
        joined.append(
            JoinedPrediction(
                tx_id=tx_id,
                timestamp=timestamp,
                date=str(ratt_row.get("date") or timestamp[:10]),
                label=final_label,
                stacker_score=float(final_row["score"]),
                stacker_probability=float(final_row["probability"]),
                ratt_score=float(ratt_row["score"]),
                ratt_probability=float(ratt_row["probability"]),
            )
        )
    return joined


def rank_scores(rows: list[JoinedPrediction], field_name: str) -> dict[str, float]:
    ranked = sorted(rows, key=lambda row: (-float(getattr(row, field_name)), row.tx_id))
    if len(ranked) <= 1:
        return {row.tx_id: 1.0 for row in ranked}
    denominator = len(ranked) - 1
    return {row.tx_id: 1.0 - (rank / denominator) for rank, row in enumerate(ranked)}


def z_score_stats(rows: list[JoinedPrediction], field_name: str) -> tuple[float, float]:
    values = [float(getattr(row, field_name)) for row in rows]
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    stddev = math.sqrt(variance)
    return mean, stddev


def z_scores(
    rows: list[JoinedPrediction],
    field_name: str,
    stats: tuple[float, float] | None = None,
) -> dict[str, float]:
    mean, stddev = stats if stats is not None else z_score_stats(rows, field_name)
    if stddev == 0.0:
        return {row.tx_id: 0.0 for row in rows}
    return {row.tx_id: (float(getattr(row, field_name)) - mean) / stddev for row in rows}


def build_blended_predictions(
    rows: list[JoinedPrediction],
    ratt_module: ModuleType,
    blend_type: str,
    ratt_weight: float,
    frozen_zscore_stats: dict[str, tuple[float, float]] | None = None,
) -> list[object]:
    stacker_weight = 1.0 - ratt_weight
    stacker_rank = rank_scores(rows, "stacker_score") if blend_type == "rank_blend" else {}
    ratt_rank = rank_scores(rows, "ratt_score") if blend_type == "rank_blend" else {}
    if blend_type == "zscore_blend":
        stacker_z = z_scores(rows, "stacker_score")
        ratt_z = z_scores(rows, "ratt_score")
    elif blend_type == "frozen_zscore_blend":
        if frozen_zscore_stats is None:
            raise ValueError("frozen_zscore_blend requires frozen_zscore_stats.")
        stacker_z = z_scores(rows, "stacker_score", frozen_zscore_stats["stacker_score"])
        ratt_z = z_scores(rows, "ratt_score", frozen_zscore_stats["ratt_score"])
    else:
        stacker_z = {}
        ratt_z = {}

    predictions: list[object] = []
    for row in rows:
        if blend_type == "probability_blend":
            probability = (
                stacker_weight * row.stacker_probability
                + ratt_weight * row.ratt_probability
            )
            score = logit(probability)
        elif blend_type == "rank_blend":
            score = stacker_weight * stacker_rank[row.tx_id] + ratt_weight * ratt_rank[row.tx_id]
            probability = score
        elif blend_type in {"zscore_blend", "frozen_zscore_blend"}:
            score = stacker_weight * stacker_z[row.tx_id] + ratt_weight * ratt_z[row.tx_id]
            probability = sigmoid(score)
        else:
            raise ValueError(f"Unexpected blend type: {blend_type}")

        predictions.append(
            ratt_module.MetricPrediction(
                tx_id=row.tx_id,
                timestamp=row.timestamp,
                date=row.date,
                label=row.label,
                score=float(score),
                probability=float(clamp_probability(probability)),
            )
        )
    return predictions


def top_point_one_precision(metrics: dict[str, object], split_name: str) -> float | None:
    split_metrics = metrics[split_name]
    assert isinstance(split_metrics, dict)
    top_slices = split_metrics["top_slices"]
    assert isinstance(top_slices, dict)
    return top_slices["top_0.1pct"]["precision"]


def f1_value(metrics: dict[str, object], split_name: str, threshold_key: str) -> float | None:
    split_metrics = metrics[split_name]
    assert isinstance(split_metrics, dict)
    classification_metrics = split_metrics["classification_metrics"]
    assert isinstance(classification_metrics, dict)
    threshold_metrics = classification_metrics[threshold_key]
    assert isinstance(threshold_metrics, dict)
    value = threshold_metrics["f1"]
    return None if value is None else float(value)


def flatten_result(blend_type: str, ratt_weight: float, metrics: dict[str, object]) -> dict[str, object]:
    validation = metrics["validation"]
    test = metrics["test"]
    threshold_selection = metrics.get("threshold_selection", {})
    selected_threshold = None
    if isinstance(threshold_selection, dict) and "validation_best_f1" in threshold_selection:
        selected_threshold = threshold_selection["validation_best_f1"]["threshold"]
    assert isinstance(validation, dict)
    assert isinstance(test, dict)
    return {
        "blend_type": blend_type,
        "ratt_weight": ratt_weight,
        "validation_ap": validation["average_precision"],
        "test_ap": test["average_precision"],
        "validation_top_0.1pct_precision": top_point_one_precision(metrics, "validation"),
        "test_top_0.1pct_precision": top_point_one_precision(metrics, "test"),
        "validation_f1_at_0.5": f1_value(metrics, "validation", "probability_threshold_0_5"),
        "test_f1_at_0.5": f1_value(metrics, "test", "probability_threshold_0_5"),
        "validation_f1_at_validation_best_threshold": f1_value(
            metrics, "validation", "validation_best_f1_threshold"
        ),
        "test_f1_at_validation_best_threshold": f1_value(
            metrics, "test", "validation_best_f1_threshold"
        ),
        "validation_best_f1_threshold": selected_threshold,
    }


def write_grid_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    fieldnames = [
        "blend_type",
        "ratt_weight",
        "validation_ap",
        "test_ap",
        "validation_top_0.1pct_precision",
        "test_top_0.1pct_precision",
        "validation_f1_at_0.5",
        "test_f1_at_0.5",
        "validation_f1_at_validation_best_threshold",
        "test_f1_at_validation_best_threshold",
        "validation_best_f1_threshold",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def select_best(rows: list[dict[str, object]], metric_name: str) -> dict[str, object]:
    return max(rows, key=lambda row: (float(row[metric_name]), -float(row["ratt_weight"])))


def write_report(summary: dict[str, object], output_path: Path) -> None:
    best_ap = summary["best_by_validation_ap"]
    best_top = summary["best_by_validation_top_0.1pct_precision"]
    best_f1 = summary["best_by_validation_best_f1"]
    baseline = summary["baseline_stacker_only"]

    lines = [
        "# RATT-GBDT Score Blend Probe v1",
        "",
        "This probe blends the final GBDT stacker score with the direct `RATT` scorer output.",
        "It is an exploratory ranking/calibration check, not a promoted model.",
        "",
        "## Baseline",
        "",
        f"- validation AP: `{baseline['validation_ap']:.6f}`",
        f"- test AP: `{baseline['test_ap']:.6f}`",
        f"- test top `0.1%` precision: `{baseline['test_top_0.1pct_precision']:.6f}`",
        "",
        "## Validation-Selected Winners",
        "",
        (
            "- best validation AP: "
            f"`{best_ap['blend_type']}` weight `{best_ap['ratt_weight']}` "
            f"with validation AP `{best_ap['validation_ap']:.6f}` and test AP `{best_ap['test_ap']:.6f}`"
        ),
        (
            "- best validation top `0.1%` precision: "
            f"`{best_top['blend_type']}` weight `{best_top['ratt_weight']}` "
            f"with validation top precision `{best_top['validation_top_0.1pct_precision']:.6f}` "
            f"and test top precision `{best_top['test_top_0.1pct_precision']:.6f}`"
        ),
        (
            "- best validation selected-threshold F1: "
            f"`{best_f1['blend_type']}` weight `{best_f1['ratt_weight']}` "
            f"with validation F1 `{best_f1['validation_f1_at_validation_best_threshold']:.6f}` "
            f"and test F1 `{best_f1['test_f1_at_validation_best_threshold']:.6f}`"
        ),
        "",
        "## Interpretation Placeholder",
        "",
        "Interpret this after comparing the validation-selected winners against the stacker-only baseline.",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_metrics_impl")
    validation_rows = load_joined_split(args.model_dir, "validation")
    test_rows = load_joined_split(args.model_dir, "test")
    frozen_zscore_stats = {
        "stacker_score": z_score_stats(validation_rows, "stacker_score"),
        "ratt_score": z_score_stats(validation_rows, "ratt_score"),
    }
    blend_types = args.blend_type or [
        "probability_blend",
        "rank_blend",
        "zscore_blend",
        "frozen_zscore_blend",
    ]

    grid_rows: list[dict[str, object]] = []
    metrics_by_key: dict[str, dict[str, object]] = {}
    for blend_type in blend_types:
        for ratt_weight in blend_weights(args.weight_step, args.min_weight, args.max_weight):
            split_predictions = {
                "validation": build_blended_predictions(
                    validation_rows,
                    ratt_module,
                    blend_type,
                    ratt_weight,
                    frozen_zscore_stats=frozen_zscore_stats,
                ),
                "test": build_blended_predictions(
                    test_rows,
                    ratt_module,
                    blend_type,
                    ratt_weight,
                    frozen_zscore_stats=frozen_zscore_stats,
                ),
            }
            metrics = ratt_module.compute_metrics(
                split_predictions=split_predictions,
                output_dir=output_dir,
                save_predictions=False,
                include_train=False,
            )
            key = f"{blend_type}__{ratt_weight:.10g}"
            metrics_by_key[key] = metrics
            grid_rows.append(flatten_result(blend_type, ratt_weight, metrics))

    baseline_candidates = [
        row
        for row in grid_rows
        if row["blend_type"] == "probability_blend" and float(row["ratt_weight"]) == 0.0
    ]
    if not baseline_candidates:
        baseline_metrics = ratt_module.compute_metrics(
            split_predictions={
                "validation": build_blended_predictions(validation_rows, ratt_module, "probability_blend", 0.0),
                "test": build_blended_predictions(test_rows, ratt_module, "probability_blend", 0.0),
            },
            output_dir=output_dir,
            save_predictions=False,
            include_train=False,
        )
        baseline_candidates = [flatten_result("probability_blend", 0.0, baseline_metrics)]

    summary = {
        "script": SCRIPT_NAME,
        "model_dir": str(args.model_dir),
        "weight_step": args.weight_step,
        "min_weight": args.min_weight,
        "max_weight": args.max_weight,
        "blend_types": blend_types,
        "frozen_zscore_stats": {
            key: {"mean": value[0], "stddev": value[1]}
            for key, value in frozen_zscore_stats.items()
        },
        "baseline_stacker_only": baseline_candidates[0],
        "best_by_validation_ap": select_best(grid_rows, "validation_ap"),
        "best_by_validation_top_0.1pct_precision": select_best(grid_rows, "validation_top_0.1pct_precision"),
        "best_by_validation_best_f1": select_best(grid_rows, "validation_f1_at_validation_best_threshold"),
    }

    write_grid_csv(grid_rows, output_dir / "blend_grid.csv")
    (output_dir / "blend_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_report(summary, output_dir / "blend_report.md")

    print("RATT-GBDT score blend probe completed.")
    print(f"Output dir: {output_dir}")
    print(
        "Best validation AP: "
        f"{summary['best_by_validation_ap']['blend_type']} "
        f"w={summary['best_by_validation_ap']['ratt_weight']} "
        f"test AP={summary['best_by_validation_ap']['test_ap']}"
    )


if __name__ == "__main__":
    main()
