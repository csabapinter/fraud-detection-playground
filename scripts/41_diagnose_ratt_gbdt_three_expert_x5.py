from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType


DEFAULT_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_exp_x5_three_expert_probe_iter2_calibrated/scores_with_gaps")
RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
X1_SCRIPT_PATH = Path("scripts/30_probe_ratt_gbdt_context_combiner_x1.py")
SCRIPT_NAME = "scripts/41_diagnose_ratt_gbdt_three_expert_x5.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose the leading X5 three-expert branch against the current X3 frontier "
            "and the X1/X2 expert references."
        )
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--x1-model-dir", type=Path, default=None)
    parser.add_argument("--x2-model-dir", type=Path, default=None)
    parser.add_argument("--x3-model-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=200)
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


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_prediction_csv(path: Path) -> dict[str, dict[str, object]]:
    require_file(path)
    rows_by_tx_id: dict[str, dict[str, object]] = {}
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            timestamp = str(row["timestamp"])
            rows_by_tx_id[str(row["tx_id"])] = {
                "tx_id": str(row["tx_id"]),
                "timestamp": timestamp,
                "date": timestamp[:10],
                "label": int(row["label"]),
                "score": float(row["score"]),
                "probability": float(row["probability"]),
            }
    return rows_by_tx_id


def metric_predictions_for_rows(ratt_module: ModuleType, rows: list[dict[str, object]], prefix: str) -> list[object]:
    return [
        ratt_module.MetricPrediction(
            tx_id=str(row["tx_id"]),
            timestamp=str(row["timestamp"]),
            date=str(row["date"]),
            label=int(row["label"]),
            score=float(row[f"{prefix}_score"]),
            probability=float(row[f"{prefix}_probability"]),
        )
        for row in rows
    ]


def metrics_for_rows(ratt_module: ModuleType, rows: list[dict[str, object]], prefix: str) -> dict[str, object]:
    return ratt_module.metrics_from_predictions(metric_predictions_for_rows(ratt_module, rows, prefix))


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(header)
        writer.writerows(rows)


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[midpoint])
    return float((ordered[midpoint - 1] + ordered[midpoint]) / 2.0)


def pair_history_bucket(log_prior_tx_count: float, has_prior_pair: float) -> str:
    if has_prior_pair < 0.5:
        return "0"
    approx_count = max(1, int(round(math.expm1(float(log_prior_tx_count)))))
    if approx_count == 1:
        return "1"
    if 2 <= approx_count <= 5:
        return "2_5"
    if 6 <= approx_count <= 20:
        return "6_20"
    return "gt_20"


def top_rows_by_key(rows: list[dict[str, object]], key: str, top_k: int, reverse: bool) -> list[dict[str, object]]:
    return sorted(rows, key=lambda row: (float(row[key]), str(row["tx_id"])), reverse=reverse)[:top_k]


def row_export_values(row: dict[str, object]) -> list[object]:
    return [
        row["tx_id"],
        row["timestamp"],
        row["label"],
        row["x5_score"],
        row["x3_score"],
        row["x5_minus_x3_score"],
        row["x1_score"],
        row["x2_score"],
        row["has_prior_pair"],
        row["cold_start_flag"],
        row["pair_history_bucket"],
        row["pair_log_prior_tx_count"],
        row["pair_log_active_day_count"],
    ]


def main() -> None:
    args = parse_args()
    model_dir = args.model_dir
    run_summary_path = model_dir / "run_summary.json"
    final_validation_path = model_dir / "final_validation_predictions.csv"
    final_test_path = model_dir / "final_test_predictions.csv"
    require_file(run_summary_path)
    require_file(final_validation_path)
    require_file(final_test_path)
    require_file(RATT_SCRIPT_PATH)
    require_file(X1_SCRIPT_PATH)

    run_summary = load_json(run_summary_path)
    x1_model_dir = args.x1_model_dir or Path(str(run_summary["x1_model_dir"]))
    x2_model_dir = args.x2_model_dir or Path(str(run_summary["x2_model_dir"]))
    x3_model_dir = args.x3_model_dir or Path(str(run_summary["x3_model_dir"]))
    output_dir = args.output_dir or (model_dir.parent / f"{model_dir.name}_diagnosis")
    output_dir.mkdir(parents=True, exist_ok=True)

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_x5_diag")
    x1_module = load_module(X1_SCRIPT_PATH, "x1_context_combiner_x5_diag")

    context_cache_path = Path(str(run_summary["context_cache_path"]))
    require_file(context_cache_path)
    require_file(x1_model_dir / "final_validation_predictions.csv")
    require_file(x1_model_dir / "final_test_predictions.csv")
    require_file(x2_model_dir / "final_validation_predictions.csv")
    require_file(x2_model_dir / "final_test_predictions.csv")
    require_file(x3_model_dir / "final_validation_predictions.csv")
    require_file(x3_model_dir / "final_test_predictions.csv")

    rows_by_split = x1_module.load_context_cache(context_cache_path)
    validation_rows = rows_by_split["validation"]
    test_rows = rows_by_split["test"]

    x5_validation_predictions = parse_prediction_csv(final_validation_path)
    x5_test_predictions = parse_prediction_csv(final_test_path)
    x1_validation_predictions = parse_prediction_csv(x1_model_dir / "final_validation_predictions.csv")
    x1_test_predictions = parse_prediction_csv(x1_model_dir / "final_test_predictions.csv")
    x2_validation_predictions = parse_prediction_csv(x2_model_dir / "final_validation_predictions.csv")
    x2_test_predictions = parse_prediction_csv(x2_model_dir / "final_test_predictions.csv")
    x3_validation_predictions = parse_prediction_csv(x3_model_dir / "final_validation_predictions.csv")
    x3_test_predictions = parse_prediction_csv(x3_model_dir / "final_test_predictions.csv")

    def build_enriched_rows(
        split_rows: list[object],
        x5_predictions: dict[str, dict[str, object]],
        x1_predictions: dict[str, dict[str, object]],
        x2_predictions: dict[str, dict[str, object]],
        x3_predictions: dict[str, dict[str, object]],
    ) -> list[dict[str, object]]:
        enriched: list[dict[str, object]] = []
        for row in split_rows:
            tx_id = row.tx_id
            x5_pred = x5_predictions[tx_id]
            x1_pred = x1_predictions[tx_id]
            x2_pred = x2_predictions[tx_id]
            x3_pred = x3_predictions[tx_id]
            feature_values = row.feature_values
            has_prior_pair = float(feature_values["has_prior_pair"])
            pair_log_prior = float(feature_values["pair_log_prior_tx_count"])
            pair_log_days = float(feature_values["pair_log_active_day_count"])
            cold_start_flag = float(feature_values["cold_start_flag"])
            enriched.append(
                {
                    "tx_id": tx_id,
                    "timestamp": x5_pred["timestamp"],
                    "date": x5_pred["date"],
                    "label": int(x5_pred["label"]),
                    "x5_score": float(x5_pred["score"]),
                    "x5_probability": float(x5_pred["probability"]),
                    "x1_score": float(x1_pred["score"]),
                    "x1_probability": float(x1_pred["probability"]),
                    "x2_score": float(x2_pred["score"]),
                    "x2_probability": float(x2_pred["probability"]),
                    "x3_score": float(x3_pred["score"]),
                    "x3_probability": float(x3_pred["probability"]),
                    "x5_minus_x3_score": float(x5_pred["score"]) - float(x3_pred["score"]),
                    "x5_minus_x2_score": float(x5_pred["score"]) - float(x2_pred["score"]),
                    "x5_minus_x1_score": float(x5_pred["score"]) - float(x1_pred["score"]),
                    "has_prior_pair": has_prior_pair,
                    "cold_start_flag": cold_start_flag,
                    "pair_log_prior_tx_count": pair_log_prior,
                    "pair_log_active_day_count": pair_log_days,
                    "pair_history_bucket": pair_history_bucket(pair_log_prior, has_prior_pair),
                }
            )
        return enriched

    _validation_enriched = build_enriched_rows(
        validation_rows,
        x5_validation_predictions,
        x1_validation_predictions,
        x2_validation_predictions,
        x3_validation_predictions,
    )
    test_enriched = build_enriched_rows(
        test_rows,
        x5_test_predictions,
        x1_test_predictions,
        x2_test_predictions,
        x3_test_predictions,
    )

    slice_specs = [
        ("all_test", lambda row: True),
        ("pair_active", lambda row: float(row["has_prior_pair"]) >= 0.5),
        ("cold_start", lambda row: float(row["cold_start_flag"]) >= 0.5),
        ("hardest_day_2022_09_09", lambda row: str(row["date"]) == "2022-09-09"),
        ("pair_active_positive", lambda row: float(row["has_prior_pair"]) >= 0.5 and int(row["label"]) == 1),
        ("pair_active_negative", lambda row: float(row["has_prior_pair"]) >= 0.5 and int(row["label"]) == 0),
        ("cold_start_positive", lambda row: float(row["cold_start_flag"]) >= 0.5 and int(row["label"]) == 1),
        ("cold_start_negative", lambda row: float(row["cold_start_flag"]) >= 0.5 and int(row["label"]) == 0),
    ]

    slice_rows: list[list[object]] = []
    slice_summary: dict[str, object] = {}
    for slice_name, selector in slice_specs:
        rows = [row for row in test_enriched if selector(row)]
        if not rows:
            continue
        x1_metrics = metrics_for_rows(ratt_module, rows, "x1")
        x2_metrics = metrics_for_rows(ratt_module, rows, "x2")
        x3_metrics = metrics_for_rows(ratt_module, rows, "x3")
        x5_metrics = metrics_for_rows(ratt_module, rows, "x5")
        summary = {
            "row_count": len(rows),
            "positive_count": sum(int(row["label"]) for row in rows),
            "x1_average_precision": x1_metrics["average_precision"],
            "x2_average_precision": x2_metrics["average_precision"],
            "x3_average_precision": x3_metrics["average_precision"],
            "x5_average_precision": x5_metrics["average_precision"],
            "x5_minus_x3_mean": mean([float(row["x5_minus_x3_score"]) for row in rows]),
            "x5_minus_x3_median": median([float(row["x5_minus_x3_score"]) for row in rows]),
        }
        slice_summary[slice_name] = summary
        slice_rows.append(
            [
                slice_name,
                summary["row_count"],
                summary["positive_count"],
                summary["x1_average_precision"],
                summary["x2_average_precision"],
                summary["x3_average_precision"],
                summary["x5_average_precision"],
                summary["x5_minus_x3_mean"],
                summary["x5_minus_x3_median"],
            ]
        )

    write_csv(
        output_dir / "test_slice_model_metrics.csv",
        [
            "slice_name",
            "row_count",
            "positive_count",
            "x1_average_precision",
            "x2_average_precision",
            "x3_average_precision",
            "x5_average_precision",
            "x5_minus_x3_mean",
            "x5_minus_x3_median",
        ],
        slice_rows,
    )

    pair_bucket_rows: list[list[object]] = []
    for bucket_name in ("0", "1", "2_5", "6_20", "gt_20"):
        rows = [row for row in test_enriched if row["pair_history_bucket"] == bucket_name]
        if not rows:
            continue
        pair_bucket_rows.append(
            [
                bucket_name,
                len(rows),
                sum(int(row["label"]) for row in rows),
                mean([float(row["x5_minus_x3_score"]) for row in rows]),
                median([float(row["x5_minus_x3_score"]) for row in rows]),
                mean([float(row["x5_minus_x2_score"]) for row in rows]),
                mean([float(row["x5_minus_x1_score"]) for row in rows]),
            ]
        )
    write_csv(
        output_dir / "test_pair_history_bucket_score_deltas.csv",
        [
            "pair_history_bucket",
            "row_count",
            "positive_count",
            "x5_minus_x3_mean",
            "x5_minus_x3_median",
            "x5_minus_x2_mean",
            "x5_minus_x1_mean",
        ],
        pair_bucket_rows,
    )

    export_header = [
        "tx_id",
        "timestamp",
        "label",
        "x5_score",
        "x3_score",
        "x5_minus_x3_score",
        "x1_score",
        "x2_score",
        "has_prior_pair",
        "cold_start_flag",
        "pair_history_bucket",
        "pair_log_prior_tx_count",
        "pair_log_active_day_count",
    ]
    write_csv(
        output_dir / "test_largest_positive_x5_minus_x3_rows.csv",
        export_header,
        [row_export_values(row) for row in top_rows_by_key(test_enriched, "x5_minus_x3_score", args.top_k, True)],
    )
    write_csv(
        output_dir / "test_largest_negative_x5_minus_x3_rows.csv",
        export_header,
        [row_export_values(row) for row in top_rows_by_key(test_enriched, "x5_minus_x3_score", args.top_k, False)],
    )

    summary = {
        "script": SCRIPT_NAME,
        "model_dir": str(model_dir),
        "x1_model_dir": str(x1_model_dir),
        "x2_model_dir": str(x2_model_dir),
        "x3_model_dir": str(x3_model_dir),
        "variant_name": str(run_summary["variant_name"]),
        "test_slice_summary": slice_summary,
    }
    (output_dir / "x5_diagnosis_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    report_lines = [
        "# X5 Three-Expert Diagnosis",
        "",
        "Focused questions:",
        "",
        "- where does the leading X5 branch improve over the current X3 frontier?",
        "- what does it give back relative to the current X3 frontier?",
        "- is the new gain broad or slice-specific?",
        "",
        f"- diagnosed model: `{model_dir}`",
        "",
        "Key slice comparison:",
        "",
        f"- all-test AP: X3 `{slice_summary['all_test']['x3_average_precision']}` vs X5 `{slice_summary['all_test']['x5_average_precision']}`",
        f"- pair-active AP: X3 `{slice_summary['pair_active']['x3_average_precision']}` vs X5 `{slice_summary['pair_active']['x5_average_precision']}`",
        f"- cold-start AP: X3 `{slice_summary['cold_start']['x3_average_precision']}` vs X5 `{slice_summary['cold_start']['x5_average_precision']}`",
        f"- hardest-day AP: X3 `{slice_summary['hardest_day_2022_09_09']['x3_average_precision']}` vs X5 `{slice_summary['hardest_day_2022_09_09']['x5_average_precision']}`",
        "",
        "Artifacts:",
        "",
        "- `test_slice_model_metrics.csv`",
        "- `test_pair_history_bucket_score_deltas.csv`",
        "- `test_largest_positive_x5_minus_x3_rows.csv`",
        "- `test_largest_negative_x5_minus_x3_rows.csv`",
        "- `x5_diagnosis_summary.json`",
    ]
    (output_dir / "x5_diagnosis_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("X5 three-expert diagnosis completed.")
    print(
        "All-test APs: "
        f"X3={slice_summary['all_test']['x3_average_precision']} "
        f"X5={slice_summary['all_test']['x5_average_precision']}"
    )
    print(
        "Pair-active APs: "
        f"X3={slice_summary['pair_active']['x3_average_precision']} "
        f"X5={slice_summary['pair_active']['x5_average_precision']}"
    )


if __name__ == "__main__":
    main()
