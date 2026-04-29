from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType


"""
Diagnose the cold-start tradeoff introduced by a RATT-GBDT candidate.

The standard failure-mode diagnosis reports a cold-start AP delta, but the
bucket is small enough that rank-level detail matters. This script focuses on
that bucket and compares the current candidate, its comparison model, and the
direct RATT scorer.
"""


DEFAULT_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated")
DEFAULT_COMPARISON_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10")
DEFAULT_BENCHMARK_DIR = Path("data/8_graph_export/pair_conditioned_benchmark_v1_official_full")
DEFAULT_RETRIEVAL_INDEX_DIR = Path("data/8_graph_export/ratt_retrieval_index_v1_official_full")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated_cold_start_diagnosis")

RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
SCRIPT_NAME = "scripts/29_diagnose_ratt_gbdt_cold_start_tradeoff_v1.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose cold-start ranking tradeoffs for a RATT-GBDT candidate.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--comparison-model-dir", type=Path, default=DEFAULT_COMPARISON_MODEL_DIR)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--retrieval-index-dir", type=Path, default=DEFAULT_RETRIEVAL_INDEX_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--top-k", type=int, default=50)
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file is missing: {path}")


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_module(path: Path, module_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def parse_prediction_csv(path: Path) -> dict[str, dict[str, object]]:
    require_file(path)
    rows_by_tx_id: dict[str, dict[str, object]] = {}
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            timestamp = row["timestamp"]
            rows_by_tx_id[str(row["tx_id"])] = {
                "tx_id": str(row["tx_id"]),
                "timestamp": timestamp,
                "date": str(row.get("date") or timestamp[:10]),
                "label": int(row["label"]),
                "score": float(row["score"]),
                "probability": float(row["probability"]),
            }
    return rows_by_tx_id


def pair_history_bucket(prior_count: float) -> str:
    if prior_count < 0.5:
        return "0"
    if prior_count < 1.5:
        return "1"
    if prior_count <= 5.5:
        return "2_5"
    if prior_count <= 20.5:
        return "6_20"
    return "gt_20"


def cold_start_type(source_has_prior: float, target_has_prior: float) -> str:
    source_new = source_has_prior < 0.5
    target_new = target_has_prior < 0.5
    if source_new and target_new:
        return "both_new"
    if source_new:
        return "source_new"
    if target_new:
        return "target_new"
    return "not_cold_start"


def metric_predictions_for_rows(
    rows: list[dict[str, object]],
    ratt_module: ModuleType,
    score_field: str,
    probability_field: str,
) -> list[object]:
    return [
        ratt_module.MetricPrediction(
            tx_id=str(row["tx_id"]),
            timestamp=str(row["timestamp"]),
            date=str(row["date"]),
            label=int(row["label"]),
            score=float(row[score_field]),
            probability=float(row[probability_field]),
        )
        for row in rows
    ]


def metrics_for_rows(
    rows: list[dict[str, object]],
    ratt_module: ModuleType,
    score_field: str,
    probability_field: str,
) -> dict[str, object]:
    return ratt_module.metrics_from_predictions(
        metric_predictions_for_rows(rows, ratt_module, score_field, probability_field)
    )


def get_top_metric(metrics: dict[str, object], key: str, metric: str) -> float | int | None:
    top_slices = metrics.get("top_slices", {})
    if not isinstance(top_slices, dict):
        return None
    value = top_slices.get(key, {})
    if not isinstance(value, dict):
        return None
    return value.get(metric)


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(header)
        writer.writerows(rows)


def rank_map(rows: list[dict[str, object]], score_field: str) -> dict[str, int]:
    ranked = sorted(rows, key=lambda row: (-float(row[score_field]), str(row["tx_id"])))
    return {str(row["tx_id"]): rank for rank, row in enumerate(ranked, start=1)}


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[midpoint]
    return (ordered[midpoint - 1] + ordered[midpoint]) / 2.0


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    require_file(args.model_dir / "model.json")
    require_file(args.model_dir / "final_validation_predictions.csv")
    require_file(args.model_dir / "final_test_predictions.csv")
    require_file(args.model_dir / "validation_ratt_predictions.csv")
    require_file(args.model_dir / "test_ratt_predictions.csv")
    require_file(args.comparison_model_dir / "final_validation_predictions.csv")
    require_file(args.comparison_model_dir / "final_test_predictions.csv")
    require_file(args.benchmark_dir / "shared_sample_manifest.csv")
    require_file(args.retrieval_index_dir / "episodes.csv")
    require_file(RATT_SCRIPT_PATH)

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_cold_start_impl")
    model_json = load_json(args.model_dir / "model.json")
    no_transaction_categories = bool(model_json.get("no_transaction_categories", False))

    tx_numeric_fields = ratt_module.TRANSACTION_NUMERIC_FEATURES
    tx_categorical_fields = () if no_transaction_categories else ratt_module.TRANSACTION_CATEGORICAL_FEATURES
    _rows_by_split, manifest_by_tx_id = ratt_module.load_manifest(args.benchmark_dir)
    local_dynamic_rows = ratt_module.load_local_dynamic_rows(args.benchmark_dir, manifest_by_tx_id)
    base_queries, _pair_keys, _source_keys, _analog_buckets = ratt_module.build_base_query_rows(
        args.retrieval_index_dir,
        manifest_by_tx_id,
        local_dynamic_rows,
        tx_numeric_fields,
        tx_categorical_fields,
    )

    current_rows = {}
    current_rows.update(parse_prediction_csv(args.model_dir / "final_validation_predictions.csv"))
    current_rows.update(parse_prediction_csv(args.model_dir / "final_test_predictions.csv"))
    comparison_rows = {}
    comparison_rows.update(parse_prediction_csv(args.comparison_model_dir / "final_validation_predictions.csv"))
    comparison_rows.update(parse_prediction_csv(args.comparison_model_dir / "final_test_predictions.csv"))
    direct_rows = {}
    direct_rows.update(parse_prediction_csv(args.model_dir / "validation_ratt_predictions.csv"))
    direct_rows.update(parse_prediction_csv(args.model_dir / "test_ratt_predictions.csv"))

    required_tx_ids = sorted(set(current_rows) & set(comparison_rows) & set(direct_rows) & set(base_queries))
    if not required_tx_ids:
        raise ValueError("No overlapping tx_ids found across predictions and benchmark context.")

    source_total_idx = ratt_module.LOCAL_DYNAMIC_FEATURE_FIELDS.index("prior_total_tx_count")
    source_has_prior_idx = ratt_module.LOCAL_DYNAMIC_FEATURE_FIELDS.index("has_prior_activity")
    target_total_idx = ratt_module.LOCAL_DYNAMIC_FEATURE_FIELDS.index("prior_total_tx_count")
    target_has_prior_idx = ratt_module.LOCAL_DYNAMIC_FEATURE_FIELDS.index("has_prior_activity")
    has_prior_pair_idx = ratt_module.PAIR_FEATURE_FIELDS.index("has_prior_pair")
    pair_prior_tx_count_idx = ratt_module.PAIR_FEATURE_FIELDS.index("pair__prior_tx_count")

    enriched_rows: list[dict[str, object]] = []
    for tx_id in required_tx_ids:
        manifest = manifest_by_tx_id[tx_id]
        if manifest.split_name not in {"validation", "test"}:
            continue
        base_query = base_queries[tx_id]
        current = current_rows[tx_id]
        comparison = comparison_rows[tx_id]
        direct = direct_rows[tx_id]
        source_has_prior = float(base_query.source_dynamic_values[source_has_prior_idx])
        target_has_prior = float(base_query.target_dynamic_values[target_has_prior_idx])
        source_prior_total = float(base_query.source_dynamic_values[source_total_idx])
        target_prior_total = float(base_query.target_dynamic_values[target_total_idx])
        pair_prior_tx_count = float(base_query.pair_numeric_values[pair_prior_tx_count_idx])
        row = {
            "tx_id": tx_id,
            "timestamp": current["timestamp"],
            "date": current["date"],
            "split_name": manifest.split_name,
            "label": int(current["label"]),
            "cold_start_type": cold_start_type(source_has_prior, target_has_prior),
            "cold_start_flag": 1 if source_has_prior < 0.5 or target_has_prior < 0.5 else 0,
            "source_has_prior": source_has_prior,
            "target_has_prior": target_has_prior,
            "source_prior_total_tx_count": source_prior_total,
            "target_prior_total_tx_count": target_prior_total,
            "has_prior_pair": float(base_query.pair_numeric_values[has_prior_pair_idx]),
            "pair_prior_tx_count": pair_prior_tx_count,
            "pair_history_bucket": pair_history_bucket(pair_prior_tx_count),
            "current_score": float(current["score"]),
            "current_probability": float(current["probability"]),
            "comparison_score": float(comparison["score"]),
            "comparison_probability": float(comparison["probability"]),
            "direct_ratt_score": float(direct["score"]),
            "direct_ratt_probability": float(direct["probability"]),
        }
        enriched_rows.append(row)

    test_rows = [row for row in enriched_rows if row["split_name"] == "test"]
    cold_rows = [row for row in test_rows if int(row["cold_start_flag"]) == 1]
    if not cold_rows:
        raise ValueError("No test cold-start rows found.")

    model_specs = [
        ("current_blend", "current_score", "current_probability"),
        ("comparison_stacker", "comparison_score", "comparison_probability"),
        ("direct_ratt", "direct_ratt_score", "direct_ratt_probability"),
    ]
    scopes = [
        ("all_test", test_rows),
        ("cold_start_all", cold_rows),
        ("cold_start_source_new", [row for row in cold_rows if row["cold_start_type"] == "source_new"]),
        ("cold_start_target_new", [row for row in cold_rows if row["cold_start_type"] == "target_new"]),
        ("cold_start_both_new", [row for row in cold_rows if row["cold_start_type"] == "both_new"]),
        ("cold_start_2022_09_09", [row for row in cold_rows if row["date"] == "2022-09-09"]),
        ("cold_start_2022_09_10", [row for row in cold_rows if row["date"] == "2022-09-10"]),
    ]

    slice_rows: list[list[object]] = []
    metrics_by_scope_model: dict[str, dict[str, object]] = {}
    for scope_name, scoped_rows in scopes:
        if not scoped_rows:
            continue
        for model_name, score_field, probability_field in model_specs:
            metrics = metrics_for_rows(scoped_rows, ratt_module, score_field, probability_field)
            metrics_by_scope_model[f"{scope_name}::{model_name}"] = metrics
            slice_rows.append(
                [
                    scope_name,
                    model_name,
                    metrics["row_count"],
                    metrics["positive_count"],
                    metrics["positive_rate"],
                    metrics["average_precision"],
                    metrics["roc_auc"],
                    get_top_metric(metrics, "top_0.1pct", "precision"),
                    get_top_metric(metrics, "top_0.1pct", "recall"),
                    get_top_metric(metrics, "top_0.5pct", "precision"),
                    get_top_metric(metrics, "top_0.5pct", "recall"),
                    get_top_metric(metrics, "top_1.0pct", "precision"),
                    get_top_metric(metrics, "top_1.0pct", "recall"),
                    metrics["classification_metrics"]["probability_threshold_0_5"]["f1"],
                ]
            )

    cold_rank_maps = {
        "current_blend": rank_map(cold_rows, "current_score"),
        "comparison_stacker": rank_map(cold_rows, "comparison_score"),
        "direct_ratt": rank_map(cold_rows, "direct_ratt_score"),
    }
    positive_rows = [row for row in cold_rows if int(row["label"]) == 1]
    positive_rank_rows: list[list[object]] = []
    for row in sorted(positive_rows, key=lambda item: cold_rank_maps["current_blend"][str(item["tx_id"])]):
        tx_id = str(row["tx_id"])
        current_rank = cold_rank_maps["current_blend"][tx_id]
        comparison_rank = cold_rank_maps["comparison_stacker"][tx_id]
        positive_rank_rows.append(
            [
                tx_id,
                row["date"],
                row["cold_start_type"],
                row["source_prior_total_tx_count"],
                row["target_prior_total_tx_count"],
                row["has_prior_pair"],
                row["pair_history_bucket"],
                current_rank,
                comparison_rank,
                cold_rank_maps["direct_ratt"][tx_id],
                comparison_rank - current_rank,
                row["current_score"],
                row["comparison_score"],
                row["direct_ratt_score"],
                row["current_probability"],
                row["comparison_probability"],
                row["direct_ratt_probability"],
            ]
        )

    top_rows: list[list[object]] = []
    for model_name, score_field, probability_field in model_specs:
        ranked = sorted(cold_rows, key=lambda row: (-float(row[score_field]), str(row["tx_id"])))
        for rank, row in enumerate(ranked[: args.top_k], start=1):
            top_rows.append(
                [
                    model_name,
                    rank,
                    row["tx_id"],
                    row["date"],
                    row["label"],
                    row["cold_start_type"],
                    row["source_prior_total_tx_count"],
                    row["target_prior_total_tx_count"],
                    row["has_prior_pair"],
                    row["pair_history_bucket"],
                    row[score_field],
                    row[probability_field],
                    row["current_score"],
                    row["comparison_score"],
                    row["direct_ratt_score"],
                ]
            )

    write_csv(
        output_dir / "cold_start_slice_metrics.csv",
        [
            "scope",
            "model",
            "row_count",
            "positive_count",
            "positive_rate",
            "average_precision",
            "roc_auc",
            "top_0.1pct_precision",
            "top_0.1pct_recall",
            "top_0.5pct_precision",
            "top_0.5pct_recall",
            "top_1.0pct_precision",
            "top_1.0pct_recall",
            "f1_at_0.5",
        ],
        slice_rows,
    )
    write_csv(
        output_dir / "cold_start_positive_rank_comparison.csv",
        [
            "tx_id",
            "date",
            "cold_start_type",
            "source_prior_total_tx_count",
            "target_prior_total_tx_count",
            "has_prior_pair",
            "pair_history_bucket",
            "current_rank",
            "comparison_rank",
            "direct_ratt_rank",
            "comparison_minus_current_rank",
            "current_score",
            "comparison_score",
            "direct_ratt_score",
            "current_probability",
            "comparison_probability",
            "direct_ratt_probability",
        ],
        positive_rank_rows,
    )
    write_csv(
        output_dir / "cold_start_top_ranked_rows.csv",
        [
            "model",
            "rank",
            "tx_id",
            "date",
            "label",
            "cold_start_type",
            "source_prior_total_tx_count",
            "target_prior_total_tx_count",
            "has_prior_pair",
            "pair_history_bucket",
            "model_score",
            "model_probability",
            "current_score",
            "comparison_score",
            "direct_ratt_score",
        ],
        top_rows,
    )

    current_cold_metrics = metrics_by_scope_model["cold_start_all::current_blend"]
    comparison_cold_metrics = metrics_by_scope_model["cold_start_all::comparison_stacker"]
    current_positive_ranks = [cold_rank_maps["current_blend"][str(row["tx_id"])] for row in positive_rows]
    comparison_positive_ranks = [cold_rank_maps["comparison_stacker"][str(row["tx_id"])] for row in positive_rows]
    current_better_count = sum(
        1
        for row in positive_rows
        if cold_rank_maps["current_blend"][str(row["tx_id"])]
        < cold_rank_maps["comparison_stacker"][str(row["tx_id"])]
    )
    comparison_better_count = sum(
        1
        for row in positive_rows
        if cold_rank_maps["comparison_stacker"][str(row["tx_id"])]
        < cold_rank_maps["current_blend"][str(row["tx_id"])]
    )

    summary = {
        "script": SCRIPT_NAME,
        "model_dir": str(args.model_dir),
        "comparison_model_dir": str(args.comparison_model_dir),
        "cold_start_definition": "source_has_prior_activity == 0 OR target_has_prior_activity == 0",
        "cold_start_row_count": len(cold_rows),
        "cold_start_positive_count": len(positive_rows),
        "current_cold_start_average_precision": current_cold_metrics["average_precision"],
        "comparison_cold_start_average_precision": comparison_cold_metrics["average_precision"],
        "delta_cold_start_average_precision": (
            None
            if current_cold_metrics["average_precision"] is None
            or comparison_cold_metrics["average_precision"] is None
            else current_cold_metrics["average_precision"] - comparison_cold_metrics["average_precision"]
        ),
        "current_cold_start_top_0.1pct_precision": get_top_metric(current_cold_metrics, "top_0.1pct", "precision"),
        "comparison_cold_start_top_0.1pct_precision": get_top_metric(
            comparison_cold_metrics,
            "top_0.1pct",
            "precision",
        ),
        "current_positive_rank_median": median([float(value) for value in current_positive_ranks]),
        "comparison_positive_rank_median": median([float(value) for value in comparison_positive_ranks]),
        "current_positive_rank_mean": mean([float(value) for value in current_positive_ranks]),
        "comparison_positive_rank_mean": mean([float(value) for value in comparison_positive_ranks]),
        "positive_rows_ranked_better_by_current": current_better_count,
        "positive_rows_ranked_better_by_comparison": comparison_better_count,
        "positive_rows_tied": len(positive_rows) - current_better_count - comparison_better_count,
    }
    (output_dir / "cold_start_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    report_lines = [
        "# RATT-GBDT Cold-Start Tradeoff Diagnosis v1",
        "",
        f"- model dir: `{args.model_dir}`",
        f"- comparison model dir: `{args.comparison_model_dir}`",
        f"- cold-start definition: `{summary['cold_start_definition']}`",
        f"- cold-start test rows: `{summary['cold_start_row_count']}`",
        f"- cold-start positives: `{summary['cold_start_positive_count']}`",
        "",
        "## Headline",
        "",
        f"- current cold-start AP: `{summary['current_cold_start_average_precision']}`",
        f"- comparison cold-start AP: `{summary['comparison_cold_start_average_precision']}`",
        f"- delta AP: `{summary['delta_cold_start_average_precision']}`",
        f"- current top `0.1%` precision: `{summary['current_cold_start_top_0.1pct_precision']}`",
        f"- comparison top `0.1%` precision: `{summary['comparison_cold_start_top_0.1pct_precision']}`",
        "",
        "## Positive Rank Movement",
        "",
        f"- positives ranked better by current: `{summary['positive_rows_ranked_better_by_current']}`",
        f"- positives ranked better by comparison: `{summary['positive_rows_ranked_better_by_comparison']}`",
        f"- tied positive ranks: `{summary['positive_rows_tied']}`",
        f"- current median positive rank: `{summary['current_positive_rank_median']}`",
        f"- comparison median positive rank: `{summary['comparison_positive_rank_median']}`",
        "",
        "## Artifacts",
        "",
        "- `cold_start_slice_metrics.csv`",
        "- `cold_start_positive_rank_comparison.csv`",
        "- `cold_start_top_ranked_rows.csv`",
        "- `cold_start_summary.json`",
    ]
    (output_dir / "cold_start_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("RATT-GBDT cold-start diagnosis completed.")
    print(f"Output dir: {output_dir}")
    print(f"Cold-start AP delta: {summary['delta_cold_start_average_precision']}")


if __name__ == "__main__":
    main()
