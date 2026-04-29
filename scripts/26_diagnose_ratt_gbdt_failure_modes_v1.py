from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import ModuleType


"""
Diagnose failure modes for a completed RATT-GBDT run.

The diagnosis joins model predictions back to the benchmark transaction context
so hardest-day behavior, alert concentration, and key failure buckets remain
auditable instead of living only in aggregate metrics.
"""


DEFAULT_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_v1_sampled_debug")
DEFAULT_BENCHMARK_DIR = Path("data/8_graph_export/pair_conditioned_benchmark_v1_debug")
DEFAULT_RETRIEVAL_INDEX_DIR = Path("data/8_graph_export/ratt_retrieval_index_v1_sampled_debug")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/ratt_gbdt_v1_sampled_debug_diagnosis")
DEFAULT_BASELINE_METRICS = Path("data/7_modeling/pair_conditioned_mlp_v1/metrics.json")

RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
SCRIPT_NAME = "scripts/26_diagnose_ratt_gbdt_failure_modes_v1.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose hardest-day behavior and failure buckets for a completed RATT-GBDT run."
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--retrieval-index-dir", type=Path, default=DEFAULT_RETRIEVAL_INDEX_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--benchmark-scope",
        choices=("sampled_debug", "official_full"),
        default="sampled_debug",
        help="Benchmark scope label recorded in the diagnosis artifacts.",
    )
    parser.add_argument(
        "--baseline-metrics",
        type=Path,
        default=DEFAULT_BASELINE_METRICS,
        help="Optional aggregate metrics JSON for the strongest comparison baseline for this scope.",
    )
    parser.add_argument(
        "--baseline-label",
        type=str,
        default="strongest available local control",
        help="Human-readable label for the comparison baseline used in the report.",
    )
    parser.add_argument(
        "--comparison-model-dir",
        type=Path,
        default=None,
        help="Optional completed RATT-GBDT model directory to compare slice metrics against.",
    )
    parser.add_argument(
        "--comparison-label",
        type=str,
        default="older frozen official-full reference",
        help="Human-readable label for the optional comparison model.",
    )
    parser.add_argument(
        "--high-volume-quantile",
        type=float,
        default=0.95,
        help="Quantile threshold used to define high-volume targets on the test split.",
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file is missing: {path}")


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


def parse_prediction_csv(path: Path, family: str) -> dict[str, dict[str, object]]:
    require_file(path)
    rows_by_tx_id: dict[str, dict[str, object]] = {}
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            timestamp = row["timestamp"]
            date = row.get("date", "") or timestamp[:10]
            rows_by_tx_id[row["tx_id"]] = {
                "tx_id": row["tx_id"],
                "timestamp": timestamp,
                "date": date,
                "label": int(row["label"]),
                "score": float(row["score"]),
                "probability": float(row["probability"]),
                "gate": None if "gate" not in row else float(row["gate"]),
                "family": family,
            }
    return rows_by_tx_id


def quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if q <= 0.0:
        return min(values)
    if q >= 1.0:
        return max(values)
    ordered = sorted(values)
    index = int(math.floor((len(ordered) - 1) * q))
    return float(ordered[index])


def model_metrics_for_rows(ratt_module: ModuleType, rows: list[dict[str, object]], score_field: str) -> dict[str, object]:
    predictions = [
        ratt_module.MetricPrediction(
            tx_id=str(row["tx_id"]),
            timestamp=str(row["timestamp"]),
            date=str(row["date"]),
            label=int(row["label"]),
            score=float(row[score_field]),
            probability=float(row[f"{score_field}_probability"]),
        )
        for row in rows
    ]
    return ratt_module.metrics_from_predictions(predictions)


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(header)
        writer.writerows(rows)


def mean_value(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def pair_history_bucket(prior_tx_count: float) -> str:
    count = int(round(float(prior_tx_count)))
    if count <= 0:
        return "0"
    if count == 1:
        return "1"
    if 2 <= count <= 5:
        return "2_5"
    if 6 <= count <= 20:
        return "6_20"
    return "gt_20"


def safe_top_slice(metrics: dict[str, object], slice_name: str) -> dict[str, object]:
    return dict(metrics.get("top_slices", {}).get(slice_name, {}))


def calibration_like_deciles(
    rows: list[dict[str, object]],
    probability_field: str,
    score_field: str,
    num_bins: int = 10,
) -> list[list[object]]:
    if not rows:
        return []
    ranked = sorted(rows, key=lambda row: (-float(row[probability_field]), str(row["tx_id"])))
    total = len(ranked)
    output: list[list[object]] = []
    for decile_index in range(num_bins):
        start = int(math.floor(total * decile_index / num_bins))
        end = int(math.floor(total * (decile_index + 1) / num_bins))
        if start >= end:
            continue
        bucket_rows = ranked[start:end]
        probs = [float(row[probability_field]) for row in bucket_rows]
        scores = [float(row[score_field]) for row in bucket_rows]
        positives = sum(int(row["label"]) for row in bucket_rows)
        output.append(
            [
                decile_index + 1,
                start + 1,
                end,
                len(bucket_rows),
                positives,
                positives / len(bucket_rows),
                mean_value(probs),
                min(probs),
                max(probs),
                mean_value(scores),
                min(scores),
                max(scores),
            ]
        )
    return output


def score_quantile_summary(
    rows: list[dict[str, object]],
    score_field: str,
    probability_field: str,
) -> list[list[object]]:
    if not rows:
        return []
    positive_rows = [row for row in rows if int(row["label"]) == 1]
    negative_rows = [row for row in rows if int(row["label"]) == 0]

    def quantiles_for(group_rows: list[dict[str, object]], field: str) -> dict[str, float | None]:
        if not group_rows:
            return {label: None for label in ("p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99")}
        values = [float(row[field]) for row in group_rows]
        return {
            "p01": quantile(values, 0.01),
            "p05": quantile(values, 0.05),
            "p10": quantile(values, 0.10),
            "p25": quantile(values, 0.25),
            "p50": quantile(values, 0.50),
            "p75": quantile(values, 0.75),
            "p90": quantile(values, 0.90),
            "p95": quantile(values, 0.95),
            "p99": quantile(values, 0.99),
        }

    output: list[list[object]] = []
    for group_name, group_rows in (
        ("all_rows", rows),
        ("positives", positive_rows),
        ("negatives", negative_rows),
    ):
        score_quantiles = quantiles_for(group_rows, score_field)
        prob_quantiles = quantiles_for(group_rows, probability_field)
        output.append(
            [
                group_name,
                len(group_rows),
                sum(int(row["label"]) for row in group_rows),
                mean_value([float(row[score_field]) for row in group_rows]) if group_rows else None,
                mean_value([float(row[probability_field]) for row in group_rows]) if group_rows else None,
                score_quantiles["p01"],
                score_quantiles["p05"],
                score_quantiles["p10"],
                score_quantiles["p25"],
                score_quantiles["p50"],
                score_quantiles["p75"],
                score_quantiles["p90"],
                score_quantiles["p95"],
                score_quantiles["p99"],
                prob_quantiles["p01"],
                prob_quantiles["p05"],
                prob_quantiles["p10"],
                prob_quantiles["p25"],
                prob_quantiles["p50"],
                prob_quantiles["p75"],
                prob_quantiles["p90"],
                prob_quantiles["p95"],
                prob_quantiles["p99"],
            ]
        )
    return output


def concentration_rows(
    rows: list[dict[str, object]],
    key_field: str,
    score_field: str,
    rate: float,
) -> list[list[object]]:
    if not rows:
        return []
    ranked = sorted(rows, key=lambda row: (-float(row[score_field]), str(row["tx_id"])))
    cutoff = max(1, int(math.ceil(len(ranked) * rate)))
    top_rows = ranked[:cutoff]
    total_positive = sum(int(row["label"]) for row in top_rows)

    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in top_rows:
        grouped[str(row[key_field])].append(row)

    output: list[list[object]] = []
    for key_value, key_rows in sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0])):
        tp_count = sum(int(row["label"]) for row in key_rows)
        output.append(
            [
                key_value,
                len(key_rows),
                tp_count,
                len(key_rows) / cutoff,
                None if total_positive == 0 else tp_count / total_positive,
            ]
        )
    return output


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    require_file(args.model_dir / "model.json")
    require_file(args.model_dir / "validation_ratt_predictions.csv")
    require_file(args.model_dir / "test_ratt_predictions.csv")
    require_file(args.model_dir / "final_validation_predictions.csv")
    require_file(args.model_dir / "final_test_predictions.csv")
    require_file(args.benchmark_dir / "shared_sample_manifest.csv")
    require_file(args.retrieval_index_dir / "episodes.csv")
    require_file(RATT_SCRIPT_PATH)
    if args.comparison_model_dir is not None:
        require_file(args.comparison_model_dir / "final_validation_predictions.csv")
        require_file(args.comparison_model_dir / "final_test_predictions.csv")

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_diagnosis_impl")
    model_json = load_json(args.model_dir / "model.json")

    no_transaction_categories = bool(model_json.get("no_transaction_categories", False))
    tier_caps = model_json.get("tier_caps") or {"same_pair": 16, "same_source": 12, "analog": 8}
    history_caps = model_json.get("history_caps") or {"same_pair": 64, "same_source": 128, "analog": 128}

    tx_numeric_fields = ratt_module.TRANSACTION_NUMERIC_FEATURES
    tx_categorical_fields = () if no_transaction_categories else ratt_module.TRANSACTION_CATEGORICAL_FEATURES
    _rows_by_split, manifest_by_tx_id = ratt_module.load_manifest(args.benchmark_dir)
    local_dynamic_rows = ratt_module.load_local_dynamic_rows(args.benchmark_dir, manifest_by_tx_id)
    base_queries, relevant_pair_keys, relevant_source_keys, relevant_analog_buckets = ratt_module.build_base_query_rows(
        args.retrieval_index_dir,
        manifest_by_tx_id,
        local_dynamic_rows,
        tx_numeric_fields,
        tx_categorical_fields,
    )
    split_samples, _retrieval_diagnostics = ratt_module.build_query_samples_and_diagnostics(
        retrieval_index_dir=args.retrieval_index_dir,
        base_queries=base_queries,
        relevant_pair_keys=relevant_pair_keys,
        relevant_source_keys=relevant_source_keys,
        relevant_analog_buckets=relevant_analog_buckets,
        tier_caps={
            "same_pair": int(tier_caps["same_pair"]),
            "same_source": int(tier_caps["same_source"]),
            "analog": int(tier_caps["analog"]),
        },
        history_caps={
            "same_pair": int(history_caps["same_pair"]),
            "same_source": int(history_caps["same_source"]),
            "analog": int(history_caps["analog"]),
        },
        use_tx_categories=not no_transaction_categories,
    )
    sample_by_tx_id = {
        sample.tx_id: sample
        for split_name in ("validation", "test")
        for sample in split_samples[split_name]
    }

    direct_rows = {}
    direct_rows.update(parse_prediction_csv(args.model_dir / "validation_ratt_predictions.csv", "direct_ratt"))
    direct_rows.update(parse_prediction_csv(args.model_dir / "test_ratt_predictions.csv", "direct_ratt"))

    final_rows = {}
    final_rows.update(parse_prediction_csv(args.model_dir / "final_validation_predictions.csv", "final_stacker"))
    final_rows.update(parse_prediction_csv(args.model_dir / "final_test_predictions.csv", "final_stacker"))

    comparison_final_rows: dict[str, dict[str, object]] = {}
    if args.comparison_model_dir is not None:
        comparison_final_rows.update(
            parse_prediction_csv(args.comparison_model_dir / "final_validation_predictions.csv", "comparison_final_stacker")
        )
        comparison_final_rows.update(
            parse_prediction_csv(args.comparison_model_dir / "final_test_predictions.csv", "comparison_final_stacker")
        )

    required_tx_ids = sorted(set(direct_rows) & set(final_rows) & set(sample_by_tx_id))
    if not required_tx_ids:
        raise ValueError("No overlapping tx_ids were found across predictions and sampled benchmark context.")
    if comparison_final_rows:
        required_tx_ids = [tx_id for tx_id in required_tx_ids if tx_id in comparison_final_rows]
        if not required_tx_ids:
            raise ValueError("No overlapping tx_ids were found for the optional comparison model.")

    source_prior_total_idx = ratt_module.LOCAL_DYNAMIC_FEATURE_FIELDS.index("prior_total_tx_count")
    source_has_prior_idx = ratt_module.LOCAL_DYNAMIC_FEATURE_FIELDS.index("has_prior_activity")
    target_has_prior_idx = ratt_module.LOCAL_DYNAMIC_FEATURE_FIELDS.index("has_prior_activity")
    has_prior_pair_idx = ratt_module.PAIR_FEATURE_FIELDS.index("has_prior_pair")
    pair_prior_tx_count_idx = ratt_module.PAIR_FEATURE_FIELDS.index("pair__prior_tx_count")
    retrieval_feature_index = {
        feature_name: index
        for index, feature_name in enumerate(ratt_module.RETRIEVAL_SUMMARY_FIELDS)
    }
    same_pair_hit_idx = retrieval_feature_index["same_pair__hit_flag"]
    same_pair_support_quality_idx = retrieval_feature_index["same_pair__support_quality"]
    same_pair_mean_recency_idx = retrieval_feature_index["same_pair__mean_recency_score"]
    retrieval_same_pair_share_idx = retrieval_feature_index["retrieval_same_pair_share"]
    retrieval_same_source_share_idx = retrieval_feature_index["retrieval_same_source_share"]
    modal_payment_format = Counter(
        base_query.signature.payment_format for base_query in base_queries.values()
    ).most_common(1)[0][0]

    test_target_prior_counts = [
        float(base_queries[tx_id].target_dynamic_values[source_prior_total_idx])
        for tx_id in required_tx_ids
        if manifest_by_tx_id[tx_id].split_name == "test"
    ]
    high_volume_threshold = quantile(test_target_prior_counts, args.high_volume_quantile)

    enriched_rows: list[dict[str, object]] = []
    for tx_id in required_tx_ids:
        sample = sample_by_tx_id[tx_id]
        base_query = base_queries[tx_id]
        direct = direct_rows[tx_id]
        final = final_rows[tx_id]
        comparison_final = comparison_final_rows.get(tx_id)
        retrieval_any_flag = float(sample.retrieval_summary_values[-2])
        retrieval_low_support_flag = float(sample.retrieval_summary_values[-1])
        target_prior_total = float(base_query.target_dynamic_values[source_prior_total_idx])
        source_has_prior = float(base_query.source_dynamic_values[source_has_prior_idx])
        target_has_prior = float(base_query.target_dynamic_values[target_has_prior_idx])
        has_prior_pair = float(base_query.pair_numeric_values[has_prior_pair_idx])
        pair_prior_tx_count = float(base_query.pair_numeric_values[pair_prior_tx_count_idx])
        category_sensitive = (
            base_query.signature.payment_format != modal_payment_format
            or base_query.signature.payment_currency != base_query.signature.receiving_currency
        )

        enriched_rows.append(
            {
                "tx_id": tx_id,
                "timestamp": final["timestamp"],
                "date": final["date"],
                "split_name": manifest_by_tx_id[tx_id].split_name,
                "label": int(final["label"]),
                "direct_ratt_score": float(direct["score"]),
                "direct_ratt_score_probability": float(direct["probability"]),
                "final_stacker_score": float(final["score"]),
                "final_stacker_score_probability": float(final["probability"]),
                "comparison_final_stacker_score": None if comparison_final is None else float(comparison_final["score"]),
                "comparison_final_stacker_score_probability": None
                if comparison_final is None
                else float(comparison_final["probability"]),
                "source_account_key": base_query.source_account_key,
                "target_account_key": base_query.target_account_key,
                "pair_key": base_query.pair_key,
                "has_prior_pair": has_prior_pair,
                "pair_prior_tx_count": pair_prior_tx_count,
                "pair_history_bucket": pair_history_bucket(pair_prior_tx_count),
                "retrieval_any_flag": retrieval_any_flag,
                "retrieval_low_support_flag": retrieval_low_support_flag,
                "same_pair_hit_flag": float(sample.retrieval_summary_values[same_pair_hit_idx]),
                "same_pair_support_quality": float(sample.retrieval_summary_values[same_pair_support_quality_idx]),
                "same_pair_mean_recency_score": float(sample.retrieval_summary_values[same_pair_mean_recency_idx]),
                "retrieval_same_pair_share": float(sample.retrieval_summary_values[retrieval_same_pair_share_idx]),
                "retrieval_same_source_share": float(sample.retrieval_summary_values[retrieval_same_source_share_idx]),
                "target_prior_total_tx_count": target_prior_total,
                "cold_start_flag": 1.0 if source_has_prior == 0.0 or target_has_prior == 0.0 else 0.0,
                "high_volume_target_flag": 1.0 if target_prior_total >= high_volume_threshold else 0.0,
                "category_sensitive_flag": 1.0 if category_sensitive else 0.0,
            }
        )

    test_rows = [row for row in enriched_rows if row["split_name"] == "test"]
    validation_rows = [row for row in enriched_rows if row["split_name"] == "validation"]
    pair_active_rows = [row for row in test_rows if float(row["has_prior_pair"]) >= 0.5]

    per_day_test_rows: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in test_rows:
        per_day_test_rows[str(row["date"])].append(row)

    hardest_day = None
    hardest_day_ap = None
    per_day_metrics: dict[str, dict[str, object]] = {}
    for day_value, day_rows in sorted(per_day_test_rows.items()):
        day_metrics = model_metrics_for_rows(ratt_module, day_rows, "final_stacker_score")
        per_day_metrics[day_value] = day_metrics
        ap = day_metrics["average_precision"]
        if ap is None:
            continue
        if hardest_day_ap is None or float(ap) < float(hardest_day_ap):
            hardest_day = day_value
            hardest_day_ap = ap

    hardest_day_rows = [] if hardest_day is None else per_day_test_rows[hardest_day]

    top_alert_slice_rows: list[list[object]] = []
    for scope_name, scoped_rows in (
        ("validation", validation_rows),
        ("test", test_rows),
        ("test_hardest_day", hardest_day_rows),
    ):
        if not scoped_rows:
            continue
        for model_name, score_field in (
            ("direct_ratt", "direct_ratt_score"),
            ("final_stacker", "final_stacker_score"),
        ):
            metrics = model_metrics_for_rows(ratt_module, scoped_rows, score_field)
            top_01 = metrics["top_slices"].get("top_0.1pct", {})
            top_05 = metrics["top_slices"].get("top_0.5pct", {})
            top_alert_slice_rows.append(
                [
                    scope_name,
                    model_name,
                    metrics["row_count"],
                    metrics["positive_count"],
                    metrics["average_precision"],
                    top_01.get("precision"),
                    top_01.get("recall"),
                    top_05.get("precision"),
                    top_05.get("recall"),
                ]
            )

    bucket_definitions = [
        ("has_prior_pair", lambda row: float(row["has_prior_pair"]) >= 0.5),
        ("no_prior_pair", lambda row: float(row["has_prior_pair"]) < 0.5),
        ("empty_or_low_retrieval", lambda row: float(row["retrieval_any_flag"]) < 0.5 or float(row["retrieval_low_support_flag"]) >= 0.5),
        ("high_volume_targets", lambda row: float(row["high_volume_target_flag"]) >= 0.5),
        ("cold_start_rows", lambda row: float(row["cold_start_flag"]) >= 0.5),
        ("category_sensitive_rows", lambda row: float(row["category_sensitive_flag"]) >= 0.5),
    ]
    failure_bucket_rows: list[list[object]] = []
    for bucket_name, predicate in bucket_definitions:
        scoped_rows = [row for row in test_rows if predicate(row)]
        if not scoped_rows:
            continue
        direct_metrics = model_metrics_for_rows(ratt_module, scoped_rows, "direct_ratt_score")
        final_metrics = model_metrics_for_rows(ratt_module, scoped_rows, "final_stacker_score")
        failure_bucket_rows.append(
            [
                bucket_name,
                len(scoped_rows),
                sum(int(row["label"]) for row in scoped_rows),
                sum(int(row["label"]) for row in scoped_rows) / len(scoped_rows),
                direct_metrics["average_precision"],
                final_metrics["average_precision"],
            ]
        )

    pair_history_depth_rows: list[list[object]] = []
    pair_history_bucket_order = ("0", "1", "2_5", "6_20", "gt_20")
    for bucket_name in pair_history_bucket_order:
        scoped_rows = [row for row in test_rows if str(row["pair_history_bucket"]) == bucket_name]
        if not scoped_rows:
            continue
        direct_metrics = model_metrics_for_rows(ratt_module, scoped_rows, "direct_ratt_score")
        final_metrics = model_metrics_for_rows(ratt_module, scoped_rows, "final_stacker_score")
        direct_top_01 = safe_top_slice(direct_metrics, "top_0.1pct")
        final_top_01 = safe_top_slice(final_metrics, "top_0.1pct")
        final_top_10 = safe_top_slice(final_metrics, "top_1.0pct")
        pair_history_depth_rows.append(
            [
                bucket_name,
                len(scoped_rows),
                sum(int(row["label"]) for row in scoped_rows),
                sum(int(row["label"]) for row in scoped_rows) / len(scoped_rows),
                direct_metrics["average_precision"],
                final_metrics["average_precision"],
                direct_top_01.get("precision"),
                direct_top_01.get("recall"),
                final_top_01.get("precision"),
                final_top_01.get("recall"),
                final_top_10.get("precision"),
                final_top_10.get("recall"),
                mean_value([float(row["same_pair_hit_flag"]) for row in scoped_rows]),
                mean_value([float(row["same_pair_support_quality"]) for row in scoped_rows]),
                mean_value([float(row["same_pair_mean_recency_score"]) for row in scoped_rows]),
                mean_value([float(row["retrieval_same_pair_share"]) for row in scoped_rows]),
                mean_value([float(row["retrieval_same_source_share"]) for row in scoped_rows]),
            ]
        )

    pair_active_top_slice_rows: list[list[object]] = []
    pair_active_support_by_slice_rows: list[list[object]] = []
    if pair_active_rows:
        for model_name, score_field in (
            ("direct_ratt", "direct_ratt_score"),
            ("final_stacker", "final_stacker_score"),
        ):
            metrics = model_metrics_for_rows(ratt_module, pair_active_rows, score_field)
            top_01 = safe_top_slice(metrics, "top_0.1pct")
            top_05 = safe_top_slice(metrics, "top_0.5pct")
            top_10 = safe_top_slice(metrics, "top_1.0pct")
            pair_active_top_slice_rows.append(
                [
                    model_name,
                    metrics["row_count"],
                    metrics["positive_count"],
                    metrics["average_precision"],
                    top_01.get("precision"),
                    top_01.get("recall"),
                    top_05.get("precision"),
                    top_05.get("recall"),
                    top_10.get("precision"),
                    top_10.get("recall"),
                ]
            )

            ranked_rows = sorted(pair_active_rows, key=lambda row: (-float(row[score_field]), str(row["tx_id"])))
            for slice_name, rate in (
                ("all_rows", 1.0),
                ("top_1pct", 0.01),
                ("top_0_5pct", 0.005),
                ("top_0_1pct", 0.001),
            ):
                cutoff = len(ranked_rows) if rate >= 1.0 else max(1, int(math.ceil(len(ranked_rows) * rate)))
                slice_rows = ranked_rows[:cutoff]
                pair_active_support_by_slice_rows.append(
                    [
                        model_name,
                        slice_name,
                        len(slice_rows),
                        sum(int(row["label"]) for row in slice_rows),
                        sum(int(row["label"]) for row in slice_rows) / len(slice_rows),
                        mean_value([float(row["pair_prior_tx_count"]) for row in slice_rows]),
                        mean_value([float(row["same_pair_hit_flag"]) for row in slice_rows]),
                        mean_value([float(row["same_pair_support_quality"]) for row in slice_rows]),
                        mean_value([float(row["same_pair_mean_recency_score"]) for row in slice_rows]),
                        mean_value([float(row["retrieval_same_pair_share"]) for row in slice_rows]),
                        mean_value([float(row["retrieval_same_source_share"]) for row in slice_rows]),
                    ]
                )

    pair_active_support_by_depth_rows: list[list[object]] = []
    for bucket_name in ("1", "2_5", "6_20", "gt_20"):
        scoped_rows = [row for row in pair_active_rows if str(row["pair_history_bucket"]) == bucket_name]
        if not scoped_rows:
            continue
        direct_metrics = model_metrics_for_rows(ratt_module, scoped_rows, "direct_ratt_score")
        final_metrics = model_metrics_for_rows(ratt_module, scoped_rows, "final_stacker_score")
        pair_active_support_by_depth_rows.append(
            [
                bucket_name,
                len(scoped_rows),
                sum(int(row["label"]) for row in scoped_rows),
                sum(int(row["label"]) for row in scoped_rows) / len(scoped_rows),
                direct_metrics["average_precision"],
                final_metrics["average_precision"],
                mean_value([float(row["same_pair_hit_flag"]) for row in scoped_rows]),
                mean_value([float(row["same_pair_support_quality"]) for row in scoped_rows]),
                mean_value([float(row["same_pair_mean_recency_score"]) for row in scoped_rows]),
                mean_value([float(row["retrieval_same_pair_share"]) for row in scoped_rows]),
                mean_value([float(row["retrieval_same_source_share"]) for row in scoped_rows]),
            ]
        )

    pair_active_calibration_rows: list[list[object]] = []
    pair_active_score_quantile_rows: list[list[object]] = []
    if pair_active_rows:
        for model_name, score_field, probability_field in (
            ("direct_ratt", "direct_ratt_score", "direct_ratt_score_probability"),
            ("final_stacker", "final_stacker_score", "final_stacker_score_probability"),
        ):
            for row in calibration_like_deciles(pair_active_rows, probability_field, score_field):
                pair_active_calibration_rows.append([model_name] + row)
            for row in score_quantile_summary(pair_active_rows, score_field, probability_field):
                pair_active_score_quantile_rows.append([model_name] + row)

    comparison_failure_bucket_rows: list[list[object]] = []
    comparison_pair_history_rows: list[list[object]] = []
    comparison_pair_active_top_slice_rows: list[list[object]] = []
    comparison_test_ap = None
    comparison_hardest_day_ap = None
    comparison_pair_active_ap = None
    if comparison_final_rows:
        comparison_test_metrics = model_metrics_for_rows(ratt_module, test_rows, "comparison_final_stacker_score")
        comparison_test_ap = comparison_test_metrics["average_precision"]
        comparison_hardest_day_metrics = (
            None
            if not hardest_day_rows
            else model_metrics_for_rows(ratt_module, hardest_day_rows, "comparison_final_stacker_score")
        )
        comparison_hardest_day_ap = (
            None if comparison_hardest_day_metrics is None else comparison_hardest_day_metrics["average_precision"]
        )
        comparison_pair_active_metrics = (
            None
            if not pair_active_rows
            else model_metrics_for_rows(ratt_module, pair_active_rows, "comparison_final_stacker_score")
        )
        comparison_pair_active_ap = (
            None if comparison_pair_active_metrics is None else comparison_pair_active_metrics["average_precision"]
        )

        for bucket_name, predicate in bucket_definitions:
            scoped_rows = [row for row in test_rows if predicate(row)]
            if not scoped_rows:
                continue
            current_metrics = model_metrics_for_rows(ratt_module, scoped_rows, "final_stacker_score")
            comparison_metrics = model_metrics_for_rows(ratt_module, scoped_rows, "comparison_final_stacker_score")
            comparison_failure_bucket_rows.append(
                [
                    bucket_name,
                    len(scoped_rows),
                    sum(int(row["label"]) for row in scoped_rows),
                    current_metrics["average_precision"],
                    comparison_metrics["average_precision"],
                    None
                    if current_metrics["average_precision"] is None or comparison_metrics["average_precision"] is None
                    else float(current_metrics["average_precision"]) - float(comparison_metrics["average_precision"]),
                ]
            )

        for bucket_name in pair_history_bucket_order:
            scoped_rows = [row for row in test_rows if str(row["pair_history_bucket"]) == bucket_name]
            if not scoped_rows:
                continue
            current_metrics = model_metrics_for_rows(ratt_module, scoped_rows, "final_stacker_score")
            comparison_metrics = model_metrics_for_rows(ratt_module, scoped_rows, "comparison_final_stacker_score")
            current_top_01 = safe_top_slice(current_metrics, "top_0.1pct")
            comparison_top_01 = safe_top_slice(comparison_metrics, "top_0.1pct")
            comparison_pair_history_rows.append(
                [
                    bucket_name,
                    len(scoped_rows),
                    sum(int(row["label"]) for row in scoped_rows),
                    current_metrics["average_precision"],
                    comparison_metrics["average_precision"],
                    None
                    if current_metrics["average_precision"] is None or comparison_metrics["average_precision"] is None
                    else float(current_metrics["average_precision"]) - float(comparison_metrics["average_precision"]),
                    current_top_01.get("precision"),
                    comparison_top_01.get("precision"),
                    None
                    if current_top_01.get("precision") is None or comparison_top_01.get("precision") is None
                    else float(current_top_01["precision"]) - float(comparison_top_01["precision"]),
                ]
            )

        if pair_active_rows:
            for model_name, score_field in (
                ("current_final_stacker", "final_stacker_score"),
                ("comparison_final_stacker", "comparison_final_stacker_score"),
            ):
                metrics = model_metrics_for_rows(ratt_module, pair_active_rows, score_field)
                top_01 = safe_top_slice(metrics, "top_0.1pct")
                top_05 = safe_top_slice(metrics, "top_0.5pct")
                top_10 = safe_top_slice(metrics, "top_1.0pct")
                comparison_pair_active_top_slice_rows.append(
                    [
                        model_name,
                        metrics["row_count"],
                        metrics["positive_count"],
                        metrics["average_precision"],
                        top_01.get("precision"),
                        top_01.get("recall"),
                        top_05.get("precision"),
                        top_05.get("recall"),
                        top_10.get("precision"),
                        top_10.get("recall"),
                    ]
                )

    target_concentration = concentration_rows(test_rows, "target_account_key", "final_stacker_score", 0.001)
    source_concentration = concentration_rows(test_rows, "source_account_key", "final_stacker_score", 0.001)
    pair_concentration = concentration_rows(test_rows, "pair_key", "final_stacker_score", 0.001)

    baseline_metrics = load_json(args.baseline_metrics) if args.baseline_metrics.is_file() else None
    baseline_test_ap = None if baseline_metrics is None else baseline_metrics.get("test", {}).get("average_precision")

    test_direct_metrics = model_metrics_for_rows(ratt_module, test_rows, "direct_ratt_score")
    test_final_metrics = model_metrics_for_rows(ratt_module, test_rows, "final_stacker_score")
    pair_active_direct_metrics = (
        None if not pair_active_rows else model_metrics_for_rows(ratt_module, pair_active_rows, "direct_ratt_score")
    )
    pair_active_final_metrics = (
        None if not pair_active_rows else model_metrics_for_rows(ratt_module, pair_active_rows, "final_stacker_score")
    )
    weakest_pair_active_bucket = None
    weakest_pair_active_bucket_ap = None
    for row in pair_active_support_by_depth_rows:
        bucket_ap = row[5]
        if bucket_ap is None:
            continue
        if weakest_pair_active_bucket_ap is None or float(bucket_ap) < float(weakest_pair_active_bucket_ap):
            weakest_pair_active_bucket = row[0]
            weakest_pair_active_bucket_ap = bucket_ap

    report_lines = [
        "# Hardest Day Report",
        "",
        f"- script: `{SCRIPT_NAME}`",
        f"- benchmark scope: `{args.benchmark_scope}`",
        f"- model dir: `{args.model_dir}`",
        f"- hardest test day: `{hardest_day}`",
        f"- hardest test day AP: `{hardest_day_ap}`",
        "",
        "## Test Summary",
        "",
        f"- direct RATT test AP: `{test_direct_metrics['average_precision']}`",
        f"- final stacker test AP: `{test_final_metrics['average_precision']}`",
        f"- {args.baseline_label} test AP: `{baseline_test_ap}`",
        "",
        "## Pair-Active Notes",
        "",
    ]
    if pair_active_rows and pair_active_direct_metrics is not None and pair_active_final_metrics is not None:
        report_lines.extend(
            [
                f"- pair-active test row count: `{len(pair_active_rows)}`",
                f"- pair-active positive count: `{sum(int(row['label']) for row in pair_active_rows)}`",
                f"- pair-active direct RATT AP: `{pair_active_direct_metrics['average_precision']}`",
                f"- pair-active final stacker AP: `{pair_active_final_metrics['average_precision']}`",
                f"- pair-active same-pair hit rate: `{mean_value([float(row['same_pair_hit_flag']) for row in pair_active_rows])}`",
                f"- pair-active mean same-pair support quality: `{mean_value([float(row['same_pair_support_quality']) for row in pair_active_rows])}`",
                f"- pair-active mean retrieval same-source share: `{mean_value([float(row['retrieval_same_source_share']) for row in pair_active_rows])}`",
            ]
        )
    if weakest_pair_active_bucket is not None:
        report_lines.extend(
            [
                f"- weakest pair-active depth bucket by final AP: `{weakest_pair_active_bucket}` with AP `{weakest_pair_active_bucket_ap}`",
                "",
            ]
        )
    if comparison_final_rows:
        report_lines.extend(
            [
                "## Comparison Against Earlier Hybrid Reference",
                "",
                f"- comparison label: `{args.comparison_label}`",
                f"- current final stacker test AP: `{test_final_metrics['average_precision']}`",
                f"- comparison final stacker test AP: `{comparison_test_ap}`",
                f"- current hardest-day AP: `{hardest_day_ap}`",
                f"- comparison hardest-day AP: `{comparison_hardest_day_ap}`",
            ]
        )
        if pair_active_final_metrics is not None:
            report_lines.extend(
                [
                    f"- current pair-active final AP: `{pair_active_final_metrics['average_precision']}`",
                    f"- comparison pair-active final AP: `{comparison_pair_active_ap}`",
                    "",
                ]
            )
    report_lines.extend(
        [
        "## Concentration Notes",
        "",
        ]
    )
    if target_concentration:
        report_lines.append(
            f"- largest target share in final stacker top 0.1% slice: `{target_concentration[0][0]}` with share `{target_concentration[0][3]}`"
        )
    if source_concentration:
        report_lines.append(
            f"- largest source share in final stacker top 0.1% slice: `{source_concentration[0][0]}` with share `{source_concentration[0][3]}`"
        )
    if pair_concentration:
        report_lines.append(
            f"- largest pair share in final stacker top 0.1% slice: `{pair_concentration[0][0]}` with share `{pair_concentration[0][3]}`"
        )

    (output_dir / "hardest_day_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    write_csv(
        output_dir / "top_alert_slice_comparison.csv",
        [
            "scope_name",
            "model_name",
            "row_count",
            "positive_count",
            "average_precision",
            "top_0_1pct_precision",
            "top_0_1pct_recall",
            "top_0_5pct_precision",
            "top_0_5pct_recall",
        ],
        top_alert_slice_rows,
    )
    write_csv(
        output_dir / "failure_buckets.csv",
        [
            "bucket_name",
            "row_count",
            "positive_count",
            "positive_rate",
            "direct_ratt_average_precision",
            "final_stacker_average_precision",
        ],
        failure_bucket_rows,
    )
    write_csv(
        output_dir / "pair_history_depth_buckets.csv",
        [
            "pair_history_bucket",
            "row_count",
            "positive_count",
            "positive_rate",
            "direct_ratt_average_precision",
            "final_stacker_average_precision",
            "direct_ratt_top_0_1pct_precision",
            "direct_ratt_top_0_1pct_recall",
            "final_stacker_top_0_1pct_precision",
            "final_stacker_top_0_1pct_recall",
            "final_stacker_top_1_0pct_precision",
            "final_stacker_top_1_0pct_recall",
            "same_pair_hit_rate",
            "same_pair_support_quality_mean",
            "same_pair_mean_recency_score_mean",
            "retrieval_same_pair_share_mean",
            "retrieval_same_source_share_mean",
        ],
        pair_history_depth_rows,
    )
    write_csv(
        output_dir / "pair_active_top_slice_comparison.csv",
        [
            "model_name",
            "row_count",
            "positive_count",
            "average_precision",
            "top_0_1pct_precision",
            "top_0_1pct_recall",
            "top_0_5pct_precision",
            "top_0_5pct_recall",
            "top_1_0pct_precision",
            "top_1_0pct_recall",
        ],
        pair_active_top_slice_rows,
    )
    write_csv(
        output_dir / "pair_active_support_by_depth.csv",
        [
            "pair_history_bucket",
            "row_count",
            "positive_count",
            "positive_rate",
            "direct_ratt_average_precision",
            "final_stacker_average_precision",
            "same_pair_hit_rate",
            "same_pair_support_quality_mean",
            "same_pair_mean_recency_score_mean",
            "retrieval_same_pair_share_mean",
            "retrieval_same_source_share_mean",
        ],
        pair_active_support_by_depth_rows,
    )
    write_csv(
        output_dir / "pair_active_support_by_slice.csv",
        [
            "model_name",
            "slice_name",
            "row_count",
            "positive_count",
            "positive_rate",
            "avg_pair_prior_tx_count",
            "same_pair_hit_rate",
            "same_pair_support_quality_mean",
            "same_pair_mean_recency_score_mean",
            "retrieval_same_pair_share_mean",
            "retrieval_same_source_share_mean",
        ],
        pair_active_support_by_slice_rows,
    )
    write_csv(
        output_dir / "pair_active_calibration_deciles.csv",
        [
            "model_name",
            "decile_rank",
            "rank_start",
            "rank_end",
            "row_count",
            "positive_count",
            "positive_rate",
            "mean_probability",
            "min_probability",
            "max_probability",
            "mean_score",
            "min_score",
            "max_score",
        ],
        pair_active_calibration_rows,
    )
    write_csv(
        output_dir / "pair_active_score_quantiles.csv",
        [
            "model_name",
            "group_name",
            "row_count",
            "positive_count",
            "mean_score",
            "mean_probability",
            "score_p01",
            "score_p05",
            "score_p10",
            "score_p25",
            "score_p50",
            "score_p75",
            "score_p90",
            "score_p95",
            "score_p99",
            "probability_p01",
            "probability_p05",
            "probability_p10",
            "probability_p25",
            "probability_p50",
            "probability_p75",
            "probability_p90",
            "probability_p95",
            "probability_p99",
        ],
        pair_active_score_quantile_rows,
    )
    if comparison_failure_bucket_rows:
        write_csv(
            output_dir / "failure_bucket_reference_comparison.csv",
            [
                "bucket_name",
                "row_count",
                "positive_count",
                "current_final_stacker_average_precision",
                "comparison_final_stacker_average_precision",
                "delta_average_precision",
            ],
            comparison_failure_bucket_rows,
        )
    if comparison_pair_history_rows:
        write_csv(
            output_dir / "pair_history_reference_comparison.csv",
            [
                "pair_history_bucket",
                "row_count",
                "positive_count",
                "current_final_stacker_average_precision",
                "comparison_final_stacker_average_precision",
                "delta_average_precision",
                "current_final_stacker_top_0_1pct_precision",
                "comparison_final_stacker_top_0_1pct_precision",
                "delta_top_0_1pct_precision",
            ],
            comparison_pair_history_rows,
        )
    if comparison_pair_active_top_slice_rows:
        write_csv(
            output_dir / "pair_active_top_slice_reference_comparison.csv",
            [
                "model_name",
                "row_count",
                "positive_count",
                "average_precision",
                "top_0_1pct_precision",
                "top_0_1pct_recall",
                "top_0_5pct_precision",
                "top_0_5pct_recall",
                "top_1_0pct_precision",
                "top_1_0pct_recall",
            ],
            comparison_pair_active_top_slice_rows,
        )
    write_csv(
        output_dir / "concentration_by_target.csv",
        ["target_account_key", "row_count", "true_positive_count", "slice_share", "true_positive_share"],
        target_concentration,
    )
    write_csv(
        output_dir / "concentration_by_source.csv",
        ["source_account_key", "row_count", "true_positive_count", "slice_share", "true_positive_share"],
        source_concentration,
    )
    write_csv(
        output_dir / "concentration_by_pair.csv",
        ["pair_key", "row_count", "true_positive_count", "slice_share", "true_positive_share"],
        pair_concentration,
    )
    (output_dir / "comparison_summary.json").write_text(
        json.dumps(
            {
                "benchmark_scope": args.benchmark_scope,
                "hardest_day": hardest_day,
                "hardest_day_average_precision": hardest_day_ap,
                "test_direct_ratt_average_precision": test_direct_metrics["average_precision"],
                "test_final_stacker_average_precision": test_final_metrics["average_precision"],
                "baseline_label": args.baseline_label,
                "baseline_test_average_precision": baseline_test_ap,
                "comparison_model_label": None if not comparison_final_rows else args.comparison_label,
                "comparison_model_summary": None
                if not comparison_final_rows
                else {
                    "test_final_stacker_average_precision": comparison_test_ap,
                    "hardest_day_average_precision": comparison_hardest_day_ap,
                    "pair_active_final_stacker_average_precision": comparison_pair_active_ap,
                },
                "pair_active_summary": {
                    "row_count": len(pair_active_rows),
                    "positive_count": sum(int(row["label"]) for row in pair_active_rows),
                    "direct_ratt_average_precision": None
                    if pair_active_direct_metrics is None
                    else pair_active_direct_metrics["average_precision"],
                    "final_stacker_average_precision": None
                    if pair_active_final_metrics is None
                    else pair_active_final_metrics["average_precision"],
                    "same_pair_hit_rate": mean_value([float(row["same_pair_hit_flag"]) for row in pair_active_rows]),
                    "same_pair_support_quality_mean": mean_value(
                        [float(row["same_pair_support_quality"]) for row in pair_active_rows]
                    ),
                    "same_pair_mean_recency_score_mean": mean_value(
                        [float(row["same_pair_mean_recency_score"]) for row in pair_active_rows]
                    ),
                    "retrieval_same_pair_share_mean": mean_value(
                        [float(row["retrieval_same_pair_share"]) for row in pair_active_rows]
                    ),
                    "retrieval_same_source_share_mean": mean_value(
                        [float(row["retrieval_same_source_share"]) for row in pair_active_rows]
                    ),
                    "weakest_depth_bucket": weakest_pair_active_bucket,
                    "weakest_depth_bucket_average_precision": weakest_pair_active_bucket_ap,
                },
                "per_day_test_metrics": per_day_metrics,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print("RATT-GBDT diagnosis completed.")
    print(f"Output dir: {output_dir}")
    print(f"Hardest day: {hardest_day}")


if __name__ == "__main__":
    main()
