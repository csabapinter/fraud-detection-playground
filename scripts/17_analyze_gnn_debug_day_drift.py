from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


"""
Analyze day-level drift inside a graph_export_v1 debug slice.

This script is meant to explain validation-to-test transfer problems in the
current GNN debug benchmark by comparing:

- class prevalence and row volume
- direct transaction feature distributions
- transaction-weighted source/target node-state feature distributions
- unique source/target/pair counts per day

It writes a reusable evidence bundle with machine-readable summaries and a
human-readable markdown report.
"""


DEFAULT_EXPORT_DIR = Path("data/8_graph_export/graph_export_v1_debug_train_validation_test")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/gnn_debug_day_drift")
DEFAULT_GNN_SUITE = Path(
    "data/7_modeling/gnn_stability_check_self_loops_raw_node_head_fixed_sampling_seed_large_limits/suite_summary.json"
)
DEFAULT_GRAPH_OFF_METRICS = Path(
    "data/7_modeling/graph_off_mlp_v1_debug_train_validation_test_large_limits/metrics.json"
)

TRANSACTION_CATEGORICAL_COLUMNS = (
    "payment_format",
    "payment_currency",
    "receiving_currency",
)
TRANSACTION_FLAG_COLUMNS = (
    "is_cross_bank",
    "is_self_loop",
    "is_amount_mismatch",
    "is_currency_mismatch",
    "is_whole_amount_paid",
)
TRANSACTION_NUMERIC_COLUMNS = (
    "amount_paid",
    "amount_received",
    "absolute_amount_difference",
    "received_to_paid_ratio",
    "log_amount_paid",
    "log_amount_received",
    "distance_to_nearest_100_paid",
    "distance_to_nearest_1000_paid",
    "hour_of_day",
)
NODE_FEATURE_COLUMNS = (
    "has_prior_activity",
    "has_prior_outbound",
    "has_prior_inbound",
    "prior_total_tx_count",
    "prior_outbound_tx_count",
    "prior_inbound_tx_count",
    "prior_outbound_total_amount_paid",
    "prior_inbound_total_amount_received",
    "prior_outbound_cross_bank_fraction",
    "prior_inbound_cross_bank_fraction",
    "prior_self_loop_tx_fraction",
    "prior_outbound_repeat_counterparty_tx_fraction",
    "prior_inbound_repeat_counterparty_tx_fraction",
    "prior_outbound_1d_tx_count",
    "prior_inbound_1d_tx_count",
    "prior_outbound_seconds_since_previous_tx_clean",
    "prior_inbound_seconds_since_previous_tx_clean",
    "active_day_count",
    "days_since_first_activity",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze day-level drift inside a GNN debug graph export.")
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=DEFAULT_EXPORT_DIR,
        help="Path to the graph_export_v1 debug directory to analyze.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where drift analysis artifacts should be written.",
    )
    parser.add_argument(
        "--gnn-suite-summary",
        type=Path,
        default=DEFAULT_GNN_SUITE,
        help="Optional fixed-sampling GNN suite summary JSON to reference in the report.",
    )
    parser.add_argument(
        "--graph-off-metrics",
        type=Path,
        default=DEFAULT_GRAPH_OFF_METRICS,
        help="Optional graph-off metrics JSON to reference in the report.",
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file is missing: {path}")


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def init_numeric_summary(columns: tuple[str, ...]) -> dict[str, dict[str, float]]:
    return {
        name: {"sum": 0.0, "sum_squares": 0.0}
        for name in columns
    }


def accumulate_numeric(summary: dict[str, dict[str, float]], row: dict[str, str], columns: tuple[str, ...]) -> None:
    for name in columns:
        value = float(row[name])
        summary[name]["sum"] += value
        summary[name]["sum_squares"] += value * value


def finalize_numeric(summary: dict[str, dict[str, float]], row_count: int) -> dict[str, dict[str, float | None]]:
    result: dict[str, dict[str, float | None]] = {}
    for name, values in summary.items():
        if row_count == 0:
            result[name] = {"mean": None, "std": None}
            continue
        mean = values["sum"] / row_count
        variance = max((values["sum_squares"] / row_count) - (mean * mean), 0.0)
        result[name] = {"mean": mean, "std": math.sqrt(variance)}
    return result


def share(counter: Counter[str], key: str, total: int) -> float:
    if total == 0:
        return 0.0
    return counter.get(key, 0) / total


def summarize_transaction_side(export_dir: Path, scored_day_split_names: dict[str, str]) -> tuple[dict[str, object], dict[str, object]]:
    scored_path = export_dir / "scored_transactions.csv"
    require_file(scored_path)

    day_stats: dict[str, dict[str, object]] = {
        day: {
            "split_name": split_name,
            "row_count": 0,
            "positive_count": 0,
            "source_nodes": set(),
            "target_nodes": set(),
            "pairs": set(),
            "categorical_counts": {name: Counter() for name in TRANSACTION_CATEGORICAL_COLUMNS},
            "flag_sums": {name: 0 for name in TRANSACTION_FLAG_COLUMNS},
            "numeric": init_numeric_summary(TRANSACTION_NUMERIC_COLUMNS),
        }
        for day, split_name in scored_day_split_names.items()
    }

    split_stats: dict[str, dict[str, object]] = defaultdict(
        lambda: {
            "days": [],
            "row_count": 0,
            "positive_count": 0,
            "source_nodes": set(),
            "target_nodes": set(),
            "pairs": set(),
            "categorical_counts": {name: Counter() for name in TRANSACTION_CATEGORICAL_COLUMNS},
            "flag_sums": {name: 0 for name in TRANSACTION_FLAG_COLUMNS},
            "numeric": init_numeric_summary(TRANSACTION_NUMERIC_COLUMNS),
        }
    )

    with scored_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            day = row["date"]
            if day not in day_stats:
                continue

            split_name = row["split_name"]
            day_entry = day_stats[day]
            split_entry = split_stats[split_name]

            day_entry["row_count"] += 1
            split_entry["row_count"] += 1

            label = int(row["is_laundering"])
            day_entry["positive_count"] += label
            split_entry["positive_count"] += label

            source_node_id = int(row["source_node_id"])
            target_node_id = int(row["target_node_id"])
            pair = (source_node_id, target_node_id)
            day_entry["source_nodes"].add(source_node_id)
            day_entry["target_nodes"].add(target_node_id)
            day_entry["pairs"].add(pair)
            split_entry["source_nodes"].add(source_node_id)
            split_entry["target_nodes"].add(target_node_id)
            split_entry["pairs"].add(pair)

            for name in TRANSACTION_CATEGORICAL_COLUMNS:
                value = row[name]
                day_entry["categorical_counts"][name][value] += 1
                split_entry["categorical_counts"][name][value] += 1

            for name in TRANSACTION_FLAG_COLUMNS:
                value = int(row[name])
                day_entry["flag_sums"][name] += value
                split_entry["flag_sums"][name] += value

            accumulate_numeric(day_entry["numeric"], row, TRANSACTION_NUMERIC_COLUMNS)
            accumulate_numeric(split_entry["numeric"], row, TRANSACTION_NUMERIC_COLUMNS)

    for day, split_name in scored_day_split_names.items():
        split_stats[split_name]["days"].append(day)
    for split_name in split_stats:
        split_stats[split_name]["days"].sort()

    finalized_days: dict[str, object] = {}
    for day, entry in day_stats.items():
        row_count = entry["row_count"]
        finalized_days[day] = {
            "split_name": entry["split_name"],
            "row_count": row_count,
            "positive_count": entry["positive_count"],
            "positive_rate": (entry["positive_count"] / row_count) if row_count else None,
            "unique_source_count": len(entry["source_nodes"]),
            "unique_target_count": len(entry["target_nodes"]),
            "unique_pair_count": len(entry["pairs"]),
            "flag_rates": {
                name: (entry["flag_sums"][name] / row_count) if row_count else None
                for name in TRANSACTION_FLAG_COLUMNS
            },
            "numeric": finalize_numeric(entry["numeric"], row_count),
            "categorical_counts": {
                name: dict(counter)
                for name, counter in entry["categorical_counts"].items()
            },
        }

    finalized_splits: dict[str, object] = {}
    for split_name, entry in split_stats.items():
        row_count = entry["row_count"]
        finalized_splits[split_name] = {
            "days": entry["days"],
            "row_count": row_count,
            "positive_count": entry["positive_count"],
            "positive_rate": (entry["positive_count"] / row_count) if row_count else None,
            "unique_source_count": len(entry["source_nodes"]),
            "unique_target_count": len(entry["target_nodes"]),
            "unique_pair_count": len(entry["pairs"]),
            "flag_rates": {
                name: (entry["flag_sums"][name] / row_count) if row_count else None
                for name in TRANSACTION_FLAG_COLUMNS
            },
            "numeric": finalize_numeric(entry["numeric"], row_count),
            "categorical_counts": {
                name: dict(counter)
                for name, counter in entry["categorical_counts"].items()
            },
        }

    return finalized_days, finalized_splits


def load_day_node_features(export_dir: Path, target_day: str) -> dict[int, list[float]]:
    path = export_dir / "account_dynamic_features_by_day.csv"
    require_file(path)
    result: dict[int, list[float]] = {}
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            if row["snapshot_day"] != target_day:
                continue
            node_id = int(row["node_id"])
            result[node_id] = [float(row[name]) for name in NODE_FEATURE_COLUMNS]
    return result


def summarize_node_side(
    export_dir: Path,
    scored_day_split_names: dict[str, str],
) -> tuple[dict[str, object], dict[str, object]]:
    scored_path = export_dir / "scored_transactions.csv"
    require_file(scored_path)

    day_stats: dict[str, dict[str, object]] = {
        day: {
            "split_name": split_name,
            "row_count": 0,
            "source_sums": [0.0] * len(NODE_FEATURE_COLUMNS),
            "target_sums": [0.0] * len(NODE_FEATURE_COLUMNS),
        }
        for day, split_name in scored_day_split_names.items()
    }

    split_stats: dict[str, dict[str, object]] = defaultdict(
        lambda: {
            "days": [],
            "row_count": 0,
            "source_sums": [0.0] * len(NODE_FEATURE_COLUMNS),
            "target_sums": [0.0] * len(NODE_FEATURE_COLUMNS),
        }
    )

    for day, split_name in scored_day_split_names.items():
        day_features = load_day_node_features(export_dir, day)
        with scored_path.open("r", encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            for row in reader:
                if row["date"] != day:
                    continue
                source_values = day_features[int(row["source_node_id"])]
                target_values = day_features[int(row["target_node_id"])]

                day_entry = day_stats[day]
                split_entry = split_stats[split_name]
                day_entry["row_count"] += 1
                split_entry["row_count"] += 1

                for index, value in enumerate(source_values):
                    day_entry["source_sums"][index] += value
                    split_entry["source_sums"][index] += value
                for index, value in enumerate(target_values):
                    day_entry["target_sums"][index] += value
                    split_entry["target_sums"][index] += value

    for day, split_name in scored_day_split_names.items():
        split_stats[split_name]["days"].append(day)
    for split_name in split_stats:
        split_stats[split_name]["days"].sort()

    finalized_days: dict[str, object] = {}
    for day, entry in day_stats.items():
        row_count = entry["row_count"]
        finalized_days[day] = {
            "split_name": entry["split_name"],
            "row_count": row_count,
            "source_means": {
                feature_name: (entry["source_sums"][index] / row_count) if row_count else None
                for index, feature_name in enumerate(NODE_FEATURE_COLUMNS)
            },
            "target_means": {
                feature_name: (entry["target_sums"][index] / row_count) if row_count else None
                for index, feature_name in enumerate(NODE_FEATURE_COLUMNS)
            },
        }

    finalized_splits: dict[str, object] = {}
    for split_name, entry in split_stats.items():
        row_count = entry["row_count"]
        finalized_splits[split_name] = {
            "days": entry["days"],
            "row_count": row_count,
            "source_means": {
                feature_name: (entry["source_sums"][index] / row_count) if row_count else None
                for index, feature_name in enumerate(NODE_FEATURE_COLUMNS)
            },
            "target_means": {
                feature_name: (entry["target_sums"][index] / row_count) if row_count else None
                for index, feature_name in enumerate(NODE_FEATURE_COLUMNS)
            },
        }

    return finalized_days, finalized_splits


def category_shift_rows(validation_counts: dict[str, dict[str, int]], test_counts: dict[str, dict[str, int]], validation_rows: int, test_rows: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for column in TRANSACTION_CATEGORICAL_COLUMNS:
        values = set(validation_counts[column]) | set(test_counts[column])
        for value in values:
            validation_share = validation_counts[column].get(value, 0) / validation_rows if validation_rows else 0.0
            test_share = test_counts[column].get(value, 0) / test_rows if test_rows else 0.0
            rows.append(
                {
                    "column": column,
                    "value": value,
                    "validation_share": validation_share,
                    "test_share": test_share,
                    "share_delta": test_share - validation_share,
                    "abs_share_delta": abs(test_share - validation_share),
                }
            )
    rows.sort(key=lambda item: (-item["abs_share_delta"], item["column"], item["value"]))
    return rows


def numeric_drift_rows(validation_numeric: dict[str, dict[str, float | None]], test_numeric: dict[str, dict[str, float | None]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for column in TRANSACTION_NUMERIC_COLUMNS:
        validation_mean = validation_numeric[column]["mean"]
        test_mean = test_numeric[column]["mean"]
        delta = None if validation_mean is None or test_mean is None else test_mean - validation_mean
        ratio = None
        if validation_mean not in (None, 0) and test_mean is not None:
            ratio = test_mean / validation_mean
        rows.append(
            {
                "column": column,
                "validation_mean": validation_mean,
                "test_mean": test_mean,
                "mean_delta": delta,
                "mean_ratio": ratio,
            }
        )
    rows.sort(key=lambda item: abs(item["mean_delta"]) if item["mean_delta"] is not None else -1.0, reverse=True)
    return rows


def node_drift_rows(validation_node: dict[str, dict[str, float | None]], test_node: dict[str, dict[str, float | None]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for role in ("source_means", "target_means"):
        for column in NODE_FEATURE_COLUMNS:
            validation_mean = validation_node[role][column]
            test_mean = test_node[role][column]
            delta = None if validation_mean is None or test_mean is None else test_mean - validation_mean
            ratio = None
            if validation_mean not in (None, 0) and test_mean is not None:
                ratio = test_mean / validation_mean
            rows.append(
                {
                    "role": role.removesuffix("_means"),
                    "column": column,
                    "validation_mean": validation_mean,
                    "test_mean": test_mean,
                    "mean_delta": delta,
                    "mean_ratio": ratio,
                }
            )
    rows.sort(key=lambda item: abs(item["mean_delta"]) if item["mean_delta"] is not None else -1.0, reverse=True)
    return rows


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_optional_json(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    return load_json(path)


def build_report(
    day_summary: dict[str, object],
    split_transaction_summary: dict[str, object],
    split_node_summary: dict[str, object],
    category_rows: list[dict[str, object]],
    numeric_rows: list[dict[str, object]],
    node_rows: list[dict[str, object]],
    gnn_suite_summary: dict[str, object] | None,
    graph_off_metrics: dict[str, object] | None,
) -> str:
    validation = split_transaction_summary["validation"]
    test = split_transaction_summary["test"]
    validation_node = split_node_summary["validation"]
    test_node = split_node_summary["test"]

    lines: list[str] = []
    lines.append("# GNN Debug Day Drift Report")
    lines.append("")
    lines.append("## Why This Exists")
    lines.append("")
    lines.append(
        "This report explains why the current widened debug benchmark shows much weaker transfer from "
        "validation to test than expected for both the self-loop GNN and the graph-off control."
    )
    lines.append("")
    lines.append("## Benchmark Context")
    lines.append("")
    if gnn_suite_summary is not None:
        test_ap = gnn_suite_summary["summary_statistics"]["test"]["average_precision"]
        lines.append(
            f"- Fixed-sampling self-loop GNN with raw node head, larger limits: "
            f"test AP mean `{test_ap['mean']:.6f}`, median `{test_ap['median']:.6f}`."
        )
    if graph_off_metrics is not None:
        lines.append(
            f"- Graph-off control on the same larger sampled contract: "
            f"validation AP `{graph_off_metrics['validation']['average_precision']:.6f}`, "
            f"test AP `{graph_off_metrics['test']['average_precision']:.6f}`."
        )
    lines.append(
        "- Because both models degrade on test, the first question is whether the test day itself is materially different."
    )
    lines.append("")
    lines.append("## Main Findings")
    lines.append("")
    lines.append(
        f"- Test day `2022-09-09` has `{test['row_count']:,}` scored transactions versus "
        f"`{validation['row_count']:,}` across validation days `2022-09-07` and `2022-09-08` combined."
    )
    lines.append(
        f"- Validation positive rate is `{validation['positive_rate']:.6f}`, while test positive rate is "
        f"`{test['positive_rate']:.6f}`."
    )
    lines.append(
        f"- Test therefore has a materially lower base rate, which makes AP inherently harder even before any model shift is considered."
    )
    lines.append(
        f"- Test also introduces more structural volume: unique sources `{test['unique_source_count']:,}` vs "
        f"`{validation['unique_source_count']:,}`, unique targets `{test['unique_target_count']:,}` vs "
        f"`{validation['unique_target_count']:,}`, unique pairs `{test['unique_pair_count']:,}` vs "
        f"`{validation['unique_pair_count']:,}`."
    )
    lines.append("")
    lines.append("## Direct Transaction Drift")
    lines.append("")
    top_category = category_rows[0]
    lines.append(
        f"- Largest categorical share shift: `{top_category['column']} = {top_category['value']}` moved from "
        f"`{top_category['validation_share']:.4f}` in validation to `{top_category['test_share']:.4f}` in test."
    )
    ach_row = next((row for row in category_rows if row["column"] == "payment_format" and row["value"] == "ACH"), None)
    if ach_row is not None:
        lines.append(
            f"- `payment_format = ACH` increased from `{ach_row['validation_share']:.4f}` in validation to "
            f"`{ach_row['test_share']:.4f}` in test."
        )
    cross_bank_delta = test["flag_rates"]["is_cross_bank"] - validation["flag_rates"]["is_cross_bank"]
    lines.append(
        f"- `is_cross_bank` rate increased by `{cross_bank_delta:.4f}` absolute share points from validation to test."
    )
    abs_diff_row = next(row for row in numeric_rows if row["column"] == "absolute_amount_difference")
    lines.append(
        f"- Mean `absolute_amount_difference` increased from `{abs_diff_row['validation_mean']:.2f}` to "
        f"`{abs_diff_row['test_mean']:.2f}`."
    )
    log_paid_row = next(row for row in numeric_rows if row["column"] == "log_amount_paid")
    lines.append(
        f"- Mean `log_amount_paid` increased from `{log_paid_row['validation_mean']:.4f}` to "
        f"`{log_paid_row['test_mean']:.4f}`."
    )
    lines.append("")
    lines.append("## Node-State Drift")
    lines.append("")
    source_repeat = next(row for row in node_rows if row["role"] == "source" and row["column"] == "prior_outbound_repeat_counterparty_tx_fraction")
    source_recency = next(row for row in node_rows if row["role"] == "source" and row["column"] == "prior_outbound_seconds_since_previous_tx_clean")
    target_total = next(row for row in node_rows if row["role"] == "target" and row["column"] == "prior_total_tx_count")
    target_1d = next(row for row in node_rows if row["role"] == "target" and row["column"] == "prior_outbound_1d_tx_count")
    lines.append(
        f"- Source accounts on the test day are less repeat-pattern-heavy: "
        f"`prior_outbound_repeat_counterparty_tx_fraction` moved from `{source_repeat['validation_mean']:.4f}` "
        f"to `{source_repeat['test_mean']:.4f}`."
    )
    lines.append(
        f"- Source outbound recency is much longer on the test day: "
        f"`prior_outbound_seconds_since_previous_tx_clean` moved from `{source_recency['validation_mean']:.2f}` "
        f"to `{source_recency['test_mean']:.2f}`."
    )
    lines.append(
        f"- Target accounts on the test day are far more hub-like: "
        f"`prior_total_tx_count` moved from `{target_total['validation_mean']:.2f}` to `{target_total['test_mean']:.2f}`."
    )
    lines.append(
        f"- The same target-side pattern appears in recent outbound activity: "
        f"`prior_outbound_1d_tx_count` moved from `{target_1d['validation_mean']:.2f}` to `{target_1d['test_mean']:.2f}`."
    )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append(
        "- The test day is not just a noisier version of validation. It is a different operating regime: lower prevalence, "
        "more total traffic, more entities and pairs, and materially different source/target behavioral context."
    )
    lines.append(
        "- That regime shift is large enough to hurt both the graph-off control and the self-loop GNN, so the current transfer problem "
        "should not be framed as a pure GNN failure."
    )
    lines.append(
        "- The source-side drift suggests the model sees fewer clean repeat patterns on the test day. The target-side drift suggests "
        "the test day includes much more interaction with already-active hub-like destination accounts."
    )
    lines.append(
        "- In business terms, `2022-09-09` looks less like a continuation of the validation days and more like a denser, more hub-driven "
        "transaction day with a lower event yield."
    )
    lines.append("")
    lines.append("## Practical Conclusion")
    lines.append("")
    lines.append(
        "- The next investigation should focus on split transfer and day-level regime differences before further GNN architecture changes."
    )
    lines.append(
        "- A good next step would be to compare multiple adjacent validation/test day choices or to build a slightly broader debug slice "
        "so the first graph benchmark is not dominated by one unusually shifted day."
    )
    lines.append("")
    lines.append("## Day-Level Counts")
    lines.append("")
    for day in sorted(day_summary):
        entry = day_summary[day]
        lines.append(
            f"- `{day}` (`{entry['split_name']}`): rows `{entry['row_count']:,}`, positives `{entry['positive_count']:,}`, "
            f"positive rate `{entry['positive_rate']:.6f}`, unique sources `{entry['unique_source_count']:,}`, "
            f"unique targets `{entry['unique_target_count']:,}`, unique pairs `{entry['unique_pair_count']:,}`."
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    export_dir: Path = args.export_dir
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    split_manifest = load_json(export_dir / "split_manifest.json")
    scored_day_split_names = dict(split_manifest["scored_day_split_names"])

    day_transaction_summary, split_transaction_summary = summarize_transaction_side(export_dir, scored_day_split_names)
    day_node_summary, split_node_summary = summarize_node_side(export_dir, scored_day_split_names)

    validation = split_transaction_summary["validation"]
    test = split_transaction_summary["test"]
    category_rows = category_shift_rows(
        validation_counts=validation["categorical_counts"],
        test_counts=test["categorical_counts"],
        validation_rows=validation["row_count"],
        test_rows=test["row_count"],
    )
    numeric_rows = numeric_drift_rows(validation["numeric"], test["numeric"])
    node_rows = node_drift_rows(split_node_summary["validation"], split_node_summary["test"])

    gnn_suite_summary = read_optional_json(args.gnn_suite_summary)
    graph_off_metrics = read_optional_json(args.graph_off_metrics)

    machine_summary = {
        "export_dir": str(export_dir),
        "day_transaction_summary": day_transaction_summary,
        "split_transaction_summary": split_transaction_summary,
        "day_node_summary": day_node_summary,
        "split_node_summary": split_node_summary,
        "top_category_shifts": category_rows[:20],
        "top_numeric_mean_shifts": numeric_rows[:20],
        "top_node_mean_shifts": node_rows[:20],
        "context": {
            "gnn_suite_summary_path": str(args.gnn_suite_summary) if args.gnn_suite_summary.is_file() else None,
            "graph_off_metrics_path": str(args.graph_off_metrics) if args.graph_off_metrics.is_file() else None,
        },
    }
    (output_dir / "day_drift_summary.json").write_text(
        json.dumps(machine_summary, indent=2) + "\n",
        encoding="utf-8",
    )

    write_csv(
        output_dir / "category_shifts.csv",
        category_rows,
        ["column", "value", "validation_share", "test_share", "share_delta", "abs_share_delta"],
    )
    write_csv(
        output_dir / "numeric_feature_drift.csv",
        numeric_rows,
        ["column", "validation_mean", "test_mean", "mean_delta", "mean_ratio"],
    )
    write_csv(
        output_dir / "node_feature_drift.csv",
        node_rows,
        ["role", "column", "validation_mean", "test_mean", "mean_delta", "mean_ratio"],
    )

    report = build_report(
        day_summary=day_transaction_summary,
        split_transaction_summary=split_transaction_summary,
        split_node_summary=split_node_summary,
        category_rows=category_rows,
        numeric_rows=numeric_rows,
        node_rows=node_rows,
        gnn_suite_summary=gnn_suite_summary,
        graph_off_metrics=graph_off_metrics,
    )
    (output_dir / "drift_report.md").write_text(report + "\n", encoding="utf-8")

    print("GNN debug day drift analysis completed.")
    print(f"Output directory: {output_dir}")
    print(f"Validation rows: {validation['row_count']:,}, positives: {validation['positive_count']:,}, rate: {validation['positive_rate']:.6f}")
    print(f"Test rows: {test['row_count']:,}, positives: {test['positive_count']:,}, rate: {test['positive_rate']:.6f}")
    print(f"Top category shift: {category_rows[0]['column']}={category_rows[0]['value']} delta={category_rows[0]['share_delta']:.6f}")


if __name__ == "__main__":
    main()
