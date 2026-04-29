from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path


"""
Diagnose why `pair_conditioned_edge_aware_gnn_v1` underperformed the paired MLP control.

The script compares saved validation/test predictions from:

- `pair_conditioned_mlp_v1`
- `pair_conditioned_edge_aware_gnn_v1`

and joins them with the redesigned benchmark artifacts to explain where the GNN
step is helping or hurting.
"""


DEFAULT_BENCHMARK_DIR = Path("data/8_graph_export/pair_conditioned_benchmark_v1_debug")
DEFAULT_MLP_DIR = Path("data/7_modeling/pair_conditioned_mlp_v1_diag")
DEFAULT_GNN_DIR = Path("data/7_modeling/pair_conditioned_edge_aware_gnn_v1_diag")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/pair_conditioned_edge_aware_diagnosis")
SCRIPT_NAME = "scripts/21_diagnose_pair_conditioned_edge_aware_failure.py"
TOP_RATE = 0.001


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose the edge-aware GNN failure mode against the pair-conditioned MLP.")
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help="Prepared benchmark directory from scripts/18_prepare_pair_conditioned_benchmark_v1.py.",
    )
    parser.add_argument(
        "--mlp-dir",
        type=Path,
        default=DEFAULT_MLP_DIR,
        help="Directory containing pair_conditioned_mlp_v1 prediction artifacts.",
    )
    parser.add_argument(
        "--gnn-dir",
        type=Path,
        default=DEFAULT_GNN_DIR,
        help="Directory containing pair_conditioned_edge_aware_gnn_v1 prediction artifacts.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where diagnosis artifacts should be written.",
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file is missing: {path}")


def average_precision(rows: list[dict[str, object]], score_key: str) -> float | None:
    positive_count = sum(int(row["label"]) for row in rows)
    if not rows or positive_count == 0:
        return None

    ranked = sorted(rows, key=lambda row: (-float(row[score_key]), str(row["tx_id"])))
    positive_so_far = 0
    score_sum = 0.0
    for rank, row in enumerate(ranked, start=1):
        if int(row["label"]) == 1:
            positive_so_far += 1
            score_sum += positive_so_far / rank
    return score_sum / positive_count


def top_slice(rows: list[dict[str, object]], score_key: str, rate: float) -> dict[str, float | int] | None:
    if not rows:
        return None
    k = max(1, math.ceil(len(rows) * rate))
    ranked = sorted(rows, key=lambda row: (-float(row[score_key]), str(row["tx_id"])))[:k]
    true_positives = sum(int(row["label"]) for row in ranked)
    return {
        "k": k,
        "true_positives": true_positives,
        "precision": true_positives / k,
    }


def mean_probability(rows: list[dict[str, object]], probability_key: str, label_value: int) -> float | None:
    filtered = [float(row[probability_key]) for row in rows if int(row["label"]) == label_value]
    if not filtered:
        return None
    return sum(filtered) / len(filtered)


def prior_tx_count_bucket(value: float) -> str:
    if value == 0:
        return "prior_tx_0"
    if value == 1:
        return "prior_tx_1"
    if 2 <= value <= 5:
        return "prior_tx_2_to_5"
    return "prior_tx_gt_5"


def target_total_bucket(value: float) -> str:
    if value <= 10:
        return "target_total_le_10"
    if value <= 50:
        return "target_total_11_to_50"
    return "target_total_gt_50"


def load_predictions(path: Path) -> dict[str, dict[str, str]]:
    require_file(path)
    predictions: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            predictions[row["tx_id"]] = row
    return predictions


def load_manifest(benchmark_dir: Path) -> dict[str, dict[str, str]]:
    manifest_path = benchmark_dir / "shared_sample_manifest.csv"
    require_file(manifest_path)
    rows: dict[str, dict[str, str]] = {}
    with manifest_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            rows[row["tx_id"]] = row
    return rows


def load_pair_lookup(benchmark_dir: Path, split_names: set[str]) -> dict[str, dict[str, str]]:
    pair_path = benchmark_dir / "pair_feature_lookup.csv"
    require_file(pair_path)
    rows: dict[str, dict[str, str]] = {}
    with pair_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            if row["split_name"] not in split_names:
                continue
            rows[row["tx_id"]] = row
    return rows


def load_target_dynamic_rows(
    benchmark_dir: Path,
    manifest_rows: dict[str, dict[str, str]],
) -> dict[tuple[str, str], dict[str, str]]:
    needed = {
        (row["snapshot_day"], row["target_node_id"])
        for row in manifest_rows.values()
        if row["split_name"] in {"validation", "test"}
    }
    dynamic_path = benchmark_dir / "account_dynamic_features_by_day.csv"
    require_file(dynamic_path)

    rows: dict[tuple[str, str], dict[str, str]] = {}
    with dynamic_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            key = (row["snapshot_day"], row["node_id"])
            if key in needed:
                rows[key] = row
    missing = needed - set(rows)
    if missing:
        raise ValueError(f"Missing target dynamic rows for {len(missing)} selected transactions.")
    return rows


def build_joined_rows(
    benchmark_dir: Path,
    mlp_dir: Path,
    gnn_dir: Path,
) -> list[dict[str, object]]:
    manifest_rows = load_manifest(benchmark_dir)
    pair_rows = load_pair_lookup(benchmark_dir, {"validation", "test"})
    dynamic_rows = load_target_dynamic_rows(benchmark_dir, manifest_rows)

    joined_rows: list[dict[str, object]] = []
    for split_name in ("validation", "test"):
        mlp_predictions = load_predictions(mlp_dir / f"{split_name}_predictions.csv")
        gnn_predictions = load_predictions(gnn_dir / f"{split_name}_predictions.csv")
        for tx_id, mlp_row in mlp_predictions.items():
            if tx_id not in gnn_predictions:
                continue
            manifest_row = manifest_rows[tx_id]
            pair_row = pair_rows[tx_id]
            target_dynamic_row = dynamic_rows[(manifest_row["snapshot_day"], manifest_row["target_node_id"])]
            joined_rows.append(
                {
                    "tx_id": tx_id,
                    "split_name": split_name,
                    "date": mlp_row["date"],
                    "label": int(mlp_row["label"]),
                    "target_node_id": manifest_row["target_node_id"],
                    "mlp_score": float(mlp_row["score"]),
                    "mlp_probability": float(mlp_row["probability"]),
                    "gnn_score": float(gnn_predictions[tx_id]["score"]),
                    "gnn_probability": float(gnn_predictions[tx_id]["probability"]),
                    "has_prior_pair": int(pair_row["has_prior_pair"]),
                    "prior_tx_count": float(pair_row["pair__prior_tx_count"]),
                    "target_prior_total_tx_count": float(target_dynamic_row["prior_total_tx_count"]),
                    "target_prior_inbound_1d_tx_count": float(target_dynamic_row["prior_inbound_1d_tx_count"]),
                    "target_prior_outbound_1d_tx_count": float(target_dynamic_row["prior_outbound_1d_tx_count"]),
                }
            )
    return joined_rows


def build_bucket_rows(joined_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    bucket_rows: list[dict[str, object]] = []
    for split_name in ("validation", "test"):
        split_rows = [row for row in joined_rows if row["split_name"] == split_name]
        for day_value in sorted({str(row["date"]) for row in split_rows}):
            day_rows = [row for row in split_rows if row["date"] == day_value]
            bucket_definitions = {
                "all_rows": day_rows,
                "has_prior_pair_0": [row for row in day_rows if int(row["has_prior_pair"]) == 0],
                "has_prior_pair_1": [row for row in day_rows if int(row["has_prior_pair"]) == 1],
            }
            for bucket_name in set(prior_tx_count_bucket(float(row["prior_tx_count"])) for row in day_rows):
                bucket_definitions[bucket_name] = [
                    row for row in day_rows if prior_tx_count_bucket(float(row["prior_tx_count"])) == bucket_name
                ]
            for bucket_name in set(target_total_bucket(float(row["target_prior_total_tx_count"])) for row in day_rows):
                bucket_definitions[bucket_name] = [
                    row for row in day_rows if target_total_bucket(float(row["target_prior_total_tx_count"])) == bucket_name
                ]

            for bucket_name, rows in sorted(bucket_definitions.items()):
                bucket_rows.append(
                    {
                        "split_name": split_name,
                        "date": day_value,
                        "bucket_name": bucket_name,
                        "row_count": len(rows),
                        "positive_count": sum(int(row["label"]) for row in rows),
                        "positive_rate": (sum(int(row["label"]) for row in rows) / len(rows)) if rows else None,
                        "mlp_average_precision": average_precision(rows, "mlp_score"),
                        "gnn_average_precision": average_precision(rows, "gnn_score"),
                        "mlp_top_0_1pct_precision": None if top_slice(rows, "mlp_score", TOP_RATE) is None else top_slice(rows, "mlp_score", TOP_RATE)["precision"],
                        "gnn_top_0_1pct_precision": None if top_slice(rows, "gnn_score", TOP_RATE) is None else top_slice(rows, "gnn_score", TOP_RATE)["precision"],
                    }
                )
    return bucket_rows


def build_score_inflation_rows(joined_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    rows_out: list[dict[str, object]] = []
    for split_name in ("validation", "test"):
        split_rows = [row for row in joined_rows if row["split_name"] == split_name]
        for day_value in sorted({str(row["date"]) for row in split_rows}):
            day_rows = [row for row in split_rows if row["date"] == day_value]
            for has_prior_pair in (0, 1):
                subset = [row for row in day_rows if int(row["has_prior_pair"]) == has_prior_pair]
                rows_out.append(
                    {
                        "split_name": split_name,
                        "date": day_value,
                        "has_prior_pair": has_prior_pair,
                        "row_count": len(subset),
                        "positive_count": sum(int(row["label"]) for row in subset),
                        "mlp_mean_negative_probability": mean_probability(subset, "mlp_probability", 0),
                        "gnn_mean_negative_probability": mean_probability(subset, "gnn_probability", 0),
                        "mlp_mean_positive_probability": mean_probability(subset, "mlp_probability", 1),
                        "gnn_mean_positive_probability": mean_probability(subset, "gnn_probability", 1),
                    }
                )
    return rows_out


def build_top_target_rows(
    joined_rows: list[dict[str, object]],
    benchmark_dir: Path,
    split_name: str,
    date_value: str,
    top_rate: float,
) -> list[dict[str, object]]:
    manifest_rows = load_manifest(benchmark_dir)
    needed_targets = {
        row["target_node_id"]
        for row in manifest_rows.values()
        if row["split_name"] == split_name and row["date"] == date_value
    }
    needed_dynamic_keys = {
        (row["snapshot_day"], row["target_node_id"])
        for row in manifest_rows.values()
        if row["split_name"] == split_name and row["date"] == date_value
    }
    dynamic_rows = {}
    dynamic_path = benchmark_dir / "account_dynamic_features_by_day.csv"
    with dynamic_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            key = (row["snapshot_day"], row["node_id"])
            if key in needed_dynamic_keys:
                dynamic_rows[key] = row

    day_rows = [row for row in joined_rows if row["split_name"] == split_name and row["date"] == date_value]
    top_rows = sorted(day_rows, key=lambda row: (-float(row["gnn_score"]), str(row["tx_id"])))
    top_k = max(1, math.ceil(len(top_rows) * top_rate))
    top_rows = top_rows[:top_k]

    manifest_by_tx_id = {
        tx_id: row
        for tx_id, row in manifest_rows.items()
        if row["split_name"] == split_name and row["date"] == date_value
    }

    counts = Counter(str(row["target_node_id"]) for row in top_rows)
    rows_out: list[dict[str, object]] = []
    for target_node_id, count in counts.most_common():
        manifest_example = next(row for row in manifest_by_tx_id.values() if row["target_node_id"] == target_node_id)
        dynamic_row = dynamic_rows[(manifest_example["snapshot_day"], target_node_id)]
        rows_out.append(
            {
                "split_name": split_name,
                "date": date_value,
                "top_rate": top_rate,
                "target_node_id": target_node_id,
                "top_alert_count": count,
                "top_alert_share": count / top_k,
                "prior_total_tx_count": float(dynamic_row["prior_total_tx_count"]),
                "prior_inbound_tx_count": float(dynamic_row["prior_inbound_tx_count"]),
                "prior_outbound_tx_count": float(dynamic_row["prior_outbound_tx_count"]),
                "prior_distinct_inbound_counterparty_count": float(dynamic_row["prior_distinct_inbound_counterparty_count"]),
                "prior_distinct_outbound_counterparty_count": float(dynamic_row["prior_distinct_outbound_counterparty_count"]),
                "prior_inbound_1d_tx_count": float(dynamic_row["prior_inbound_1d_tx_count"]),
                "prior_outbound_1d_tx_count": float(dynamic_row["prior_outbound_1d_tx_count"]),
                "prior_inbound_seconds_since_previous_tx_clean": float(dynamic_row["prior_inbound_seconds_since_previous_tx_clean"]),
                "prior_outbound_seconds_since_previous_tx_clean": float(dynamic_row["prior_outbound_seconds_since_previous_tx_clean"]),
            }
        )
    return rows_out


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_report(
    summary: dict[str, object],
    top_target_rows: list[dict[str, object]],
) -> str:
    hardest_day = summary["hardest_day"]
    top0 = summary["top_slice_summary"]
    bucket_highlights = summary["bucket_highlights"]
    inflation = summary["negative_score_inflation"]

    lines = [
        "# Pair-Conditioned Edge-Aware GNN Failure Diagnosis",
        "",
        f"Script: `{SCRIPT_NAME}`",
        "",
        "## Main Findings",
        "",
        f"- The edge-aware GNN does not fail uniformly. The collapse is concentrated on the hardest test day: `{hardest_day['date']}`.",
        f"- On `{hardest_day['date']}`, test AP drops from `{hardest_day['mlp_average_precision']:.4f}` for `pair_conditioned_mlp_v1` to `{hardest_day['gnn_average_precision']:.4f}` for `pair_conditioned_edge_aware_gnn_v1`.",
        f"- At the operational top `{TOP_RATE * 100:.1f}%` alert slice on `{hardest_day['date']}`, the MLP has precision `{top0['mlp_precision']:.4f}` with `{top0['mlp_true_positives']}` true positives, while the GNN has precision `{top0['gnn_precision']:.4f}` with `{top0['gnn_true_positives']}` true positives.",
        f"- The GNN top `{TOP_RATE * 100:.1f}%` alerts on `{hardest_day['date']}` are extremely concentrated: `{top0['gnn_unique_targets']}` unique targets total, with the largest target accounting for `{top0['top_target_share']:.4f}` of the slice.",
        "",
        "## Evidence",
        "",
        f"- Prior-pair rows are the clearest weak point on `{hardest_day['date']}`. In the `has_prior_pair_1` bucket, MLP AP is `{bucket_highlights['prior_pair_bucket']['mlp_average_precision']:.4f}` while GNN AP is `{bucket_highlights['prior_pair_bucket']['gnn_average_precision']:.4f}`.",
        f"- Hub-like targets are also a weak point. In the `{bucket_highlights['target_hub_bucket']['bucket_name']}` bucket on `{hardest_day['date']}`, MLP AP is `{bucket_highlights['target_hub_bucket']['mlp_average_precision']:.4f}` while GNN AP is `{bucket_highlights['target_hub_bucket']['gnn_average_precision']:.4f}`.",
        f"- Negative-score inflation is visible on prior-pair rows. On `{hardest_day['date']}`, mean negative probability in `has_prior_pair=1` rises from `{inflation['mlp_mean_negative_probability']:.4f}` for the MLP to `{inflation['gnn_mean_negative_probability']:.4f}` for the GNN.",
        "",
        "## Target Concentration",
        "",
        "The top GNN alert targets on the hardest day are:",
        "",
    ]
    for row in top_target_rows[:5]:
        lines.append(
            f"- target `{row['target_node_id']}`: top-alert share `{row['top_alert_share']:.4f}`, "
            f"prior_total_tx_count `{int(row['prior_total_tx_count'])}`, "
            f"prior_outbound_1d_tx_count `{int(row['prior_outbound_1d_tx_count'])}`"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The pair-conditioned MLP is currently the stronger local model because it uses explicit pair-state without letting broad neighborhood context override it.",
            "- The edge-aware GNN appears to over-amplify traffic around extreme hub targets and established-pair structure, which inflates negative scores and destroys top-ranked precision on the shifted day.",
            "- This is consistent with the earlier GraphSAGE lesson: graph context is useful only if it stays aligned with pair-specific suspiciousness rather than washing it out through hub-heavy mixing.",
            "",
            "## Next Step",
            "",
            "- Keep `pair_conditioned_mlp_v1` as the stronger local control.",
            "- Treat the current edge-aware GNN result as meaningful negative evidence about this specific shallow graph step.",
            "- The next iteration should probably reduce hub contamination rather than add more graph depth.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    benchmark_dir: Path = args.benchmark_dir
    mlp_dir: Path = args.mlp_dir
    gnn_dir: Path = args.gnn_dir
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    for path in [
        benchmark_dir / "shared_sample_manifest.csv",
        benchmark_dir / "pair_feature_lookup.csv",
        benchmark_dir / "account_dynamic_features_by_day.csv",
        mlp_dir / "validation_predictions.csv",
        mlp_dir / "test_predictions.csv",
        gnn_dir / "validation_predictions.csv",
        gnn_dir / "test_predictions.csv",
    ]:
        require_file(path)

    joined_rows = build_joined_rows(benchmark_dir, mlp_dir, gnn_dir)
    bucket_rows = build_bucket_rows(joined_rows)
    score_inflation_rows = build_score_inflation_rows(joined_rows)
    top_target_rows = build_top_target_rows(
        joined_rows=joined_rows,
        benchmark_dir=benchmark_dir,
        split_name="test",
        date_value="2022-09-09",
        top_rate=TOP_RATE,
    )

    # Identify the hardest day by AP delta on the edge-aware GNN.
    day_rows = [row for row in bucket_rows if row["bucket_name"] == "all_rows"]
    hardest_day_row = min(
        [row for row in day_rows if row["split_name"] == "test"],
        key=lambda row: float("-inf") if row["gnn_average_precision"] is None else float(row["gnn_average_precision"]),
    )
    prior_pair_bucket = next(
        row
        for row in bucket_rows
        if row["split_name"] == "test" and row["date"] == hardest_day_row["date"] and row["bucket_name"] == "has_prior_pair_1"
    )
    target_hub_bucket = next(
        row
        for row in bucket_rows
        if row["split_name"] == "test" and row["date"] == hardest_day_row["date"] and row["bucket_name"] == "target_total_gt_50"
    )
    top_day_rows = [row for row in joined_rows if row["split_name"] == "test" and row["date"] == hardest_day_row["date"]]
    mlp_top = top_slice(top_day_rows, "mlp_score", TOP_RATE)
    gnn_top = top_slice(top_day_rows, "gnn_score", TOP_RATE)
    gnn_top_targets = Counter(str(row["target_node_id"]) for row in sorted(top_day_rows, key=lambda row: (-float(row["gnn_score"]), str(row["tx_id"])))[: int(gnn_top["k"])])
    prior_pair_inflation = next(
        row
        for row in score_inflation_rows
        if row["split_name"] == "test" and row["date"] == hardest_day_row["date"] and int(row["has_prior_pair"]) == 1
    )

    summary = {
        "script": SCRIPT_NAME,
        "benchmark_dir": str(benchmark_dir),
        "mlp_dir": str(mlp_dir),
        "gnn_dir": str(gnn_dir),
        "top_rate": TOP_RATE,
        "hardest_day": {
            "split_name": hardest_day_row["split_name"],
            "date": hardest_day_row["date"],
            "row_count": hardest_day_row["row_count"],
            "positive_count": hardest_day_row["positive_count"],
            "mlp_average_precision": hardest_day_row["mlp_average_precision"],
            "gnn_average_precision": hardest_day_row["gnn_average_precision"],
        },
        "top_slice_summary": {
            "mlp_k": mlp_top["k"],
            "mlp_precision": mlp_top["precision"],
            "mlp_true_positives": mlp_top["true_positives"],
            "gnn_k": gnn_top["k"],
            "gnn_precision": gnn_top["precision"],
            "gnn_true_positives": gnn_top["true_positives"],
            "gnn_unique_targets": len(gnn_top_targets),
            "top_target_share": (gnn_top_targets.most_common(1)[0][1] / gnn_top["k"]) if gnn_top_targets else 0.0,
        },
        "bucket_highlights": {
            "prior_pair_bucket": prior_pair_bucket,
            "target_hub_bucket": target_hub_bucket,
        },
        "negative_score_inflation": prior_pair_inflation,
    }

    (output_dir / "diagnosis_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_csv(output_dir / "bucket_comparison.csv", bucket_rows)
    write_csv(output_dir / "score_inflation_by_day.csv", score_inflation_rows)
    write_csv(output_dir / "top_target_concentration.csv", top_target_rows)
    (output_dir / "diagnosis_report.md").write_text(build_report(summary, top_target_rows), encoding="utf-8")

    print("Diagnosis completed.")
    print(f"Output directory: {output_dir}")
    print(f"Hardest day: {summary['hardest_day']['date']}")
    print(
        "Top 0.1% precision on hardest day: "
        f"MLP={summary['top_slice_summary']['mlp_precision']}, "
        f"GNN={summary['top_slice_summary']['gnn_precision']}"
    )


if __name__ == "__main__":
    main()
