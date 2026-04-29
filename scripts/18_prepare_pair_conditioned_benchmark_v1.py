from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path


"""
Prepare the redesigned benchmark for the next pair-conditioned GNN candidate.

This script is intentionally benchmark-first. It reuses the existing
`graph_export_v1` contract, then adds only the extra artifacts needed for the
next phase:

- a shared sample manifest reused across compared models
- a per-transaction pair-feature lookup with explicit `has_prior_pair`
- benchmark-level metadata and validation reports

The benchmark window is the redesigned debug slice agreed in the GNN plan:

- train: 2022-09-04 to 2022-09-06
- validation: 2022-09-07 to 2022-09-08
- test: 2022-09-09 to 2022-09-10
"""


DEFAULT_OUTPUT_DIR = Path("data/8_graph_export/pair_conditioned_benchmark_v1_debug")
DEFAULT_DEBUG_START_DAY = "2022-09-04"
DEFAULT_DEBUG_DAYS = 7
DEFAULT_SAMPLE_SEED = 2026
DEFAULT_SPLIT_LIMITS = {
    "train": 150_000,
    "validation": 100_000,
    "test": 100_000,
}

SCRIPT_NAME = "scripts/18_prepare_pair_conditioned_benchmark_v1.py"
EXPORT_SCRIPT = Path("scripts/12_export_graph_v1.py")
VALIDATOR_SCRIPT = Path("scripts/13_validate_graph_export_v1.py")

REQUESTED_SPLITS = ("train", "validation", "test")
PAIR_EDGE_KEY_COLUMNS = ("snapshot_day", "source_node_id", "target_node_id")

SAMPLE_MANIFEST_FIELDS = [
    "split_name",
    "date",
    "snapshot_day",
    "tx_id",
    "row_number",
    "timestamp",
    "source_node_id",
    "target_node_id",
    "is_laundering",
    "sample_rank",
]


@dataclass
class SampledTransaction:
    split_name: str
    date: str
    snapshot_day: str
    tx_id: str
    row_number: int
    timestamp: str
    source_node_id: str
    target_node_id: str
    is_laundering: int
    has_prior_pair: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the redesigned benchmark artifacts for pair-conditioned GNN experiments."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where the benchmark export and preparation artifacts should live.",
    )
    parser.add_argument(
        "--debug-start-day",
        type=str,
        default=DEFAULT_DEBUG_START_DAY,
        help="First day of the redesigned benchmark export window.",
    )
    parser.add_argument(
        "--debug-days",
        type=int,
        default=DEFAULT_DEBUG_DAYS,
        help="Number of contiguous scored days in the redesigned benchmark window.",
    )
    parser.add_argument(
        "--train-limit",
        type=int,
        default=DEFAULT_SPLIT_LIMITS["train"],
        help="Shared sampled row cap for the train split. Use 0 or a negative value to keep all rows.",
    )
    parser.add_argument(
        "--validation-limit",
        type=int,
        default=DEFAULT_SPLIT_LIMITS["validation"],
        help="Shared sampled row cap for the validation split. Use 0 or a negative value to keep all rows.",
    )
    parser.add_argument(
        "--test-limit",
        type=int,
        default=DEFAULT_SPLIT_LIMITS["test"],
        help="Shared sampled row cap for the test split. Use 0 or a negative value to keep all rows.",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=DEFAULT_SAMPLE_SEED,
        help="Seed used for the shared deterministic reservoir sampling manifest.",
    )
    parser.add_argument(
        "--force-reexport",
        action="store_true",
        help="Always rerun the base graph export even if a matching export already exists.",
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file is missing: {path}")


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_day(raw_day: str) -> date:
    return date.fromisoformat(raw_day)


def iter_days(start_day: str, day_count: int) -> list[str]:
    start = parse_day(start_day)
    return [(start + timedelta(days=offset)).isoformat() for offset in range(day_count)]


def benchmark_split_days(days: list[str]) -> dict[str, list[str]]:
    split_days = {"train": [], "validation": [], "test": []}
    for day_value in days:
        if "2022-09-01" <= day_value <= "2022-09-06":
            split_days["train"].append(day_value)
        elif "2022-09-07" <= day_value <= "2022-09-08":
            split_days["validation"].append(day_value)
        elif "2022-09-09" <= day_value <= "2022-09-10":
            split_days["test"].append(day_value)
        else:
            raise ValueError(f"Requested benchmark day is outside the locked benchmark window: {day_value}")
    return split_days


def export_matches_request(output_dir: Path, debug_start_day: str, debug_days: int) -> bool:
    metadata_path = output_dir / "metadata.json"
    feature_schema_path = output_dir / "feature_schema.json"
    split_manifest_path = output_dir / "split_manifest.json"
    debug_subset_manifest_path = output_dir / "debug_subset_manifest.json"

    required = [metadata_path, feature_schema_path, split_manifest_path, debug_subset_manifest_path]
    if not all(path.is_file() for path in required):
        return False

    metadata = load_json(metadata_path)
    debug_subset_manifest = load_json(debug_subset_manifest_path)
    expected_days = iter_days(debug_start_day, debug_days)

    return (
        str(metadata.get("debug_start_day")) == debug_start_day
        and int(metadata.get("debug_days", -1)) == debug_days
        and list(debug_subset_manifest.get("scored_days", [])) == expected_days
    )


def run_python_script(script_path: Path, arguments: list[str]) -> None:
    command = [sys.executable, str(script_path), *arguments]
    subprocess.run(command, check=True)


def ensure_export_ready(args: argparse.Namespace) -> tuple[bool, dict[str, object], dict[str, object], dict[str, object], dict[str, object]]:
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    export_reused = export_matches_request(output_dir, args.debug_start_day, args.debug_days) and not args.force_reexport
    if export_reused:
        print("Reusing existing redesigned export window.")
    else:
        print("Running the base graph exporter for the redesigned benchmark window...")
        run_python_script(
            EXPORT_SCRIPT,
            [
                "--debug-start-day",
                args.debug_start_day,
                "--debug-days",
                str(args.debug_days),
                "--output-dir",
                str(output_dir),
            ],
        )

    print("Validating the base export...")
    run_python_script(VALIDATOR_SCRIPT, ["--export-dir", str(output_dir)])

    feature_schema = load_json(output_dir / "feature_schema.json")
    split_manifest = load_json(output_dir / "split_manifest.json")
    debug_subset_manifest = load_json(output_dir / "debug_subset_manifest.json")
    validation_report = load_json(output_dir / "validation_report_recomputed.json")
    if not bool(validation_report["passed"]):
        raise ValueError("The base graph export did not pass validation; benchmark preparation cannot continue.")

    return export_reused, feature_schema, split_manifest, debug_subset_manifest, validation_report


def next_csv_row(reader: csv.DictReader) -> dict[str, str] | None:
    try:
        return next(reader)
    except StopIteration:
        return None


def prefixed_pair_columns(pair_edge_columns: list[str]) -> list[str]:
    return [f"pair__{column}" for column in pair_edge_columns if column not in PAIR_EDGE_KEY_COLUMNS]


def zero_pair_payload(pair_edge_columns: list[str]) -> dict[str, str]:
    payload: dict[str, str] = {}
    for column in pair_edge_columns:
        if column in PAIR_EDGE_KEY_COLUMNS:
            continue
        payload[f"pair__{column}"] = "0"
    return payload


def reservoir_add(
    reservoir: list[SampledTransaction],
    sample: SampledTransaction,
    limit: int | None,
    seen_count: int,
    rng: random.Random,
) -> None:
    if limit is None:
        reservoir.append(sample)
        return

    if len(reservoir) < limit:
        reservoir.append(sample)
        return

    replacement_index = rng.randint(0, seen_count - 1)
    if replacement_index < limit:
        reservoir[replacement_index] = sample


def load_pair_rows_for_day(
    requested_day: str,
    pair_reader: csv.DictReader,
    buffered_row: dict[str, str] | None,
) -> tuple[dict[tuple[str, str], dict[str, str]], dict[str, str] | None]:
    day_pairs: dict[tuple[str, str], dict[str, str]] = {}
    row = buffered_row

    while row is not None and row["snapshot_day"] < requested_day:
        row = next_csv_row(pair_reader)

    while row is not None and row["snapshot_day"] == requested_day:
        key = (row["source_node_id"], row["target_node_id"])
        day_pairs[key] = row
        row = next_csv_row(pair_reader)

    return day_pairs, row


def summarize_pair_coverage(
    matched_rows_by_split: dict[str, int],
    row_counts_by_split: dict[str, int],
    matched_rows_by_day: dict[str, int],
    row_counts_by_day: dict[str, int],
) -> tuple[dict[str, dict[str, float | int]], dict[str, dict[str, float | int]]]:
    split_summary: dict[str, dict[str, float | int]] = {}
    day_summary: dict[str, dict[str, float | int]] = {}

    for split_name, total_rows in row_counts_by_split.items():
        matched_rows = matched_rows_by_split.get(split_name, 0)
        split_summary[split_name] = {
            "matched_rows": matched_rows,
            "coverage_rate": (matched_rows / total_rows) if total_rows else 0.0,
        }

    for day_value, total_rows in row_counts_by_day.items():
        matched_rows = matched_rows_by_day.get(day_value, 0)
        day_summary[day_value] = {
            "matched_rows": matched_rows,
            "coverage_rate": (matched_rows / total_rows) if total_rows else 0.0,
        }

    return split_summary, day_summary


def main() -> None:
    args = parse_args()
    if args.debug_days <= 0:
        raise ValueError("--debug-days must be positive.")

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    expected_days = iter_days(args.debug_start_day, args.debug_days)
    expected_split_days = benchmark_split_days(expected_days)

    export_reused, feature_schema, split_manifest, debug_subset_manifest, validation_report = ensure_export_ready(args)

    if list(debug_subset_manifest["scored_days"]) != expected_days:
        raise ValueError("The prepared export does not contain the requested redesigned benchmark days.")

    export_tables = feature_schema["tables"]
    scored_transactions_path = output_dir / export_tables["scored_transactions"]["path"]
    pair_edges_path = output_dir / export_tables["account_pair_edges_by_day"]["path"]
    require_file(scored_transactions_path)
    require_file(pair_edges_path)

    pair_edge_columns = list(export_tables["account_pair_edges_by_day"]["columns"])
    pair_lookup_fields = [
        "tx_id",
        "row_number",
        "timestamp",
        "date",
        "split_name",
        "snapshot_day",
        "source_node_id",
        "target_node_id",
        "has_prior_pair",
        *prefixed_pair_columns(pair_edge_columns),
    ]

    pair_lookup_path = output_dir / "pair_feature_lookup.csv"
    sample_manifest_path = output_dir / "shared_sample_manifest.csv"
    benchmark_feature_schema_path = output_dir / "benchmark_feature_schema.json"
    benchmark_split_manifest_path = output_dir / "pair_conditioned_split_manifest.json"
    benchmark_validation_path = output_dir / "pair_conditioned_benchmark_validation_report.json"
    benchmark_metadata_path = output_dir / "pair_conditioned_benchmark_metadata.json"

    requested_limits = {
        "train": None if args.train_limit <= 0 else args.train_limit,
        "validation": None if args.validation_limit <= 0 else args.validation_limit,
        "test": None if args.test_limit <= 0 else args.test_limit,
    }
    split_rngs = {
        split_name: random.Random(args.sample_seed + (1000 * (index + 1)))
        for index, split_name in enumerate(REQUESTED_SPLITS)
    }
    split_seen_counts = {split_name: 0 for split_name in REQUESTED_SPLITS}
    split_reservoirs: dict[str, list[SampledTransaction]] = {split_name: [] for split_name in REQUESTED_SPLITS}

    raw_rows_by_split = {split_name: 0 for split_name in REQUESTED_SPLITS}
    raw_positive_rows_by_split = {split_name: 0 for split_name in REQUESTED_SPLITS}
    raw_rows_by_day = {day_value: 0 for day_value in expected_days}
    raw_positive_rows_by_day = {day_value: 0 for day_value in expected_days}
    matched_pair_rows_by_split = {split_name: 0 for split_name in REQUESTED_SPLITS}
    matched_pair_rows_by_day = {day_value: 0 for day_value in expected_days}

    print("Preparing pair-feature lookup and shared sample manifest...")
    with scored_transactions_path.open("r", encoding="utf-8", newline="") as scored_source, \
        pair_edges_path.open("r", encoding="utf-8", newline="") as pair_source, \
        pair_lookup_path.open("w", encoding="utf-8", newline="") as pair_lookup_target:
        scored_reader = csv.DictReader(scored_source)
        pair_reader = csv.DictReader(pair_source)
        pair_lookup_writer = csv.DictWriter(pair_lookup_target, fieldnames=pair_lookup_fields)
        pair_lookup_writer.writeheader()

        buffered_pair_row = next_csv_row(pair_reader)
        current_scored_row = next_csv_row(scored_reader)
        default_pair_payload = zero_pair_payload(pair_edge_columns)
        pair_lookup_row_count = 0

        for day_value in expected_days:
            day_pair_rows, buffered_pair_row = load_pair_rows_for_day(day_value, pair_reader, buffered_pair_row)

            while current_scored_row is not None and current_scored_row["snapshot_day"] == day_value:
                split_name = current_scored_row["split_name"]
                if split_name not in REQUESTED_SPLITS:
                    raise ValueError(
                        f"Unexpected split in redesigned benchmark export: {split_name}. "
                        "Only train/validation/test are expected here."
                    )

                pair_key = (current_scored_row["source_node_id"], current_scored_row["target_node_id"])
                matched_pair_row = day_pair_rows.get(pair_key)
                has_prior_pair = 1 if matched_pair_row is not None else 0

                pair_lookup_row = {
                    "tx_id": current_scored_row["tx_id"],
                    "row_number": current_scored_row["row_number"],
                    "timestamp": current_scored_row["timestamp"],
                    "date": current_scored_row["date"],
                    "split_name": split_name,
                    "snapshot_day": current_scored_row["snapshot_day"],
                    "source_node_id": current_scored_row["source_node_id"],
                    "target_node_id": current_scored_row["target_node_id"],
                    "has_prior_pair": str(has_prior_pair),
                }
                if matched_pair_row is None:
                    pair_lookup_row.update(default_pair_payload)
                else:
                    for column in pair_edge_columns:
                        if column in PAIR_EDGE_KEY_COLUMNS:
                            continue
                        pair_lookup_row[f"pair__{column}"] = matched_pair_row[column]

                pair_lookup_writer.writerow(pair_lookup_row)
                pair_lookup_row_count += 1

                raw_rows_by_split[split_name] += 1
                raw_positive_rows_by_split[split_name] += int(current_scored_row["is_laundering"])
                raw_rows_by_day[day_value] += 1
                raw_positive_rows_by_day[day_value] += int(current_scored_row["is_laundering"])
                matched_pair_rows_by_split[split_name] += has_prior_pair
                matched_pair_rows_by_day[day_value] += has_prior_pair

                split_seen_counts[split_name] += 1
                sample = SampledTransaction(
                    split_name=split_name,
                    date=current_scored_row["date"],
                    snapshot_day=current_scored_row["snapshot_day"],
                    tx_id=current_scored_row["tx_id"],
                    row_number=int(current_scored_row["row_number"]),
                    timestamp=current_scored_row["timestamp"],
                    source_node_id=current_scored_row["source_node_id"],
                    target_node_id=current_scored_row["target_node_id"],
                    is_laundering=int(current_scored_row["is_laundering"]),
                    has_prior_pair=has_prior_pair,
                )
                reservoir_add(
                    reservoir=split_reservoirs[split_name],
                    sample=sample,
                    limit=requested_limits[split_name],
                    seen_count=split_seen_counts[split_name],
                    rng=split_rngs[split_name],
                )

                current_scored_row = next_csv_row(scored_reader)

        if current_scored_row is not None:
            raise ValueError("The scored transaction export contains rows outside the requested redesigned benchmark window.")

    print("Writing the shared sample manifest...")
    sampled_rows_by_split = {split_name: 0 for split_name in REQUESTED_SPLITS}
    sampled_positive_rows_by_split = {split_name: 0 for split_name in REQUESTED_SPLITS}
    sampled_rows_by_day = {day_value: 0 for day_value in expected_days}
    sampled_positive_rows_by_day = {day_value: 0 for day_value in expected_days}
    sampled_pair_rows_by_split = {split_name: 0 for split_name in REQUESTED_SPLITS}
    sampled_pair_rows_by_day = {day_value: 0 for day_value in expected_days}

    selected_tx_ids: set[str] = set()
    duplicate_sample_tx_ids = 0
    with sample_manifest_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=SAMPLE_MANIFEST_FIELDS)
        writer.writeheader()

        for split_name in REQUESTED_SPLITS:
            ordered_samples = sorted(
                split_reservoirs[split_name],
                key=lambda item: (item.timestamp, item.row_number, item.tx_id),
            )
            for rank, sample in enumerate(ordered_samples, start=1):
                duplicate_sample_tx_ids += int(sample.tx_id in selected_tx_ids)
                selected_tx_ids.add(sample.tx_id)
                sampled_rows_by_split[split_name] += 1
                sampled_positive_rows_by_split[split_name] += sample.is_laundering
                sampled_rows_by_day[sample.date] += 1
                sampled_positive_rows_by_day[sample.date] += sample.is_laundering
                sampled_pair_rows_by_split[split_name] += sample.has_prior_pair
                sampled_pair_rows_by_day[sample.date] += sample.has_prior_pair

                writer.writerow(
                    {
                        "split_name": sample.split_name,
                        "date": sample.date,
                        "snapshot_day": sample.snapshot_day,
                        "tx_id": sample.tx_id,
                        "row_number": sample.row_number,
                        "timestamp": sample.timestamp,
                        "source_node_id": sample.source_node_id,
                        "target_node_id": sample.target_node_id,
                        "is_laundering": sample.is_laundering,
                        "sample_rank": rank,
                    }
                )

    raw_pair_coverage_by_split, raw_pair_coverage_by_day = summarize_pair_coverage(
        matched_pair_rows_by_split,
        raw_rows_by_split,
        matched_pair_rows_by_day,
        raw_rows_by_day,
    )
    sampled_pair_coverage_by_split, sampled_pair_coverage_by_day = summarize_pair_coverage(
        sampled_pair_rows_by_split,
        sampled_rows_by_split,
        sampled_pair_rows_by_day,
        sampled_rows_by_day,
    )

    benchmark_feature_schema = {
        "table_format": "csv",
        "tables": {
            "pair_feature_lookup": {"path": "pair_feature_lookup.csv", "columns": pair_lookup_fields},
            "shared_sample_manifest": {"path": "shared_sample_manifest.csv", "columns": SAMPLE_MANIFEST_FIELDS},
        },
        "base_export_tables": {
            table_name: table_info["path"] for table_name, table_info in feature_schema["tables"].items()
        },
    }

    benchmark_split_manifest = {
        "benchmark_days": expected_days,
        "benchmark_split_days": expected_split_days,
        "sample_limits_requested": requested_limits,
        "sample_seed": args.sample_seed,
        "raw_rows_by_split": raw_rows_by_split,
        "raw_positive_rows_by_split": raw_positive_rows_by_split,
        "raw_rows_by_day": raw_rows_by_day,
        "raw_positive_rows_by_day": raw_positive_rows_by_day,
        "sampled_rows_by_split": sampled_rows_by_split,
        "sampled_positive_rows_by_split": sampled_positive_rows_by_split,
        "sampled_rows_by_day": sampled_rows_by_day,
        "sampled_positive_rows_by_day": sampled_positive_rows_by_day,
        "raw_pair_coverage_by_split": raw_pair_coverage_by_split,
        "raw_pair_coverage_by_day": raw_pair_coverage_by_day,
        "sampled_pair_coverage_by_split": sampled_pair_coverage_by_split,
        "sampled_pair_coverage_by_day": sampled_pair_coverage_by_day,
    }

    print("Validating the prepared benchmark artifacts...")
    pair_lookup_has_prior_pair_invalid = 0
    pair_lookup_row_count_recomputed = 0
    sample_manifest_row_count_recomputed = 0
    sample_manifest_hits_in_pair_lookup = 0
    found_selected_tx_ids: set[str] = set()
    selected_tx_ids_remaining = set(selected_tx_ids)

    with pair_lookup_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            pair_lookup_row_count_recomputed += 1
            if row["has_prior_pair"] not in {"0", "1"}:
                pair_lookup_has_prior_pair_invalid += 1
            if row["tx_id"] in selected_tx_ids_remaining:
                found_selected_tx_ids.add(row["tx_id"])
                sample_manifest_hits_in_pair_lookup += 1
                selected_tx_ids_remaining.remove(row["tx_id"])

    with sample_manifest_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for _row in reader:
            sample_manifest_row_count_recomputed += 1

    sample_limit_checks = {
        split_name: (
            requested_limits[split_name] is None
            or sampled_rows_by_split[split_name] <= requested_limits[split_name]
        )
        for split_name in REQUESTED_SPLITS
    }

    benchmark_validation_report = {
        "script": SCRIPT_NAME,
        "output_dir": str(output_dir),
        "passed": False,
        "checks": {
            "base_export_validation_passed": bool(validation_report["passed"]),
            "prepared_days_match_requested_days": list(debug_subset_manifest["scored_days"]) == expected_days,
            "pair_lookup_row_count_matches_scored_rows": pair_lookup_row_count_recomputed == sum(raw_rows_by_split.values()),
            "pair_lookup_has_binary_has_prior_pair_flag": pair_lookup_has_prior_pair_invalid == 0,
            "shared_sample_manifest_rows_match_selected_rows": sample_manifest_row_count_recomputed == sum(sampled_rows_by_split.values()),
            "shared_sample_manifest_has_no_duplicate_tx_ids": duplicate_sample_tx_ids == 0,
            "shared_sample_manifest_rows_resolve_to_pair_lookup": sample_manifest_hits_in_pair_lookup == sample_manifest_row_count_recomputed,
            "shared_sample_manifest_respects_requested_limits": all(sample_limit_checks.values()),
            "pair_lookup_tx_hits_cover_all_selected_rows": len(found_selected_tx_ids) == len(selected_tx_ids),
            "expected_split_days_match_raw_day_counts": {
                split_name: expected_split_days[split_name] == [
                    day_value
                    for day_value, count in raw_rows_by_day.items()
                    if count > 0 and day_value in expected_split_days[split_name]
                ]
                for split_name in REQUESTED_SPLITS
            } == {split_name: True for split_name in REQUESTED_SPLITS},
        },
        "pair_lookup_row_count": pair_lookup_row_count_recomputed,
        "shared_sample_manifest_row_count": sample_manifest_row_count_recomputed,
        "duplicate_sample_tx_ids": duplicate_sample_tx_ids,
        "missing_selected_tx_ids_after_pair_lookup_scan": len(selected_tx_ids_remaining),
    }
    benchmark_validation_report["passed"] = all(benchmark_validation_report["checks"].values())

    benchmark_metadata = {
        "script": SCRIPT_NAME,
        "output_dir": str(output_dir),
        "export_reused": export_reused,
        "base_export_script": str(EXPORT_SCRIPT),
        "base_validator_script": str(VALIDATOR_SCRIPT),
        "debug_start_day": args.debug_start_day,
        "debug_days": args.debug_days,
        "benchmark_days": expected_days,
        "benchmark_split_days": expected_split_days,
        "sample_limits_requested": requested_limits,
        "sample_seed": args.sample_seed,
        "base_export_validation_passed": bool(validation_report["passed"]),
        "raw_scored_row_count": sum(raw_rows_by_split.values()),
        "shared_sample_row_count": sum(sampled_rows_by_split.values()),
        "files": {
            "benchmark_feature_schema": benchmark_feature_schema_path.name,
            "benchmark_split_manifest": benchmark_split_manifest_path.name,
            "benchmark_validation_report": benchmark_validation_path.name,
            "benchmark_metadata": benchmark_metadata_path.name,
            "pair_feature_lookup": pair_lookup_path.name,
            "shared_sample_manifest": sample_manifest_path.name,
        },
    }

    benchmark_feature_schema_path.write_text(json.dumps(benchmark_feature_schema, indent=2) + "\n", encoding="utf-8")
    benchmark_split_manifest_path.write_text(json.dumps(benchmark_split_manifest, indent=2) + "\n", encoding="utf-8")
    benchmark_validation_path.write_text(json.dumps(benchmark_validation_report, indent=2) + "\n", encoding="utf-8")
    benchmark_metadata_path.write_text(json.dumps(benchmark_metadata, indent=2) + "\n", encoding="utf-8")

    print("")
    print("Pair-conditioned benchmark preparation completed.")
    print(f"Output directory: {output_dir}")
    print(f"Export reused: {export_reused}")
    for split_name in REQUESTED_SPLITS:
        print(
            f"- {split_name}: raw_rows={raw_rows_by_split[split_name]} "
            f"raw_positives={raw_positive_rows_by_split[split_name]} "
            f"sampled_rows={sampled_rows_by_split[split_name]} "
            f"sampled_positives={sampled_positive_rows_by_split[split_name]} "
            f"raw_pair_coverage={raw_pair_coverage_by_split[split_name]['coverage_rate']:.4f} "
            f"sampled_pair_coverage={sampled_pair_coverage_by_split[split_name]['coverage_rate']:.4f}"
        )
    print(f"Benchmark validation passed: {benchmark_validation_report['passed']}")


if __name__ == "__main__":
    main()
