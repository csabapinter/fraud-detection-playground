from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


DEFAULT_EXPORT_DIR = Path("data/8_graph_export/graph_export_v1_debug")
SCRIPT_NAME = "scripts/13_validate_graph_export_v1.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a graph_export_v1 directory.")
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=DEFAULT_EXPORT_DIR,
        help="Graph export directory to validate.",
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required export file is missing: {path}")


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def count_csv_rows(path: Path) -> tuple[list[str], int]:
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        header = list(reader.fieldnames or [])
        row_count = sum(1 for _ in reader)
    return header, row_count


def main() -> None:
    args = parse_args()
    export_dir = args.export_dir

    metadata_path = export_dir / "metadata.json"
    feature_schema_path = export_dir / "feature_schema.json"
    split_manifest_path = export_dir / "split_manifest.json"
    debug_subset_manifest_path = export_dir / "debug_subset_manifest.json"
    embedded_validation_path = export_dir / "validation_report.json"

    for path in [
        metadata_path,
        feature_schema_path,
        split_manifest_path,
        debug_subset_manifest_path,
        embedded_validation_path,
    ]:
        require_file(path)

    metadata = load_json(metadata_path)
    feature_schema = load_json(feature_schema_path)
    split_manifest = load_json(split_manifest_path)
    debug_subset_manifest = load_json(debug_subset_manifest_path)
    embedded_validation = load_json(embedded_validation_path)

    tables = feature_schema["tables"]
    checked_files: dict[str, dict[str, object]] = {}

    for table_name, table_info in tables.items():
        table_path = export_dir / table_info["path"]
        require_file(table_path)
        header, row_count = count_csv_rows(table_path)
        checked_files[table_name] = {
            "path": str(table_path),
            "row_count": row_count,
            "header_matches_schema": header == table_info["columns"],
        }

    node_ids: set[int] = set()
    with (export_dir / tables["node_id_map"]["path"]).open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            node_ids.add(int(row["node_id"]))

    scored_rows = 0
    scored_positive_rows = 0
    scored_days_seen: dict[str, int] = {}
    invalid_scored_links = 0
    with (export_dir / tables["scored_transactions"]["path"]).open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            scored_rows += 1
            scored_positive_rows += int(row["is_laundering"])
            scored_days_seen[row["date"]] = scored_days_seen.get(row["date"], 0) + 1
            if int(row["source_node_id"]) not in node_ids or int(row["target_node_id"]) not in node_ids:
                invalid_scored_links += 1

    expected_dynamic_rows = sum(int(value) for value in metadata["snapshot_dynamic_rows_per_day"].values())
    expected_pair_rows = sum(int(value) for value in metadata["snapshot_pair_rows_per_day"].values())
    expected_scored_rows = sum(int(value) for value in metadata["scored_rows_per_day"].values())
    expected_scored_positives = sum(int(value) for value in split_manifest["scored_positive_rows_per_day"].values())

    checks = {
        "table_format_is_csv_for_current_export": feature_schema["table_format"] == "csv",
        "embedded_validation_passed": bool(embedded_validation["passed"]),
        "node_id_map_row_count_matches_metadata": checked_files["node_id_map"]["row_count"] == int(metadata["node_id_map_rows"]),
        "account_static_row_count_matches_metadata": checked_files["account_static_features"]["row_count"] == int(metadata["account_static_feature_rows"]),
        "account_dynamic_row_count_matches_metadata": checked_files["account_dynamic_features_by_day"]["row_count"] == expected_dynamic_rows,
        "pair_edge_row_count_matches_metadata": checked_files["account_pair_edges_by_day"]["row_count"] == expected_pair_rows,
        "scored_transaction_row_count_matches_metadata": checked_files["scored_transactions"]["row_count"] == expected_scored_rows,
        "scored_positive_count_matches_split_manifest": scored_positive_rows == expected_scored_positives,
        "scored_transaction_links_resolve_to_known_nodes": invalid_scored_links == 0,
        "all_table_headers_match_feature_schema": all(
            bool(info["header_matches_schema"]) for info in checked_files.values()
        ),
        "debug_manifest_days_match_split_manifest_days": debug_subset_manifest["scored_days"] == split_manifest["scored_days"],
        "scored_row_count_by_day_matches_split_manifest": scored_days_seen == {
            day: int(count) for day, count in split_manifest["scored_rows_per_day"].items()
        },
    }

    validation_report = {
        "script": SCRIPT_NAME,
        "export_dir": str(export_dir),
        "passed": all(checks.values()),
        "checks": checks,
        "checked_files": checked_files,
        "scored_positive_rows": scored_positive_rows,
        "invalid_scored_links": invalid_scored_links,
    }

    output_path = export_dir / "validation_report_recomputed.json"
    output_path.write_text(json.dumps(validation_report, indent=2) + "\n", encoding="utf-8")

    print("Graph export validation completed.")
    print(f"Export directory: {export_dir}")
    print(f"Validation passed: {validation_report['passed']}")
    for name, passed in checks.items():
        print(f"- {name}: {passed}")
    print(f"Wrote: {output_path}")


if __name__ == "__main__":
    main()
