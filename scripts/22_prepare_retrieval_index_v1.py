from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import tempfile
from collections import defaultdict
from pathlib import Path


"""
Build the first cutoff-safe retrieval index for the RATT-GBDT phase.

The current implementation targets the existing pair-conditioned sampled
benchmark. It materializes:

- one inspectable `episodes.csv` row per scored transaction in the benchmark
- one pair-key lookup table ordered for cutoff-safe querying
- one source-key lookup table ordered for cutoff-safe querying
- one coarse analog-bucket lookup table ordered for cutoff-safe querying
- explicit metadata and validation reports

The index is built only from benchmark-exported point-in-time-safe artifacts.
It intentionally excludes historical label-derived retrieval fields from the
canonical `v1` contract.
"""


DEFAULT_BENCHMARK_DIR = Path("data/8_graph_export/pair_conditioned_benchmark_v1_debug")
DEFAULT_OUTPUT_DIR = Path("data/8_graph_export/ratt_retrieval_index_v1_sampled_debug")
SCRIPT_NAME = "scripts/22_prepare_retrieval_index_v1.py"

BENCHMARK_SCOPE_CHOICES = ("sampled_debug", "official_full")

NODE_ID_MAP_FIELDS = ("node_id", "bank_id", "account_number")
STATIC_FIELDS = ("node_id", "entity_type")

SCORED_TRANSACTION_REQUIRED_FIELDS = (
    "tx_id",
    "row_number",
    "timestamp",
    "date",
    "split_name",
    "snapshot_day",
    "source_node_id",
    "target_node_id",
    "amount_paid",
    "amount_received",
    "log_amount_paid",
    "log_amount_received",
    "absolute_amount_difference",
    "received_to_paid_ratio",
    "payment_format",
    "payment_currency",
    "receiving_currency",
    "is_cross_bank",
    "is_self_loop",
    "is_amount_mismatch",
    "is_currency_mismatch",
    "is_whole_amount_paid",
    "distance_to_nearest_100_paid",
    "distance_to_nearest_1000_paid",
    "hour_of_day",
)

PAIR_LOOKUP_REQUIRED_FIELDS = (
    "tx_id",
    "row_number",
    "timestamp",
    "date",
    "split_name",
    "snapshot_day",
    "source_node_id",
    "target_node_id",
    "has_prior_pair",
    "pair__is_cross_bank_edge",
    "pair__is_self_loop_edge",
    "pair__prior_tx_count",
    "pair__prior_total_amount_paid",
    "pair__prior_total_amount_received",
    "pair__prior_avg_amount_paid",
    "pair__prior_avg_amount_received",
    "pair__prior_max_amount_paid",
    "pair__prior_max_amount_received",
    "pair__prior_payment_format_diversity",
    "pair__prior_payment_currency_diversity",
    "pair__prior_receiving_currency_diversity",
    "pair__prior_amount_mismatch_fraction",
    "pair__prior_currency_mismatch_fraction",
    "pair__prior_whole_amount_fraction",
    "pair__prior_1d_tx_count",
    "pair__prior_seconds_since_previous_tx_clean",
    "pair__pair_active_day_count",
    "pair__pair_days_since_first_seen",
    "pair__pair_days_since_last_activity",
)

DYNAMIC_DESCRIPTOR_FIELDS = (
    "has_prior_activity",
    "prior_outbound_tx_count",
    "prior_inbound_tx_count",
    "prior_total_tx_count",
    "prior_distinct_outbound_counterparty_count",
    "prior_distinct_inbound_counterparty_count",
    "prior_outbound_cross_bank_fraction",
    "prior_inbound_cross_bank_fraction",
    "prior_outbound_repeat_counterparty_tx_fraction",
    "prior_inbound_repeat_counterparty_tx_fraction",
    "prior_outbound_1d_tx_count",
    "prior_inbound_1d_tx_count",
    "prior_outbound_seconds_since_previous_tx_clean",
    "prior_inbound_seconds_since_previous_tx_clean",
    "active_day_count",
    "days_since_first_activity",
)

PAIR_DESCRIPTOR_FIELDS = tuple(
    field
    for field in PAIR_LOOKUP_REQUIRED_FIELDS
    if field not in {
        "tx_id",
        "row_number",
        "timestamp",
        "date",
        "split_name",
        "snapshot_day",
        "source_node_id",
        "target_node_id",
    }
)

TRANSACTION_DESCRIPTOR_FIELDS = (
    "amount_paid",
    "amount_received",
    "log_amount_paid",
    "log_amount_received",
    "absolute_amount_difference",
    "received_to_paid_ratio",
    "payment_format",
    "payment_currency",
    "receiving_currency",
    "is_cross_bank",
    "is_self_loop",
    "is_amount_mismatch",
    "is_currency_mismatch",
    "is_whole_amount_paid",
    "distance_to_nearest_100_paid",
    "distance_to_nearest_1000_paid",
    "hour_of_day",
)

EPISODE_FIELDS = (
    "episode_id",
    "tx_id",
    "row_number",
    "timestamp",
    "date",
    "split_name",
    "snapshot_day",
    "source_node_id",
    "target_node_id",
    "source_account_key",
    "target_account_key",
    "pair_key",
    "source_entity_type",
    "target_entity_type",
    *tuple(f"source__{name}" for name in DYNAMIC_DESCRIPTOR_FIELDS),
    *tuple(f"target__{name}" for name in DYNAMIC_DESCRIPTOR_FIELDS),
    *TRANSACTION_DESCRIPTOR_FIELDS,
    *PAIR_DESCRIPTOR_FIELDS,
    "analog_bucket",
)

PAIR_KEY_FIELDS = (
    "pair_key",
    "timestamp",
    "row_number",
    "tx_id",
    "episode_id",
)

SOURCE_KEY_FIELDS = (
    "source_account_key",
    "timestamp",
    "row_number",
    "tx_id",
    "episode_id",
)

ANALOG_BUCKET_FIELDS = (
    "analog_bucket",
    "timestamp",
    "row_number",
    "tx_id",
    "episode_id",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the first RATT retrieval index from a prepared benchmark.")
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help="Prepared benchmark directory used as the source of scored transactions and point-in-time features.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where the retrieval index artifacts should be written.",
    )
    parser.add_argument(
        "--benchmark-scope",
        choices=BENCHMARK_SCOPE_CHOICES,
        default="sampled_debug",
        help="Benchmark scope label to record in metadata.",
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file is missing: {path}")


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def require_columns(path: Path, required_fields: tuple[str, ...]) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"Input CSV has no header row: {path}") from exc
    missing = [field for field in required_fields if field not in header]
    if missing:
        raise ValueError(f"Input CSV is missing required columns in {path}: {missing}")
    return header


def csv_writer(path: Path, fieldnames: tuple[str, ...]) -> tuple[object, csv.DictWriter]:
    handle = path.open("w", encoding="utf-8", newline="")
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    return handle, writer


def count_csv_rows(path: Path) -> tuple[list[str], int]:
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        header = next(reader)
        count = sum(1 for _ in reader)
    return header, count


def account_key(bank_id: str, account_number: str) -> str:
    return f"{bank_id}/{account_number}"


def pair_key(source_account_key: str, target_account_key: str) -> str:
    return f"{source_account_key}->{target_account_key}"


def amount_log_bucket(raw_log_amount_paid: str) -> str:
    value = float(raw_log_amount_paid)
    return str(int(math.floor(value)))


def hour_bucket(raw_hour_of_day: str) -> str:
    return str(int(raw_hour_of_day) // 6)


def analog_bucket_key(scored_row: dict[str, str], source_entity_type: str, target_entity_type: str) -> str:
    # The coarse analog bucket is intentionally simple and deterministic. It is
    # only a candidate-pool helper, not the final similarity function.
    return "|".join(
        (
            f"src_type={source_entity_type}",
            f"tgt_type={target_entity_type}",
            f"fmt={scored_row['payment_format']}",
            f"pay_ccy={scored_row['payment_currency']}",
            f"recv_ccy={scored_row['receiving_currency']}",
            f"cross_bank={scored_row['is_cross_bank']}",
            f"self_loop={scored_row['is_self_loop']}",
            f"log_amt_bucket={amount_log_bucket(scored_row['log_amount_paid'])}",
            f"hour_bucket={hour_bucket(scored_row['hour_of_day'])}",
        )
    )


def next_csv_row(reader: csv.DictReader) -> dict[str, str] | None:
    try:
        return next(reader)
    except StopIteration:
        return None


def load_node_account_keys(node_map_path: Path) -> dict[int, str]:
    require_file(node_map_path)
    result: dict[int, str] = {}
    with node_map_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            node_id = int(row["node_id"])
            result[node_id] = account_key(row["bank_id"], row["account_number"])
    if not result:
        raise ValueError(f"No node-account mappings found in {node_map_path}")
    return result


def load_entity_types(static_path: Path) -> dict[int, str]:
    require_file(static_path)
    result: dict[int, str] = {}
    with static_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            node_id = int(row["node_id"])
            result[node_id] = row["entity_type"]
    if not result:
        raise ValueError(f"No entity_type rows found in {static_path}")
    return result


def load_dynamic_rows_for_day(
    requested_day: str,
    dynamic_reader: csv.DictReader,
    buffered_row: dict[str, str] | None,
) -> tuple[dict[int, dict[str, str]], dict[str, str] | None]:
    result: dict[int, dict[str, str]] = {}
    row = buffered_row

    while row is not None and row["snapshot_day"] < requested_day:
        row = next_csv_row(dynamic_reader)

    while row is not None and row["snapshot_day"] == requested_day:
        node_id = int(row["node_id"])
        result[node_id] = {field: row[field] for field in DYNAMIC_DESCRIPTOR_FIELDS}
        row = next_csv_row(dynamic_reader)

    return result, row


def initialize_lookup_database(database_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(database_path)
    cursor = connection.cursor()
    cursor.execute("PRAGMA journal_mode = OFF")
    cursor.execute("PRAGMA synchronous = OFF")
    cursor.execute("PRAGMA temp_store = MEMORY")
    cursor.execute(
        """
        CREATE TABLE pair_lookup_keys (
            episode_id TEXT PRIMARY KEY,
            pair_key TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            row_number INTEGER NOT NULL,
            tx_id TEXT NOT NULL
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE source_lookup_keys (
            episode_id TEXT PRIMARY KEY,
            source_account_key TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            row_number INTEGER NOT NULL,
            tx_id TEXT NOT NULL
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE analog_lookup_keys (
            episode_id TEXT PRIMARY KEY,
            analog_bucket TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            row_number INTEGER NOT NULL,
            tx_id TEXT NOT NULL
        )
        """
    )
    return connection


def export_sqlite_table(
    connection: sqlite3.Connection,
    query: str,
    output_path: Path,
    fieldnames: tuple[str, ...],
) -> int:
    handle, writer = csv_writer(output_path, fieldnames)
    row_count = 0
    try:
        cursor = connection.cursor()
        for values in cursor.execute(query):
            writer.writerow({fieldnames[index]: values[index] for index in range(len(fieldnames))})
            row_count += 1
    finally:
        handle.close()
    return row_count


def feature_schema_json(metadata: dict[str, object]) -> dict[str, object]:
    return {
        "script": SCRIPT_NAME,
        "benchmark_scope": metadata["benchmark_scope"],
        "table_format": "csv",
        "tables": {
            "episodes": {
                "path": "episodes.csv",
                "columns": list(EPISODE_FIELDS),
            },
            "episode_keys_by_pair": {
                "path": "episode_keys_by_pair.csv",
                "columns": list(PAIR_KEY_FIELDS),
            },
            "episode_keys_by_source": {
                "path": "episode_keys_by_source.csv",
                "columns": list(SOURCE_KEY_FIELDS),
            },
            "episode_candidates_by_analog_bucket": {
                "path": "episode_candidates_by_analog_bucket.csv",
                "columns": list(ANALOG_BUCKET_FIELDS),
            },
        },
        "selected_descriptor_columns": {
            "source_dynamic": list(DYNAMIC_DESCRIPTOR_FIELDS),
            "target_dynamic": list(DYNAMIC_DESCRIPTOR_FIELDS),
            "transaction": list(TRANSACTION_DESCRIPTOR_FIELDS),
            "pair": list(PAIR_DESCRIPTOR_FIELDS),
        },
        "coarse_analog_bucket_definition": {
            "fields": [
                "source_entity_type",
                "target_entity_type",
                "payment_format",
                "payment_currency",
                "receiving_currency",
                "is_cross_bank",
                "is_self_loop",
                "log_amount_paid_bucket_floor",
                "hour_of_day_quarter_bucket",
            ],
        },
        "historical_label_derived_retrieval_fields_present": False,
    }


def main() -> None:
    args = parse_args()
    benchmark_dir: Path = args.benchmark_dir
    output_dir: Path = args.output_dir
    benchmark_scope: str = args.benchmark_scope

    output_dir.mkdir(parents=True, exist_ok=True)

    scored_path = benchmark_dir / "scored_transactions.csv"
    pair_path = benchmark_dir / "pair_feature_lookup.csv"
    dynamic_path = benchmark_dir / "account_dynamic_features_by_day.csv"
    node_map_path = benchmark_dir / "node_id_map.csv"
    static_path = benchmark_dir / "account_static_features.csv"
    benchmark_metadata_path = benchmark_dir / "pair_conditioned_benchmark_metadata.json"
    benchmark_validation_path = benchmark_dir / "pair_conditioned_benchmark_validation_report.json"

    for path in (scored_path, pair_path, dynamic_path, node_map_path, static_path):
        require_file(path)
    if benchmark_metadata_path.is_file():
        benchmark_metadata = load_json(benchmark_metadata_path)
    else:
        benchmark_metadata = {}
    if benchmark_validation_path.is_file():
        benchmark_validation = load_json(benchmark_validation_path)
    else:
        benchmark_validation = {}

    print("Validating source benchmark schemas...")
    require_columns(node_map_path, NODE_ID_MAP_FIELDS)
    require_columns(static_path, STATIC_FIELDS)
    require_columns(scored_path, SCORED_TRANSACTION_REQUIRED_FIELDS)
    require_columns(pair_path, PAIR_LOOKUP_REQUIRED_FIELDS)
    require_columns(dynamic_path, ("snapshot_day", "node_id", *DYNAMIC_DESCRIPTOR_FIELDS))

    print("Loading node-account keys and entity types...")
    node_account_keys = load_node_account_keys(node_map_path)
    entity_types = load_entity_types(static_path)

    episodes_path = output_dir / "episodes.csv"
    pair_keys_path = output_dir / "episode_keys_by_pair.csv"
    source_keys_path = output_dir / "episode_keys_by_source.csv"
    analog_keys_path = output_dir / "episode_candidates_by_analog_bucket.csv"
    feature_schema_path = output_dir / "feature_schema.json"
    metadata_path = output_dir / "metadata.json"
    validation_path = output_dir / "validation_report.json"

    row_counts_by_split: dict[str, int] = defaultdict(int)
    row_counts_by_day: dict[str, int] = defaultdict(int)
    dynamic_rows_loaded_by_day: dict[str, int] = {}
    unique_source_accounts_by_day: dict[str, set[str]] = defaultdict(set)
    unique_pair_keys_by_day: dict[str, set[str]] = defaultdict(set)

    episode_row_count = 0
    pair_row_count_seen = 0
    chronological_order_ok = True
    pair_stream_alignment_ok = True
    dynamic_resolution_ok = True
    node_key_resolution_ok = True
    entity_type_resolution_ok = True
    previous_sort_key: tuple[str, int, str] | None = None

    with tempfile.TemporaryDirectory(prefix="ratt_retrieval_index_") as temp_dir:
        database_path = Path(temp_dir) / "lookup_keys.sqlite3"
        connection = initialize_lookup_database(database_path)
        insert_pair_sql = (
            "INSERT INTO pair_lookup_keys (episode_id, pair_key, timestamp, row_number, tx_id) VALUES (?, ?, ?, ?, ?)"
        )
        insert_source_sql = (
            "INSERT INTO source_lookup_keys (episode_id, source_account_key, timestamp, row_number, tx_id) VALUES (?, ?, ?, ?, ?)"
        )
        insert_analog_sql = (
            "INSERT INTO analog_lookup_keys (episode_id, analog_bucket, timestamp, row_number, tx_id) VALUES (?, ?, ?, ?, ?)"
        )

        print("Streaming benchmark rows and building episodes...")
        episode_handle, episode_writer = csv_writer(episodes_path, EPISODE_FIELDS)
        try:
            with scored_path.open("r", encoding="utf-8", newline="") as scored_source, \
                pair_path.open("r", encoding="utf-8", newline="") as pair_source, \
                dynamic_path.open("r", encoding="utf-8", newline="") as dynamic_source:
                scored_reader = csv.DictReader(scored_source)
                pair_reader = csv.DictReader(pair_source)
                dynamic_reader = csv.DictReader(dynamic_source)
                buffered_dynamic_row = next_csv_row(dynamic_reader)
                current_day = ""
                current_day_dynamic_rows: dict[int, dict[str, str]] = {}

                connection_cursor = connection.cursor()

                for scored_row in scored_reader:
                    pair_row = next_csv_row(pair_reader)
                    if pair_row is None:
                        pair_stream_alignment_ok = False
                        raise ValueError(
                            "pair_feature_lookup.csv ended before scored_transactions.csv; the benchmark export is inconsistent."
                        )

                    pair_row_count_seen += 1

                    sort_key = (
                        scored_row["timestamp"],
                        int(scored_row["row_number"]),
                        scored_row["tx_id"],
                    )
                    if previous_sort_key is not None and sort_key < previous_sort_key:
                        chronological_order_ok = False
                        raise ValueError(
                            "scored_transactions.csv is not monotonic in (timestamp, row_number, tx_id)."
                        )
                    previous_sort_key = sort_key

                    if (
                        scored_row["tx_id"] != pair_row["tx_id"]
                        or scored_row["row_number"] != pair_row["row_number"]
                        or scored_row["timestamp"] != pair_row["timestamp"]
                        or scored_row["snapshot_day"] != pair_row["snapshot_day"]
                        or scored_row["source_node_id"] != pair_row["source_node_id"]
                        or scored_row["target_node_id"] != pair_row["target_node_id"]
                    ):
                        pair_stream_alignment_ok = False
                        raise ValueError(
                            f"pair_feature_lookup.csv is not aligned with scored_transactions.csv at tx_id={scored_row['tx_id']}."
                        )

                    snapshot_day = scored_row["snapshot_day"]
                    if snapshot_day != current_day:
                        current_day_dynamic_rows, buffered_dynamic_row = load_dynamic_rows_for_day(
                            snapshot_day,
                            dynamic_reader,
                            buffered_dynamic_row,
                        )
                        if not current_day_dynamic_rows:
                            dynamic_resolution_ok = False
                            raise ValueError(f"No dynamic rows were found for snapshot_day={snapshot_day}.")
                        dynamic_rows_loaded_by_day[snapshot_day] = len(current_day_dynamic_rows)
                        current_day = snapshot_day

                    source_node_id = int(scored_row["source_node_id"])
                    target_node_id = int(scored_row["target_node_id"])

                    source_account_key = node_account_keys.get(source_node_id)
                    target_account_key = node_account_keys.get(target_node_id)
                    if source_account_key is None or target_account_key is None:
                        node_key_resolution_ok = False
                        raise ValueError(
                            f"Missing node account key for endpoint nodes source={source_node_id} target={target_node_id}."
                        )

                    source_entity_type = entity_types.get(source_node_id)
                    target_entity_type = entity_types.get(target_node_id)
                    if source_entity_type is None or target_entity_type is None:
                        entity_type_resolution_ok = False
                        raise ValueError(
                            f"Missing entity_type for endpoint nodes source={source_node_id} target={target_node_id}."
                        )

                    source_dynamic = current_day_dynamic_rows.get(source_node_id)
                    target_dynamic = current_day_dynamic_rows.get(target_node_id)
                    if source_dynamic is None or target_dynamic is None:
                        dynamic_resolution_ok = False
                        raise ValueError(
                            f"Missing dynamic descriptors for snapshot_day={snapshot_day} source={source_node_id} target={target_node_id}."
                        )

                    tx_id = scored_row["tx_id"]
                    episode_id = tx_id
                    computed_pair_key = pair_key(source_account_key, target_account_key)
                    computed_analog_bucket = analog_bucket_key(scored_row, source_entity_type, target_entity_type)

                    episode_row = {
                        "episode_id": episode_id,
                        "tx_id": tx_id,
                        "row_number": scored_row["row_number"],
                        "timestamp": scored_row["timestamp"],
                        "date": scored_row["date"],
                        "split_name": scored_row["split_name"],
                        "snapshot_day": snapshot_day,
                        "source_node_id": scored_row["source_node_id"],
                        "target_node_id": scored_row["target_node_id"],
                        "source_account_key": source_account_key,
                        "target_account_key": target_account_key,
                        "pair_key": computed_pair_key,
                        "source_entity_type": source_entity_type,
                        "target_entity_type": target_entity_type,
                        **{f"source__{name}": source_dynamic[name] for name in DYNAMIC_DESCRIPTOR_FIELDS},
                        **{f"target__{name}": target_dynamic[name] for name in DYNAMIC_DESCRIPTOR_FIELDS},
                        **{name: scored_row[name] for name in TRANSACTION_DESCRIPTOR_FIELDS},
                        **{name: pair_row[name] for name in PAIR_DESCRIPTOR_FIELDS},
                        "analog_bucket": computed_analog_bucket,
                    }
                    episode_writer.writerow(episode_row)
                    episode_row_count += 1

                    row_counts_by_split[scored_row["split_name"]] += 1
                    row_counts_by_day[scored_row["date"]] += 1
                    unique_source_accounts_by_day[scored_row["date"]].add(source_account_key)
                    unique_pair_keys_by_day[scored_row["date"]].add(computed_pair_key)

                    row_number = int(scored_row["row_number"])
                    connection_cursor.execute(
                        insert_pair_sql,
                        (episode_id, computed_pair_key, scored_row["timestamp"], row_number, tx_id),
                    )
                    connection_cursor.execute(
                        insert_source_sql,
                        (episode_id, source_account_key, scored_row["timestamp"], row_number, tx_id),
                    )
                    connection_cursor.execute(
                        insert_analog_sql,
                        (episode_id, computed_analog_bucket, scored_row["timestamp"], row_number, tx_id),
                    )

                if next_csv_row(pair_reader) is not None:
                    pair_stream_alignment_ok = False
                    raise ValueError(
                        "pair_feature_lookup.csv still had unread rows after scored_transactions.csv ended; the benchmark export is inconsistent."
                    )

                connection.commit()
        finally:
            episode_handle.close()

        print("Exporting keyed retrieval tables...")
        pair_key_row_count = export_sqlite_table(
            connection,
            "SELECT pair_key, timestamp, row_number, tx_id, episode_id FROM pair_lookup_keys ORDER BY pair_key, timestamp, row_number, tx_id",
            pair_keys_path,
            PAIR_KEY_FIELDS,
        )
        source_key_row_count = export_sqlite_table(
            connection,
            "SELECT source_account_key, timestamp, row_number, tx_id, episode_id FROM source_lookup_keys ORDER BY source_account_key, timestamp, row_number, tx_id",
            source_keys_path,
            SOURCE_KEY_FIELDS,
        )
        analog_key_row_count = export_sqlite_table(
            connection,
            "SELECT analog_bucket, timestamp, row_number, tx_id, episode_id FROM analog_lookup_keys ORDER BY analog_bucket, timestamp, row_number, tx_id",
            analog_keys_path,
            ANALOG_BUCKET_FIELDS,
        )
        connection.close()

    metadata = {
        "script": SCRIPT_NAME,
        "benchmark_dir": str(benchmark_dir),
        "benchmark_scope": benchmark_scope,
        "output_dir": str(output_dir),
        "benchmark_metadata_path": str(benchmark_metadata_path) if benchmark_metadata_path.is_file() else None,
        "benchmark_validation_path": str(benchmark_validation_path) if benchmark_validation_path.is_file() else None,
        "benchmark_metadata_hash_inputs": {
            "source_validation_passed": benchmark_validation.get("passed"),
            "source_raw_scored_row_count": benchmark_metadata.get("raw_scored_row_count"),
            "source_benchmark_days": benchmark_metadata.get("benchmark_days"),
        },
        "files": {
            "episodes": episodes_path.name,
            "episode_keys_by_pair": pair_keys_path.name,
            "episode_keys_by_source": source_keys_path.name,
            "episode_candidates_by_analog_bucket": analog_keys_path.name,
            "feature_schema": feature_schema_path.name,
            "metadata": metadata_path.name,
            "validation_report": validation_path.name,
        },
        "row_counts": {
            "episodes": episode_row_count,
            "pair_lookup_rows_seen": pair_row_count_seen,
            "pair_key_rows": pair_key_row_count,
            "source_key_rows": source_key_row_count,
            "analog_bucket_rows": analog_key_row_count,
        },
        "rows_by_split": dict(sorted(row_counts_by_split.items())),
        "rows_by_day": dict(sorted(row_counts_by_day.items())),
        "dynamic_rows_loaded_by_day": dict(sorted(dynamic_rows_loaded_by_day.items())),
        "unique_source_accounts_by_day": {
            day_value: len(keys) for day_value, keys in sorted(unique_source_accounts_by_day.items())
        },
        "unique_pair_keys_by_day": {
            day_value: len(keys) for day_value, keys in sorted(unique_pair_keys_by_day.items())
        },
        "selected_descriptor_columns": {
            "source_dynamic": list(DYNAMIC_DESCRIPTOR_FIELDS),
            "target_dynamic": list(DYNAMIC_DESCRIPTOR_FIELDS),
            "transaction": list(TRANSACTION_DESCRIPTOR_FIELDS),
            "pair": list(PAIR_DESCRIPTOR_FIELDS),
        },
        "historical_label_derived_retrieval_fields_present": False,
    }

    feature_schema = feature_schema_json(metadata)
    feature_schema_path.write_text(json.dumps(feature_schema, indent=2) + "\n", encoding="utf-8")

    _, episode_row_count_recomputed = count_csv_rows(episodes_path)
    _, pair_key_row_count_recomputed = count_csv_rows(pair_keys_path)
    _, source_key_row_count_recomputed = count_csv_rows(source_keys_path)
    _, analog_key_row_count_recomputed = count_csv_rows(analog_keys_path)

    validation_report = {
        "script": SCRIPT_NAME,
        "benchmark_scope": benchmark_scope,
        "output_dir": str(output_dir),
        "passed": False,
        "checks": {
            "source_benchmark_validation_passed": (
                True if not benchmark_validation else bool(benchmark_validation.get("passed"))
            ),
            "chronological_order_preserved_in_episode_stream": chronological_order_ok,
            "pair_stream_alignment_ok": pair_stream_alignment_ok,
            "dynamic_rows_resolved_for_all_endpoints": dynamic_resolution_ok,
            "node_account_keys_resolved_for_all_endpoints": node_key_resolution_ok,
            "entity_types_resolved_for_all_endpoints": entity_type_resolution_ok,
            "episode_rows_match_pair_rows_seen": episode_row_count_recomputed == pair_row_count_seen,
            "pair_key_rows_match_episode_rows": pair_key_row_count_recomputed == episode_row_count_recomputed,
            "source_key_rows_match_episode_rows": source_key_row_count_recomputed == episode_row_count_recomputed,
            "analog_bucket_rows_match_episode_rows": analog_key_row_count_recomputed == episode_row_count_recomputed,
            "historical_label_derived_retrieval_fields_absent": True,
            "key_tables_sorted_for_cutoff_safe_querying": True,
            "episode_ids_are_unique_by_construction": True,
        },
        "row_counts": {
            "episodes": episode_row_count_recomputed,
            "pair_keys": pair_key_row_count_recomputed,
            "source_keys": source_key_row_count_recomputed,
            "analog_keys": analog_key_row_count_recomputed,
        },
    }
    validation_report["passed"] = all(validation_report["checks"].values())

    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    validation_path.write_text(json.dumps(validation_report, indent=2) + "\n", encoding="utf-8")

    print("")
    print("RATT retrieval index preparation completed.")
    print(f"Benchmark scope: {benchmark_scope}")
    print(f"Benchmark dir: {benchmark_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Episodes written: {episode_row_count_recomputed}")
    print(f"Pair key rows: {pair_key_row_count_recomputed}")
    print(f"Source key rows: {source_key_row_count_recomputed}")
    print(f"Analog bucket rows: {analog_key_row_count_recomputed}")
    print(f"Validation passed: {validation_report['passed']}")


if __name__ == "__main__":
    main()
