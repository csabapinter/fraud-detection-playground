from __future__ import annotations

import argparse
import csv
import math
import sqlite3
import tempfile
from datetime import datetime
from pathlib import Path


"""
Engineer a separate account feature table for static node-level graph tasks.

This stage is intentionally account-focused and label-agnostic. The project may
later define several different derived account-labeling tasks, including
semi-supervised node classification. To keep those later choices open, this
script does not use laundering labels or pattern membership as features.

The design goal is a broad but clean node feature warehouse:

- preserve the extracted `account_features.csv` snapshot unchanged
- carry that extracted snapshot forward into a new engineered table
- add richer account behavior, concentration, temporal, and local-structure
  summaries derived from the transaction history
- avoid any feature that would already assume a particular downstream label
  definition

Unlike transaction-time feature extraction, a static full-history view is
acceptable here. The intended use case is future static node classification on
the account graph, not transaction-time scoring.
"""


BASE_FEATURES_INPUT = Path("data/5_features/account_features.csv")
TRANSACTIONS_INPUT = Path("data/2_preprocessed/transactions.csv")
DEFAULT_OUTPUT_PATH = Path("data/6_engineered_features/account_features_engineered.csv")

EXPECTED_ACCOUNT_ROWS = 518_581

BASE_TABLE = "account_base_features"
TRANSACTIONS_TABLE = "transactions"

BASE_FIELDNAMES = [
    "bank_id",
    "bank_name",
    "account_number",
    "entity_id",
    "entity_name",
    "entity_type",
    "used_in_transactions",
    "total_incident_tx_count",
    "outbound_tx_count",
    "inbound_tx_count",
    "self_loop_tx_count",
    "outbound_total_amount_paid",
    "outbound_avg_amount_paid",
    "outbound_max_amount_paid",
    "inbound_total_amount_received",
    "inbound_avg_amount_received",
    "inbound_max_amount_received",
    "distinct_outbound_counterparty_count",
    "distinct_inbound_counterparty_count",
    "distinct_outbound_bank_count",
    "distinct_inbound_bank_count",
    "outbound_cross_bank_count",
    "inbound_cross_bank_count",
    "outbound_payment_format_diversity",
    "inbound_payment_format_diversity",
    "outbound_payment_currency_diversity",
    "inbound_receiving_currency_diversity",
    "first_seen_timestamp",
    "last_seen_timestamp",
    "active_day_count",
]

ADDED_FIELDNAMES = [
    "total_counterparty_count",
    "total_bank_count",
    "outbound_tx_fraction",
    "inbound_tx_fraction",
    "outbound_to_inbound_tx_ratio",
    "outbound_to_inbound_amount_ratio",
    "net_amount_flow",
    "absolute_net_amount_flow",
    "avg_outbound_to_inbound_amount_ratio",
    "cross_bank_tx_fraction",
    "self_loop_tx_fraction",
    "tx_per_active_day",
    "active_span_days",
    "outbound_counterparties_per_tx",
    "inbound_counterparties_per_tx",
    "total_counterparties_per_tx",
    "outbound_banks_per_tx",
    "inbound_banks_per_tx",
    "total_banks_per_tx",
    "reciprocal_counterparty_count",
    "reciprocal_counterparty_fraction",
    "outbound_top_counterparty_share",
    "inbound_top_counterparty_share",
    "outbound_counterparty_hhi",
    "inbound_counterparty_hhi",
    "outbound_repeat_counterparty_tx_fraction",
    "inbound_repeat_counterparty_tx_fraction",
    "outbound_one_off_counterparty_share",
    "inbound_one_off_counterparty_share",
    "outbound_top_bank_share",
    "inbound_top_bank_share",
    "outbound_bank_hhi",
    "inbound_bank_hhi",
    "outbound_top_payment_format_share",
    "inbound_top_payment_format_share",
    "outbound_top_currency_share",
    "inbound_top_currency_share",
    "incident_busiest_day_share",
    "incident_busiest_hour_share",
    "incident_mean_interarrival_seconds",
    "incident_std_interarrival_seconds",
    "outbound_amount_coefficient_of_variation",
    "inbound_amount_coefficient_of_variation",
    "outbound_max_to_avg_amount_ratio",
    "inbound_max_to_avg_amount_ratio",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Engineer a separate label-agnostic account feature table for static node-level tasks."
    )
    parser.add_argument(
        "--base-features",
        type=Path,
        default=BASE_FEATURES_INPUT,
        help="Extracted account feature CSV to carry forward as the base snapshot.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path for the engineered account feature CSV.",
    )
    parser.add_argument(
        "--transaction-limit",
        type=int,
        default=None,
        help=(
            "Optional cap on how many transactions to load for a faster validation run. "
            "For the cleanest subset validation, pair this with account_features_subset.csv as the base snapshot."
        ),
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file is missing: {path}")


def rounded(value: float) -> float:
    return round(value, 6)


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def safe_coefficient_of_variation(sum_squares: float, mean: float, count: int) -> float:
    if count <= 0 or mean <= 0:
        return 0.0

    variance = max(0.0, (sum_squares / count) - (mean * mean))
    return math.sqrt(variance) / mean


def active_span_days(first_seen_timestamp: str, last_seen_timestamp: str) -> int:
    if not first_seen_timestamp or not last_seen_timestamp:
        return 0

    first_date = datetime.fromisoformat(first_seen_timestamp).date()
    last_date = datetime.fromisoformat(last_seen_timestamp).date()
    return (last_date - first_date).days + 1


def build_temporary_database(
    base_features_input: Path,
    transactions_input: Path,
    database_path: Path,
    transaction_limit: int | None,
) -> None:
    connection = sqlite3.connect(database_path)
    try:
        cursor = connection.cursor()
        cursor.execute("PRAGMA journal_mode = OFF")
        cursor.execute("PRAGMA synchronous = OFF")
        cursor.execute("PRAGMA temp_store = MEMORY")

        cursor.execute(
            f"""
            CREATE TABLE {BASE_TABLE} (
                bank_id TEXT NOT NULL,
                bank_name TEXT NOT NULL,
                account_number TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                entity_name TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                used_in_transactions INTEGER NOT NULL,
                total_incident_tx_count INTEGER NOT NULL,
                outbound_tx_count INTEGER NOT NULL,
                inbound_tx_count INTEGER NOT NULL,
                self_loop_tx_count INTEGER NOT NULL,
                outbound_total_amount_paid REAL NOT NULL,
                outbound_avg_amount_paid REAL NOT NULL,
                outbound_max_amount_paid REAL NOT NULL,
                inbound_total_amount_received REAL NOT NULL,
                inbound_avg_amount_received REAL NOT NULL,
                inbound_max_amount_received REAL NOT NULL,
                distinct_outbound_counterparty_count INTEGER NOT NULL,
                distinct_inbound_counterparty_count INTEGER NOT NULL,
                distinct_outbound_bank_count INTEGER NOT NULL,
                distinct_inbound_bank_count INTEGER NOT NULL,
                outbound_cross_bank_count INTEGER NOT NULL,
                inbound_cross_bank_count INTEGER NOT NULL,
                outbound_payment_format_diversity INTEGER NOT NULL,
                inbound_payment_format_diversity INTEGER NOT NULL,
                outbound_payment_currency_diversity INTEGER NOT NULL,
                inbound_receiving_currency_diversity INTEGER NOT NULL,
                first_seen_timestamp TEXT NOT NULL,
                last_seen_timestamp TEXT NOT NULL,
                active_day_count INTEGER NOT NULL
            )
            """
        )
        cursor.execute(
            f"""
            CREATE TABLE {TRANSACTIONS_TABLE} (
                tx_id TEXT NOT NULL,
                row_number INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                from_bank_id TEXT NOT NULL,
                from_account_number TEXT NOT NULL,
                to_bank_id TEXT NOT NULL,
                to_account_number TEXT NOT NULL,
                amount_paid REAL NOT NULL,
                payment_currency TEXT NOT NULL,
                amount_received REAL NOT NULL,
                receiving_currency TEXT NOT NULL,
                payment_format TEXT NOT NULL
            )
            """
        )

        base_insert_sql = (
            f"INSERT INTO {BASE_TABLE} ("
            "bank_id, bank_name, account_number, entity_id, entity_name, entity_type, "
            "used_in_transactions, total_incident_tx_count, outbound_tx_count, inbound_tx_count, self_loop_tx_count, "
            "outbound_total_amount_paid, outbound_avg_amount_paid, outbound_max_amount_paid, "
            "inbound_total_amount_received, inbound_avg_amount_received, inbound_max_amount_received, "
            "distinct_outbound_counterparty_count, distinct_inbound_counterparty_count, "
            "distinct_outbound_bank_count, distinct_inbound_bank_count, "
            "outbound_cross_bank_count, inbound_cross_bank_count, "
            "outbound_payment_format_diversity, inbound_payment_format_diversity, "
            "outbound_payment_currency_diversity, inbound_receiving_currency_diversity, "
            "first_seen_timestamp, last_seen_timestamp, active_day_count"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        transaction_insert_sql = (
            f"INSERT INTO {TRANSACTIONS_TABLE} ("
            "tx_id, row_number, timestamp, from_bank_id, from_account_number, "
            "to_bank_id, to_account_number, amount_paid, payment_currency, "
            "amount_received, receiving_currency, payment_format"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )

        base_batch: list[tuple[object, ...]] = []
        with base_features_input.open("r", encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            for row in reader:
                base_batch.append(
                    (
                        row["bank_id"],
                        row["bank_name"],
                        row["account_number"],
                        row["entity_id"],
                        row["entity_name"],
                        row["entity_type"],
                        int(row["used_in_transactions"]),
                        int(row["total_incident_tx_count"]),
                        int(row["outbound_tx_count"]),
                        int(row["inbound_tx_count"]),
                        int(row["self_loop_tx_count"]),
                        float(row["outbound_total_amount_paid"]),
                        float(row["outbound_avg_amount_paid"]),
                        float(row["outbound_max_amount_paid"]),
                        float(row["inbound_total_amount_received"]),
                        float(row["inbound_avg_amount_received"]),
                        float(row["inbound_max_amount_received"]),
                        int(row["distinct_outbound_counterparty_count"]),
                        int(row["distinct_inbound_counterparty_count"]),
                        int(row["distinct_outbound_bank_count"]),
                        int(row["distinct_inbound_bank_count"]),
                        int(row["outbound_cross_bank_count"]),
                        int(row["inbound_cross_bank_count"]),
                        int(row["outbound_payment_format_diversity"]),
                        int(row["inbound_payment_format_diversity"]),
                        int(row["outbound_payment_currency_diversity"]),
                        int(row["inbound_receiving_currency_diversity"]),
                        row["first_seen_timestamp"],
                        row["last_seen_timestamp"],
                        int(row["active_day_count"]),
                    )
                )
                if len(base_batch) >= 10_000:
                    cursor.executemany(base_insert_sql, base_batch)
                    base_batch.clear()
        if base_batch:
            cursor.executemany(base_insert_sql, base_batch)

        transaction_batch: list[tuple[object, ...]] = []
        loaded_transactions = 0
        with transactions_input.open("r", encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            for row in reader:
                if transaction_limit is not None and loaded_transactions >= transaction_limit:
                    break

                loaded_transactions += 1
                transaction_batch.append(
                    (
                        row["tx_id"],
                        int(row["row_number"]),
                        row["timestamp"],
                        row["from_bank_id"],
                        row["from_account_number"],
                        row["to_bank_id"],
                        row["to_account_number"],
                        float(row["amount_paid"]),
                        row["payment_currency"],
                        float(row["amount_received"]),
                        row["receiving_currency"],
                        row["payment_format"],
                    )
                )
                if len(transaction_batch) >= 10_000:
                    cursor.executemany(transaction_insert_sql, transaction_batch)
                    transaction_batch.clear()
        if transaction_batch:
            cursor.executemany(transaction_insert_sql, transaction_batch)

        cursor.execute(f"CREATE INDEX idx_{BASE_TABLE}_key ON {BASE_TABLE} (bank_id, account_number)")
        cursor.execute(
            f"CREATE INDEX idx_{TRANSACTIONS_TABLE}_from_key "
            f"ON {TRANSACTIONS_TABLE} (from_bank_id, from_account_number)"
        )
        cursor.execute(
            f"CREATE INDEX idx_{TRANSACTIONS_TABLE}_to_key "
            f"ON {TRANSACTIONS_TABLE} (to_bank_id, to_account_number)"
        )
        cursor.execute(f"CREATE INDEX idx_{TRANSACTIONS_TABLE}_timestamp_row ON {TRANSACTIONS_TABLE} (timestamp, row_number)")
        connection.commit()
    finally:
        connection.close()


def iter_engineered_rows(database_path: Path) -> sqlite3.Cursor:
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row

    query = f"""
        WITH
        outbound_counterparty AS (
            SELECT
                from_bank_id AS bank_id,
                from_account_number AS account_number,
                printf('%s|%s', to_bank_id, to_account_number) AS counterparty_key,
                COUNT(*) AS tx_count
            FROM {TRANSACTIONS_TABLE}
            GROUP BY from_bank_id, from_account_number, counterparty_key
        ),
        outbound_counterparty_stats AS (
            SELECT
                bank_id,
                account_number,
                1.0 * MAX(tx_count) / SUM(tx_count) AS outbound_top_counterparty_share,
                1.0 * SUM(tx_count * tx_count) / (SUM(tx_count) * SUM(tx_count)) AS outbound_counterparty_hhi,
                1.0 * SUM(CASE WHEN tx_count > 1 THEN tx_count ELSE 0 END) / SUM(tx_count)
                    AS outbound_repeat_counterparty_tx_fraction,
                -- This is counterparty-weighted rather than transaction-weighted:
                -- it measures how many distinct counterparties were one-off.
                1.0 * SUM(CASE WHEN tx_count = 1 THEN 1 ELSE 0 END) / COUNT(*)
                    AS outbound_one_off_counterparty_share
            FROM outbound_counterparty
            GROUP BY bank_id, account_number
        ),
        inbound_counterparty AS (
            SELECT
                to_bank_id AS bank_id,
                to_account_number AS account_number,
                printf('%s|%s', from_bank_id, from_account_number) AS counterparty_key,
                COUNT(*) AS tx_count
            FROM {TRANSACTIONS_TABLE}
            GROUP BY to_bank_id, to_account_number, counterparty_key
        ),
        inbound_counterparty_stats AS (
            SELECT
                bank_id,
                account_number,
                1.0 * MAX(tx_count) / SUM(tx_count) AS inbound_top_counterparty_share,
                1.0 * SUM(tx_count * tx_count) / (SUM(tx_count) * SUM(tx_count)) AS inbound_counterparty_hhi,
                1.0 * SUM(CASE WHEN tx_count > 1 THEN tx_count ELSE 0 END) / SUM(tx_count)
                    AS inbound_repeat_counterparty_tx_fraction,
                1.0 * SUM(CASE WHEN tx_count = 1 THEN 1 ELSE 0 END) / COUNT(*)
                    AS inbound_one_off_counterparty_share
            FROM inbound_counterparty
            GROUP BY bank_id, account_number
        ),
        all_counterparties AS (
            SELECT DISTINCT
                from_bank_id AS bank_id,
                from_account_number AS account_number,
                printf('%s|%s', to_bank_id, to_account_number) AS counterparty_key
            FROM {TRANSACTIONS_TABLE}
            UNION
            SELECT DISTINCT
                to_bank_id AS bank_id,
                to_account_number AS account_number,
                printf('%s|%s', from_bank_id, from_account_number) AS counterparty_key
            FROM {TRANSACTIONS_TABLE}
        ),
        total_counterparties AS (
            SELECT
                bank_id,
                account_number,
                COUNT(*) AS total_counterparty_count
            FROM all_counterparties
            GROUP BY bank_id, account_number
        ),
        outbound_neighbors AS (
            SELECT DISTINCT
                from_bank_id AS bank_id,
                from_account_number AS account_number,
                printf('%s|%s', to_bank_id, to_account_number) AS counterparty_key
            FROM {TRANSACTIONS_TABLE}
        ),
        inbound_neighbors AS (
            SELECT DISTINCT
                to_bank_id AS bank_id,
                to_account_number AS account_number,
                printf('%s|%s', from_bank_id, from_account_number) AS counterparty_key
            FROM {TRANSACTIONS_TABLE}
        ),
        reciprocal_counterparties AS (
            SELECT
                outbound_neighbors.bank_id,
                outbound_neighbors.account_number,
                COUNT(*) AS reciprocal_counterparty_count
            FROM outbound_neighbors
            JOIN inbound_neighbors
              ON outbound_neighbors.bank_id = inbound_neighbors.bank_id
             AND outbound_neighbors.account_number = inbound_neighbors.account_number
             AND outbound_neighbors.counterparty_key = inbound_neighbors.counterparty_key
            GROUP BY outbound_neighbors.bank_id, outbound_neighbors.account_number
        ),
        outbound_bank_counts AS (
            SELECT
                from_bank_id AS bank_id,
                from_account_number AS account_number,
                to_bank_id AS counterparty_bank_id,
                COUNT(*) AS tx_count
            FROM {TRANSACTIONS_TABLE}
            GROUP BY from_bank_id, from_account_number, to_bank_id
        ),
        outbound_bank_stats AS (
            SELECT
                bank_id,
                account_number,
                1.0 * MAX(tx_count) / SUM(tx_count) AS outbound_top_bank_share,
                1.0 * SUM(tx_count * tx_count) / (SUM(tx_count) * SUM(tx_count)) AS outbound_bank_hhi
            FROM outbound_bank_counts
            GROUP BY bank_id, account_number
        ),
        inbound_bank_counts AS (
            SELECT
                to_bank_id AS bank_id,
                to_account_number AS account_number,
                from_bank_id AS counterparty_bank_id,
                COUNT(*) AS tx_count
            FROM {TRANSACTIONS_TABLE}
            GROUP BY to_bank_id, to_account_number, from_bank_id
        ),
        inbound_bank_stats AS (
            SELECT
                bank_id,
                account_number,
                1.0 * MAX(tx_count) / SUM(tx_count) AS inbound_top_bank_share,
                1.0 * SUM(tx_count * tx_count) / (SUM(tx_count) * SUM(tx_count)) AS inbound_bank_hhi
            FROM inbound_bank_counts
            GROUP BY bank_id, account_number
        ),
        all_banks AS (
            SELECT DISTINCT
                from_bank_id AS bank_id,
                from_account_number AS account_number,
                to_bank_id AS counterparty_bank_id
            FROM {TRANSACTIONS_TABLE}
            UNION
            SELECT DISTINCT
                to_bank_id AS bank_id,
                to_account_number AS account_number,
                from_bank_id AS counterparty_bank_id
            FROM {TRANSACTIONS_TABLE}
        ),
        total_banks AS (
            SELECT
                bank_id,
                account_number,
                COUNT(*) AS total_bank_count
            FROM all_banks
            GROUP BY bank_id, account_number
        ),
        outbound_format_counts AS (
            SELECT
                from_bank_id AS bank_id,
                from_account_number AS account_number,
                payment_format,
                COUNT(*) AS tx_count
            FROM {TRANSACTIONS_TABLE}
            GROUP BY from_bank_id, from_account_number, payment_format
        ),
        outbound_format_stats AS (
            SELECT
                bank_id,
                account_number,
                1.0 * MAX(tx_count) / SUM(tx_count) AS outbound_top_payment_format_share
            FROM outbound_format_counts
            GROUP BY bank_id, account_number
        ),
        inbound_format_counts AS (
            SELECT
                to_bank_id AS bank_id,
                to_account_number AS account_number,
                payment_format,
                COUNT(*) AS tx_count
            FROM {TRANSACTIONS_TABLE}
            GROUP BY to_bank_id, to_account_number, payment_format
        ),
        inbound_format_stats AS (
            SELECT
                bank_id,
                account_number,
                1.0 * MAX(tx_count) / SUM(tx_count) AS inbound_top_payment_format_share
            FROM inbound_format_counts
            GROUP BY bank_id, account_number
        ),
        outbound_currency_counts AS (
            SELECT
                from_bank_id AS bank_id,
                from_account_number AS account_number,
                payment_currency,
                COUNT(*) AS tx_count
            FROM {TRANSACTIONS_TABLE}
            GROUP BY from_bank_id, from_account_number, payment_currency
        ),
        outbound_currency_stats AS (
            SELECT
                bank_id,
                account_number,
                1.0 * MAX(tx_count) / SUM(tx_count) AS outbound_top_currency_share
            FROM outbound_currency_counts
            GROUP BY bank_id, account_number
        ),
        inbound_currency_counts AS (
            SELECT
                to_bank_id AS bank_id,
                to_account_number AS account_number,
                receiving_currency,
                COUNT(*) AS tx_count
            FROM {TRANSACTIONS_TABLE}
            GROUP BY to_bank_id, to_account_number, receiving_currency
        ),
        inbound_currency_stats AS (
            SELECT
                bank_id,
                account_number,
                1.0 * MAX(tx_count) / SUM(tx_count) AS inbound_top_currency_share
            FROM inbound_currency_counts
            GROUP BY bank_id, account_number
        ),
        incident_events AS (
            SELECT
                from_bank_id AS bank_id,
                from_account_number AS account_number,
                tx_id,
                row_number,
                timestamp,
                substr(timestamp, 1, 10) AS activity_day,
                substr(timestamp, 12, 2) AS activity_hour
            FROM {TRANSACTIONS_TABLE}
            UNION
            SELECT
                to_bank_id AS bank_id,
                to_account_number AS account_number,
                tx_id,
                row_number,
                timestamp,
                substr(timestamp, 1, 10) AS activity_day,
                substr(timestamp, 12, 2) AS activity_hour
            FROM {TRANSACTIONS_TABLE}
        ),
        incident_by_day AS (
            SELECT
                bank_id,
                account_number,
                activity_day,
                COUNT(*) AS tx_count
            FROM incident_events
            GROUP BY bank_id, account_number, activity_day
        ),
        incident_day_stats AS (
            SELECT
                bank_id,
                account_number,
                1.0 * MAX(tx_count) / SUM(tx_count) AS incident_busiest_day_share
            FROM incident_by_day
            GROUP BY bank_id, account_number
        ),
        incident_by_hour AS (
            SELECT
                bank_id,
                account_number,
                activity_hour,
                COUNT(*) AS tx_count
            FROM incident_events
            GROUP BY bank_id, account_number, activity_hour
        ),
        incident_hour_stats AS (
            SELECT
                bank_id,
                account_number,
                1.0 * MAX(tx_count) / SUM(tx_count) AS incident_busiest_hour_share
            FROM incident_by_hour
            GROUP BY bank_id, account_number
        ),
        incident_ordered AS (
            SELECT
                bank_id,
                account_number,
                timestamp,
                row_number,
                LAG(timestamp) OVER (
                    PARTITION BY bank_id, account_number
                    ORDER BY timestamp, row_number
                ) AS previous_timestamp
            FROM incident_events
        ),
        incident_intervals AS (
            SELECT
                bank_id,
                account_number,
                CAST(strftime('%s', timestamp) AS INTEGER)
                    - CAST(strftime('%s', previous_timestamp) AS INTEGER) AS interval_seconds
            FROM incident_ordered
            WHERE previous_timestamp IS NOT NULL
        ),
        incident_interarrival_stats AS (
            SELECT
                bank_id,
                account_number,
                AVG(1.0 * interval_seconds) AS incident_mean_interarrival_seconds,
                AVG(1.0 * interval_seconds * interval_seconds) AS incident_mean_squared_interarrival_seconds
            FROM incident_intervals
            GROUP BY bank_id, account_number
        ),
        outbound_amount_squares AS (
            SELECT
                from_bank_id AS bank_id,
                from_account_number AS account_number,
                SUM(1.0 * amount_paid * amount_paid) AS outbound_amount_sum_squares
            FROM {TRANSACTIONS_TABLE}
            GROUP BY from_bank_id, from_account_number
        ),
        inbound_amount_squares AS (
            SELECT
                to_bank_id AS bank_id,
                to_account_number AS account_number,
                SUM(1.0 * amount_received * amount_received) AS inbound_amount_sum_squares
            FROM {TRANSACTIONS_TABLE}
            GROUP BY to_bank_id, to_account_number
        )
        SELECT
            base.*,
            COALESCE(total_counterparties.total_counterparty_count, 0) AS total_counterparty_count,
            COALESCE(total_banks.total_bank_count, 0) AS total_bank_count,
            COALESCE(reciprocal_counterparties.reciprocal_counterparty_count, 0) AS reciprocal_counterparty_count,
            COALESCE(outbound_counterparty_stats.outbound_top_counterparty_share, 0.0)
                AS outbound_top_counterparty_share,
            COALESCE(inbound_counterparty_stats.inbound_top_counterparty_share, 0.0)
                AS inbound_top_counterparty_share,
            COALESCE(outbound_counterparty_stats.outbound_counterparty_hhi, 0.0)
                AS outbound_counterparty_hhi,
            COALESCE(inbound_counterparty_stats.inbound_counterparty_hhi, 0.0)
                AS inbound_counterparty_hhi,
            COALESCE(outbound_counterparty_stats.outbound_repeat_counterparty_tx_fraction, 0.0)
                AS outbound_repeat_counterparty_tx_fraction,
            COALESCE(inbound_counterparty_stats.inbound_repeat_counterparty_tx_fraction, 0.0)
                AS inbound_repeat_counterparty_tx_fraction,
            COALESCE(outbound_counterparty_stats.outbound_one_off_counterparty_share, 0.0)
                AS outbound_one_off_counterparty_share,
            COALESCE(inbound_counterparty_stats.inbound_one_off_counterparty_share, 0.0)
                AS inbound_one_off_counterparty_share,
            COALESCE(outbound_bank_stats.outbound_top_bank_share, 0.0) AS outbound_top_bank_share,
            COALESCE(inbound_bank_stats.inbound_top_bank_share, 0.0) AS inbound_top_bank_share,
            COALESCE(outbound_bank_stats.outbound_bank_hhi, 0.0) AS outbound_bank_hhi,
            COALESCE(inbound_bank_stats.inbound_bank_hhi, 0.0) AS inbound_bank_hhi,
            COALESCE(outbound_format_stats.outbound_top_payment_format_share, 0.0)
                AS outbound_top_payment_format_share,
            COALESCE(inbound_format_stats.inbound_top_payment_format_share, 0.0)
                AS inbound_top_payment_format_share,
            COALESCE(outbound_currency_stats.outbound_top_currency_share, 0.0) AS outbound_top_currency_share,
            COALESCE(inbound_currency_stats.inbound_top_currency_share, 0.0) AS inbound_top_currency_share,
            COALESCE(incident_day_stats.incident_busiest_day_share, 0.0) AS incident_busiest_day_share,
            COALESCE(incident_hour_stats.incident_busiest_hour_share, 0.0) AS incident_busiest_hour_share,
            COALESCE(incident_interarrival_stats.incident_mean_interarrival_seconds, 0.0)
                AS incident_mean_interarrival_seconds,
            COALESCE(incident_interarrival_stats.incident_mean_squared_interarrival_seconds, 0.0)
                AS incident_mean_squared_interarrival_seconds,
            COALESCE(outbound_amount_squares.outbound_amount_sum_squares, 0.0) AS outbound_amount_sum_squares,
            COALESCE(inbound_amount_squares.inbound_amount_sum_squares, 0.0) AS inbound_amount_sum_squares
        FROM {BASE_TABLE} AS base
        LEFT JOIN total_counterparties
            ON base.bank_id = total_counterparties.bank_id
           AND base.account_number = total_counterparties.account_number
        LEFT JOIN total_banks
            ON base.bank_id = total_banks.bank_id
           AND base.account_number = total_banks.account_number
        LEFT JOIN reciprocal_counterparties
            ON base.bank_id = reciprocal_counterparties.bank_id
           AND base.account_number = reciprocal_counterparties.account_number
        LEFT JOIN outbound_counterparty_stats
            ON base.bank_id = outbound_counterparty_stats.bank_id
           AND base.account_number = outbound_counterparty_stats.account_number
        LEFT JOIN inbound_counterparty_stats
            ON base.bank_id = inbound_counterparty_stats.bank_id
           AND base.account_number = inbound_counterparty_stats.account_number
        LEFT JOIN outbound_bank_stats
            ON base.bank_id = outbound_bank_stats.bank_id
           AND base.account_number = outbound_bank_stats.account_number
        LEFT JOIN inbound_bank_stats
            ON base.bank_id = inbound_bank_stats.bank_id
           AND base.account_number = inbound_bank_stats.account_number
        LEFT JOIN outbound_format_stats
            ON base.bank_id = outbound_format_stats.bank_id
           AND base.account_number = outbound_format_stats.account_number
        LEFT JOIN inbound_format_stats
            ON base.bank_id = inbound_format_stats.bank_id
           AND base.account_number = inbound_format_stats.account_number
        LEFT JOIN outbound_currency_stats
            ON base.bank_id = outbound_currency_stats.bank_id
           AND base.account_number = outbound_currency_stats.account_number
        LEFT JOIN inbound_currency_stats
            ON base.bank_id = inbound_currency_stats.bank_id
           AND base.account_number = inbound_currency_stats.account_number
        LEFT JOIN incident_day_stats
            ON base.bank_id = incident_day_stats.bank_id
           AND base.account_number = incident_day_stats.account_number
        LEFT JOIN incident_hour_stats
            ON base.bank_id = incident_hour_stats.bank_id
           AND base.account_number = incident_hour_stats.account_number
        LEFT JOIN incident_interarrival_stats
            ON base.bank_id = incident_interarrival_stats.bank_id
           AND base.account_number = incident_interarrival_stats.account_number
        LEFT JOIN outbound_amount_squares
            ON base.bank_id = outbound_amount_squares.bank_id
           AND base.account_number = outbound_amount_squares.account_number
        LEFT JOIN inbound_amount_squares
            ON base.bank_id = inbound_amount_squares.bank_id
           AND base.account_number = inbound_amount_squares.account_number
        ORDER BY CAST(base.bank_id AS INTEGER), base.account_number
    """
    return connection.execute(query)


def main() -> None:
    args = parse_args()
    base_features_input: Path = args.base_features
    output_path: Path = args.output
    transaction_limit: int | None = args.transaction_limit

    require_file(base_features_input)
    require_file(TRANSACTIONS_INPUT)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="fd_account_engineering_sqlite_") as temp_dir, output_path.open(
        "w", encoding="utf-8", newline=""
    ) as target:
        database_path = Path(temp_dir) / "account_engineering.sqlite"
        build_temporary_database(base_features_input, TRANSACTIONS_INPUT, database_path, transaction_limit)
        rows = iter_engineered_rows(database_path)

        writer = csv.DictWriter(target, fieldnames=BASE_FIELDNAMES + ADDED_FIELDNAMES)
        writer.writeheader()

        written_rows = 0
        active_accounts = 0

        try:
            for row in rows:
                written_rows += 1
                active_accounts += int(row["used_in_transactions"])

                total_incident_tx_count = int(row["total_incident_tx_count"])
                outbound_tx_count = int(row["outbound_tx_count"])
                inbound_tx_count = int(row["inbound_tx_count"])
                active_day_count = int(row["active_day_count"])
                outbound_total_amount_paid = float(row["outbound_total_amount_paid"])
                inbound_total_amount_received = float(row["inbound_total_amount_received"])
                outbound_avg_amount_paid = float(row["outbound_avg_amount_paid"])
                inbound_avg_amount_received = float(row["inbound_avg_amount_received"])
                outbound_max_amount_paid = float(row["outbound_max_amount_paid"])
                inbound_max_amount_received = float(row["inbound_max_amount_received"])
                total_counterparty_count = int(row["total_counterparty_count"])
                total_bank_count = int(row["total_bank_count"])
                reciprocal_counterparty_count = int(row["reciprocal_counterparty_count"])
                outbound_amount_sum_squares = float(row["outbound_amount_sum_squares"])
                inbound_amount_sum_squares = float(row["inbound_amount_sum_squares"])
                incident_mean_interarrival_seconds = float(row["incident_mean_interarrival_seconds"])
                incident_mean_squared_interarrival_seconds = float(row["incident_mean_squared_interarrival_seconds"])
                first_seen_timestamp = row["first_seen_timestamp"]
                last_seen_timestamp = row["last_seen_timestamp"]

                incident_std_interarrival_seconds = 0.0
                if incident_mean_interarrival_seconds > 0:
                    variance = max(
                        0.0,
                        incident_mean_squared_interarrival_seconds - (incident_mean_interarrival_seconds**2),
                    )
                    incident_std_interarrival_seconds = math.sqrt(variance)

                engineered_row = {
                    key: row[key]
                    for key in BASE_FIELDNAMES
                }
                engineered_row.update(
                    {
                        # These features normalize the raw activity counts into
                        # directionality and balance summaries that are easier
                        # to compare across low- and high-volume accounts.
                        "total_counterparty_count": total_counterparty_count,
                        "total_bank_count": total_bank_count,
                        "outbound_tx_fraction": rounded(safe_ratio(outbound_tx_count, total_incident_tx_count)),
                        "inbound_tx_fraction": rounded(safe_ratio(inbound_tx_count, total_incident_tx_count)),
                        "outbound_to_inbound_tx_ratio": rounded(safe_ratio(outbound_tx_count, inbound_tx_count)),
                        "outbound_to_inbound_amount_ratio": rounded(
                            safe_ratio(outbound_total_amount_paid, inbound_total_amount_received)
                        ),
                        "net_amount_flow": rounded(inbound_total_amount_received - outbound_total_amount_paid),
                        "absolute_net_amount_flow": rounded(
                            abs(inbound_total_amount_received - outbound_total_amount_paid)
                        ),
                        "avg_outbound_to_inbound_amount_ratio": rounded(
                            safe_ratio(outbound_avg_amount_paid, inbound_avg_amount_received)
                        ),
                        "cross_bank_tx_fraction": rounded(
                            safe_ratio(
                                int(row["outbound_cross_bank_count"]) + int(row["inbound_cross_bank_count"]),
                                total_incident_tx_count,
                            )
                        ),
                        "self_loop_tx_fraction": rounded(safe_ratio(int(row["self_loop_tx_count"]), total_incident_tx_count)),
                        "tx_per_active_day": rounded(safe_ratio(total_incident_tx_count, active_day_count)),
                        "active_span_days": active_span_days(first_seen_timestamp, last_seen_timestamp),
                        # Diversity and normalization features characterize how
                        # broad the account's local neighborhood is.
                        "outbound_counterparties_per_tx": rounded(
                            safe_ratio(int(row["distinct_outbound_counterparty_count"]), outbound_tx_count)
                        ),
                        "inbound_counterparties_per_tx": rounded(
                            safe_ratio(int(row["distinct_inbound_counterparty_count"]), inbound_tx_count)
                        ),
                        "total_counterparties_per_tx": rounded(
                            safe_ratio(total_counterparty_count, total_incident_tx_count)
                        ),
                        "outbound_banks_per_tx": rounded(safe_ratio(int(row["distinct_outbound_bank_count"]), outbound_tx_count)),
                        "inbound_banks_per_tx": rounded(safe_ratio(int(row["distinct_inbound_bank_count"]), inbound_tx_count)),
                        "total_banks_per_tx": rounded(safe_ratio(total_bank_count, total_incident_tx_count)),
                        # Reciprocity is a simple but useful graph-native node
                        # feature for later node-classification experiments.
                        "reciprocal_counterparty_count": reciprocal_counterparty_count,
                        "reciprocal_counterparty_fraction": rounded(
                            safe_ratio(reciprocal_counterparty_count, total_counterparty_count)
                        ),
                        # Concentration metrics help distinguish diverse
                        # behavior from behavior dominated by a few repeated
                        # neighbors, banks, or transaction types.
                        "outbound_top_counterparty_share": rounded(float(row["outbound_top_counterparty_share"])),
                        "inbound_top_counterparty_share": rounded(float(row["inbound_top_counterparty_share"])),
                        "outbound_counterparty_hhi": rounded(float(row["outbound_counterparty_hhi"])),
                        "inbound_counterparty_hhi": rounded(float(row["inbound_counterparty_hhi"])),
                        "outbound_repeat_counterparty_tx_fraction": rounded(
                            float(row["outbound_repeat_counterparty_tx_fraction"])
                        ),
                        "inbound_repeat_counterparty_tx_fraction": rounded(
                            float(row["inbound_repeat_counterparty_tx_fraction"])
                        ),
                        "outbound_one_off_counterparty_share": rounded(
                            float(row["outbound_one_off_counterparty_share"])
                        ),
                        "inbound_one_off_counterparty_share": rounded(
                            float(row["inbound_one_off_counterparty_share"])
                        ),
                        "outbound_top_bank_share": rounded(float(row["outbound_top_bank_share"])),
                        "inbound_top_bank_share": rounded(float(row["inbound_top_bank_share"])),
                        "outbound_bank_hhi": rounded(float(row["outbound_bank_hhi"])),
                        "inbound_bank_hhi": rounded(float(row["inbound_bank_hhi"])),
                        "outbound_top_payment_format_share": rounded(
                            float(row["outbound_top_payment_format_share"])
                        ),
                        "inbound_top_payment_format_share": rounded(
                            float(row["inbound_top_payment_format_share"])
                        ),
                        "outbound_top_currency_share": rounded(float(row["outbound_top_currency_share"])),
                        "inbound_top_currency_share": rounded(float(row["inbound_top_currency_share"])),
                        # Temporal shape features stay label-agnostic while
                        # still capturing whether the node's activity is steady
                        # or concentrated into bursts.
                        "incident_busiest_day_share": rounded(float(row["incident_busiest_day_share"])),
                        "incident_busiest_hour_share": rounded(float(row["incident_busiest_hour_share"])),
                        "incident_mean_interarrival_seconds": rounded(incident_mean_interarrival_seconds),
                        "incident_std_interarrival_seconds": rounded(incident_std_interarrival_seconds),
                        # Amount-shape features summarize how variable the
                        # account's transferred amounts are, without assuming a
                        # downstream label definition.
                        "outbound_amount_coefficient_of_variation": rounded(
                            safe_coefficient_of_variation(
                                outbound_amount_sum_squares,
                                outbound_avg_amount_paid,
                                outbound_tx_count,
                            )
                        ),
                        "inbound_amount_coefficient_of_variation": rounded(
                            safe_coefficient_of_variation(
                                inbound_amount_sum_squares,
                                inbound_avg_amount_received,
                                inbound_tx_count,
                            )
                        ),
                        "outbound_max_to_avg_amount_ratio": rounded(
                            safe_ratio(outbound_max_amount_paid, outbound_avg_amount_paid)
                        ),
                        "inbound_max_to_avg_amount_ratio": rounded(
                            safe_ratio(inbound_max_amount_received, inbound_avg_amount_received)
                        ),
                    }
                )
                writer.writerow(engineered_row)
        finally:
            rows.connection.close()

    if written_rows != EXPECTED_ACCOUNT_ROWS:
        raise ValueError(f"Unexpected account row count: expected {EXPECTED_ACCOUNT_ROWS}, saw {written_rows}")

    print("Account feature engineering completed successfully.")
    if transaction_limit is None:
        print("Mode: full engineered export")
    else:
        print(f"Mode: subset engineered export (transaction limit = {transaction_limit})")
    print(f"Base feature input: {base_features_input}")
    print(f"Transactions input: {TRANSACTIONS_INPUT}")
    print(f"Output file: {output_path}")
    print(f"Account rows written: {written_rows}")
    print(f"Accounts marked active in base snapshot: {active_accounts}")


if __name__ == "__main__":
    main()
