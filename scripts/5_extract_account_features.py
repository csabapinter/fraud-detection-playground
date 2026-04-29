from __future__ import annotations

import argparse
import csv
import sqlite3
import tempfile
from pathlib import Path


"""
Extract account-level summary features from the preprocessed AMLworld tables.

This script produces one row per account from the preprocessed accounts table
and enriches it with full-history transaction summaries. The default output is
descriptive: it is useful for exploration, graph inspection, and later static
node-feature experiments, but it should not be treated as training-safe for
transaction-time prediction by default.

That distinction matters:
- `transaction_features.csv` was built under a strict time-safety rule
- `account_features.csv` here is a full-history snapshot unless a limited run is
  requested for validation

Like the transaction feature extractor, this script uses Python's built-in
SQLite support as a local aggregation engine. That keeps the implementation
dependency-free while still allowing multi-million-row grouping and distinct
counts without forcing everything into Python memory at once.
"""


ACCOUNTS_INPUT = Path("data/2_preprocessed/accounts.csv")
TRANSACTIONS_INPUT = Path("data/2_preprocessed/transactions.csv")
DEFAULT_OUTPUT_PATH = Path("data/5_features/account_features.csv")

EXPECTED_ACCOUNT_ROWS = 518_581

ACCOUNTS_TABLE = "accounts"
TRANSACTIONS_TABLE = "transactions"

FIELDNAMES = [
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


def parse_args() -> argparse.Namespace:
    # This stage deliberately keeps a small CLI surface. The goal is a
    # reproducible one-off export, not a general feature platform.
    parser = argparse.ArgumentParser(description="Extract descriptive account-level features from the preprocessed data.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path for the generated account feature CSV.",
    )
    parser.add_argument(
        "--transaction-limit",
        type=int,
        default=None,
        help=(
            "Optional cap on how many transaction rows to load for a faster validation run. "
            "This produces a partial descriptive snapshot and is not intended as a final artifact."
        ),
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file is missing: {path}")


def rounded(value: float) -> float:
    # The raw aggregates are computed in SQLite as floating-point values. Round
    # once at the final serialization boundary so the CSV remains stable across
    # reruns without obscuring the underlying magnitude of the summaries.
    return round(value, 6)


def build_temporary_database(database_path: Path, transaction_limit: int | None) -> None:
    # SQLite is used here for the same reason as in the transaction feature
    # extractor: multi-million-row grouping and distinct counts are awkward to
    # express efficiently in pure in-memory Python dictionaries when the goal is
    # simply to materialize one descriptive snapshot table. Using the standard
    # library keeps the step dependency-free.
    connection = sqlite3.connect(database_path)
    try:
        cursor = connection.cursor()
        cursor.execute("PRAGMA journal_mode = OFF")
        cursor.execute("PRAGMA synchronous = OFF")
        cursor.execute("PRAGMA temp_store = MEMORY")

        cursor.execute(
            f"""
            CREATE TABLE {ACCOUNTS_TABLE} (
                bank_id TEXT NOT NULL,
                bank_name TEXT NOT NULL,
                account_number TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                entity_name TEXT NOT NULL,
                entity_type TEXT NOT NULL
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

        account_insert_sql = (
            f"INSERT INTO {ACCOUNTS_TABLE} "
            "(bank_id, bank_name, account_number, entity_id, entity_name, entity_type) "
            "VALUES (?, ?, ?, ?, ?, ?)"
        )
        transaction_insert_sql = (
            f"INSERT INTO {TRANSACTIONS_TABLE} "
            "("
            "tx_id, row_number, timestamp, from_bank_id, from_account_number, "
            "to_bank_id, to_account_number, amount_paid, payment_currency, "
            "amount_received, receiving_currency, payment_format"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )

        account_batch: list[tuple[object, ...]] = []
        with ACCOUNTS_INPUT.open("r", encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            for row in reader:
                # Accounts are already canonicalized in preprocessing, so this
                # step preserves those identifiers exactly and uses the table as
                # the authoritative universe of accounts to be described.
                account_batch.append(
                    (
                        row["bank_id"],
                        row["bank_name"],
                        row["account_number"],
                        row["entity_id"],
                        row["entity_name"],
                        row["entity_type"],
                    )
                )
                if len(account_batch) >= 10_000:
                    cursor.executemany(account_insert_sql, account_batch)
                    account_batch.clear()
        if account_batch:
            cursor.executemany(account_insert_sql, account_batch)

        transaction_batch: list[tuple[object, ...]] = []
        loaded_transactions = 0
        with TRANSACTIONS_INPUT.open("r", encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            for row in reader:
                if transaction_limit is not None and loaded_transactions >= transaction_limit:
                    break
                loaded_transactions += 1
                # The limited mode exists only for faster validation. It keeps
                # the first N preprocessed transaction rows and therefore
                # produces a partial descriptive snapshot, not a training-safe
                # or chronologically complete view.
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

        cursor.execute(f"CREATE INDEX idx_{ACCOUNTS_TABLE}_key ON {ACCOUNTS_TABLE} (bank_id, account_number)")
        cursor.execute(
            f"CREATE INDEX idx_{TRANSACTIONS_TABLE}_from_key ON {TRANSACTIONS_TABLE} (from_bank_id, from_account_number)"
        )
        cursor.execute(
            f"CREATE INDEX idx_{TRANSACTIONS_TABLE}_to_key ON {TRANSACTIONS_TABLE} (to_bank_id, to_account_number)"
        )
        cursor.execute(f"CREATE INDEX idx_{TRANSACTIONS_TABLE}_timestamp ON {TRANSACTIONS_TABLE} (timestamp)")
        connection.commit()
    finally:
        connection.close()


def iter_account_feature_rows(database_path: Path) -> sqlite3.Cursor:
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row

    # The SQL is organized as small named summaries and then joined back to the
    # full account table. This keeps the output lossless with respect to account
    # cardinality: inactive accounts still appear with zero-valued summaries.
    query = f"""
        WITH
        outbound AS (
            -- Sender-side behavior summaries. These describe how an account
            -- spends funds across counterparties, banks, currencies, and
            -- payment formats over the loaded history.
            SELECT
                from_bank_id AS bank_id,
                from_account_number AS account_number,
                COUNT(*) AS outbound_tx_count,
                SUM(amount_paid) AS outbound_total_amount_paid,
                AVG(amount_paid) AS outbound_avg_amount_paid,
                MAX(amount_paid) AS outbound_max_amount_paid,
                COUNT(DISTINCT printf('%s|%s', to_bank_id, to_account_number)) AS distinct_outbound_counterparty_count,
                COUNT(DISTINCT to_bank_id) AS distinct_outbound_bank_count,
                SUM(CASE WHEN from_bank_id != to_bank_id THEN 1 ELSE 0 END) AS outbound_cross_bank_count,
                COUNT(DISTINCT payment_format) AS outbound_payment_format_diversity,
                COUNT(DISTINCT payment_currency) AS outbound_payment_currency_diversity
            FROM {TRANSACTIONS_TABLE}
            GROUP BY from_bank_id, from_account_number
        ),
        inbound AS (
            -- Receiver-side behavior summaries. The structure mirrors the
            -- outbound block so inbound and outbound context remain symmetric.
            SELECT
                to_bank_id AS bank_id,
                to_account_number AS account_number,
                COUNT(*) AS inbound_tx_count,
                SUM(amount_received) AS inbound_total_amount_received,
                AVG(amount_received) AS inbound_avg_amount_received,
                MAX(amount_received) AS inbound_max_amount_received,
                COUNT(DISTINCT printf('%s|%s', from_bank_id, from_account_number)) AS distinct_inbound_counterparty_count,
                COUNT(DISTINCT from_bank_id) AS distinct_inbound_bank_count,
                SUM(CASE WHEN from_bank_id != to_bank_id THEN 1 ELSE 0 END) AS inbound_cross_bank_count,
                COUNT(DISTINCT payment_format) AS inbound_payment_format_diversity,
                COUNT(DISTINCT receiving_currency) AS inbound_receiving_currency_diversity
            FROM {TRANSACTIONS_TABLE}
            GROUP BY to_bank_id, to_account_number
        ),
        self_loops AS (
            -- Self-loops are worth isolating because they can otherwise be
            -- hard to recover once inbound and outbound traffic are merged into
            -- generic totals.
            SELECT
                from_bank_id AS bank_id,
                from_account_number AS account_number,
                COUNT(*) AS self_loop_tx_count
            FROM {TRANSACTIONS_TABLE}
            WHERE from_bank_id = to_bank_id
              AND from_account_number = to_account_number
            GROUP BY from_bank_id, from_account_number
        ),
        incident_events AS (
            -- The same account can appear as sender or receiver. This union
            -- produces a neutral "account participated in transaction X at
            -- time T" event stream for first/last seen timestamps and active
            -- day counts.
            SELECT
                from_bank_id AS bank_id,
                from_account_number AS account_number,
                tx_id,
                timestamp,
                substr(timestamp, 1, 10) AS activity_day
            FROM {TRANSACTIONS_TABLE}
            UNION
            SELECT
                to_bank_id AS bank_id,
                to_account_number AS account_number,
                tx_id,
                timestamp,
                substr(timestamp, 1, 10) AS activity_day
            FROM {TRANSACTIONS_TABLE}
        ),
        incident AS (
            SELECT
                bank_id,
                account_number,
                COUNT(DISTINCT tx_id) AS total_incident_tx_count,
                MIN(timestamp) AS first_seen_timestamp,
                MAX(timestamp) AS last_seen_timestamp,
                COUNT(DISTINCT activity_day) AS active_day_count
            FROM incident_events
            GROUP BY bank_id, account_number
        )
        SELECT
            a.bank_id,
            a.bank_name,
            a.account_number,
            a.entity_id,
            a.entity_name,
            a.entity_type,
            CASE WHEN incident.total_incident_tx_count IS NULL THEN 0 ELSE 1 END AS used_in_transactions,
            COALESCE(incident.total_incident_tx_count, 0) AS total_incident_tx_count,
            COALESCE(outbound.outbound_tx_count, 0) AS outbound_tx_count,
            COALESCE(inbound.inbound_tx_count, 0) AS inbound_tx_count,
            COALESCE(self_loops.self_loop_tx_count, 0) AS self_loop_tx_count,
            COALESCE(outbound.outbound_total_amount_paid, 0.0) AS outbound_total_amount_paid,
            COALESCE(outbound.outbound_avg_amount_paid, 0.0) AS outbound_avg_amount_paid,
            COALESCE(outbound.outbound_max_amount_paid, 0.0) AS outbound_max_amount_paid,
            COALESCE(inbound.inbound_total_amount_received, 0.0) AS inbound_total_amount_received,
            COALESCE(inbound.inbound_avg_amount_received, 0.0) AS inbound_avg_amount_received,
            COALESCE(inbound.inbound_max_amount_received, 0.0) AS inbound_max_amount_received,
            COALESCE(outbound.distinct_outbound_counterparty_count, 0) AS distinct_outbound_counterparty_count,
            COALESCE(inbound.distinct_inbound_counterparty_count, 0) AS distinct_inbound_counterparty_count,
            COALESCE(outbound.distinct_outbound_bank_count, 0) AS distinct_outbound_bank_count,
            COALESCE(inbound.distinct_inbound_bank_count, 0) AS distinct_inbound_bank_count,
            COALESCE(outbound.outbound_cross_bank_count, 0) AS outbound_cross_bank_count,
            COALESCE(inbound.inbound_cross_bank_count, 0) AS inbound_cross_bank_count,
            COALESCE(outbound.outbound_payment_format_diversity, 0) AS outbound_payment_format_diversity,
            COALESCE(inbound.inbound_payment_format_diversity, 0) AS inbound_payment_format_diversity,
            COALESCE(outbound.outbound_payment_currency_diversity, 0) AS outbound_payment_currency_diversity,
            COALESCE(inbound.inbound_receiving_currency_diversity, 0) AS inbound_receiving_currency_diversity,
            COALESCE(incident.first_seen_timestamp, '') AS first_seen_timestamp,
            COALESCE(incident.last_seen_timestamp, '') AS last_seen_timestamp,
            COALESCE(incident.active_day_count, 0) AS active_day_count
        FROM {ACCOUNTS_TABLE} AS a
        LEFT JOIN outbound
            ON a.bank_id = outbound.bank_id
           AND a.account_number = outbound.account_number
        LEFT JOIN inbound
            ON a.bank_id = inbound.bank_id
           AND a.account_number = inbound.account_number
        LEFT JOIN self_loops
            ON a.bank_id = self_loops.bank_id
           AND a.account_number = self_loops.account_number
        LEFT JOIN incident
            ON a.bank_id = incident.bank_id
           AND a.account_number = incident.account_number
        ORDER BY CAST(a.bank_id AS INTEGER), a.account_number
    """
    return connection.execute(query)


def main() -> None:
    args = parse_args()
    output_path: Path = args.output
    transaction_limit: int | None = args.transaction_limit

    require_file(ACCOUNTS_INPUT)
    require_file(TRANSACTIONS_INPUT)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="fd_account_feature_sqlite_") as temp_dir, output_path.open(
        "w", encoding="utf-8", newline=""
    ) as target:
        database_path = Path(temp_dir) / "account_features.sqlite"
        build_temporary_database(database_path, transaction_limit)
        rows = iter_account_feature_rows(database_path)
        writer = csv.DictWriter(target, fieldnames=FIELDNAMES)
        writer.writeheader()

        written_rows = 0
        active_accounts = 0

        try:
            for row in rows:
                written_rows += 1
                active_accounts += int(row["used_in_transactions"])

                # Serialization is intentionally explicit rather than relying on
                # sqlite3's implicit string conversion. That makes the output
                # schema easier to inspect and keeps integer/float fields stable
                # for later ML ingestion.
                writer.writerow(
                    {
                        "bank_id": row["bank_id"],
                        "bank_name": row["bank_name"],
                        "account_number": row["account_number"],
                        "entity_id": row["entity_id"],
                        "entity_name": row["entity_name"],
                        "entity_type": row["entity_type"],
                        "used_in_transactions": int(row["used_in_transactions"]),
                        "total_incident_tx_count": int(row["total_incident_tx_count"]),
                        "outbound_tx_count": int(row["outbound_tx_count"]),
                        "inbound_tx_count": int(row["inbound_tx_count"]),
                        "self_loop_tx_count": int(row["self_loop_tx_count"]),
                        "outbound_total_amount_paid": rounded(float(row["outbound_total_amount_paid"])),
                        "outbound_avg_amount_paid": rounded(float(row["outbound_avg_amount_paid"])),
                        "outbound_max_amount_paid": rounded(float(row["outbound_max_amount_paid"])),
                        "inbound_total_amount_received": rounded(float(row["inbound_total_amount_received"])),
                        "inbound_avg_amount_received": rounded(float(row["inbound_avg_amount_received"])),
                        "inbound_max_amount_received": rounded(float(row["inbound_max_amount_received"])),
                        "distinct_outbound_counterparty_count": int(row["distinct_outbound_counterparty_count"]),
                        "distinct_inbound_counterparty_count": int(row["distinct_inbound_counterparty_count"]),
                        "distinct_outbound_bank_count": int(row["distinct_outbound_bank_count"]),
                        "distinct_inbound_bank_count": int(row["distinct_inbound_bank_count"]),
                        "outbound_cross_bank_count": int(row["outbound_cross_bank_count"]),
                        "inbound_cross_bank_count": int(row["inbound_cross_bank_count"]),
                        "outbound_payment_format_diversity": int(row["outbound_payment_format_diversity"]),
                        "inbound_payment_format_diversity": int(row["inbound_payment_format_diversity"]),
                        "outbound_payment_currency_diversity": int(row["outbound_payment_currency_diversity"]),
                        "inbound_receiving_currency_diversity": int(row["inbound_receiving_currency_diversity"]),
                        "first_seen_timestamp": row["first_seen_timestamp"],
                        "last_seen_timestamp": row["last_seen_timestamp"],
                        "active_day_count": int(row["active_day_count"]),
                    }
                )
        finally:
            rows.connection.close()

    if written_rows != EXPECTED_ACCOUNT_ROWS:
        raise ValueError(f"Unexpected account row count: expected {EXPECTED_ACCOUNT_ROWS}, saw {written_rows}")

    print("Account feature extraction completed successfully.")
    if transaction_limit is None:
        print("Mode: full-history descriptive export")
    else:
        print(f"Mode: partial descriptive export (transaction limit = {transaction_limit})")
    print(f"Accounts input: {ACCOUNTS_INPUT}")
    print(f"Transactions input: {TRANSACTIONS_INPUT}")
    print(f"Output file: {output_path}")
    print(f"Account rows written: {written_rows}")
    print(f"Accounts active in loaded transactions: {active_accounts}")


if __name__ == "__main__":
    main()
