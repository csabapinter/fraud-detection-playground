from __future__ import annotations

import argparse
import csv
import math
import sqlite3
import tempfile
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Type, TypeVar


"""
Extract time-safe transaction features from the preprocessed AMLworld tables.

This step is intentionally pure Python. RDF and SPARQL remain useful elsewhere
in the project, but rolling transaction features are easier to compute and
validate directly from the canonicalized CSV tables than through a query layer.

The script builds one feature row per transaction for the transaction-level
laundering prediction task. The central design rule is time safety:

- a transaction may use its own direct attributes as features
- historical aggregates may only use transactions already seen at the current
  decision point
- because the dataset has minute-level timestamps, `row_number` is used as the
  deterministic tie-breaker when several transactions share the same minute

The implementation therefore processes the preprocessed transaction table in
non-decreasing `(timestamp, row_number)` order and updates rolling state only
after writing the current feature row.

One source-specific complication matters here: the preprocessed transaction file
preserves source row order, but that row order is not globally chronological.
To avoid "future before past" leakage, the extractor first loads the transaction
table into a temporary SQLite database and then streams it back in sorted time
order. That is heavier than a single pass over the CSV, but it is the simplest
way to keep the time rule correct without adding external dependencies.

The first feature set is deliberately conservative:

- direct transaction attributes
- source-account history summaries
- target-account history summaries
- bank-pair corridor summaries
- simple time-window counts over the last hour and last day

More aggressive multi-hop or label-aware features are intentionally excluded
from v1. The goal here is to create a defensible, leakage-resistant baseline
feature table rather than an exhaustive graph-mining system.
"""


DATASET_SPLIT = "HI-Small"

INPUT_PATH = Path("data/2_preprocessed/transactions.csv")
DEFAULT_OUTPUT_PATH = Path("data/5_features/transaction_features.csv")

EXPECTED_TRANSACTION_ROWS = 5_078_345
EXPECTED_POSITIVE_TRANSACTIONS = 5_177

ONE_HOUR_SECONDS = 60 * 60
ONE_DAY_SECONDS = 24 * 60 * 60
UNIX_EPOCH = datetime(1970, 1, 1)

FIELDNAMES = [
    "tx_id",
    "dataset_split",
    "row_number",
    "timestamp",
    "from_bank_id",
    "from_account_number",
    "to_bank_id",
    "to_account_number",
    "payment_currency",
    "receiving_currency",
    "payment_format",
    "amount_paid",
    "amount_received",
    "log_amount_paid",
    "log_amount_received",
    "absolute_amount_difference",
    "received_to_paid_ratio",
    "is_cross_bank",
    "is_self_loop",
    "is_amount_mismatch",
    "is_currency_mismatch",
    "is_whole_amount_paid",
    "distance_to_nearest_100_paid",
    "distance_to_nearest_1000_paid",
    "hour_of_day",
    "day_index",
    "source_prior_outbound_tx_count",
    "source_prior_outbound_total_amount",
    "source_prior_outbound_avg_amount",
    "source_prior_outbound_same_payment_format_count",
    "source_prior_outbound_same_currency_count",
    "source_prior_outbound_cross_bank_count",
    "source_prior_outbound_self_loop_count",
    "source_prior_outbound_1h_tx_count",
    "source_prior_outbound_1d_tx_count",
    "source_prior_outbound_seconds_since_previous_tx",
    "target_prior_inbound_tx_count",
    "target_prior_inbound_total_amount",
    "target_prior_inbound_avg_amount",
    "target_prior_inbound_same_payment_format_count",
    "target_prior_inbound_same_currency_count",
    "target_prior_inbound_cross_bank_count",
    "target_prior_inbound_self_loop_count",
    "target_prior_inbound_1h_tx_count",
    "target_prior_inbound_1d_tx_count",
    "target_prior_inbound_seconds_since_previous_tx",
    "bank_pair_prior_tx_count",
    "bank_pair_prior_total_amount",
    "bank_pair_prior_avg_amount",
    "bank_pair_prior_1h_tx_count",
    "bank_pair_prior_1d_tx_count",
    "bank_pair_prior_seconds_since_previous_tx",
    "is_laundering",
]


@dataclass
class DirectionalAccountState:
    """
    Rolling state for one account in one direction.

    Source-side and target-side histories are tracked separately because
    outbound and inbound behavior mean different things operationally. Keeping
    those histories distinct makes the feature table easier to interpret later.
    """

    tx_count: int = 0
    total_amount: float = 0.0
    cross_bank_count: int = 0
    self_loop_count: int = 0
    last_timestamp_seconds: int | None = None
    window_1h: deque[int] = field(default_factory=deque)
    window_1d: deque[int] = field(default_factory=deque)
    payment_format_counts: dict[str, int] = field(default_factory=dict)
    currency_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class BankPairState:
    """
    Rolling state for a directed bank pair.

    The first version only keeps simple corridor summaries. That is enough to
    represent whether a transaction is arriving on a frequently used route
    without committing to a broader global graph abstraction yet.
    """

    tx_count: int = 0
    total_amount: float = 0.0
    last_timestamp_seconds: int | None = None
    window_1h: deque[int] = field(default_factory=deque)
    window_1d: deque[int] = field(default_factory=deque)


StateKey = TypeVar("StateKey")
StateValue = TypeVar("StateValue")

ORDERING_TABLE_NAME = "ordered_transactions"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract time-safe transaction features from the preprocessed data.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path for the generated transaction feature CSV.",
    )
    parser.add_argument(
        "--transaction-limit",
        type=int,
        default=None,
        help="Optional cap on how many transactions to process for a faster validation run.",
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file is missing: {path}")


def parse_timestamp_seconds(raw_timestamp: str) -> tuple[datetime, int]:
    parsed = datetime.fromisoformat(raw_timestamp)
    return parsed, int((parsed - UNIX_EPOCH).total_seconds())


def build_ordering_database(input_path: Path, database_path: Path) -> None:
    # SQLite is used here as a one-off local ordering engine. The project is not
    # adopting a database dependency in the broader architecture; this is simply
    # a pragmatic way to sort a multi-million-row CSV in time order using only
    # the Python standard library.
    connection = sqlite3.connect(database_path)
    try:
        cursor = connection.cursor()
        cursor.execute("PRAGMA journal_mode = OFF")
        cursor.execute("PRAGMA synchronous = OFF")
        cursor.execute("PRAGMA temp_store = MEMORY")
        cursor.execute(
            f"""
            CREATE TABLE {ORDERING_TABLE_NAME} (
                tx_id TEXT NOT NULL,
                dataset_split TEXT NOT NULL,
                row_number INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                timestamp_seconds INTEGER NOT NULL,
                from_bank_id TEXT NOT NULL,
                from_account_number TEXT NOT NULL,
                to_bank_id TEXT NOT NULL,
                to_account_number TEXT NOT NULL,
                amount_paid TEXT NOT NULL,
                payment_currency TEXT NOT NULL,
                amount_received TEXT NOT NULL,
                receiving_currency TEXT NOT NULL,
                payment_format TEXT NOT NULL,
                is_laundering TEXT NOT NULL
            )
            """
        )

        insert_sql = (
            f"INSERT INTO {ORDERING_TABLE_NAME} "
            "("
            "tx_id, dataset_split, row_number, timestamp, timestamp_seconds, "
            "from_bank_id, from_account_number, to_bank_id, to_account_number, "
            "amount_paid, payment_currency, amount_received, receiving_currency, "
            "payment_format, is_laundering"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )

        batch: list[tuple[object, ...]] = []
        with input_path.open("r", encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            for row in reader:
                _parsed_timestamp, timestamp_seconds = parse_timestamp_seconds(row["timestamp"])
                batch.append(
                    (
                        row["tx_id"],
                        row["dataset_split"],
                        int(row["row_number"]),
                        row["timestamp"],
                        timestamp_seconds,
                        row["from_bank_id"],
                        row["from_account_number"],
                        row["to_bank_id"],
                        row["to_account_number"],
                        row["amount_paid"],
                        row["payment_currency"],
                        row["amount_received"],
                        row["receiving_currency"],
                        row["payment_format"],
                        row["is_laundering"],
                    )
                )
                if len(batch) >= 10_000:
                    cursor.executemany(insert_sql, batch)
                    batch.clear()

        if batch:
            cursor.executemany(insert_sql, batch)

        cursor.execute(
            f"CREATE INDEX idx_{ORDERING_TABLE_NAME}_timestamp_row ON {ORDERING_TABLE_NAME} (timestamp_seconds, row_number)"
        )
        connection.commit()
    finally:
        connection.close()


def iter_transactions_in_time_order(database_path: Path, transaction_limit: int | None) -> sqlite3.Cursor:
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row

    query = (
        f"SELECT tx_id, dataset_split, row_number, timestamp, timestamp_seconds, "
        "from_bank_id, from_account_number, to_bank_id, to_account_number, "
        "amount_paid, payment_currency, amount_received, receiving_currency, "
        f"payment_format, is_laundering FROM {ORDERING_TABLE_NAME} "
        "ORDER BY timestamp_seconds, row_number"
    )
    parameters: tuple[object, ...] = ()
    if transaction_limit is not None:
        query += " LIMIT ?"
        parameters = (transaction_limit,)

    return connection.execute(query, parameters)


def trim_window(window: deque[int], current_seconds: int, width_seconds: int) -> int:
    # A window stores only already-seen transactions. Because the current row has
    # not yet been inserted, the window length after trimming is exactly the
    # prior-count feature for that horizon.
    while window and current_seconds - window[0] > width_seconds:
        window.popleft()
    return len(window)


def increment_count(mapping: dict[str, int], key: str) -> None:
    mapping[key] = mapping.get(key, 0) + 1


def get_or_create_state(
    mapping: dict[StateKey, StateValue], key: StateKey, factory: Type[StateValue]
) -> StateValue:
    state = mapping.get(key)
    if state is None:
        state = factory()
        mapping[key] = state
    return state


def get_account_index(
    account_index_by_key: dict[tuple[str, str], int], bank_id: str, account_number: str
) -> int:
    key = (bank_id, account_number)
    account_index = account_index_by_key.get(key)
    if account_index is None:
        account_index = len(account_index_by_key)
        account_index_by_key[key] = account_index
    return account_index


def safe_average(total_amount: float, tx_count: int) -> float:
    if tx_count == 0:
        return 0.0
    return total_amount / tx_count


def seconds_since_previous(last_timestamp_seconds: int | None, current_seconds: int) -> int:
    if last_timestamp_seconds is None:
        return -1
    return current_seconds - last_timestamp_seconds


def is_whole_amount(value: float) -> int:
    return int(value.is_integer())


def distance_to_nearest_multiple(value: float, multiple: float) -> float:
    if multiple <= 0:
        raise ValueError(f"Multiple must be positive, got {multiple!r}")
    remainder = value % multiple
    return min(remainder, multiple - remainder) if remainder else 0.0


def label_to_int(raw_label: str) -> int:
    if raw_label == "true":
        return 1
    if raw_label == "false":
        return 0
    raise ValueError(f"Unexpected laundering label: {raw_label!r}")


def rounded(value: float) -> float:
    # The feature table is not meant to preserve arbitrary floating-point noise.
    # Rounding keeps the CSV stable enough for human inspection while retaining
    # more than enough precision for exploratory modeling.
    return round(value, 6)


def main() -> None:
    args = parse_args()
    output_path: Path = args.output
    transaction_limit: int | None = args.transaction_limit

    require_file(INPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    outbound_states: dict[int, DirectionalAccountState] = {}
    inbound_states: dict[int, DirectionalAccountState] = {}
    bank_pair_states: dict[tuple[str, str], BankPairState] = {}
    account_index_by_key: dict[tuple[str, str], int] = {}

    processed_transactions = 0
    positive_transactions = 0
    first_timestamp: datetime | None = None
    previous_sort_key: tuple[int, int] | None = None
    with tempfile.TemporaryDirectory(prefix="fd_feature_sort_") as temp_dir, output_path.open(
        "w", encoding="utf-8", newline=""
    ) as target:
        ordering_database_path = Path(temp_dir) / "ordered_transactions.sqlite"
        build_ordering_database(INPUT_PATH, ordering_database_path)
        # The cursor keeps a reference to its SQLite connection, which is closed
        # explicitly after extraction so the temporary database can be cleaned
        # up before the script exits.
        ordered_rows = iter_transactions_in_time_order(ordering_database_path, transaction_limit)
        writer = csv.DictWriter(target, fieldnames=FIELDNAMES)
        writer.writeheader()

        try:
            for row in ordered_rows:
                processed_transactions += 1

                timestamp_seconds = int(row["timestamp_seconds"])
                parsed_timestamp = datetime.utcfromtimestamp(timestamp_seconds)
                row_number = int(row["row_number"])
                sort_key = (timestamp_seconds, row_number)
                if previous_sort_key is not None and sort_key < previous_sort_key:
                    raise ValueError(
                        "The ordered transaction stream is not monotonic in (timestamp, row_number). "
                        f"Saw {sort_key!r} after {previous_sort_key!r}."
                    )
                previous_sort_key = sort_key

                if first_timestamp is None:
                    first_timestamp = parsed_timestamp
                assert first_timestamp is not None

                from_bank_id = row["from_bank_id"]
                to_bank_id = row["to_bank_id"]
                from_account_number = row["from_account_number"]
                to_account_number = row["to_account_number"]

                payment_currency = row["payment_currency"]
                receiving_currency = row["receiving_currency"]
                payment_format = row["payment_format"]

                amount_paid = float(row["amount_paid"])
                amount_received = float(row["amount_received"])

                from_account_index = get_account_index(account_index_by_key, from_bank_id, from_account_number)
                to_account_index = get_account_index(account_index_by_key, to_bank_id, to_account_number)

                outbound_state = get_or_create_state(outbound_states, from_account_index, DirectionalAccountState)
                inbound_state = get_or_create_state(inbound_states, to_account_index, DirectionalAccountState)
                bank_pair_key = (from_bank_id, to_bank_id)
                bank_pair_state = get_or_create_state(bank_pair_states, bank_pair_key, BankPairState)

                is_cross_bank = int(from_bank_id != to_bank_id)
                is_self_loop = int(from_bank_id == to_bank_id and from_account_number == to_account_number)
                is_amount_mismatch = int(not math.isclose(amount_paid, amount_received, rel_tol=0.0, abs_tol=1e-9))
                is_currency_mismatch = int(payment_currency != receiving_currency)
                is_laundering = label_to_int(row["is_laundering"])
                positive_transactions += is_laundering

                source_prior_outbound_1h = trim_window(outbound_state.window_1h, timestamp_seconds, ONE_HOUR_SECONDS)
                source_prior_outbound_1d = trim_window(outbound_state.window_1d, timestamp_seconds, ONE_DAY_SECONDS)
                target_prior_inbound_1h = trim_window(inbound_state.window_1h, timestamp_seconds, ONE_HOUR_SECONDS)
                target_prior_inbound_1d = trim_window(inbound_state.window_1d, timestamp_seconds, ONE_DAY_SECONDS)
                bank_pair_prior_1h = trim_window(bank_pair_state.window_1h, timestamp_seconds, ONE_HOUR_SECONDS)
                bank_pair_prior_1d = trim_window(bank_pair_state.window_1d, timestamp_seconds, ONE_DAY_SECONDS)

                feature_row = {
                    "tx_id": row["tx_id"],
                    "dataset_split": row["dataset_split"],
                    "row_number": row_number,
                    "timestamp": row["timestamp"],
                    "from_bank_id": from_bank_id,
                    "from_account_number": from_account_number,
                    "to_bank_id": to_bank_id,
                    "to_account_number": to_account_number,
                    "payment_currency": payment_currency,
                    "receiving_currency": receiving_currency,
                    "payment_format": payment_format,
                    "amount_paid": row["amount_paid"],
                    "amount_received": row["amount_received"],
                    "log_amount_paid": rounded(math.log1p(amount_paid)),
                    "log_amount_received": rounded(math.log1p(amount_received)),
                    "absolute_amount_difference": rounded(abs(amount_received - amount_paid)),
                    "received_to_paid_ratio": rounded((amount_received / amount_paid) if amount_paid != 0 else 0.0),
                    "is_cross_bank": is_cross_bank,
                    "is_self_loop": is_self_loop,
                    "is_amount_mismatch": is_amount_mismatch,
                    "is_currency_mismatch": is_currency_mismatch,
                    "is_whole_amount_paid": is_whole_amount(amount_paid),
                    "distance_to_nearest_100_paid": rounded(distance_to_nearest_multiple(amount_paid, 100.0)),
                    "distance_to_nearest_1000_paid": rounded(distance_to_nearest_multiple(amount_paid, 1000.0)),
                    "hour_of_day": parsed_timestamp.hour,
                    "day_index": (parsed_timestamp.date() - first_timestamp.date()).days,
                    "source_prior_outbound_tx_count": outbound_state.tx_count,
                    "source_prior_outbound_total_amount": rounded(outbound_state.total_amount),
                    "source_prior_outbound_avg_amount": rounded(
                        safe_average(outbound_state.total_amount, outbound_state.tx_count)
                    ),
                    "source_prior_outbound_same_payment_format_count": outbound_state.payment_format_counts.get(
                        payment_format, 0
                    ),
                    "source_prior_outbound_same_currency_count": outbound_state.currency_counts.get(payment_currency, 0),
                    "source_prior_outbound_cross_bank_count": outbound_state.cross_bank_count,
                    "source_prior_outbound_self_loop_count": outbound_state.self_loop_count,
                    "source_prior_outbound_1h_tx_count": source_prior_outbound_1h,
                    "source_prior_outbound_1d_tx_count": source_prior_outbound_1d,
                    "source_prior_outbound_seconds_since_previous_tx": seconds_since_previous(
                        outbound_state.last_timestamp_seconds, timestamp_seconds
                    ),
                    "target_prior_inbound_tx_count": inbound_state.tx_count,
                    "target_prior_inbound_total_amount": rounded(inbound_state.total_amount),
                    "target_prior_inbound_avg_amount": rounded(
                        safe_average(inbound_state.total_amount, inbound_state.tx_count)
                    ),
                    "target_prior_inbound_same_payment_format_count": inbound_state.payment_format_counts.get(
                        payment_format, 0
                    ),
                    "target_prior_inbound_same_currency_count": inbound_state.currency_counts.get(receiving_currency, 0),
                    "target_prior_inbound_cross_bank_count": inbound_state.cross_bank_count,
                    "target_prior_inbound_self_loop_count": inbound_state.self_loop_count,
                    "target_prior_inbound_1h_tx_count": target_prior_inbound_1h,
                    "target_prior_inbound_1d_tx_count": target_prior_inbound_1d,
                    "target_prior_inbound_seconds_since_previous_tx": seconds_since_previous(
                        inbound_state.last_timestamp_seconds, timestamp_seconds
                    ),
                    "bank_pair_prior_tx_count": bank_pair_state.tx_count,
                    "bank_pair_prior_total_amount": rounded(bank_pair_state.total_amount),
                    "bank_pair_prior_avg_amount": rounded(
                        safe_average(bank_pair_state.total_amount, bank_pair_state.tx_count)
                    ),
                    "bank_pair_prior_1h_tx_count": bank_pair_prior_1h,
                    "bank_pair_prior_1d_tx_count": bank_pair_prior_1d,
                    "bank_pair_prior_seconds_since_previous_tx": seconds_since_previous(
                        bank_pair_state.last_timestamp_seconds, timestamp_seconds
                    ),
                    "is_laundering": is_laundering,
                }
                writer.writerow(feature_row)

                # State is updated only after the feature row is written so every
                # historical feature truly reflects "what was known already" at the
                # moment this transaction is being scored.
                outbound_state.tx_count += 1
                outbound_state.total_amount += amount_paid
                outbound_state.cross_bank_count += is_cross_bank
                outbound_state.self_loop_count += is_self_loop
                outbound_state.last_timestamp_seconds = timestamp_seconds
                outbound_state.window_1h.append(timestamp_seconds)
                outbound_state.window_1d.append(timestamp_seconds)
                increment_count(outbound_state.payment_format_counts, payment_format)
                increment_count(outbound_state.currency_counts, payment_currency)

                inbound_state.tx_count += 1
                inbound_state.total_amount += amount_received
                inbound_state.cross_bank_count += is_cross_bank
                inbound_state.self_loop_count += is_self_loop
                inbound_state.last_timestamp_seconds = timestamp_seconds
                inbound_state.window_1h.append(timestamp_seconds)
                inbound_state.window_1d.append(timestamp_seconds)
                increment_count(inbound_state.payment_format_counts, payment_format)
                increment_count(inbound_state.currency_counts, receiving_currency)

                bank_pair_state.tx_count += 1
                bank_pair_state.total_amount += amount_paid
                bank_pair_state.last_timestamp_seconds = timestamp_seconds
                bank_pair_state.window_1h.append(timestamp_seconds)
                bank_pair_state.window_1d.append(timestamp_seconds)
        finally:
            ordered_rows.connection.close()

    if transaction_limit is None:
        if processed_transactions != EXPECTED_TRANSACTION_ROWS:
            raise ValueError(
                f"Unexpected transaction count: expected {EXPECTED_TRANSACTION_ROWS}, saw {processed_transactions}"
            )
        if positive_transactions != EXPECTED_POSITIVE_TRANSACTIONS:
            raise ValueError(
                f"Unexpected positive count: expected {EXPECTED_POSITIVE_TRANSACTIONS}, saw {positive_transactions}"
            )

    print("Transaction feature extraction completed successfully.")
    if transaction_limit is None:
        print("Mode: full export")
    else:
        print(f"Mode: subset export (transaction limit = {transaction_limit})")
    print(f"Input file: {INPUT_PATH}")
    print(f"Output file: {output_path}")
    print(f"Transactions processed: {processed_transactions}")
    print(f"Positive transactions: {positive_transactions}")
    print(f"Distinct accounts seen: {len(account_index_by_key)}")
    print(f"Distinct directed bank pairs seen: {len(bank_pair_states)}")


if __name__ == "__main__":
    main()
