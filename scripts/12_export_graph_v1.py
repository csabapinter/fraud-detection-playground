from __future__ import annotations

import argparse
import csv
import json
from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path


"""
Export the first leak-safe graph representation for the GNN phase.

The implementation intentionally starts with a debug subset rather than the full
graph. The goal is to validate the graph contract, export layout, and time
safety rules before introducing PyTorch Geometric training code.

Two practical constraints shape this exporter:

- the repository already has a chronologically safe engineered transaction table
  that is easier to stream than rebuilding all current-transaction features from
  scratch
- the current local environment does not include a Parquet backend, so this
  first implementation writes neutral CSV tables and records that fallback in
  metadata

The key time rule is:

- the snapshot for day D contains only state from transactions strictly before
  day D
"""


ACCOUNTS_INPUT = Path("data/2_preprocessed/accounts.csv")
TRANSACTION_INPUT = Path("data/6_engineered_features/transaction_features_engineered.csv")
DEFAULT_OUTPUT_DIR = Path("data/8_graph_export/graph_export_v1_debug")

SCRIPT_NAME = "scripts/12_export_graph_v1.py"

DEFAULT_DEBUG_START_DAY = "2022-09-11"
DEFAULT_DEBUG_DAYS = 2
UNIX_EPOCH = datetime(1970, 1, 1)

SPLIT_DATE_RANGES = {
    "train": ("2022-09-01", "2022-09-06"),
    "validation": ("2022-09-07", "2022-09-08"),
    "test": ("2022-09-09", "2022-09-10"),
    "anomaly_holdout": ("2022-09-11", "2022-09-18"),
}

ACCOUNT_STATIC_FIELDS = [
    "node_id",
    "bank_id",
    "bank_name",
    "account_number",
    "entity_id",
    "entity_name",
    "entity_type",
    "is_scored_account",
    "is_one_hop_neighbor",
]

NODE_ID_MAP_FIELDS = [
    "node_id",
    "bank_id",
    "account_number",
]

ACCOUNT_DYNAMIC_FIELDS = [
    "snapshot_day",
    "node_id",
    "has_prior_activity",
    "has_prior_outbound",
    "has_prior_inbound",
    "prior_outbound_tx_count",
    "prior_inbound_tx_count",
    "prior_total_tx_count",
    "prior_outbound_total_amount_paid",
    "prior_inbound_total_amount_received",
    "prior_outbound_avg_amount_paid",
    "prior_inbound_avg_amount_received",
    "prior_outbound_max_amount_paid",
    "prior_inbound_max_amount_received",
    "prior_net_amount_flow",
    "prior_absolute_net_amount_flow",
    "prior_distinct_outbound_counterparty_count",
    "prior_distinct_inbound_counterparty_count",
    "prior_distinct_outbound_bank_count",
    "prior_distinct_inbound_bank_count",
    "prior_outbound_payment_format_diversity",
    "prior_inbound_payment_format_diversity",
    "prior_outbound_payment_currency_diversity",
    "prior_inbound_receiving_currency_diversity",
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
]

PAIR_EDGE_FIELDS = [
    "snapshot_day",
    "source_node_id",
    "target_node_id",
    "is_cross_bank_edge",
    "is_self_loop_edge",
    "prior_tx_count",
    "prior_total_amount_paid",
    "prior_total_amount_received",
    "prior_avg_amount_paid",
    "prior_avg_amount_received",
    "prior_max_amount_paid",
    "prior_max_amount_received",
    "prior_payment_format_diversity",
    "prior_payment_currency_diversity",
    "prior_receiving_currency_diversity",
    "prior_amount_mismatch_fraction",
    "prior_currency_mismatch_fraction",
    "prior_whole_amount_fraction",
    "prior_1d_tx_count",
    "prior_seconds_since_previous_tx_clean",
    "pair_active_day_count",
    "pair_days_since_first_seen",
    "pair_days_since_last_activity",
]

SCORED_TRANSACTION_FIELDS = [
    "tx_id",
    "row_number",
    "timestamp",
    "date",
    "split_name",
    "snapshot_day",
    "source_node_id",
    "target_node_id",
    "is_laundering",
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
]


@dataclass
class AccountStaticRow:
    node_id: int
    bank_id: str
    bank_name: str
    account_number: str
    entity_id: str
    entity_name: str
    entity_type: str


@dataclass
class AccountState:
    total_tx_count: int = 0
    outbound_tx_count: int = 0
    inbound_tx_count: int = 0
    outbound_total_amount_paid: float = 0.0
    inbound_total_amount_received: float = 0.0
    outbound_max_amount_paid: float = 0.0
    inbound_max_amount_received: float = 0.0
    outbound_cross_bank_count: int = 0
    inbound_cross_bank_count: int = 0
    self_loop_tx_count: int = 0
    last_outbound_timestamp_seconds: int | None = None
    last_inbound_timestamp_seconds: int | None = None
    first_activity_day: date | None = None
    last_activity_day: date | None = None
    active_day_count: int = 0
    outbound_1d: deque[int] = field(default_factory=deque)
    inbound_1d: deque[int] = field(default_factory=deque)
    outbound_counterparty_counts: dict[int, int] = field(default_factory=dict)
    inbound_counterparty_counts: dict[int, int] = field(default_factory=dict)
    outbound_repeat_counterparty_tx_count: int = 0
    inbound_repeat_counterparty_tx_count: int = 0
    outbound_banks: set[str] = field(default_factory=set)
    inbound_banks: set[str] = field(default_factory=set)
    outbound_payment_formats: set[str] = field(default_factory=set)
    inbound_payment_formats: set[str] = field(default_factory=set)
    outbound_payment_currencies: set[str] = field(default_factory=set)
    inbound_receiving_currencies: set[str] = field(default_factory=set)


@dataclass
class PairState:
    source_node_id: int
    target_node_id: int
    source_bank_id: str
    target_bank_id: str
    tx_count: int = 0
    total_amount_paid: float = 0.0
    total_amount_received: float = 0.0
    max_amount_paid: float = 0.0
    max_amount_received: float = 0.0
    payment_formats: set[str] = field(default_factory=set)
    payment_currencies: set[str] = field(default_factory=set)
    receiving_currencies: set[str] = field(default_factory=set)
    amount_mismatch_count: int = 0
    currency_mismatch_count: int = 0
    whole_amount_count: int = 0
    last_timestamp_seconds: int | None = None
    first_seen_day: date | None = None
    last_activity_day: date | None = None
    active_day_count: int = 0
    window_1d: deque[int] = field(default_factory=deque)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export the first leak-safe graph representation on a debug subset.")
    parser.add_argument(
        "--accounts-input",
        type=Path,
        default=ACCOUNTS_INPUT,
        help="Static accounts CSV used to build the node map and static metadata table.",
    )
    parser.add_argument(
        "--transaction-input",
        type=Path,
        default=TRANSACTION_INPUT,
        help="Chronologically safe engineered transaction feature CSV used to build the graph export.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where the debug graph export should be written.",
    )
    parser.add_argument(
        "--debug-start-day",
        type=str,
        default=DEFAULT_DEBUG_START_DAY,
        help=(
            "First scored day to include in the debug subset. "
            "Defaults to a small anomaly slice for faster export validation."
        ),
    )
    parser.add_argument(
        "--debug-days",
        type=int,
        default=DEFAULT_DEBUG_DAYS,
        help="How many contiguous scored days to include in the debug subset.",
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


def clean_seconds(value: int | None) -> int:
    return value if value is not None and value >= 0 else 0


def parse_day(raw_day: str) -> date:
    return date.fromisoformat(raw_day)


def iter_days(start_day: date, day_count: int) -> list[date]:
    return [start_day + timedelta(days=offset) for offset in range(day_count)]


def split_name_from_day(day_value: str) -> str:
    for split_name, (start, end) in SPLIT_DATE_RANGES.items():
        if start <= day_value <= end:
            return split_name
    raise ValueError(f"Day does not fall into a locked split range: {day_value}")


def load_accounts(accounts_input: Path) -> tuple[dict[tuple[str, str], int], dict[int, AccountStaticRow]]:
    account_key_to_id: dict[tuple[str, str], int] = {}
    accounts_by_id: dict[int, AccountStaticRow] = {}

    with accounts_input.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            node_id = len(account_key_to_id)
            key = (row["bank_id"], row["account_number"])
            account_key_to_id[key] = node_id
            accounts_by_id[node_id] = AccountStaticRow(
                node_id=node_id,
                bank_id=row["bank_id"],
                bank_name=row["bank_name"],
                account_number=row["account_number"],
                entity_id=row["entity_id"],
                entity_name=row["entity_name"],
                entity_type=row["entity_type"],
            )

    return account_key_to_id, accounts_by_id


def parse_timestamp_seconds(raw_timestamp: str) -> int:
    parsed = datetime.fromisoformat(raw_timestamp)
    return int((parsed - UNIX_EPOCH).total_seconds())


def iter_transactions(path: Path) -> csv.DictReader:
    source = path.open("r", encoding="utf-8", newline="")
    reader = csv.DictReader(source)
    setattr(reader, "_source_handle", source)
    return reader


def close_transaction_reader(reader: csv.DictReader) -> None:
    source = getattr(reader, "_source_handle", None)
    if source is not None:
        source.close()


def transaction_node_ids(
    row: dict[str, str],
    account_key_to_id: dict[tuple[str, str], int],
) -> tuple[int, int]:
    source_key = (row["from_bank_id"], row["from_account_number"])
    target_key = (row["to_bank_id"], row["to_account_number"])
    return account_key_to_id[source_key], account_key_to_id[target_key]


def collect_scored_accounts(
    transaction_input: Path,
    account_key_to_id: dict[tuple[str, str], int],
    scored_days: set[str],
) -> tuple[set[int], dict[str, dict[str, int]]]:
    scored_accounts: set[int] = set()
    per_day_counts: dict[str, dict[str, int]] = {day: {"row_count": 0, "positive_count": 0} for day in scored_days}

    reader = iter_transactions(transaction_input)
    try:
        for row in reader:
            day_value = row["timestamp"][:10]
            if day_value not in scored_days:
                continue

            source_node_id, target_node_id = transaction_node_ids(row, account_key_to_id)
            scored_accounts.add(source_node_id)
            scored_accounts.add(target_node_id)
            per_day_counts[day_value]["row_count"] += 1
            per_day_counts[day_value]["positive_count"] += int(row["is_laundering"])
    finally:
        close_transaction_reader(reader)

    return scored_accounts, per_day_counts


def expand_included_nodes(
    transaction_input: Path,
    account_key_to_id: dict[tuple[str, str], int],
    scored_accounts: set[int],
    last_scored_day: str,
) -> set[int]:
    included = set(scored_accounts)

    reader = iter_transactions(transaction_input)
    try:
        for row in reader:
            day_value = row["timestamp"][:10]
            if day_value > last_scored_day:
                break

            source_node_id, target_node_id = transaction_node_ids(row, account_key_to_id)
            if source_node_id in scored_accounts or target_node_id in scored_accounts:
                included.add(source_node_id)
                included.add(target_node_id)
    finally:
        close_transaction_reader(reader)

    return included


def detect_table_format() -> str:
    # The current repository environment is intentionally light and does not
    # include a Parquet backend. Record the fallback explicitly rather than
    # silently pretending to write Parquet.
    return "csv"


def csv_writer(path: Path, fieldnames: list[str]) -> tuple[object, csv.DictWriter]:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", encoding="utf-8", newline="")
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    return handle, writer


def advance_day_marker(first_day: date | None, last_day: date | None, active_day_count: int, current_day: date) -> tuple[date | None, date | None, int]:
    if first_day is None:
        return current_day, current_day, 1
    if last_day == current_day:
        return first_day, last_day, active_day_count
    return first_day, current_day, active_day_count + 1


def update_account_state(
    state: AccountState,
    current_day: date,
    timestamp_seconds: int,
    amount_paid: float,
    amount_received: float,
    counterparty_node_id: int,
    counterparty_bank_id: str,
    payment_format: str,
    payment_currency: str,
    receiving_currency: str,
    is_cross_bank: int,
    direction: str,
) -> None:
    state.first_activity_day, state.last_activity_day, state.active_day_count = advance_day_marker(
        state.first_activity_day,
        state.last_activity_day,
        state.active_day_count,
        current_day,
    )

    if direction == "outbound":
        state.outbound_tx_count += 1
        state.outbound_total_amount_paid += amount_paid
        state.outbound_max_amount_paid = max(state.outbound_max_amount_paid, amount_paid)
        state.outbound_cross_bank_count += is_cross_bank
        state.last_outbound_timestamp_seconds = timestamp_seconds
        state.outbound_1d.append(timestamp_seconds)
        state.outbound_banks.add(counterparty_bank_id)
        state.outbound_payment_formats.add(payment_format)
        state.outbound_payment_currencies.add(payment_currency)

        previous = state.outbound_counterparty_counts.get(counterparty_node_id, 0)
        new_count = previous + 1
        state.outbound_counterparty_counts[counterparty_node_id] = new_count
        if previous == 1:
            state.outbound_repeat_counterparty_tx_count += 2
        elif previous >= 2:
            state.outbound_repeat_counterparty_tx_count += 1
    else:
        state.inbound_tx_count += 1
        state.inbound_total_amount_received += amount_received
        state.inbound_max_amount_received = max(state.inbound_max_amount_received, amount_received)
        state.inbound_cross_bank_count += is_cross_bank
        state.last_inbound_timestamp_seconds = timestamp_seconds
        state.inbound_1d.append(timestamp_seconds)
        state.inbound_banks.add(counterparty_bank_id)
        state.inbound_payment_formats.add(payment_format)
        state.inbound_receiving_currencies.add(receiving_currency)

        previous = state.inbound_counterparty_counts.get(counterparty_node_id, 0)
        new_count = previous + 1
        state.inbound_counterparty_counts[counterparty_node_id] = new_count
        if previous == 1:
            state.inbound_repeat_counterparty_tx_count += 2
        elif previous >= 2:
            state.inbound_repeat_counterparty_tx_count += 1

def update_pair_state(
    state: PairState,
    current_day: date,
    timestamp_seconds: int,
    amount_paid: float,
    amount_received: float,
    payment_format: str,
    payment_currency: str,
    receiving_currency: str,
    is_amount_mismatch: int,
    is_currency_mismatch: int,
    is_whole_amount_paid: int,
) -> None:
    state.first_seen_day, state.last_activity_day, state.active_day_count = advance_day_marker(
        state.first_seen_day,
        state.last_activity_day,
        state.active_day_count,
        current_day,
    )
    state.tx_count += 1
    state.total_amount_paid += amount_paid
    state.total_amount_received += amount_received
    state.max_amount_paid = max(state.max_amount_paid, amount_paid)
    state.max_amount_received = max(state.max_amount_received, amount_received)
    state.payment_formats.add(payment_format)
    state.payment_currencies.add(payment_currency)
    state.receiving_currencies.add(receiving_currency)
    state.amount_mismatch_count += is_amount_mismatch
    state.currency_mismatch_count += is_currency_mismatch
    state.whole_amount_count += is_whole_amount_paid
    state.last_timestamp_seconds = timestamp_seconds
    state.window_1d.append(timestamp_seconds)


def evict_old_timestamps(window: deque[int], day_start_seconds: int) -> None:
    threshold = day_start_seconds - (24 * 60 * 60)
    while window and window[0] < threshold:
        window.popleft()


def account_dynamic_row(snapshot_day: date, day_start_seconds: int, node_id: int, state: AccountState | None) -> dict[str, object]:
    if state is None:
        return {
            "snapshot_day": snapshot_day.isoformat(),
            "node_id": node_id,
            "has_prior_activity": 0,
            "has_prior_outbound": 0,
            "has_prior_inbound": 0,
            "prior_outbound_tx_count": 0,
            "prior_inbound_tx_count": 0,
            "prior_total_tx_count": 0,
            "prior_outbound_total_amount_paid": 0.0,
            "prior_inbound_total_amount_received": 0.0,
            "prior_outbound_avg_amount_paid": 0.0,
            "prior_inbound_avg_amount_received": 0.0,
            "prior_outbound_max_amount_paid": 0.0,
            "prior_inbound_max_amount_received": 0.0,
            "prior_net_amount_flow": 0.0,
            "prior_absolute_net_amount_flow": 0.0,
            "prior_distinct_outbound_counterparty_count": 0,
            "prior_distinct_inbound_counterparty_count": 0,
            "prior_distinct_outbound_bank_count": 0,
            "prior_distinct_inbound_bank_count": 0,
            "prior_outbound_payment_format_diversity": 0,
            "prior_inbound_payment_format_diversity": 0,
            "prior_outbound_payment_currency_diversity": 0,
            "prior_inbound_receiving_currency_diversity": 0,
            "prior_outbound_cross_bank_fraction": 0.0,
            "prior_inbound_cross_bank_fraction": 0.0,
            "prior_self_loop_tx_fraction": 0.0,
            "prior_outbound_repeat_counterparty_tx_fraction": 0.0,
            "prior_inbound_repeat_counterparty_tx_fraction": 0.0,
            "prior_outbound_1d_tx_count": 0,
            "prior_inbound_1d_tx_count": 0,
            "prior_outbound_seconds_since_previous_tx_clean": 0,
            "prior_inbound_seconds_since_previous_tx_clean": 0,
            "active_day_count": 0,
            "days_since_first_activity": 0,
        }

    evict_old_timestamps(state.outbound_1d, day_start_seconds)
    evict_old_timestamps(state.inbound_1d, day_start_seconds)

    outbound_avg = safe_ratio(state.outbound_total_amount_paid, state.outbound_tx_count)
    inbound_avg = safe_ratio(state.inbound_total_amount_received, state.inbound_tx_count)
    net_amount_flow = state.outbound_total_amount_paid - state.inbound_total_amount_received
    days_since_first_activity = (
        (snapshot_day - state.first_activity_day).days if state.first_activity_day is not None else 0
    )

    return {
        "snapshot_day": snapshot_day.isoformat(),
        "node_id": node_id,
        "has_prior_activity": int(state.total_tx_count > 0),
        "has_prior_outbound": int(state.outbound_tx_count > 0),
        "has_prior_inbound": int(state.inbound_tx_count > 0),
        "prior_outbound_tx_count": state.outbound_tx_count,
        "prior_inbound_tx_count": state.inbound_tx_count,
        "prior_total_tx_count": state.total_tx_count,
        "prior_outbound_total_amount_paid": rounded(state.outbound_total_amount_paid),
        "prior_inbound_total_amount_received": rounded(state.inbound_total_amount_received),
        "prior_outbound_avg_amount_paid": rounded(outbound_avg),
        "prior_inbound_avg_amount_received": rounded(inbound_avg),
        "prior_outbound_max_amount_paid": rounded(state.outbound_max_amount_paid),
        "prior_inbound_max_amount_received": rounded(state.inbound_max_amount_received),
        "prior_net_amount_flow": rounded(net_amount_flow),
        "prior_absolute_net_amount_flow": rounded(abs(net_amount_flow)),
        "prior_distinct_outbound_counterparty_count": len(state.outbound_counterparty_counts),
        "prior_distinct_inbound_counterparty_count": len(state.inbound_counterparty_counts),
        "prior_distinct_outbound_bank_count": len(state.outbound_banks),
        "prior_distinct_inbound_bank_count": len(state.inbound_banks),
        "prior_outbound_payment_format_diversity": len(state.outbound_payment_formats),
        "prior_inbound_payment_format_diversity": len(state.inbound_payment_formats),
        "prior_outbound_payment_currency_diversity": len(state.outbound_payment_currencies),
        "prior_inbound_receiving_currency_diversity": len(state.inbound_receiving_currencies),
        "prior_outbound_cross_bank_fraction": rounded(
            safe_ratio(state.outbound_cross_bank_count, state.outbound_tx_count)
        ),
        "prior_inbound_cross_bank_fraction": rounded(
            safe_ratio(state.inbound_cross_bank_count, state.inbound_tx_count)
        ),
        "prior_self_loop_tx_fraction": rounded(
            safe_ratio(state.self_loop_tx_count, state.total_tx_count)
        ),
        "prior_outbound_repeat_counterparty_tx_fraction": rounded(
            safe_ratio(state.outbound_repeat_counterparty_tx_count, state.outbound_tx_count)
        ),
        "prior_inbound_repeat_counterparty_tx_fraction": rounded(
            safe_ratio(state.inbound_repeat_counterparty_tx_count, state.inbound_tx_count)
        ),
        "prior_outbound_1d_tx_count": len(state.outbound_1d),
        "prior_inbound_1d_tx_count": len(state.inbound_1d),
        "prior_outbound_seconds_since_previous_tx_clean": clean_seconds(
            None if state.last_outbound_timestamp_seconds is None else day_start_seconds - state.last_outbound_timestamp_seconds
        ),
        "prior_inbound_seconds_since_previous_tx_clean": clean_seconds(
            None if state.last_inbound_timestamp_seconds is None else day_start_seconds - state.last_inbound_timestamp_seconds
        ),
        "active_day_count": state.active_day_count,
        "days_since_first_activity": days_since_first_activity,
    }


def pair_edge_row(snapshot_day: date, day_start_seconds: int, state: PairState) -> dict[str, object]:
    evict_old_timestamps(state.window_1d, day_start_seconds)
    pair_days_since_first_seen = (
        (snapshot_day - state.first_seen_day).days if state.first_seen_day is not None else 0
    )
    pair_days_since_last_activity = (
        (snapshot_day - state.last_activity_day).days if state.last_activity_day is not None else 0
    )

    return {
        "snapshot_day": snapshot_day.isoformat(),
        "source_node_id": state.source_node_id,
        "target_node_id": state.target_node_id,
        "is_cross_bank_edge": int(state.source_bank_id != state.target_bank_id),
        "is_self_loop_edge": int(state.source_node_id == state.target_node_id),
        "prior_tx_count": state.tx_count,
        "prior_total_amount_paid": rounded(state.total_amount_paid),
        "prior_total_amount_received": rounded(state.total_amount_received),
        "prior_avg_amount_paid": rounded(safe_ratio(state.total_amount_paid, state.tx_count)),
        "prior_avg_amount_received": rounded(safe_ratio(state.total_amount_received, state.tx_count)),
        "prior_max_amount_paid": rounded(state.max_amount_paid),
        "prior_max_amount_received": rounded(state.max_amount_received),
        "prior_payment_format_diversity": len(state.payment_formats),
        "prior_payment_currency_diversity": len(state.payment_currencies),
        "prior_receiving_currency_diversity": len(state.receiving_currencies),
        "prior_amount_mismatch_fraction": rounded(safe_ratio(state.amount_mismatch_count, state.tx_count)),
        "prior_currency_mismatch_fraction": rounded(safe_ratio(state.currency_mismatch_count, state.tx_count)),
        "prior_whole_amount_fraction": rounded(safe_ratio(state.whole_amount_count, state.tx_count)),
        "prior_1d_tx_count": len(state.window_1d),
        "prior_seconds_since_previous_tx_clean": clean_seconds(
            None if state.last_timestamp_seconds is None else day_start_seconds - state.last_timestamp_seconds
        ),
        "pair_active_day_count": state.active_day_count,
        "pair_days_since_first_seen": pair_days_since_first_seen,
        "pair_days_since_last_activity": pair_days_since_last_activity,
    }


def scored_transaction_row(
    row: dict[str, str],
    snapshot_day: str,
    source_node_id: int,
    target_node_id: int,
) -> dict[str, object]:
    day_value = row["timestamp"][:10]
    return {
        "tx_id": row["tx_id"],
        "row_number": int(row["row_number"]),
        "timestamp": row["timestamp"],
        "date": day_value,
        "split_name": split_name_from_day(day_value),
        "snapshot_day": snapshot_day,
        "source_node_id": source_node_id,
        "target_node_id": target_node_id,
        "is_laundering": int(row["is_laundering"]),
        "amount_paid": rounded(float(row["amount_paid"])),
        "amount_received": rounded(float(row["amount_received"])),
        "log_amount_paid": rounded(float(row["log_amount_paid"])),
        "log_amount_received": rounded(float(row["log_amount_received"])),
        "absolute_amount_difference": rounded(float(row["absolute_amount_difference"])),
        "received_to_paid_ratio": rounded(float(row["received_to_paid_ratio"])),
        "payment_format": row["payment_format"],
        "payment_currency": row["payment_currency"],
        "receiving_currency": row["receiving_currency"],
        "is_cross_bank": int(row["is_cross_bank"]),
        "is_self_loop": int(row["is_self_loop"]),
        "is_amount_mismatch": int(row["is_amount_mismatch"]),
        "is_currency_mismatch": int(row["is_currency_mismatch"]),
        "is_whole_amount_paid": int(row["is_whole_amount_paid"]),
        "distance_to_nearest_100_paid": rounded(float(row["distance_to_nearest_100_paid"])),
        "distance_to_nearest_1000_paid": rounded(float(row["distance_to_nearest_1000_paid"])),
        "hour_of_day": int(row["hour_of_day"]),
    }


def write_static_tables(
    output_dir: Path,
    accounts_by_id: dict[int, AccountStaticRow],
    included_nodes: set[int],
    scored_accounts: set[int],
) -> dict[str, int]:
    node_id_map_path = output_dir / "node_id_map.csv"
    static_path = output_dir / "account_static_features.csv"

    node_handle, node_writer = csv_writer(node_id_map_path, NODE_ID_MAP_FIELDS)
    static_handle, static_writer = csv_writer(static_path, ACCOUNT_STATIC_FIELDS)

    try:
        for node_id in sorted(included_nodes):
            account = accounts_by_id[node_id]
            node_writer.writerow(
                {
                    "node_id": node_id,
                    "bank_id": account.bank_id,
                    "account_number": account.account_number,
                }
            )
            static_writer.writerow(
                {
                    "node_id": node_id,
                    "bank_id": account.bank_id,
                    "bank_name": account.bank_name,
                    "account_number": account.account_number,
                    "entity_id": account.entity_id,
                    "entity_name": account.entity_name,
                    "entity_type": account.entity_type,
                    "is_scored_account": int(node_id in scored_accounts),
                    "is_one_hop_neighbor": int(node_id not in scored_accounts),
                }
            )
    finally:
        node_handle.close()
        static_handle.close()

    return {
        "node_id_map_rows": len(included_nodes),
        "account_static_feature_rows": len(included_nodes),
    }


def main() -> None:
    args = parse_args()
    accounts_input: Path = args.accounts_input
    transaction_input: Path = args.transaction_input
    output_dir: Path = args.output_dir
    debug_start_day = parse_day(args.debug_start_day)
    debug_days = args.debug_days

    if debug_days <= 0:
        raise ValueError("--debug-days must be positive.")

    require_file(accounts_input)
    require_file(transaction_input)
    output_dir.mkdir(parents=True, exist_ok=True)

    scored_day_values = [day.isoformat() for day in iter_days(debug_start_day, debug_days)]
    scored_day_set = set(scored_day_values)
    last_scored_day = scored_day_values[-1]

    print("Loading accounts and building the node map...")
    account_key_to_id, accounts_by_id = load_accounts(accounts_input)
    print(f"Loaded {len(accounts_by_id)} accounts.")

    print("")
    print("Collecting scored accounts for the debug slice...")
    scored_accounts, per_day_counts = collect_scored_accounts(
        transaction_input=transaction_input,
        account_key_to_id=account_key_to_id,
        scored_days=scored_day_set,
    )
    print(f"Scored days: {', '.join(scored_day_values)}")
    print(f"Scored account count: {len(scored_accounts)}")

    print("")
    print("Expanding to the one-hop debug node set...")
    included_nodes = expand_included_nodes(
        transaction_input=transaction_input,
        account_key_to_id=account_key_to_id,
        scored_accounts=scored_accounts,
        last_scored_day=last_scored_day,
    )
    print(f"Included node count after one-hop expansion: {len(included_nodes)}")

    print("")
    print("Writing static graph tables...")
    static_counts = write_static_tables(
        output_dir=output_dir,
        accounts_by_id=accounts_by_id,
        included_nodes=included_nodes,
        scored_accounts=scored_accounts,
    )

    dynamic_handle, dynamic_writer = csv_writer(output_dir / "account_dynamic_features_by_day.csv", ACCOUNT_DYNAMIC_FIELDS)
    pair_handle, pair_writer = csv_writer(output_dir / "account_pair_edges_by_day.csv", PAIR_EDGE_FIELDS)
    scored_handle, scored_writer = csv_writer(output_dir / "scored_transactions.csv", SCORED_TRANSACTION_FIELDS)

    account_states: dict[int, AccountState] = {}
    pair_states: dict[tuple[int, int], PairState] = {}
    last_sort_key: tuple[str, int] | None = None
    snapshot_dynamic_rows_per_day: dict[str, int] = {}
    snapshot_pair_rows_per_day: dict[str, int] = {}
    scored_rows_per_day: dict[str, int] = {day: 0 for day in scored_day_values}
    scored_positive_rows_per_day: dict[str, int] = {day: 0 for day in scored_day_values}

    def emit_snapshot(snapshot_day_value: str) -> None:
        snapshot_day_date = parse_day(snapshot_day_value)
        day_start_seconds = parse_timestamp_seconds(snapshot_day_value + "T00:00:00")

        dynamic_count = 0
        for node_id in sorted(included_nodes):
            dynamic_writer.writerow(account_dynamic_row(snapshot_day_date, day_start_seconds, node_id, account_states.get(node_id)))
            dynamic_count += 1
        snapshot_dynamic_rows_per_day[snapshot_day_value] = dynamic_count

        pair_count = 0
        for key in sorted(pair_states):
            pair_writer.writerow(pair_edge_row(snapshot_day_date, day_start_seconds, pair_states[key]))
            pair_count += 1
        snapshot_pair_rows_per_day[snapshot_day_value] = pair_count

    print("")
    print("Streaming transactions to build dynamic node state, pair edges, and scored rows...")
    reader = iter_transactions(transaction_input)
    next_snapshot_index = 0

    try:
        for row in reader:
            day_value = row["timestamp"][:10]
            if day_value > last_scored_day:
                break

            row_number = int(row["row_number"])
            sort_key = (row["timestamp"], row_number)
            if last_sort_key is not None and sort_key < last_sort_key:
                raise ValueError(
                    "The engineered transaction table is not monotonic in (timestamp, row_number). "
                    "The graph export depends on chronological safety."
                )
            last_sort_key = sort_key

            while next_snapshot_index < len(scored_day_values) and scored_day_values[next_snapshot_index] <= day_value:
                snapshot_day_value = scored_day_values[next_snapshot_index]
                print(f"Snapshotting day start for {snapshot_day_value}...")
                emit_snapshot(snapshot_day_value)
                next_snapshot_index += 1

            source_node_id, target_node_id = transaction_node_ids(row, account_key_to_id)
            current_date = parse_day(day_value)
            timestamp_seconds = parse_timestamp_seconds(row["timestamp"])
            amount_paid = float(row["amount_paid"])
            amount_received = float(row["amount_received"])
            is_cross_bank = int(row["is_cross_bank"])
            is_self_loop = int(row["is_self_loop"])
            is_amount_mismatch = int(row["is_amount_mismatch"])
            is_currency_mismatch = int(row["is_currency_mismatch"])
            is_whole_amount_paid = int(row["is_whole_amount_paid"])

            if day_value in scored_day_set:
                scored_writer.writerow(
                    scored_transaction_row(
                        row=row,
                        snapshot_day=day_value,
                        source_node_id=source_node_id,
                        target_node_id=target_node_id,
                    )
                )
                scored_rows_per_day[day_value] += 1
                scored_positive_rows_per_day[day_value] += int(row["is_laundering"])

            source_state: AccountState | None = None
            target_state: AccountState | None = None

            if source_node_id in included_nodes:
                source_state = account_states.get(source_node_id)
                if source_state is None:
                    source_state = AccountState()
                    account_states[source_node_id] = source_state
                source_state.total_tx_count += 1

            if target_node_id in included_nodes:
                target_state = source_state if target_node_id == source_node_id else account_states.get(target_node_id)
                if target_state is None:
                    target_state = AccountState()
                    account_states[target_node_id] = target_state
                if target_state is not source_state:
                    target_state.total_tx_count += 1

            if is_self_loop and source_state is not None:
                source_state.self_loop_tx_count += 1

            if source_state is not None:
                update_account_state(
                    state=source_state,
                    current_day=current_date,
                    timestamp_seconds=timestamp_seconds,
                    amount_paid=amount_paid,
                    amount_received=amount_received,
                    counterparty_node_id=target_node_id,
                    counterparty_bank_id=row["to_bank_id"],
                    payment_format=row["payment_format"],
                    payment_currency=row["payment_currency"],
                    receiving_currency=row["receiving_currency"],
                    is_cross_bank=is_cross_bank,
                    direction="outbound",
                )

            if target_state is not None:
                update_account_state(
                    state=target_state,
                    current_day=current_date,
                    timestamp_seconds=timestamp_seconds,
                    amount_paid=amount_paid,
                    amount_received=amount_received,
                    counterparty_node_id=source_node_id,
                    counterparty_bank_id=row["from_bank_id"],
                    payment_format=row["payment_format"],
                    payment_currency=row["payment_currency"],
                    receiving_currency=row["receiving_currency"],
                    is_cross_bank=is_cross_bank,
                    direction="inbound",
                )

            if source_node_id in included_nodes and target_node_id in included_nodes:
                pair_key = (source_node_id, target_node_id)
                pair_state = pair_states.get(pair_key)
                if pair_state is None:
                    pair_state = PairState(
                        source_node_id=source_node_id,
                        target_node_id=target_node_id,
                        source_bank_id=row["from_bank_id"],
                        target_bank_id=row["to_bank_id"],
                    )
                    pair_states[pair_key] = pair_state
                update_pair_state(
                    state=pair_state,
                    current_day=current_date,
                    timestamp_seconds=timestamp_seconds,
                    amount_paid=amount_paid,
                    amount_received=amount_received,
                    payment_format=row["payment_format"],
                    payment_currency=row["payment_currency"],
                    receiving_currency=row["receiving_currency"],
                    is_amount_mismatch=is_amount_mismatch,
                    is_currency_mismatch=is_currency_mismatch,
                    is_whole_amount_paid=is_whole_amount_paid,
                )

        while next_snapshot_index < len(scored_day_values):
            snapshot_day_value = scored_day_values[next_snapshot_index]
            print(f"Snapshotting day start for {snapshot_day_value}...")
            emit_snapshot(snapshot_day_value)
            next_snapshot_index += 1
    finally:
        close_transaction_reader(reader)
        dynamic_handle.close()
        pair_handle.close()
        scored_handle.close()

    actual_format = detect_table_format()

    feature_schema = {
        "table_format": actual_format,
        "tables": {
            "node_id_map": {"path": "node_id_map.csv", "columns": NODE_ID_MAP_FIELDS},
            "account_static_features": {"path": "account_static_features.csv", "columns": ACCOUNT_STATIC_FIELDS},
            "account_dynamic_features_by_day": {"path": "account_dynamic_features_by_day.csv", "columns": ACCOUNT_DYNAMIC_FIELDS},
            "account_pair_edges_by_day": {"path": "account_pair_edges_by_day.csv", "columns": PAIR_EDGE_FIELDS},
            "scored_transactions": {"path": "scored_transactions.csv", "columns": SCORED_TRANSACTION_FIELDS},
        },
        "phase_1_static_model_features": ["entity_type"],
        "phase_1_edge_attributes_used_by_encoder": [],
    }

    split_manifest = {
        "locked_split_ranges": SPLIT_DATE_RANGES,
        "scored_days": scored_day_values,
        "scored_day_split_names": {day: split_name_from_day(day) for day in scored_day_values},
        "scored_rows_per_day": scored_rows_per_day,
        "scored_positive_rows_per_day": scored_positive_rows_per_day,
    }

    debug_subset_manifest = {
        "debug_start_day": args.debug_start_day,
        "debug_days": args.debug_days,
        "scored_days": scored_day_values,
        "scored_account_count": len(scored_accounts),
        "included_node_count": len(included_nodes),
        "one_hop_neighbor_count": len(included_nodes - scored_accounts),
        "node_inclusion_policy": "scored accounts plus one-hop counterparties seen before or during the debug slice",
        "snapshot_policy": "strictly before day start",
        "actual_table_format": actual_format,
        "intended_contract_format": "parquet",
        "per_day_source_counts": per_day_counts,
    }

    validation_report = {
        "passed": True,
        "checks": {
            "node_id_map_rows_match_static_rows": static_counts["node_id_map_rows"] == static_counts["account_static_feature_rows"],
            "snapshots_written_for_all_scored_days": set(snapshot_dynamic_rows_per_day) == scored_day_set,
            "dynamic_rows_written_for_every_included_node_per_snapshot": all(
                count == len(included_nodes) for count in snapshot_dynamic_rows_per_day.values()
            ),
            "scored_row_counts_match_collection_pass": all(
                scored_rows_per_day[day] == per_day_counts[day]["row_count"] for day in scored_day_values
            ),
            "scored_positive_counts_match_collection_pass": all(
                scored_positive_rows_per_day[day] == per_day_counts[day]["positive_count"] for day in scored_day_values
            ),
        },
        "snapshot_dynamic_rows_per_day": snapshot_dynamic_rows_per_day,
        "snapshot_pair_rows_per_day": snapshot_pair_rows_per_day,
        "scored_rows_per_day": scored_rows_per_day,
    }
    validation_report["passed"] = all(validation_report["checks"].values())

    metadata = {
        "script": SCRIPT_NAME,
        "accounts_input": str(accounts_input),
        "transaction_input": str(transaction_input),
        "output_dir": str(output_dir),
        "actual_table_format": actual_format,
        "intended_contract_format": "parquet",
        "debug_start_day": args.debug_start_day,
        "debug_days": args.debug_days,
        "scored_days": scored_day_values,
        "account_universe_size": len(accounts_by_id),
        "scored_account_count": len(scored_accounts),
        "included_node_count": len(included_nodes),
        "one_hop_neighbor_count": len(included_nodes - scored_accounts),
        "node_id_map_rows": static_counts["node_id_map_rows"],
        "account_static_feature_rows": static_counts["account_static_feature_rows"],
        "snapshot_dynamic_rows_per_day": snapshot_dynamic_rows_per_day,
        "snapshot_pair_rows_per_day": snapshot_pair_rows_per_day,
        "scored_rows_per_day": scored_rows_per_day,
        "validation_passed": validation_report["passed"],
    }

    (output_dir / "feature_schema.json").write_text(json.dumps(feature_schema, indent=2) + "\n", encoding="utf-8")
    (output_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2) + "\n", encoding="utf-8")
    (output_dir / "debug_subset_manifest.json").write_text(
        json.dumps(debug_subset_manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "validation_report.json").write_text(
        json.dumps(validation_report, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print("")
    print("Graph export completed.")
    print(f"Output directory: {output_dir}")
    print(f"Actual table format: {actual_format}")
    print(f"Scored account count: {len(scored_accounts)}")
    print(f"Included node count: {len(included_nodes)}")
    for day in scored_day_values:
        print(
            f"- {day}: scored_rows={scored_rows_per_day[day]} "
            f"positives={scored_positive_rows_per_day[day]} "
            f"dynamic_rows={snapshot_dynamic_rows_per_day.get(day, 0)} "
            f"pair_rows={snapshot_pair_rows_per_day.get(day, 0)}"
        )
    print(f"Validation passed: {validation_report['passed']}")


if __name__ == "__main__":
    main()
