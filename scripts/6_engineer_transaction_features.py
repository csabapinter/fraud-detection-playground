from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


"""
Engineer a separate transaction feature table from the extracted transaction features.

This stage is intentionally distinct from feature extraction.

`transaction_features.csv` already provides a faithful, time-safe record of the
transaction stream plus first-order historical summaries. The goal here is not
to replace that artifact, but to build a second, more opinionated table that is
better suited for downstream modeling and analysis while keeping the extracted
table untouched for reproducibility.

The engineering rules in this first version are deliberately conservative:

- keep the engineered table wide and self-contained by carrying the extracted
  columns forward
- add derived columns that improve semantic meaning, such as relative amount
  ratios, diversity counts, and fraction-based behavior summaries
- replace "magic number" recency handling with explicit prior-availability
  flags and cleaned recency values
- avoid model-specific transformations such as scaling, clipping, PCA, or
  one-hot encoding
- avoid joining the full-history account snapshot, because that would blur the
  boundary between descriptive account summaries and transaction-time-safe
  transaction features

This script assumes `transaction_features.csv` is already in chronological
`(timestamp, row_number)` order. That property is established by the extraction
step and is checked again here so the new historical features remain time-safe.
"""


INPUT_PATH = Path("data/5_features/transaction_features.csv")
DEFAULT_OUTPUT_PATH = Path("data/6_engineered_features/transaction_features_engineered.csv")

EXPECTED_TRANSACTION_ROWS = 5_078_345
EXPECTED_POSITIVE_TRANSACTIONS = 5_177

UNIX_EPOCH = datetime(1970, 1, 1)

ADDED_FIELDNAMES = [
    "has_source_prior_outbound",
    "has_target_prior_inbound",
    "has_bank_pair_prior",
    "has_account_pair_prior",
    "source_prior_outbound_seconds_since_previous_tx_clean",
    "target_prior_inbound_seconds_since_previous_tx_clean",
    "bank_pair_prior_seconds_since_previous_tx_clean",
    "source_prior_distinct_counterparty_count",
    "target_prior_distinct_counterparty_count",
    "source_prior_distinct_bank_count",
    "target_prior_distinct_bank_count",
    "account_pair_prior_tx_count",
    "account_pair_prior_total_amount",
    "account_pair_prior_avg_amount",
    "account_pair_prior_seconds_since_previous_tx",
    "amount_vs_source_prior_avg_ratio",
    "amount_vs_target_prior_avg_ratio",
    "amount_vs_bank_pair_prior_avg_ratio",
    "amount_vs_account_pair_prior_avg_ratio",
    "source_prior_cross_bank_fraction",
    "target_prior_cross_bank_fraction",
    "source_prior_self_loop_fraction",
    "target_prior_self_loop_fraction",
    "source_prior_same_format_fraction",
    "target_prior_same_format_fraction",
    "source_prior_same_currency_fraction",
    "target_prior_same_currency_fraction",
    "source_prior_counterparty_reuse_fraction",
    "target_prior_counterparty_reuse_fraction",
]


@dataclass
class AccountPairState:
    """
    Rolling state for one exact directed source-target account pair.

    The feature extractor already tracks source-account, target-account, and
    bank-pair histories. This engineering stage adds one more local relation:
    whether the exact source-target account pair has interacted before, how
    often it has done so, and how large those prior transfers were.
    """

    tx_count: int = 0
    total_amount: float = 0.0
    last_timestamp_seconds: int | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Engineer a separate transaction feature table from the extracted transaction features."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path for the engineered transaction feature CSV.",
    )
    parser.add_argument(
        "--transaction-limit",
        type=int,
        default=None,
        help="Optional cap on how many extracted feature rows to process for a faster validation run.",
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file is missing: {path}")


def rounded(value: float) -> float:
    return round(value, 6)


def parse_timestamp_seconds(raw_timestamp: str) -> int:
    parsed = datetime.fromisoformat(raw_timestamp)
    return int((parsed - UNIX_EPOCH).total_seconds())


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def cleaned_recency(raw_value: int) -> int:
    # The extracted table uses -1 when no prior event exists. The engineered
    # table keeps that original column for traceability, but also exposes a
    # cleaner numeric version that works together with an explicit availability
    # flag. Using 0 here keeps the engineered table purely numeric while still
    # making "no prior" distinguishable through the paired boolean flag.
    return raw_value if raw_value >= 0 else 0


def get_account_numeric_id(
    bank_id: str,
    account_number: str,
    account_ids: dict[tuple[str, str], int],
) -> int:
    key = (bank_id, account_number)
    existing = account_ids.get(key)
    if existing is not None:
        return existing

    numeric_id = len(account_ids)
    account_ids[key] = numeric_id
    return numeric_id


def get_or_create_set(container: dict[int, set[int] | set[str]], key: int, value_type: type) -> set[int] | set[str]:
    existing = container.get(key)
    if existing is not None:
        return existing

    created: set[int] | set[str]
    if value_type is int:
        created = set()
    else:
        created = set()
    container[key] = created
    return created


def main() -> None:
    args = parse_args()
    input_path = INPUT_PATH
    output_path: Path = args.output
    transaction_limit: int | None = args.transaction_limit

    require_file(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    account_ids: dict[tuple[str, str], int] = {}
    source_outbound_counterparties: dict[int, set[int]] = {}
    target_inbound_counterparties: dict[int, set[int]] = {}
    source_outbound_banks: dict[int, set[str]] = {}
    target_inbound_banks: dict[int, set[str]] = {}
    account_pair_states: dict[tuple[int, int], AccountPairState] = {}

    written_rows = 0
    positive_transactions = 0
    previous_sort_key: tuple[int, int] | None = None
    original_fieldnames: list[str] | None = None

    with input_path.open("r", encoding="utf-8", newline="") as source, output_path.open(
        "w", encoding="utf-8", newline=""
    ) as target:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"Input file has no header row: {input_path}")

        original_fieldnames = list(reader.fieldnames)
        writer = csv.DictWriter(target, fieldnames=original_fieldnames + ADDED_FIELDNAMES)
        writer.writeheader()

        for row in reader:
            if transaction_limit is not None and written_rows >= transaction_limit:
                break

            written_rows += 1

            row_number = int(row["row_number"])
            timestamp_seconds = parse_timestamp_seconds(row["timestamp"])
            sort_key = (timestamp_seconds, row_number)
            if previous_sort_key is not None and sort_key < previous_sort_key:
                raise ValueError(
                    "The extracted transaction feature table is not monotonic in (timestamp, row_number). "
                    "Feature engineering depends on that order remaining time-safe."
                )
            previous_sort_key = sort_key

            from_bank_id = row["from_bank_id"]
            from_account_number = row["from_account_number"]
            to_bank_id = row["to_bank_id"]
            to_account_number = row["to_account_number"]

            source_account_id = get_account_numeric_id(from_bank_id, from_account_number, account_ids)
            target_account_id = get_account_numeric_id(to_bank_id, to_account_number, account_ids)
            account_pair_key = (source_account_id, target_account_id)
            account_pair_state = account_pair_states.get(account_pair_key)
            if account_pair_state is None:
                account_pair_state = AccountPairState()
                account_pair_states[account_pair_key] = account_pair_state

            amount_paid = float(row["amount_paid"])
            amount_received = float(row["amount_received"])

            source_prior_outbound_tx_count = int(row["source_prior_outbound_tx_count"])
            source_prior_outbound_avg_amount = float(row["source_prior_outbound_avg_amount"])
            source_prior_outbound_cross_bank_count = int(row["source_prior_outbound_cross_bank_count"])
            source_prior_outbound_self_loop_count = int(row["source_prior_outbound_self_loop_count"])
            source_prior_outbound_same_payment_format_count = int(row["source_prior_outbound_same_payment_format_count"])
            source_prior_outbound_same_currency_count = int(row["source_prior_outbound_same_currency_count"])
            source_prior_outbound_seconds_since_previous_tx = int(row["source_prior_outbound_seconds_since_previous_tx"])

            target_prior_inbound_tx_count = int(row["target_prior_inbound_tx_count"])
            target_prior_inbound_avg_amount = float(row["target_prior_inbound_avg_amount"])
            target_prior_inbound_cross_bank_count = int(row["target_prior_inbound_cross_bank_count"])
            target_prior_inbound_self_loop_count = int(row["target_prior_inbound_self_loop_count"])
            target_prior_inbound_same_payment_format_count = int(row["target_prior_inbound_same_payment_format_count"])
            target_prior_inbound_same_currency_count = int(row["target_prior_inbound_same_currency_count"])
            target_prior_inbound_seconds_since_previous_tx = int(row["target_prior_inbound_seconds_since_previous_tx"])

            bank_pair_prior_tx_count = int(row["bank_pair_prior_tx_count"])
            bank_pair_prior_avg_amount = float(row["bank_pair_prior_avg_amount"])
            bank_pair_prior_seconds_since_previous_tx = int(row["bank_pair_prior_seconds_since_previous_tx"])

            has_source_prior_outbound = int(source_prior_outbound_tx_count > 0)
            has_target_prior_inbound = int(target_prior_inbound_tx_count > 0)
            has_bank_pair_prior = int(bank_pair_prior_tx_count > 0)
            has_account_pair_prior = int(account_pair_state.tx_count > 0)

            source_counterparties = source_outbound_counterparties.get(source_account_id)
            target_counterparties = target_inbound_counterparties.get(target_account_id)
            source_banks = source_outbound_banks.get(source_account_id)
            target_banks = target_inbound_banks.get(target_account_id)

            source_prior_distinct_counterparty_count = 0 if source_counterparties is None else len(source_counterparties)
            target_prior_distinct_counterparty_count = 0 if target_counterparties is None else len(target_counterparties)
            source_prior_distinct_bank_count = 0 if source_banks is None else len(source_banks)
            target_prior_distinct_bank_count = 0 if target_banks is None else len(target_banks)

            account_pair_prior_tx_count = account_pair_state.tx_count
            account_pair_prior_total_amount = account_pair_state.total_amount
            account_pair_prior_avg_amount = safe_ratio(account_pair_state.total_amount, account_pair_state.tx_count)
            account_pair_prior_seconds_since_previous_tx = (
                0
                if account_pair_state.last_timestamp_seconds is None
                else timestamp_seconds - account_pair_state.last_timestamp_seconds
            )

            engineered_row = dict(row)
            engineered_row.update(
                {
                    # Availability flags make "first seen" behavior explicit
                    # rather than relying only on -1 sentinels from extraction.
                    "has_source_prior_outbound": has_source_prior_outbound,
                    "has_target_prior_inbound": has_target_prior_inbound,
                    "has_bank_pair_prior": has_bank_pair_prior,
                    "has_account_pair_prior": has_account_pair_prior,
                    "source_prior_outbound_seconds_since_previous_tx_clean": cleaned_recency(
                        source_prior_outbound_seconds_since_previous_tx
                    ),
                    "target_prior_inbound_seconds_since_previous_tx_clean": cleaned_recency(
                        target_prior_inbound_seconds_since_previous_tx
                    ),
                    "bank_pair_prior_seconds_since_previous_tx_clean": cleaned_recency(
                        bank_pair_prior_seconds_since_previous_tx
                    ),
                    # Diversity counts describe how broad the local neighborhood
                    # already is before the current transaction arrives.
                    "source_prior_distinct_counterparty_count": source_prior_distinct_counterparty_count,
                    "target_prior_distinct_counterparty_count": target_prior_distinct_counterparty_count,
                    "source_prior_distinct_bank_count": source_prior_distinct_bank_count,
                    "target_prior_distinct_bank_count": target_prior_distinct_bank_count,
                    # Exact account-pair history captures whether this specific
                    # directed relationship is recurring rather than merely
                    # occurring inside a generally active account history.
                    "account_pair_prior_tx_count": account_pair_prior_tx_count,
                    "account_pair_prior_total_amount": rounded(account_pair_prior_total_amount),
                    "account_pair_prior_avg_amount": rounded(account_pair_prior_avg_amount),
                    "account_pair_prior_seconds_since_previous_tx": account_pair_prior_seconds_since_previous_tx,
                    # Relative amount features make raw amounts easier to
                    # interpret by comparing them against historically observed
                    # local baselines.
                    "amount_vs_source_prior_avg_ratio": rounded(
                        safe_ratio(amount_paid, source_prior_outbound_avg_amount)
                    ),
                    "amount_vs_target_prior_avg_ratio": rounded(
                        safe_ratio(amount_received, target_prior_inbound_avg_amount)
                    ),
                    "amount_vs_bank_pair_prior_avg_ratio": rounded(
                        safe_ratio(amount_paid, bank_pair_prior_avg_amount)
                    ),
                    "amount_vs_account_pair_prior_avg_ratio": rounded(
                        safe_ratio(amount_paid, account_pair_prior_avg_amount)
                    ),
                    # Fraction features turn raw historical counts into more
                    # comparable behavior summaries across low- and high-volume
                    # accounts.
                    "source_prior_cross_bank_fraction": rounded(
                        safe_ratio(source_prior_outbound_cross_bank_count, source_prior_outbound_tx_count)
                    ),
                    "target_prior_cross_bank_fraction": rounded(
                        safe_ratio(target_prior_inbound_cross_bank_count, target_prior_inbound_tx_count)
                    ),
                    "source_prior_self_loop_fraction": rounded(
                        safe_ratio(source_prior_outbound_self_loop_count, source_prior_outbound_tx_count)
                    ),
                    "target_prior_self_loop_fraction": rounded(
                        safe_ratio(target_prior_inbound_self_loop_count, target_prior_inbound_tx_count)
                    ),
                    "source_prior_same_format_fraction": rounded(
                        safe_ratio(source_prior_outbound_same_payment_format_count, source_prior_outbound_tx_count)
                    ),
                    "target_prior_same_format_fraction": rounded(
                        safe_ratio(target_prior_inbound_same_payment_format_count, target_prior_inbound_tx_count)
                    ),
                    "source_prior_same_currency_fraction": rounded(
                        safe_ratio(source_prior_outbound_same_currency_count, source_prior_outbound_tx_count)
                    ),
                    "target_prior_same_currency_fraction": rounded(
                        safe_ratio(target_prior_inbound_same_currency_count, target_prior_inbound_tx_count)
                    ),
                    # Counterparty reuse indicates whether the current endpoint
                    # pair is novel or already established in the source or
                    # target account's local history.
                    "source_prior_counterparty_reuse_fraction": rounded(
                        safe_ratio(account_pair_prior_tx_count, source_prior_outbound_tx_count)
                    ),
                    "target_prior_counterparty_reuse_fraction": rounded(
                        safe_ratio(account_pair_prior_tx_count, target_prior_inbound_tx_count)
                    ),
                }
            )
            writer.writerow(engineered_row)

            positive_transactions += int(row["is_laundering"])

            # State updates happen strictly after the current row is written so
            # every derived feature continues to respect the transaction-time
            # boundary established in extraction.
            source_outbound_counterparties.setdefault(source_account_id, set()).add(target_account_id)
            target_inbound_counterparties.setdefault(target_account_id, set()).add(source_account_id)
            source_outbound_banks.setdefault(source_account_id, set()).add(to_bank_id)
            target_inbound_banks.setdefault(target_account_id, set()).add(from_bank_id)

            account_pair_state.tx_count += 1
            account_pair_state.total_amount += amount_paid
            account_pair_state.last_timestamp_seconds = timestamp_seconds

    if transaction_limit is None and written_rows != EXPECTED_TRANSACTION_ROWS:
        raise ValueError(f"Unexpected row count: expected {EXPECTED_TRANSACTION_ROWS}, saw {written_rows}")
    if transaction_limit is None and positive_transactions != EXPECTED_POSITIVE_TRANSACTIONS:
        raise ValueError(
            f"Unexpected positive transaction count: expected {EXPECTED_POSITIVE_TRANSACTIONS}, "
            f"saw {positive_transactions}"
        )

    print("Transaction feature engineering completed successfully.")
    if transaction_limit is None:
        print("Mode: full engineered export")
    else:
        print(f"Mode: subset engineered export (transaction limit = {transaction_limit})")
    print(f"Input file: {input_path}")
    print(f"Output file: {output_path}")
    print(f"Rows written: {written_rows}")
    print(f"Positive transactions carried through: {positive_transactions}")
    print(f"Distinct accounts seen: {len(account_ids)}")
    print(f"Distinct directed account pairs seen: {len(account_pair_states)}")


if __name__ == "__main__":
    main()
