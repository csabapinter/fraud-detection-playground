from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path


"""
Preprocess the HI-Small AMLworld download into a set of stable, explicit tables.

The Kaggle source files are good raw material, but they are not ideal to build on
directly:
- bank IDs are formatted differently in the accounts and transactions files
- the transactions CSV uses the header name "Account" twice
- timestamps are not yet in an ISO-like form
- Patterns.txt is a block-structured text file, not a table
- the pattern file refers to transactions by repeating raw CSV rows rather than
  by using explicit transaction identifiers

This script performs a structural cleanup step before any RDF/OWL work:
- it keeps the original download untouched and writes preprocessed CSV outputs
  into OUTPUT_DIR
- it mints stable transaction IDs
- it converts the laundering pattern file into two relational tables
- it fails loudly if the source structure is different from what later stages
  assume

The script intentionally does not try to be generic. It is wired to the one
downloaded split so that the logic stays short and easy to audit.
"""


DATASET_SPLIT = "HI-Small"

INPUT_DIR = Path("data/1_kaggle_download")
OUTPUT_DIR = Path("data/2_preprocessed")

ACCOUNTS_INPUT = INPUT_DIR / f"{DATASET_SPLIT}_accounts.csv"
TRANSACTIONS_INPUT = INPUT_DIR / f"{DATASET_SPLIT}_Trans.csv"
PATTERNS_INPUT = INPUT_DIR / f"{DATASET_SPLIT}_Patterns.txt"

ACCOUNTS_OUTPUT = OUTPUT_DIR / "accounts.csv"
TRANSACTIONS_OUTPUT = OUTPUT_DIR / "transactions.csv"
ATTEMPTS_OUTPUT = OUTPUT_DIR / "attempts.csv"
ATTEMPT_TRANSACTIONS_OUTPUT = OUTPUT_DIR / "attempt_transactions.csv"


# These counts were established from the source files before implementation.
# They give the script a cheap but effective sanity check: if a later edit
# breaks parsing or silently drops rows, the script should fail loudly.
EXPECTED_ACCOUNT_ROWS = 518_581
EXPECTED_TRANSACTION_ROWS = 5_078_345
EXPECTED_POSITIVE_TRANSACTIONS = 5_177
EXPECTED_ATTEMPTS = 370
EXPECTED_ATTEMPT_TRANSACTIONS = 3_209


@dataclass(frozen=True)
class PreprocessedAccount:
    # One row per account. This stays close to the source table, but bank_id is
    # canonicalized and entity_type is pulled out of the synthetic entity label
    # so later ontology mapping does not have to keep reparsing strings.
    bank_id: str
    bank_name: str
    account_number: str
    entity_id: str
    entity_name: str
    entity_type: str


@dataclass(frozen=True)
class PreprocessedTransaction:
    # One row per transaction. This is the main fact table for later RDF
    # conversion, so the columns are made explicit and stable here instead of
    # leaving ambiguity for the next stage to guess its way through.
    tx_id: str
    dataset_split: str
    row_number: int
    timestamp: str
    from_bank_id: str
    from_account_number: str
    to_bank_id: str
    to_account_number: str
    amount_paid: str
    payment_currency: str
    amount_received: str
    receiving_currency: str
    payment_format: str
    is_laundering: str


@dataclass(frozen=True)
class PreprocessedAttempt:
    # One row per laundering attempt block from Patterns.txt.
    attempt_id: str
    dataset_split: str
    pattern_type: str
    pattern_note: str
    attempt_order: int


@dataclass(frozen=True)
class PreprocessedAttemptTransaction:
    # One row per transaction membership inside a laundering attempt.
    attempt_id: str
    tx_id: str
    position_in_attempt: int


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file is missing: {path}")


def preprocess_bank_id(raw_value: str) -> str:
    # The transaction file zero-pads bank IDs, while the accounts file does not.
    # Converting through int() gives one canonical representation and makes joins
    # reliable without changing the underlying identifier.
    return str(int(raw_value))


def preprocess_timestamp(raw_value: str) -> str:
    # RDF conversion is much easier if timestamps are already ISO-like strings.
    # The source file uses minute precision, so the preprocessed form keeps that
    # information and makes the missing seconds explicit.
    parsed = datetime.strptime(raw_value, "%Y/%m/%d %H:%M")
    return parsed.isoformat(timespec="seconds")


def preprocess_decimal(raw_value: str) -> str:
    # Decimal validation catches malformed numeric data without introducing
    # float rounding. The preprocessed output stays textual because CSV has no
    # native decimal type, but it is now known-good text.
    try:
        value = Decimal(raw_value)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid decimal value: {raw_value!r}") from exc
    return format(value, "f")


def preprocess_laundering_label(raw_value: str) -> str:
    # Downstream code reads better with explicit booleans than with dataset-
    # specific numeric flags. The output is still text because CSV has no real
    # boolean type.
    if raw_value == "0":
        return "false"
    if raw_value == "1":
        return "true"
    raise ValueError(f"Unexpected laundering label: {raw_value!r}")


def derive_entity_type(entity_name: str) -> str:
    # The source file does not expose entity type as its own column. The stable
    # part is the prefix before the synthetic instance number, so that is the
    # safest place to derive a coarse type for later ontology mapping.
    if " #" in entity_name:
        return entity_name.split(" #", 1)[0]
    return entity_name


def parse_attempt_header(line: str) -> tuple[str, str]:
    # Pattern headers encode both the coarse motif label and, sometimes, a note
    # about the generator's size constraint. Both are preserved because the
    # motif label is useful for ontology/query work, while the note is still
    # meaningful provenance from the source file.
    prefix = "BEGIN LAUNDERING ATTEMPT - "
    if not line.startswith(prefix):
        raise ValueError(f"Unexpected attempt header: {line!r}")
    payload = line[len(prefix) :]
    if ":" in payload:
        pattern_type, pattern_note = payload.split(":", 1)
        return pattern_type.strip(), pattern_note.strip()
    return payload.strip(), ""


def parse_attempt_footer(line: str) -> str:
    # The footer only repeats the motif type, but checking it is still useful:
    # it catches malformed blocks and parser drift early.
    prefix = "END LAUNDERING ATTEMPT - "
    if not line.startswith(prefix):
        raise ValueError(f"Unexpected attempt footer: {line!r}")
    return line[len(prefix) :].strip()


def preprocess_accounts() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    row_count = 0
    with ACCOUNTS_INPUT.open("r", encoding="utf-8", newline="") as source, ACCOUNTS_OUTPUT.open(
        "w", encoding="utf-8", newline=""
    ) as target:
        # DictReader is enough here because the source schema is regular and
        # there is no need to preserve the exact raw line for later matching.
        reader = csv.DictReader(source)
        writer = csv.DictWriter(target, fieldnames=list(PreprocessedAccount.__dataclass_fields__.keys()))
        writer.writeheader()

        for raw_row in reader:
            row_count += 1
            preprocessed = PreprocessedAccount(
                bank_id=preprocess_bank_id(raw_row["Bank ID"]),
                bank_name=raw_row["Bank Name"],
                account_number=raw_row["Account Number"],
                entity_id=raw_row["Entity ID"],
                entity_name=raw_row["Entity Name"],
                entity_type=derive_entity_type(raw_row["Entity Name"]),
            )
            writer.writerow(asdict(preprocessed))

    return row_count


def preprocess_transactions() -> tuple[int, int, dict[str, str]]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    transaction_count = 0
    positive_count = 0
    positive_raw_row_to_tx_id: dict[str, str] = {}

    # Parsing from raw lines keeps the exact source row available. That matters
    # because Patterns.txt refers back to laundering transactions by repeating
    # their original CSV line, not by giving a transaction ID.
    with TRANSACTIONS_INPUT.open("r", encoding="utf-8", newline="") as source, TRANSACTIONS_OUTPUT.open(
        "w", encoding="utf-8", newline=""
    ) as target:
        header = source.readline().rstrip("\r\n")
        expected_header = (
            "Timestamp,From Bank,Account,To Bank,Account,Amount Received,"
            "Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering"
        )
        if header != expected_header:
            raise ValueError(f"Unexpected transactions header: {header!r}")

        writer = csv.DictWriter(target, fieldnames=list(PreprocessedTransaction.__dataclass_fields__.keys()))
        writer.writeheader()

        for raw_line in source:
            raw_line = raw_line.rstrip("\r\n")
            if not raw_line:
                continue

            transaction_count += 1
            # csv.reader is still used for actual parsing so the script keeps
            # proper CSV behavior. Reading raw lines only solves the separate
            # problem that Patterns.txt refers back to transactions by exact
            # source-row text.
            row = next(csv.reader([raw_line]))
            if len(row) != 11:
                raise ValueError(f"Unexpected transaction column count at row {transaction_count}: {len(row)}")

            # The source file has no transaction identifier. Using the split
            # plus 1-based source row number makes IDs deterministic and easy to
            # trace back during debugging.
            tx_id = f"{DATASET_SPLIT}-{transaction_count}"
            is_laundering = preprocess_laundering_label(row[10])

            preprocessed = PreprocessedTransaction(
                tx_id=tx_id,
                dataset_split=DATASET_SPLIT,
                row_number=transaction_count,
                timestamp=preprocess_timestamp(row[0]),
                from_bank_id=preprocess_bank_id(row[1]),
                from_account_number=row[2],
                to_bank_id=preprocess_bank_id(row[3]),
                to_account_number=row[4],
                amount_paid=preprocess_decimal(row[7]),
                payment_currency=row[8],
                amount_received=preprocess_decimal(row[5]),
                receiving_currency=row[6],
                payment_format=row[9],
                is_laundering=is_laundering,
            )
            writer.writerow(asdict(preprocessed))

            if is_laundering == "true":
                positive_count += 1
                # The later pattern parsing step assumes that each positive raw
                # row string identifies one transaction uniquely. If that stops
                # being true, the script should fail rather than silently attach
                # pattern memberships to the wrong transaction.
                if raw_line in positive_raw_row_to_tx_id:
                    raise ValueError(
                        "A positive transaction row string appeared more than once; "
                        "exact pattern matching would become ambiguous."
                    )
                positive_raw_row_to_tx_id[raw_line] = tx_id

    return transaction_count, positive_count, positive_raw_row_to_tx_id


def preprocess_patterns(positive_raw_row_to_tx_id: dict[str, str]) -> tuple[int, int]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    attempt_count = 0
    attempt_transaction_count = 0

    current_attempt_id: str | None = None
    current_pattern_type: str | None = None
    current_position = 0

    with PATTERNS_INPUT.open("r", encoding="utf-8", newline="") as source, ATTEMPTS_OUTPUT.open(
        "w", encoding="utf-8", newline=""
    ) as attempts_target, ATTEMPT_TRANSACTIONS_OUTPUT.open("w", encoding="utf-8", newline="") as links_target:
        attempts_writer = csv.DictWriter(
            attempts_target, fieldnames=list(PreprocessedAttempt.__dataclass_fields__.keys())
        )
        links_writer = csv.DictWriter(
            links_target, fieldnames=list(PreprocessedAttemptTransaction.__dataclass_fields__.keys())
        )
        attempts_writer.writeheader()
        links_writer.writeheader()

        for raw_line in source:
            line = raw_line.rstrip("\r\n")
            if not line:
                continue

            if line.startswith("BEGIN LAUNDERING ATTEMPT - "):
                if current_attempt_id is not None:
                    raise ValueError("Found a new laundering attempt before the previous one was closed.")

                attempt_count += 1
                # Attempt IDs are local to this split and preserve file order.
                # File order matters because the source pattern file is just a
                # sequential text document with no other stable block identifier.
                current_attempt_id = f"{DATASET_SPLIT}-attempt-{attempt_count}"
                current_pattern_type, pattern_note = parse_attempt_header(line)
                current_position = 0

                # The attempts table captures block-level metadata, while the
                # membership table below captures which preprocessed transactions
                # belong to the block and in what order.
                attempt = PreprocessedAttempt(
                    attempt_id=current_attempt_id,
                    dataset_split=DATASET_SPLIT,
                    pattern_type=current_pattern_type,
                    pattern_note=pattern_note,
                    attempt_order=attempt_count,
                )
                attempts_writer.writerow(asdict(attempt))
                continue

            if line.startswith("END LAUNDERING ATTEMPT - "):
                if current_attempt_id is None or current_pattern_type is None:
                    raise ValueError("Found a laundering attempt footer without an open attempt.")

                footer_pattern_type = parse_attempt_footer(line)
                if footer_pattern_type != current_pattern_type:
                    raise ValueError(
                        "Attempt footer does not match the active attempt type: "
                        f"{footer_pattern_type!r} != {current_pattern_type!r}"
                    )

                current_attempt_id = None
                current_pattern_type = None
                current_position = 0
                continue

            if current_attempt_id is None:
                raise ValueError(f"Found a transaction line outside of an attempt block: {line!r}")

            # The text file does not provide transaction IDs. It literally
            # repeats transaction CSV lines, so lookup by raw-row string is the
            # correct reconstruction strategy for this split.
            tx_id = positive_raw_row_to_tx_id.get(line)
            if tx_id is None:
                raise ValueError(
                    "Could not map a pattern transaction back to a preprocessed transaction ID. "
                    "The exact-row linkage assumption no longer holds."
                )

            current_position += 1
            attempt_transaction_count += 1
            attempt_transaction = PreprocessedAttemptTransaction(
                attempt_id=current_attempt_id,
                tx_id=tx_id,
                position_in_attempt=current_position,
            )
            links_writer.writerow(asdict(attempt_transaction))

    if current_attempt_id is not None:
        raise ValueError("Patterns file ended while a laundering attempt block was still open.")

    return attempt_count, attempt_transaction_count


def assert_expected_count(label: str, actual: int, expected: int) -> None:
    if actual != expected:
        raise ValueError(f"Unexpected {label}: expected {expected}, found {actual}")


def main() -> None:
    # Fail fast on missing inputs so the script never leaves behind a half-built
    # output directory due to a trivial path mistake.
    require_file(ACCOUNTS_INPUT)
    require_file(TRANSACTIONS_INPUT)
    require_file(PATTERNS_INPUT)

    # Order matters here:
    # - accounts are independent
    # - transactions must come before patterns because patterns need the tx_id
    #   lookup built from the transaction pass
    account_rows = preprocess_accounts()
    transaction_rows, positive_rows, positive_lookup = preprocess_transactions()
    attempt_rows, attempt_transaction_rows = preprocess_patterns(positive_lookup)

    # These expectations are specific to the current HI-Small source files.
    # They are not generic AMLworld invariants; they are guardrails for this
    # one-off preprocessing step.
    assert_expected_count("account row count", account_rows, EXPECTED_ACCOUNT_ROWS)
    assert_expected_count("transaction row count", transaction_rows, EXPECTED_TRANSACTION_ROWS)
    assert_expected_count("positive transaction count", positive_rows, EXPECTED_POSITIVE_TRANSACTIONS)
    assert_expected_count("attempt row count", attempt_rows, EXPECTED_ATTEMPTS)
    assert_expected_count(
        "attempt transaction row count", attempt_transaction_rows, EXPECTED_ATTEMPT_TRANSACTIONS
    )

    print("Preprocessing completed successfully.")
    print(f"Accounts: {account_rows}")
    print(f"Transactions: {transaction_rows}")
    print(f"Positive transactions: {positive_rows}")
    print(f"Attempts: {attempt_rows}")
    print(f"Attempt transactions: {attempt_transaction_rows}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
