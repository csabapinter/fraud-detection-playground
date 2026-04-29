from __future__ import annotations

import argparse
import csv
import gzip
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Iterable, TextIO

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, XSD
from rdflib.plugins.parsers.ntriples import DummySink, W3CNTriplesParser


"""
Convert the preprocessed AMLworld HI-Small tables into RDF files.

This script sits immediately after preprocessing. The earlier step fixed the
 awkward source-file issues:
- bank IDs are already canonicalized
- transaction IDs already exist
- transaction columns already distinguish source and target account numbers
- laundering attempts are already tabular rather than embedded in free-form text

That means this stage can stay mostly mechanical: read preprocessed rows, mint
IRIs according to the frozen rules in rdf/README.md, and write RDF triples.

The exporter intentionally produces several files instead of one giant graph:
- ontology.ttl: a copied snapshot of the frozen ontology
- reference.ttl: shared lookup-style resources such as currencies and formats
- accounts.ttl: banks, accounts, entities, and ownership relationships
- patterns.ttl: laundering attempts plus ordered attempt-step membership nodes
- transactions.nt.gz: the large transaction fact table, written as gzipped
  N-Triples because line-oriented streaming scales much better than one huge
  Turtle file

The script also validates what it writes:
- Turtle files are parsed back with rdflib Graph.parse()
- the large N-Triples file is checked with rdflib's streaming NT parser so
  syntax can be verified without loading the whole transaction graph into memory

Subset mode exists for one reason only: fast iteration. A transaction-limited
run is useful for validating the ontology, URI rules, and serialization logic
before paying the cost of exporting the full 5M-row transaction table.
"""


DATASET_SPLIT = "HI-Small"

PREPROCESSED_DIR = Path("data/2_preprocessed")
ONTOLOGY_SOURCE = Path("rdf/ontology.ttl")
DEFAULT_OUTPUT_DIR = Path("data/3_rdf")

ACCOUNTS_INPUT = PREPROCESSED_DIR / "accounts.csv"
TRANSACTIONS_INPUT = PREPROCESSED_DIR / "transactions.csv"
ATTEMPTS_INPUT = PREPROCESSED_DIR / "attempts.csv"
ATTEMPT_TRANSACTIONS_INPUT = PREPROCESSED_DIR / "attempt_transactions.csv"


# The visible Turtle prefixes are intentionally short and local-feeling, but
# they still expand to real RDF IRIs. The `tag:` scheme keeps the identifiers
# clearly name-like instead of pretending they are web locations.
AML = Namespace("tag:fd,2026:aml#")
FD = Namespace("tag:fd,2026:")


@dataclass(frozen=True)
class AttemptMetadata:
    attempt_id: str
    dataset_split: str
    pattern_type: str
    pattern_note: str
    attempt_order: int


@dataclass(frozen=True)
class ExportSummary:
    transaction_count: int
    transaction_triple_count: int
    currencies: set[str]
    payment_formats: set[str]
    exported_tx_ids: set[str] | None


@dataclass(frozen=True)
class ValidationResult:
    path: Path
    triple_count: int


class CountingSink(DummySink):
    """
    Minimal sink for rdflib's streaming N-Triples parser.

    rdflib.Graph.parse() stores triples in memory, which is fine for the small
    Turtle files but not attractive for a tens-of-millions-of-triples export.
    The NT parser can instead stream triples into a sink object, so validation
    can count parsed triples without constructing a full graph.
    """

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def triple(self, s, p, o) -> None:  # type: ignore[override]
        self.count += 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert the preprocessed AMLworld split into RDF files.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where RDF outputs should be written.",
    )
    parser.add_argument(
        "--transaction-limit",
        type=int,
        default=None,
        help=(
            "Optional cap on how many transaction rows to export. "
            "Useful for a fast validation run before the full 5M-row export."
        ),
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file is missing: {path}")


def build_namespace_manager_graph() -> Graph:
    graph = Graph()
    graph.bind("aml", AML)
    graph.bind("fd", FD)
    graph.bind("rdf", RDF)
    graph.bind("rdfs", RDFS)
    graph.bind("xsd", XSD)
    return graph


NAMESPACE_GRAPH = build_namespace_manager_graph()
NAMESPACE_MANAGER = NAMESPACE_GRAPH.namespace_manager


def n3(term: URIRef | Literal) -> str:
    return term.n3(namespace_manager=NAMESPACE_MANAGER)


def write_turtle_prefixes(handle: TextIO) -> None:
    handle.write('@prefix aml: <tag:fd,2026:aml#> .\n')
    handle.write('@prefix fd: <tag:fd,2026:> .\n')
    handle.write('@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n')
    handle.write('@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n')
    handle.write('@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n\n')


def write_turtle_block(
    handle: TextIO, subject: URIRef, predicate_objects: Iterable[tuple[URIRef, URIRef | Literal]]
) -> None:
    pairs = list(predicate_objects)
    if not pairs:
        raise ValueError("Turtle block cannot be written with zero predicate-object pairs.")

    handle.write(f"{n3(subject)}\n")
    for index, (predicate, obj) in enumerate(pairs):
        terminator = " ;\n" if index < len(pairs) - 1 else " .\n\n"
        handle.write(f"  {n3(predicate)} {n3(obj)}{terminator}")


def write_nt_triple(handle: TextIO, subject: URIRef, predicate: URIRef, obj: URIRef | Literal) -> None:
    handle.write(f"{subject.n3()} {predicate.n3()} {obj.n3()} .\n")


def slugify(label: str) -> str:
    # The reference resources come from human-readable labels such as
    # "US Dollar" or "Credit Card". The exporter keeps the original labels as
    # rdfs:label values and uses a stable slug only for the IRI suffix.
    slug = label.strip().lower()
    slug = slug.replace("/", "-")
    slug = re.sub(r"\s+", "-", slug)
    slug = re.sub(r"[^a-z0-9-]", "", slug)
    slug = re.sub(r"-{2,}", "-", slug)
    return slug.strip("-")


def bank_uri(bank_id: str) -> URIRef:
    return FD[f"bank/{bank_id}"]


def account_uri(bank_id: str, account_number: str) -> URIRef:
    return FD[f"account/{bank_id}/{account_number}"]


def entity_uri(entity_id: str) -> URIRef:
    return FD[f"entity/{entity_id}"]


def transaction_uri(tx_id: str) -> URIRef:
    return FD[f"transaction/{tx_id}"]


def attempt_uri(attempt_id: str) -> URIRef:
    return FD[f"attempt/{attempt_id}"]


def attempt_step_uri(attempt_id: str, position_in_attempt: int) -> URIRef:
    return FD[f"attempt-step/{attempt_id}/{position_in_attempt}"]


def currency_uri(label: str) -> URIRef:
    return FD[f"currency/{slugify(label)}"]


def payment_format_uri(label: str) -> URIRef:
    return FD[f"payment-format/{slugify(label)}"]


def pattern_type_uri(label: str) -> URIRef:
    return FD[f"pattern-type/{slugify(label)}"]


def entity_class_uri(entity_type: str) -> URIRef:
    mapping = {
        "Corporation": AML.Corporation,
        "Partnership": AML.Partnership,
        "Sole Proprietorship": AML.SoleProprietorship,
        "Individual": AML.Individual,
        "Country": AML.Country,
        "Direct": AML.Direct,
    }
    try:
        return mapping[entity_type]
    except KeyError as exc:
        raise ValueError(f"Unexpected entity type: {entity_type!r}") from exc


def copy_ontology(output_dir: Path) -> Path:
    output_path = output_dir / "ontology.ttl"
    shutil.copyfile(ONTOLOGY_SOURCE, output_path)
    return output_path


def export_accounts(output_dir: Path) -> Path:
    output_path = output_dir / "accounts.ttl"

    seen_banks: dict[str, str] = {}
    seen_entities: dict[str, tuple[str, str]] = {}
    seen_accounts: set[tuple[str, str]] = set()

    with ACCOUNTS_INPUT.open("r", encoding="utf-8", newline="") as source, output_path.open(
        "w", encoding="utf-8", newline=""
    ) as target:
        write_turtle_prefixes(target)
        reader = csv.DictReader(source)

        for row in reader:
            bank_id = row["bank_id"]
            bank_name = row["bank_name"]
            account_number = row["account_number"]
            entity_id = row["entity_id"]
            entity_name = row["entity_name"]
            entity_type = row["entity_type"]

            bank_resource = bank_uri(bank_id)
            account_resource = account_uri(bank_id, account_number)
            entity_resource = entity_uri(entity_id)

            # The accounts file repeats banks and entities across many account
            # rows. The exporter writes each shared resource only once and uses
            # the repeated rows to check that repeated metadata stays consistent.
            existing_bank_name = seen_banks.get(bank_id)
            if existing_bank_name is None:
                seen_banks[bank_id] = bank_name
                write_turtle_block(
                    target,
                    bank_resource,
                    [
                        (RDF.type, AML.Bank),
                        (AML.bankCode, Literal(bank_id)),
                        (RDFS.label, Literal(bank_name)),
                    ],
                )
            elif existing_bank_name != bank_name:
                raise ValueError(f"Bank ID {bank_id!r} had conflicting names: {existing_bank_name!r} vs {bank_name!r}")

            existing_entity = seen_entities.get(entity_id)
            if existing_entity is None:
                seen_entities[entity_id] = (entity_name, entity_type)
                write_turtle_block(
                    target,
                    entity_resource,
                    [
                        (RDF.type, AML.Entity),
                        (RDF.type, entity_class_uri(entity_type)),
                        (AML.entityId, Literal(entity_id)),
                        (RDFS.label, Literal(entity_name)),
                    ],
                )
            elif existing_entity != (entity_name, entity_type):
                raise ValueError(
                    "Entity metadata conflicted for "
                    f"{entity_id!r}: {existing_entity!r} vs {(entity_name, entity_type)!r}"
                )

            account_key = (bank_id, account_number)
            if account_key in seen_accounts:
                raise ValueError(f"Duplicate account row encountered for bank/account {account_key!r}")
            seen_accounts.add(account_key)

            write_turtle_block(
                target,
                account_resource,
                [
                    (RDF.type, AML.Account),
                    (AML.accountNumber, Literal(account_number)),
                    (AML.heldAtBank, bank_resource),
                    (AML.ownedBy, entity_resource),
                ],
            )

    return output_path


def export_transactions(output_dir: Path, transaction_limit: int | None) -> ExportSummary:
    output_path = output_dir / "transactions.nt.gz"

    transaction_count = 0
    transaction_triple_count = 0
    currencies: set[str] = set()
    payment_formats: set[str] = set()
    exported_tx_ids: set[str] | None = set() if transaction_limit is not None else None

    with TRANSACTIONS_INPUT.open("r", encoding="utf-8", newline="") as source, gzip.open(
        output_path, "wt", encoding="utf-8", newline=""
    ) as target:
        reader = csv.DictReader(source)

        for row in reader:
            if transaction_limit is not None and transaction_count >= transaction_limit:
                break

            transaction_count += 1

            tx_id = row["tx_id"]
            tx_resource = transaction_uri(tx_id)
            from_bank_id = row["from_bank_id"]
            to_bank_id = row["to_bank_id"]
            from_account_number = row["from_account_number"]
            to_account_number = row["to_account_number"]

            paid_currency = row["payment_currency"]
            received_currency = row["receiving_currency"]
            payment_format = row["payment_format"]

            currencies.add(paid_currency)
            currencies.add(received_currency)
            payment_formats.add(payment_format)

            if exported_tx_ids is not None:
                exported_tx_ids.add(tx_id)

            triples = [
                (tx_resource, RDF.type, AML.Transaction),
                (tx_resource, AML.transactionId, Literal(tx_id)),
                (tx_resource, AML.datasetSplit, Literal(row["dataset_split"])),
                (tx_resource, AML.rowNumber, Literal(int(row["row_number"]), datatype=XSD.integer)),
                (
                    tx_resource,
                    AML.timestamp,
                    Literal(datetime.fromisoformat(row["timestamp"]), datatype=XSD.dateTime),
                ),
                (
                    tx_resource,
                    AML.fromAccount,
                    account_uri(from_bank_id, row["from_account_number"]),
                ),
                (
                    tx_resource,
                    AML.toAccount,
                    account_uri(to_bank_id, row["to_account_number"]),
                ),
                (tx_resource, AML.fromBank, bank_uri(from_bank_id)),
                (tx_resource, AML.toBank, bank_uri(to_bank_id)),
                (tx_resource, AML.amountPaid, Literal(Decimal(row["amount_paid"]), datatype=XSD.decimal)),
                (tx_resource, AML.paymentCurrency, currency_uri(paid_currency)),
                (
                    tx_resource,
                    AML.amountReceived,
                    Literal(Decimal(row["amount_received"]), datatype=XSD.decimal),
                ),
                (tx_resource, AML.receivingCurrency, currency_uri(received_currency)),
                (tx_resource, AML.paymentFormat, payment_format_uri(payment_format)),
                (
                    tx_resource,
                    AML.isLaundering,
                    Literal(row["is_laundering"] == "true", datatype=XSD.boolean),
                ),
            ]

            for subject, predicate, obj in triples:
                write_nt_triple(target, subject, predicate, obj)
            transaction_triple_count += len(triples)

    return ExportSummary(
        transaction_count=transaction_count,
        transaction_triple_count=transaction_triple_count,
        currencies=currencies,
        payment_formats=payment_formats,
        exported_tx_ids=exported_tx_ids,
    )


def load_attempt_metadata() -> dict[str, AttemptMetadata]:
    metadata: dict[str, AttemptMetadata] = {}
    with ATTEMPTS_INPUT.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            metadata[row["attempt_id"]] = AttemptMetadata(
                attempt_id=row["attempt_id"],
                dataset_split=row["dataset_split"],
                pattern_type=row["pattern_type"],
                pattern_note=row["pattern_note"],
                attempt_order=int(row["attempt_order"]),
            )
    return metadata


def load_attempt_steps(exported_tx_ids: set[str] | None) -> dict[str, list[tuple[int, str]]]:
    steps_by_attempt: dict[str, list[tuple[int, str]]] = {}

    with ATTEMPT_TRANSACTIONS_INPUT.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            tx_id = row["tx_id"]
            if exported_tx_ids is not None and tx_id not in exported_tx_ids:
                # In subset mode the graph is intentionally transaction-limited.
                # Attempts are therefore filtered to the transaction resources
                # that actually exist in the export bundle.
                continue

            attempt_id = row["attempt_id"]
            steps_by_attempt.setdefault(attempt_id, []).append((int(row["position_in_attempt"]), tx_id))

    for steps in steps_by_attempt.values():
        steps.sort()

    return steps_by_attempt


def export_patterns(output_dir: Path, exported_tx_ids: set[str] | None) -> tuple[Path, set[str]]:
    output_path = output_dir / "patterns.ttl"
    attempt_metadata = load_attempt_metadata()
    steps_by_attempt = load_attempt_steps(exported_tx_ids)
    pattern_types_used: set[str] = set()

    with output_path.open("w", encoding="utf-8", newline="") as target:
        write_turtle_prefixes(target)

        for attempt_id, metadata in sorted(attempt_metadata.items(), key=lambda item: item[1].attempt_order):
            steps = steps_by_attempt.get(attempt_id, [])
            if not steps:
                continue

            attempt_resource = attempt_uri(attempt_id)
            pattern_resource = pattern_type_uri(metadata.pattern_type)
            pattern_types_used.add(metadata.pattern_type)

            attempt_pairs: list[tuple[URIRef, URIRef | Literal]] = [
                (RDF.type, AML.LaunderingAttempt),
                (AML.attemptId, Literal(metadata.attempt_id)),
                (AML.datasetSplit, Literal(metadata.dataset_split)),
                (AML.patternType, pattern_resource),
                (AML.attemptOrder, Literal(metadata.attempt_order, datatype=XSD.integer)),
            ]
            if metadata.pattern_note:
                attempt_pairs.append((AML.patternNote, Literal(metadata.pattern_note)))
            for position_in_attempt, _tx_id in steps:
                attempt_pairs.append((AML.hasStep, attempt_step_uri(attempt_id, position_in_attempt)))

            write_turtle_block(target, attempt_resource, attempt_pairs)

            for position_in_attempt, tx_id in steps:
                write_turtle_block(
                    target,
                    attempt_step_uri(attempt_id, position_in_attempt),
                    [
                        (RDF.type, AML.AttemptStep),
                        (AML.positionInAttempt, Literal(position_in_attempt, datatype=XSD.integer)),
                        (AML.stepTransaction, transaction_uri(tx_id)),
                    ],
                )

    return output_path, pattern_types_used


def export_reference(
    output_dir: Path, currencies: set[str], payment_formats: set[str], pattern_types: set[str]
) -> Path:
    output_path = output_dir / "reference.ttl"

    with output_path.open("w", encoding="utf-8", newline="") as target:
        write_turtle_prefixes(target)

        for label in sorted(currencies):
            write_turtle_block(
                target,
                currency_uri(label),
                [
                    (RDF.type, AML.Currency),
                    (RDFS.label, Literal(label)),
                ],
            )

        for label in sorted(payment_formats):
            write_turtle_block(
                target,
                payment_format_uri(label),
                [
                    (RDF.type, AML.PaymentFormat),
                    (RDFS.label, Literal(label)),
                ],
            )

        for label in sorted(pattern_types):
            write_turtle_block(
                target,
                pattern_type_uri(label),
                [
                    (RDF.type, AML.PatternType),
                    (RDFS.label, Literal(label)),
                ],
            )

    return output_path


def validate_turtle(path: Path) -> ValidationResult:
    graph = Graph()
    graph.parse(path, format="turtle")
    return ValidationResult(path=path, triple_count=len(graph))


def validate_nt_gz(path: Path) -> ValidationResult:
    sink = CountingSink()
    parser = W3CNTriplesParser(sink=sink)
    with gzip.open(path, "rt", encoding="utf-8") as source:
        parser.parse(source)
    return ValidationResult(path=path, triple_count=sink.count)


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    transaction_limit: int | None = args.transaction_limit

    require_file(ONTOLOGY_SOURCE)
    require_file(ACCOUNTS_INPUT)
    require_file(TRANSACTIONS_INPUT)
    require_file(ATTEMPTS_INPUT)
    require_file(ATTEMPT_TRANSACTIONS_INPUT)

    output_dir.mkdir(parents=True, exist_ok=True)

    ontology_path = copy_ontology(output_dir)
    accounts_path = export_accounts(output_dir)
    transaction_summary = export_transactions(output_dir, transaction_limit)
    patterns_path, pattern_types_used = export_patterns(output_dir, transaction_summary.exported_tx_ids)
    reference_path = export_reference(
        output_dir,
        currencies=transaction_summary.currencies,
        payment_formats=transaction_summary.payment_formats,
        pattern_types=pattern_types_used,
    )

    # Validation happens after writing so every artifact is checked exactly as a
    # later loader would see it on disk.
    validation_results = [
        validate_turtle(ontology_path),
        validate_turtle(reference_path),
        validate_turtle(accounts_path),
        validate_turtle(patterns_path),
        validate_nt_gz(output_dir / "transactions.nt.gz"),
    ]

    print("RDF conversion completed successfully.")
    if transaction_limit is None:
        print("Mode: full export")
    else:
        print(f"Mode: subset export (transaction limit = {transaction_limit})")
    print(f"Output directory: {output_dir}")
    print(f"Transactions exported: {transaction_summary.transaction_count}")
    print(f"Transaction triples written: {transaction_summary.transaction_triple_count}")
    print(f"Distinct currencies exported: {len(transaction_summary.currencies)}")
    print(f"Distinct payment formats exported: {len(transaction_summary.payment_formats)}")
    print(f"Distinct pattern types exported: {len(pattern_types_used)}")
    print("Validation triple counts:")
    for result in validation_results:
        print(f"  {result.path.name}: {result.triple_count}")


if __name__ == "__main__":
    main()
