from __future__ import annotations

import argparse
import csv
import gzip
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, XSD
from rdflib.query import Result, ResultRow
from rdflib.term import Identifier


"""
Run SPARQL queries against a generated RDF bundle.

This script is the first thin query layer on top of the exported RDF files. The
goal is deliberately modest:
- load an RDF bundle produced by `scripts/2_rdf_conversion.py`
- execute one query from a `.rq` file
- print a readable preview to the terminal
- optionally save SELECT results as CSV

The default bundle is `data/3_rdf_subset/` rather than the full export. That is
intentional. `rdflib` is suitable for learning, debugging, and small-scale
iteration, but the full transaction graph is large enough that it should be
treated more cautiously. Starting on the subset keeps the feedback loop short.

The runner also supports a small parameter-binding mechanism. Parameters are
passed as repeated `--param name=value` flags and become pre-bound SPARQL
variables via `rdflib`'s `initBindings`. This keeps context queries readable:
they can refer to variables such as `?tx_id` or `?bank_id` directly without
introducing a separate template language.
"""


DEFAULT_BUNDLE_DIR = Path("data/3_rdf_subset")
DEFAULT_RESULTS_DIR = Path("data/4_query_results")
BUNDLE_FILES: tuple[tuple[str, str], ...] = (
    ("ontology.ttl", "turtle"),
    ("reference.ttl", "turtle"),
    ("accounts.ttl", "turtle"),
    ("patterns.ttl", "turtle"),
    ("transactions.nt.gz", "nt"),
)


AML = Namespace("tag:fd,2026:aml#")
FD = Namespace("tag:fd,2026:")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a SPARQL query against a generated RDF bundle.")
    parser.add_argument("--query", type=Path, required=True, help="Path to the .rq SPARQL query file.")
    parser.add_argument(
        "--bundle",
        type=Path,
        default=DEFAULT_BUNDLE_DIR,
        help="Directory containing the RDF bundle. Defaults to the subset export for faster iteration.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional CSV output path for SELECT results.",
    )
    parser.add_argument(
        "--save-csv",
        action="store_true",
        help="Write SELECT results to data/4_query_results/<query-stem>.csv.",
    )
    parser.add_argument(
        "--preview-rows",
        type=int,
        default=20,
        help="How many result rows to print to the terminal before truncating the preview.",
    )
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        help=(
            "Bind a query variable before execution, using name=value. "
            "Examples: --param tx_id=HI-Small-1 --param bank_id=10"
        ),
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file is missing: {path}")


def bind_namespaces(graph: Graph) -> None:
    graph.bind("aml", AML)
    graph.bind("fd", FD)
    graph.bind("rdf", RDF)
    graph.bind("rdfs", RDFS)
    graph.bind("xsd", XSD)


def load_bundle(bundle_dir: Path) -> Graph:
    graph = Graph()
    bind_namespaces(graph)

    # The loader knows the bundle shape produced by the RDF conversion step.
    # Keeping the list explicit is more robust than trying to guess which files
    # happen to exist in a directory.
    for file_name, rdf_format in BUNDLE_FILES:
        path = bundle_dir / file_name
        require_file(path)

        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as source:
                graph.parse(source, format=rdf_format)
        else:
            graph.parse(path, format=rdf_format)

    return graph


def term_to_text(term: Identifier | None, graph: Graph) -> str:
    if term is None:
        return ""

    # URI resources are easier to read as prefixed names such as `fd:bank/10`.
    # Literals are easier to read as plain lexical values than as N3 syntax.
    if isinstance(term, Literal):
        return str(term)
    if isinstance(term, URIRef):
        return term.n3(namespace_manager=graph.namespace_manager)
    return str(term)


def truncate_for_preview(text: str, width: int = 60) -> str:
    if len(text) <= width:
        return text
    return text[: width - 1] + "…"


def render_preview(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "(no rows)"

    widths: list[int] = []
    for index, header in enumerate(headers):
        column_width = len(header)
        for row in rows:
            column_width = max(column_width, len(truncate_for_preview(row[index])))
        widths.append(column_width)

    lines = []
    header_line = " | ".join(header.ljust(widths[index]) for index, header in enumerate(headers))
    separator_line = "-+-".join("-" * width for width in widths)
    lines.append(header_line)
    lines.append(separator_line)

    for row in rows:
        preview_cells = [truncate_for_preview(cell).ljust(widths[index]) for index, cell in enumerate(row)]
        lines.append(" | ".join(preview_cells))

    return "\n".join(lines)


def write_csv(path: Path, headers: list[str], rows: Iterable[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for row in rows:
            writer.writerow(row)


def default_output_path(query_path: Path) -> Path:
    return DEFAULT_RESULTS_DIR / f"{query_path.stem}.csv"


def parse_param_assignment(raw_assignment: str) -> tuple[str, str]:
    if "=" not in raw_assignment:
        raise ValueError(f"Parameter must use name=value syntax: {raw_assignment!r}")

    name, value = raw_assignment.split("=", 1)
    if not name:
        raise ValueError(f"Parameter name cannot be empty: {raw_assignment!r}")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"Invalid parameter name {name!r} in assignment {raw_assignment!r}")

    return name, value


def parse_param_value(raw_value: str) -> Identifier:
    # Most context queries want string-like identifiers such as HI-Small-1 or
    # bank codes. Basic typed coercion is still useful so the same mechanism can
    # support integer, decimal, boolean, and IRI bindings when needed.
    if raw_value in {"true", "false"}:
        return Literal(raw_value == "true", datatype=XSD.boolean)

    if raw_value.startswith("fd:"):
        return FD[raw_value[len("fd:") :]]
    if raw_value.startswith("aml:"):
        return AML[raw_value[len("aml:") :]]
    if raw_value.startswith(("tag:", "http://", "https://")):
        return URIRef(raw_value)

    if re.fullmatch(r"-?[0-9]+", raw_value):
        return Literal(int(raw_value), datatype=XSD.integer)

    if re.fullmatch(r"-?(?:[0-9]+\.[0-9]+|\.[0-9]+)", raw_value):
        try:
            return Literal(Decimal(raw_value), datatype=XSD.decimal)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid decimal parameter value: {raw_value!r}") from exc

    return Literal(raw_value)


def parse_init_bindings(raw_assignments: list[str]) -> dict[str, Identifier]:
    bindings: dict[str, Identifier] = {}
    for raw_assignment in raw_assignments:
        name, value = parse_param_assignment(raw_assignment)
        bindings[name] = parse_param_value(value)
    return bindings


def handle_select_result(
    result: Result, graph: Graph, preview_rows: int, output_path: Path | None
) -> tuple[int, list[str], list[list[str]]]:
    headers = [str(variable) for variable in result.vars]
    preview: list[list[str]] = []
    row_count = 0
    csv_handle = None
    csv_writer = None

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        csv_handle = output_path.open("w", encoding="utf-8", newline="")
        csv_writer = csv.writer(csv_handle)
        csv_writer.writerow(headers)

    # The runner walks the result once and keeps only what it needs for a small
    # terminal preview. CSV output is streamed row by row so broad result sets
    # do not require an additional in-memory copy of the full table.
    try:
        for row in result:
            row_count += 1
            assert isinstance(row, ResultRow)
            rendered_row = [term_to_text(row.get(variable), graph) for variable in result.vars]

            if len(preview) < preview_rows:
                preview.append(rendered_row)

            if csv_writer is not None:
                csv_writer.writerow(rendered_row)
    finally:
        if csv_handle is not None:
            csv_handle.close()

    return row_count, headers, preview


def main() -> None:
    args = parse_args()
    query_path: Path = args.query
    bundle_dir: Path = args.bundle
    preview_rows: int = args.preview_rows
    init_bindings = parse_init_bindings(args.param)

    require_file(query_path)

    output_path: Path | None
    if args.output is not None:
        output_path = args.output
    elif args.save_csv:
        output_path = default_output_path(query_path)
    else:
        output_path = None

    graph = load_bundle(bundle_dir)
    query_text = query_path.read_text(encoding="utf-8")
    result = graph.query(query_text, initBindings=init_bindings)

    print(f"Bundle directory: {bundle_dir}")
    print(f"Query file: {query_path}")
    print(f"Loaded triples: {len(graph)}")
    print(f"Result type: {result.type}")
    if init_bindings:
        print(f"Bound parameters: {', '.join(f'{name}={term_to_text(value, graph)}' for name, value in init_bindings.items())}")

    if result.type == "ASK":
        value = bool(result.askAnswer)
        print(f"ASK result: {value}")
        if output_path is not None:
            write_csv(output_path, ["ask_result"], [[str(value)]])
            print(f"CSV written to: {output_path}")
        return

    if result.type != "SELECT":
        raise NotImplementedError(
            "This runner currently supports SELECT and ASK queries only. "
            f"Received result type: {result.type}"
        )

    row_count, headers, preview = handle_select_result(result, graph, preview_rows, output_path)
    print(f"Rows returned: {row_count}")

    if preview:
        print("")
        print(render_preview(headers, preview))
        if row_count > len(preview):
            print("")
            print(f"Preview truncated after {len(preview)} rows.")
    else:
        print("")
        print("(no rows)")

    if output_path is not None:
        print("")
        print(f"CSV written to: {output_path}")


if __name__ == "__main__":
    main()
