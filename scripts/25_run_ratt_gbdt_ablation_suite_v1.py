from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


"""
Run the first sampled-debug ablation suite for the RATT-GBDT family.

The suite is intentionally explicit and reproducible. Each run writes to its
own subdirectory and the suite exports a compact machine-readable summary plus
a short markdown report that names the current leader and whether it clears the
minimum sampled-debug advancement gate.
"""


DEFAULT_BENCHMARK_DIR = Path("data/8_graph_export/pair_conditioned_benchmark_v1_debug")
DEFAULT_RETRIEVAL_INDEX_DIR = Path("data/8_graph_export/ratt_retrieval_index_v1_sampled_debug")
DEFAULT_ENGINEERED_INPUT = Path("data/6_engineered_features/transaction_features_engineered.csv")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/ratt_gbdt_ablation_suite_v1_sampled_debug")
DEFAULT_LOCAL_CONTROL_METRICS = Path("data/7_modeling/pair_conditioned_mlp_v1/metrics.json")
DEFAULT_OFFICIAL_BASELINE_METRICS = Path("data/7_modeling/gbdt_transaction_category_ablation/01_engineered_full/metrics.json")

STACKER_SCRIPT = Path("scripts/24_train_ratt_gbdt_stacker_v1.py")
SCORER_SCRIPT = Path("scripts/23_train_ratt_scorer_v1.py")
SCRIPT_NAME = "scripts/25_run_ratt_gbdt_ablation_suite_v1.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the sampled-debug ablation suite for the RATT-GBDT family."
    )
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--retrieval-index-dir", type=Path, default=DEFAULT_RETRIEVAL_INDEX_DIR)
    parser.add_argument("--engineered-input", type=Path, default=DEFAULT_ENGINEERED_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--benchmark-scope",
        choices=("sampled_debug", "official_full"),
        default="sampled_debug",
    )
    parser.add_argument(
        "--python-executable",
        type=Path,
        default=Path(".venv/bin/python") if Path(".venv/bin/python").exists() else Path(sys.executable),
        help="Python executable used to launch the underlying scripts.",
    )
    parser.add_argument("--device", type=str, default="auto", help="Device passed to the RATT-based runs.")
    parser.add_argument("--random-seed", type=int, default=2026)
    parser.add_argument("--ratt-epochs", type=int, default=13)
    parser.add_argument("--ratt-patience", type=int, default=4)
    parser.add_argument("--local-warmup-epochs", type=int, default=11)
    parser.add_argument("--retrieval-ramp-epochs", type=int, default=2)
    parser.add_argument("--num-oof-blocks", type=int, default=4)
    parser.add_argument("--warmup-blocks", type=int, default=1)
    parser.add_argument("--stacker-num-estimators", type=int, default=5)
    parser.add_argument("--stacker-train-subsample-size", type=int, default=25_000)
    parser.add_argument("--stacker-bin-sample-rows", type=int, default=20_000)
    parser.add_argument("--same-pair-k", type=int, default=16)
    parser.add_argument("--same-source-k", type=int, default=6)
    parser.add_argument("--analog-k", type=int, default=0)
    parser.add_argument("--analog-probe-k", type=int, default=4)
    parser.add_argument(
        "--run-filter",
        action="append",
        default=[],
        help="Optional run name substring filter. Repeat to execute only a subset of the suite.",
    )
    parser.add_argument(
        "--rerun-existing",
        action="store_true",
        help="Rerun suite members even if their output artifact already exists.",
    )
    parser.add_argument(
        "--local-control-metrics",
        type=Path,
        default=DEFAULT_LOCAL_CONTROL_METRICS,
        help="Metrics JSON for the strongest sampled-debug local non-graph control.",
    )
    parser.add_argument(
        "--official-baseline-metrics",
        type=Path,
        default=DEFAULT_OFFICIAL_BASELINE_METRICS,
        help="Metrics JSON for the official engineered_full baseline used in official_full comparisons.",
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file is missing: {path}")


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def metric_value(metrics: dict[str, object], split_name: str, path: tuple[str, ...]) -> float | None:
    current: object = metrics.get(split_name)
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    if current is None:
        return None
    return float(current)


def run_command(command: list[str], log_path: Path) -> None:
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(completed.stdout, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(
            f"Suite member failed with exit code {completed.returncode}. See {log_path} for details."
        )


def suite_definitions(args: argparse.Namespace) -> list[dict[str, object]]:
    shared_24 = [
        str(args.python_executable),
        str(STACKER_SCRIPT),
        "--benchmark-dir",
        str(args.benchmark_dir),
        "--retrieval-index-dir",
        str(args.retrieval_index_dir),
        "--engineered-input",
        str(args.engineered_input),
        "--benchmark-scope",
        args.benchmark_scope,
        "--device",
        args.device,
        "--random-seed",
        str(args.random_seed),
        "--ratt-epochs",
        str(args.ratt_epochs),
        "--ratt-patience",
        str(args.ratt_patience),
        "--local-warmup-epochs",
        str(args.local_warmup_epochs),
        "--retrieval-ramp-epochs",
        str(args.retrieval_ramp_epochs),
        "--num-oof-blocks",
        str(args.num_oof_blocks),
        "--warmup-blocks",
        str(args.warmup_blocks),
        "--stacker-num-estimators",
        str(args.stacker_num_estimators),
        "--stacker-train-subsample-size",
        str(args.stacker_train_subsample_size),
        "--stacker-bin-sample-rows",
        str(args.stacker_bin_sample_rows),
        "--same-pair-k",
        str(args.same_pair_k),
        "--same-source-k",
        str(args.same_source_k),
        "--analog-k",
        str(args.analog_k),
    ]
    shared_23 = [
        str(args.python_executable),
        str(SCORER_SCRIPT),
        "--benchmark-dir",
        str(args.benchmark_dir),
        "--retrieval-index-dir",
        str(args.retrieval_index_dir),
        "--benchmark-scope",
        args.benchmark_scope,
        "--device",
        args.device,
        "--random-seed",
        str(args.random_seed),
        "--epochs",
        str(args.ratt_epochs),
        "--patience",
        str(args.ratt_patience),
        "--local-warmup-epochs",
        str(args.local_warmup_epochs),
        "--retrieval-ramp-epochs",
        str(args.retrieval_ramp_epochs),
        "--same-pair-k",
        str(args.same_pair_k),
        "--same-source-k",
        str(args.same_source_k),
        "--analog-k",
        str(args.analog_k),
        "--save-predictions",
    ]

    return [
        {
            "name": "01_canonical_stacker",
            "family": "stacker",
            "description": "Canonical same-pair plus same-source summary-first scorer plus GBDT stacker.",
            "command": shared_24[:],
            "primary_metrics_file": "stacker_metrics.json",
        },
        {
            "name": "02_no_retrieval",
            "family": "stacker",
            "description": "All retrieval tiers disabled; keeps the rest of the stacker path.",
            "command": shared_24[:] + ["--same-pair-k", "0", "--same-source-k", "0", "--analog-k", "0"],
            "primary_metrics_file": "stacker_metrics.json",
        },
        {
            "name": "03_no_stacker",
            "family": "scorer",
            "description": "Direct RATT scorer without the GBDT stacker.",
            "command": shared_23[:],
            "primary_metrics_file": "metrics.json",
        },
        {
            "name": "04_no_engineered_features_in_stacker",
            "family": "stacker",
            "description": "Stacker trained only on RATT outputs and retrieval summaries.",
            "command": shared_24[:] + ["--no-engineered-features-in-stacker"],
            "primary_metrics_file": "stacker_metrics.json",
        },
        {
            "name": "05_analog_reenabled_probe",
            "family": "stacker",
            "description": "Diagnostic probe that re-enables the analog retrieval tier on top of the canonical path.",
            "command": shared_24[:] + ["--analog-k", str(args.analog_probe_k)],
            "primary_metrics_file": "stacker_metrics.json",
        },
        {
            "name": "06_no_transaction_categories",
            "family": "stacker",
            "description": "Drops transaction categories from the RATT scorer and retrieval similarity.",
            "command": shared_24[:] + ["--no-transaction-categories"],
            "primary_metrics_file": "stacker_metrics.json",
        },
        {
            "name": "07_retrieval_only_weak_control",
            "family": "stacker",
            "description": "Retrieval-dominant weak control without engineered stacker features.",
            "command": shared_24[:]
            + ["--retrieval-only-weak-control", "--no-engineered-features-in-stacker"],
            "primary_metrics_file": "stacker_metrics.json",
        },
    ]


def summarize_result(
    run_name: str,
    description: str,
    output_dir: Path,
    metrics_path: Path,
    local_control_test_ap: float | None,
) -> dict[str, object]:
    metrics = load_json(metrics_path)
    validation_ap = metric_value(metrics, "validation", ("average_precision",))
    test_ap = metric_value(metrics, "test", ("average_precision",))
    validation_top_01 = metric_value(metrics, "validation", ("top_slices", "top_0.1pct", "precision"))
    test_top_01 = metric_value(metrics, "test", ("top_slices", "top_0.1pct", "precision"))
    validation_f1_at_05 = metric_value(
        metrics,
        "validation",
        ("classification_metrics", "probability_threshold_0_5", "f1"),
    )
    test_f1_at_05 = metric_value(
        metrics,
        "test",
        ("classification_metrics", "probability_threshold_0_5", "f1"),
    )
    validation_f1_at_validation_best = metric_value(
        metrics,
        "validation",
        ("classification_metrics", "validation_best_f1_threshold", "f1"),
    )
    test_f1_at_validation_best = metric_value(
        metrics,
        "test",
        ("classification_metrics", "validation_best_f1_threshold", "f1"),
    )

    return {
        "run_name": run_name,
        "description": description,
        "output_dir": str(output_dir),
        "validation_average_precision": validation_ap,
        "test_average_precision": test_ap,
        "validation_top_0_1pct_precision": validation_top_01,
        "test_top_0_1pct_precision": test_top_01,
        "validation_f1_at_0_5": validation_f1_at_05,
        "test_f1_at_0_5": test_f1_at_05,
        "validation_f1_at_validation_best_threshold": validation_f1_at_validation_best,
        "test_f1_at_validation_best_threshold": test_f1_at_validation_best,
        "beats_local_control_test_ap": (
            None
            if local_control_test_ap is None or test_ap is None
            else test_ap > local_control_test_ap
        ),
    }


def write_suite_summary_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(
            [
                "run_name",
                "description",
                "output_dir",
                "validation_average_precision",
                "test_average_precision",
                "validation_top_0_1pct_precision",
                "test_top_0_1pct_precision",
                "validation_f1_at_0_5",
                "test_f1_at_0_5",
                "validation_f1_at_validation_best_threshold",
                "test_f1_at_validation_best_threshold",
                "beats_local_control_test_ap",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["run_name"],
                    row["description"],
                    row["output_dir"],
                    row["validation_average_precision"],
                    row["test_average_precision"],
                    row["validation_top_0_1pct_precision"],
                    row["test_top_0_1pct_precision"],
                    row["validation_f1_at_0_5"],
                    row["test_f1_at_0_5"],
                    row["validation_f1_at_validation_best_threshold"],
                    row["test_f1_at_validation_best_threshold"],
                    row["beats_local_control_test_ap"],
                ]
            )


def write_report(
    output_path: Path,
    benchmark_scope: str,
    suite_rows: list[dict[str, object]],
    local_control_test_ap: float | None,
    official_baseline_test_ap: float | None,
    advancement_gate_passed: bool,
    selected_candidate: str | None,
    overall_top_run: str | None,
) -> None:
    lines = [
        f"# RATT-GBDT Ablation Suite (`{benchmark_scope}`)",
        "",
        f"- script: `{SCRIPT_NAME}`",
        f"- local control test AP: `{local_control_test_ap}`" if local_control_test_ap is not None else "- local control test AP: unavailable",
        (
            f"- official baseline test AP: `{official_baseline_test_ap}`"
            if official_baseline_test_ap is not None
            else "- official baseline test AP: unavailable"
        ),
        f"- advancement gate passed: `{advancement_gate_passed}`",
        f"- selected candidate: `{selected_candidate}`" if selected_candidate is not None else "- selected candidate: none",
        f"- overall top run by test AP: `{overall_top_run}`" if overall_top_run is not None else "- overall top run by test AP: none",
        "",
        "## Ranked By Test AP",
        "",
    ]
    ranked = sorted(
        suite_rows,
        key=lambda row: (-1.0 if row["test_average_precision"] is None else -float(row["test_average_precision"]), row["run_name"]),
    )
    for row in ranked:
        lines.append(
            f"- `{row['run_name']}`: test AP `{row['test_average_precision']}`, "
            f"validation AP `{row['validation_average_precision']}`, "
            f"test F1@0.5 `{row['test_f1_at_0_5']}`, "
            f"beats local control `{row['beats_local_control_test_ap']}`"
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    require_file(args.python_executable)
    require_file(args.benchmark_dir / "shared_sample_manifest.csv")
    require_file(args.retrieval_index_dir / "episodes.csv")
    require_file(STACKER_SCRIPT)
    require_file(SCORER_SCRIPT)

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    local_control_test_ap = None
    if args.benchmark_scope == "sampled_debug" and args.local_control_metrics.is_file():
        local_control_metrics = load_json(args.local_control_metrics)
        local_control_test_ap = metric_value(local_control_metrics, "test", ("average_precision",))
    official_baseline_test_ap = None
    if args.benchmark_scope == "official_full" and args.official_baseline_metrics.is_file():
        official_baseline_metrics = load_json(args.official_baseline_metrics)
        official_baseline_test_ap = metric_value(official_baseline_metrics, "test", ("average_precision",))

    suite_manifest = {
        "script": SCRIPT_NAME,
        "benchmark_scope": args.benchmark_scope,
        "benchmark_dir": str(args.benchmark_dir),
        "retrieval_index_dir": str(args.retrieval_index_dir),
        "engineered_input": str(args.engineered_input),
        "python_executable": str(args.python_executable),
        "runs": [],
    }

    suite_rows: list[dict[str, object]] = []
    selected_definitions = suite_definitions(args)
    if args.run_filter:
        selected_definitions = [
            definition
            for definition in selected_definitions
            if any(filter_value in str(definition["name"]) for filter_value in args.run_filter)
        ]
        if not selected_definitions:
            raise ValueError("No suite members matched the provided --run-filter values.")

    for definition in selected_definitions:
        run_name = str(definition["name"])
        run_output_dir = output_dir / run_name
        command = list(definition["command"]) + ["--output-dir", str(run_output_dir)]
        metrics_path = run_output_dir / str(definition["primary_metrics_file"])
        log_path = logs_dir / f"{run_name}.log"

        suite_manifest["runs"].append(
            {
                "name": run_name,
                "family": definition["family"],
                "description": definition["description"],
                "output_dir": str(run_output_dir),
                "command": command,
                "primary_metrics_file": str(definition["primary_metrics_file"]),
            }
        )

        if args.rerun_existing or not metrics_path.is_file():
            run_command(command, log_path)

        suite_rows.append(
            summarize_result(
                run_name=run_name,
                description=str(definition["description"]),
                output_dir=run_output_dir,
                metrics_path=metrics_path,
                local_control_test_ap=local_control_test_ap,
            )
        )

    ranked_rows = sorted(
        suite_rows,
        key=lambda row: (-1.0 if row["test_average_precision"] is None else -float(row["test_average_precision"]), row["run_name"]),
    )
    overall_top_run = ranked_rows[0]["run_name"] if ranked_rows else None
    row_by_name = {row["run_name"]: row for row in suite_rows}
    canonical_candidate = row_by_name.get("01_canonical_stacker")
    no_retrieval_candidate = row_by_name.get("02_no_retrieval")

    advancement_gate_passed = bool(
        canonical_candidate is not None
        and canonical_candidate["test_average_precision"] is not None
        and (
            local_control_test_ap is None
            or float(canonical_candidate["test_average_precision"]) > float(local_control_test_ap)
        )
        and (
            no_retrieval_candidate is None
            or no_retrieval_candidate["test_average_precision"] is None
            or float(canonical_candidate["test_average_precision"]) >= float(no_retrieval_candidate["test_average_precision"])
        )
    )
    selected_candidate = canonical_candidate["run_name"] if advancement_gate_passed and canonical_candidate is not None else None

    suite_summary = {
        "benchmark_scope": args.benchmark_scope,
        "selected_candidate": selected_candidate,
        "overall_top_run": overall_top_run,
        "advancement_gate_passed": advancement_gate_passed,
        "local_control_test_average_precision": local_control_test_ap,
        "runs": suite_rows,
    }

    (output_dir / "suite_manifest.json").write_text(
        json.dumps(suite_manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "suite_summary.json").write_text(
        json.dumps(suite_summary, indent=2) + "\n",
        encoding="utf-8",
    )
    write_suite_summary_csv(suite_rows, output_dir / "suite_summary.csv")
    write_report(
        output_path=output_dir / "suite_report.md",
        benchmark_scope=args.benchmark_scope,
        suite_rows=suite_rows,
        local_control_test_ap=local_control_test_ap,
        official_baseline_test_ap=official_baseline_test_ap,
        advancement_gate_passed=advancement_gate_passed,
        selected_candidate=selected_candidate,
        overall_top_run=overall_top_run,
    )

    print("RATT-GBDT ablation suite completed.")
    print(f"Output dir: {output_dir}")
    print(f"Selected candidate: {selected_candidate}")
    print(f"Advancement gate passed: {advancement_gate_passed}")


if __name__ == "__main__":
    main()
