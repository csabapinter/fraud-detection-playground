from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


"""
Run the first bounded official-full stacker-capacity sweep for the RATT-GBDT
optimization phase.

The sweep keeps the scorer contract and retrieval path fixed while varying only
the final stacker capacity budget. Each profile can be run with the canonical
retrieval path and, optionally, a matched no-retrieval control.
"""


DEFAULT_BENCHMARK_DIR = Path("data/8_graph_export/pair_conditioned_benchmark_v1_official_full")
DEFAULT_RETRIEVAL_INDEX_DIR = Path("data/8_graph_export/ratt_retrieval_index_v1_official_full")
DEFAULT_ENGINEERED_INPUT = Path("data/6_engineered_features/transaction_features_engineered.csv")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_stacker_capacity_sweep")
DEFAULT_REFERENCE_MODEL_DIR = Path(
    "data/7_modeling/ratt_gbdt_ablation_suite_v1_official_full_iter1_pair_source_only/01_canonical_stacker"
)
DEFAULT_OFFICIAL_BASELINE_METRICS = Path("data/7_modeling/gbdt_transaction_category_ablation/01_engineered_full/metrics.json")

STACKER_SCRIPT = Path("scripts/24_train_ratt_gbdt_stacker_v1.py")
SCRIPT_NAME = "scripts/27_run_ratt_gbdt_stacker_capacity_sweep_v1.py"

SWEEP_PROFILES = (
    {
        "name": "01_medium_budget",
        "description": "Moderate stacker increase over the current canonical run.",
        "stacker_num_estimators": 10,
        "stacker_train_subsample_size": 100_000,
        "stacker_bin_sample_rows": 50_000,
    },
    {
        "name": "02_large_budget",
        "description": "Larger stacker budget with stronger train and bin sampling.",
        "stacker_num_estimators": 20,
        "stacker_train_subsample_size": 250_000,
        "stacker_bin_sample_rows": 100_000,
    },
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a bounded official-full RATT-GBDT stacker-capacity sweep."
    )
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--retrieval-index-dir", type=Path, default=DEFAULT_RETRIEVAL_INDEX_DIR)
    parser.add_argument("--engineered-input", type=Path, default=DEFAULT_ENGINEERED_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--python-executable",
        type=Path,
        default=Path(".venv/bin/python") if Path(".venv/bin/python").exists() else Path(sys.executable),
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--random-seed", type=int, default=2026)
    parser.add_argument("--ratt-epochs", type=int, default=13)
    parser.add_argument("--ratt-patience", type=int, default=4)
    parser.add_argument("--local-warmup-epochs", type=int, default=11)
    parser.add_argument("--retrieval-ramp-epochs", type=int, default=2)
    parser.add_argument("--num-oof-blocks", type=int, default=4)
    parser.add_argument("--warmup-blocks", type=int, default=1)
    parser.add_argument("--same-pair-k", type=int, default=16)
    parser.add_argument("--same-source-k", type=int, default=6)
    parser.add_argument("--analog-k", type=int, default=0)
    parser.add_argument(
        "--include-no-retrieval-controls",
        action="store_true",
        help="Run a matched no-retrieval control for each sweep profile.",
    )
    parser.add_argument(
        "--reference-model-dir",
        type=Path,
        default=DEFAULT_REFERENCE_MODEL_DIR,
        help="Current canonical official-full hybrid used as the reference line.",
    )
    parser.add_argument(
        "--official-baseline-metrics",
        type=Path,
        default=DEFAULT_OFFICIAL_BASELINE_METRICS,
    )
    parser.add_argument(
        "--profile-filter",
        action="append",
        default=[],
        help="Optional profile-name substring filter. Repeat to run only selected profiles.",
    )
    parser.add_argument(
        "--rerun-existing",
        action="store_true",
        help="Rerun profile members even if their metrics already exist.",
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
            f"Sweep member failed with exit code {completed.returncode}. See {log_path} for details."
        )


def profile_definitions(args: argparse.Namespace) -> list[dict[str, object]]:
    selected = list(SWEEP_PROFILES)
    if args.profile_filter:
        selected = [
            profile
            for profile in selected
            if any(filter_value in str(profile["name"]) for filter_value in args.profile_filter)
        ]
    if not selected:
        raise ValueError("No sweep profiles matched the provided --profile-filter values.")
    return selected


def summarize_metrics(run_name: str, output_dir: Path, metrics_path: Path) -> dict[str, object]:
    metrics = load_json(metrics_path)
    return {
        "run_name": run_name,
        "output_dir": str(output_dir),
        "validation_average_precision": metric_value(metrics, "validation", ("average_precision",)),
        "test_average_precision": metric_value(metrics, "test", ("average_precision",)),
        "validation_top_0_1pct_precision": metric_value(metrics, "validation", ("top_slices", "top_0.1pct", "precision")),
        "test_top_0_1pct_precision": metric_value(metrics, "test", ("top_slices", "top_0.1pct", "precision")),
    }


def write_summary_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(
            [
                "run_name",
                "profile_name",
                "retrieval_mode",
                "stacker_num_estimators",
                "stacker_train_subsample_size",
                "stacker_bin_sample_rows",
                "validation_average_precision",
                "test_average_precision",
                "validation_top_0_1pct_precision",
                "test_top_0_1pct_precision",
                "delta_vs_reference_test_ap",
                "delta_vs_reference_test_top_0_1pct_precision",
                "delta_vs_official_baseline_test_ap",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["run_name"],
                    row["profile_name"],
                    row["retrieval_mode"],
                    row["stacker_num_estimators"],
                    row["stacker_train_subsample_size"],
                    row["stacker_bin_sample_rows"],
                    row["validation_average_precision"],
                    row["test_average_precision"],
                    row["validation_top_0_1pct_precision"],
                    row["test_top_0_1pct_precision"],
                    row["delta_vs_reference_test_ap"],
                    row["delta_vs_reference_test_top_0_1pct_precision"],
                    row["delta_vs_official_baseline_test_ap"],
                ]
            )


def write_report(
    output_path: Path,
    reference_name: str,
    reference_test_ap: float | None,
    official_baseline_test_ap: float | None,
    suite_rows: list[dict[str, object]],
) -> None:
    lines = [
        "# RATT-GBDT Stacker Capacity Sweep (`official_full`)",
        "",
        f"- script: `{SCRIPT_NAME}`",
        f"- reference run: `{reference_name}`",
        f"- reference test AP: `{reference_test_ap}`",
        (
            f"- official baseline test AP: `{official_baseline_test_ap}`"
            if official_baseline_test_ap is not None
            else "- official baseline test AP: unavailable"
        ),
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
            f"test top `0.1%` precision `{row['test_top_0_1pct_precision']}`, "
            f"delta vs reference AP `{row['delta_vs_reference_test_ap']}`"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    require_file(args.python_executable)
    require_file(STACKER_SCRIPT)
    require_file(args.reference_model_dir / "stacker_metrics.json")

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    reference_metrics = load_json(args.reference_model_dir / "stacker_metrics.json")
    reference_test_ap = metric_value(reference_metrics, "test", ("average_precision",))
    reference_test_top_01 = metric_value(reference_metrics, "test", ("top_slices", "top_0.1pct", "precision"))
    official_baseline_test_ap = None
    if args.official_baseline_metrics.is_file():
        official_baseline_metrics = load_json(args.official_baseline_metrics)
        official_baseline_test_ap = metric_value(official_baseline_metrics, "test", ("average_precision",))

    base_command = [
        str(args.python_executable),
        str(STACKER_SCRIPT),
        "--benchmark-dir",
        str(args.benchmark_dir),
        "--retrieval-index-dir",
        str(args.retrieval_index_dir),
        "--engineered-input",
        str(args.engineered_input),
        "--benchmark-scope",
        "official_full",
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
        "--same-pair-k",
        str(args.same_pair_k),
        "--same-source-k",
        str(args.same_source_k),
        "--analog-k",
        str(args.analog_k),
    ]

    suite_manifest = {
        "script": SCRIPT_NAME,
        "benchmark_scope": "official_full",
        "reference_model_dir": str(args.reference_model_dir),
        "reference_test_average_precision": reference_test_ap,
        "official_baseline_test_average_precision": official_baseline_test_ap,
        "profiles": [],
    }

    suite_rows: list[dict[str, object]] = []

    for profile in profile_definitions(args):
        profile_name = str(profile["name"])
        profile_params = {
            "stacker_num_estimators": int(profile["stacker_num_estimators"]),
            "stacker_train_subsample_size": int(profile["stacker_train_subsample_size"]),
            "stacker_bin_sample_rows": int(profile["stacker_bin_sample_rows"]),
        }
        modes = [("canonical", False)]
        if args.include_no_retrieval_controls:
            modes.append(("no_retrieval", True))

        for retrieval_mode, disable_retrieval in modes:
            run_name = f"{profile_name}_{retrieval_mode}"
            run_output_dir = output_dir / run_name
            metrics_path = run_output_dir / "stacker_metrics.json"
            log_path = logs_dir / f"{run_name}.log"
            command = base_command + [
                "--stacker-num-estimators",
                str(profile_params["stacker_num_estimators"]),
                "--stacker-train-subsample-size",
                str(profile_params["stacker_train_subsample_size"]),
                "--stacker-bin-sample-rows",
                str(profile_params["stacker_bin_sample_rows"]),
                "--output-dir",
                str(run_output_dir),
            ]
            if disable_retrieval:
                command.extend(["--same-pair-k", "0", "--same-source-k", "0", "--analog-k", "0"])

            suite_manifest["profiles"].append(
                {
                    "run_name": run_name,
                    "profile_name": profile_name,
                    "retrieval_mode": retrieval_mode,
                    "description": str(profile["description"]),
                    "output_dir": str(run_output_dir),
                    "command": command,
                }
            )

            if args.rerun_existing or not metrics_path.is_file():
                run_command(command, log_path)

            summary = summarize_metrics(run_name, run_output_dir, metrics_path)
            summary["profile_name"] = profile_name
            summary["retrieval_mode"] = retrieval_mode
            summary["stacker_num_estimators"] = profile_params["stacker_num_estimators"]
            summary["stacker_train_subsample_size"] = profile_params["stacker_train_subsample_size"]
            summary["stacker_bin_sample_rows"] = profile_params["stacker_bin_sample_rows"]
            summary["delta_vs_reference_test_ap"] = (
                None
                if reference_test_ap is None or summary["test_average_precision"] is None
                else float(summary["test_average_precision"]) - float(reference_test_ap)
            )
            summary["delta_vs_reference_test_top_0_1pct_precision"] = (
                None
                if reference_test_top_01 is None or summary["test_top_0_1pct_precision"] is None
                else float(summary["test_top_0_1pct_precision"]) - float(reference_test_top_01)
            )
            summary["delta_vs_official_baseline_test_ap"] = (
                None
                if official_baseline_test_ap is None or summary["test_average_precision"] is None
                else float(summary["test_average_precision"]) - float(official_baseline_test_ap)
            )
            suite_rows.append(summary)

    ranked_rows = sorted(
        suite_rows,
        key=lambda row: (-1.0 if row["test_average_precision"] is None else -float(row["test_average_precision"]), row["run_name"]),
    )
    best_run = ranked_rows[0]["run_name"] if ranked_rows else None
    best_canonical = next((row["run_name"] for row in ranked_rows if row["retrieval_mode"] == "canonical"), None)

    suite_summary = {
        "benchmark_scope": "official_full",
        "reference_model_dir": str(args.reference_model_dir),
        "reference_test_average_precision": reference_test_ap,
        "official_baseline_test_average_precision": official_baseline_test_ap,
        "best_run": best_run,
        "best_canonical_run": best_canonical,
        "runs": suite_rows,
    }

    (output_dir / "suite_manifest.json").write_text(json.dumps(suite_manifest, indent=2) + "\n", encoding="utf-8")
    (output_dir / "suite_summary.json").write_text(json.dumps(suite_summary, indent=2) + "\n", encoding="utf-8")
    write_summary_csv(suite_rows, output_dir / "suite_summary.csv")
    write_report(
        output_path=output_dir / "suite_report.md",
        reference_name=str(args.reference_model_dir),
        reference_test_ap=reference_test_ap,
        official_baseline_test_ap=official_baseline_test_ap,
        suite_rows=suite_rows,
    )

    print("RATT-GBDT stacker-capacity sweep completed.")
    print(f"Output dir: {output_dir}")
    print(f"Best run: {best_run}")
    print(f"Best canonical run: {best_canonical}")


if __name__ == "__main__":
    main()
