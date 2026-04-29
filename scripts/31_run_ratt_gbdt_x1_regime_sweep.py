from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path


DEFAULT_PROBE_SCRIPT = Path("scripts/30_probe_ratt_gbdt_context_combiner_x1.py")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/ratt_gbdt_exp_x1_context_combiner_regime_sweep_iter1")
DEFAULT_VARIANTS = ("core_context", "core_no_cold_start")
SCRIPT_NAME = "scripts/31_run_ratt_gbdt_x1_regime_sweep.py"

DEFAULT_REGIMES = (
    {"name": "lr0p03_l20p01_e80_p20", "learning_rate": 0.03, "l2": 0.01, "epochs": 80, "patience": 20},
    {"name": "lr0p01_l20p01_e80_p20", "learning_rate": 0.01, "l2": 0.01, "epochs": 80, "patience": 20},
    {"name": "lr0p05_l20p01_e80_p20", "learning_rate": 0.05, "l2": 0.01, "epochs": 80, "patience": 20},
    {"name": "lr0p03_l20p001_e80_p20", "learning_rate": 0.03, "l2": 0.001, "epochs": 80, "patience": 20},
    {"name": "lr0p03_l20p05_e80_p20", "learning_rate": 0.03, "l2": 0.05, "epochs": 80, "patience": 20},
    {"name": "lr0p03_l20p01_e60_p15", "learning_rate": 0.03, "l2": 0.01, "epochs": 60, "patience": 15},
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a bounded regime-stability sweep for the X1 context combiner over a "
            "small set of training regimes."
        )
    )
    parser.add_argument("--probe-script", type=Path, default=DEFAULT_PROBE_SCRIPT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--python-executable", type=str, default=sys.executable)
    parser.add_argument("--context-cache-path", type=Path, default=None)
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        help="Exploratory X1 variant to include. Defaults to core_context and core_no_cold_start.",
    )
    parser.add_argument(
        "--skip-calibration",
        action="store_true",
        help="Skip the validation-best-threshold-to-0.5 refresh when launching the child probes.",
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file is missing: {path}")


def load_probe_summary(path: Path) -> list[dict[str, object]]:
    require_file(path)
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            rows.append(
                {
                    "variant_name": row["variant_name"],
                    "variant_kind": row["variant_kind"],
                    "validation_average_precision": float(row["validation_average_precision"]),
                    "test_average_precision": float(row["test_average_precision"]),
                    "validation_top_0.1pct_precision": float(row["validation_top_0.1pct_precision"]),
                    "test_top_0.1pct_precision": float(row["test_top_0.1pct_precision"]),
                    "validation_f1_at_0.5": float(row["validation_f1_at_0.5"]),
                    "test_f1_at_0.5": float(row["test_f1_at_0.5"]),
                }
            )
    return rows


def safe_std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return float(statistics.pstdev(values))


def summarize_variant(rows: list[dict[str, object]]) -> dict[str, object]:
    ap_values = [float(row["test_average_precision"]) for row in rows]
    top_values = [float(row["test_top_0.1pct_precision"]) for row in rows]
    f1_values = [float(row["test_f1_at_0.5"]) for row in rows]
    return {
        "regime_count": len(rows),
        "test_average_precision_mean": float(sum(ap_values) / len(ap_values)),
        "test_average_precision_std": safe_std(ap_values),
        "test_average_precision_min": min(ap_values),
        "test_average_precision_max": max(ap_values),
        "test_top_0.1pct_precision_mean": float(sum(top_values) / len(top_values)),
        "test_top_0.1pct_precision_std": safe_std(top_values),
        "test_top_0.1pct_precision_min": min(top_values),
        "test_top_0.1pct_precision_max": max(top_values),
        "test_f1_at_0.5_mean": float(sum(f1_values) / len(f1_values)),
        "test_f1_at_0.5_std": safe_std(f1_values),
        "test_f1_at_0.5_min": min(f1_values),
        "test_f1_at_0.5_max": max(f1_values),
    }


def format_float(value: float) -> str:
    if math.isnan(value):
        return "nan"
    return f"{value:.6f}"


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_report(summary: dict[str, object], output_path: Path) -> None:
    pairwise = summary["pairwise_ap_delta_core_no_cold_start_minus_core_context"]
    leader_counts = summary["leader_counts_by_test_ap"]
    lines = [
        "# X1 Regime Stability Sweep",
        "",
        f"- script: `{SCRIPT_NAME}`",
        f"- child probe: `{summary['probe_script']}`",
        f"- calibrated child probes: `{summary['calibrated_child_probes']}`",
        "",
        "## AP Leaders By Regime",
        "",
    ]
    for variant_name, count in sorted(leader_counts.items()):
        lines.append(f"- `{variant_name}`: `{count}`")
    lines.extend(
        [
            "",
            "## Pairwise Delta",
            "",
            "- definition:",
            "  `core_no_cold_start` test AP minus `core_context` test AP",
            f"- mean delta: `{format_float(pairwise['mean'])}`",
            f"- min delta: `{format_float(pairwise['min'])}`",
            f"- max delta: `{format_float(pairwise['max'])}`",
            "",
            "## Variant Means",
            "",
        ]
    )
    for variant_name, variant_summary in summary["variant_summaries"].items():
        lines.append(
            f"- `{variant_name}`: AP mean `{format_float(variant_summary['test_average_precision_mean'])}`, "
            f"top `0.1%` mean `{format_float(variant_summary['test_top_0.1pct_precision_mean'])}`, "
            f"`F1@0.5` mean `{format_float(variant_summary['test_f1_at_0.5_mean'])}`"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    require_file(args.probe_script)

    variants = tuple(args.variant) if args.variant else DEFAULT_VARIANTS
    regime_rows: list[dict[str, object]] = []

    for regime in DEFAULT_REGIMES:
        regime_output_dir = output_dir / regime["name"]
        cmd = [
            args.python_executable,
            str(args.probe_script),
            "--output-dir",
            str(regime_output_dir),
            "--learning-rate",
            str(regime["learning_rate"]),
            "--l2",
            str(regime["l2"]),
            "--epochs",
            str(regime["epochs"]),
            "--patience",
            str(regime["patience"]),
        ]
        if args.context_cache_path is not None:
            cmd.extend(["--context-cache-path", str(args.context_cache_path)])
        if not args.skip_calibration:
            cmd.append("--calibrate-validation-best-f1-to-half")
        for variant_name in variants:
            cmd.extend(["--variant", variant_name])

        print(f"Running regime {regime['name']} ...")
        subprocess.run(cmd, check=True)

        probe_rows = load_probe_summary(regime_output_dir / "probe_summary.csv")
        for row in probe_rows:
            if row["variant_kind"] != "exploratory":
                continue
            if row["variant_name"] not in variants:
                continue
            regime_rows.append(
                {
                    "regime_name": regime["name"],
                    "learning_rate": regime["learning_rate"],
                    "l2": regime["l2"],
                    "epochs": regime["epochs"],
                    "patience": regime["patience"],
                    **row,
                }
            )

    fieldnames = [
        "regime_name",
        "learning_rate",
        "l2",
        "epochs",
        "patience",
        "variant_name",
        "variant_kind",
        "validation_average_precision",
        "test_average_precision",
        "validation_top_0.1pct_precision",
        "test_top_0.1pct_precision",
        "validation_f1_at_0.5",
        "test_f1_at_0.5",
    ]
    write_csv(output_dir / "regime_results.csv", fieldnames, regime_rows)

    rows_by_variant: dict[str, list[dict[str, object]]] = {}
    rows_by_regime: dict[str, list[dict[str, object]]] = {}
    for row in regime_rows:
        rows_by_variant.setdefault(str(row["variant_name"]), []).append(row)
        rows_by_regime.setdefault(str(row["regime_name"]), []).append(row)

    leader_counts: dict[str, int] = {variant_name: 0 for variant_name in variants}
    for regime_name, rows in rows_by_regime.items():
        leader = max(rows, key=lambda row: (float(row["test_average_precision"]), float(row["test_top_0.1pct_precision"])))
        leader_counts[str(leader["variant_name"])] += 1
        print(
            f"Regime {regime_name} leader: {leader['variant_name']} "
            f"(AP={leader['test_average_precision']}, top0.1={leader['test_top_0.1pct_precision']})"
        )

    variant_summaries = {
        variant_name: summarize_variant(rows_by_variant[variant_name])
        for variant_name in variants
    }

    core_context_by_regime = {
        row["regime_name"]: float(row["test_average_precision"])
        for row in rows_by_variant.get("core_context", [])
    }
    core_no_cold_start_by_regime = {
        row["regime_name"]: float(row["test_average_precision"])
        for row in rows_by_variant.get("core_no_cold_start", [])
    }
    pairwise_deltas = [
        core_no_cold_start_by_regime[regime_name] - core_context_by_regime[regime_name]
        for regime_name in sorted(set(core_context_by_regime) & set(core_no_cold_start_by_regime))
    ]
    pairwise_summary = {
        "count": len(pairwise_deltas),
        "mean": float(sum(pairwise_deltas) / len(pairwise_deltas)) if pairwise_deltas else 0.0,
        "min": min(pairwise_deltas) if pairwise_deltas else 0.0,
        "max": max(pairwise_deltas) if pairwise_deltas else 0.0,
    }

    summary = {
        "script": SCRIPT_NAME,
        "probe_script": str(args.probe_script),
        "variants": list(variants),
        "calibrated_child_probes": not args.skip_calibration,
        "regimes": list(DEFAULT_REGIMES),
        "leader_counts_by_test_ap": leader_counts,
        "variant_summaries": variant_summaries,
        "pairwise_ap_delta_core_no_cold_start_minus_core_context": pairwise_summary,
    }
    (output_dir / "regime_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_report(summary, output_dir / "regime_report.md")

    print("X1 regime stability sweep completed.")
    for variant_name, variant_summary in variant_summaries.items():
        print(
            f"{variant_name}: AP mean={variant_summary['test_average_precision_mean']}, "
            f"top0.1 mean={variant_summary['test_top_0.1pct_precision_mean']}, "
            f"F1@0.5 mean={variant_summary['test_f1_at_0.5_mean']}"
        )
    print(
        "Pairwise AP delta core_no_cold_start - core_context: "
        f"mean={pairwise_summary['mean']}, min={pairwise_summary['min']}, max={pairwise_summary['max']}"
    )


if __name__ == "__main__":
    main()
