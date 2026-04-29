from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path


SCRIPT_PATH = Path("scripts/51_probe_ratt_gbdt_constrained_router_x12.py")
DEFAULT_OUTPUT_ROOT = Path("data/7_modeling/ratt_gbdt_exp_x12_regime_sweep_iter1")
VARIANT_NAME = "full_disagreement"
REGIMES = (
    ("pbiasm5_nbiasm15", -5.0, -1.5),
    ("pbiasm6_nbiasm15", -6.0, -1.5),
    ("pbiasm5_nbiasm10", -5.0, -1.0),
    ("pbiasm6_nbiasm10", -6.0, -1.0),
    ("pbiasm6_nbias05", -6.0, -0.5),
    ("pbiasm7_nbias10", -7.0, -1.0),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a bounded X12 gate-regime sweep over stronger positive-suppression "
            "and negative-admission bias settings for the current best X12 architecture."
        )
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--python-bin", default="./.venv/bin/python")
    parser.add_argument("--variant", default=VARIANT_NAME)
    parser.add_argument("--calibrate-validation-best-f1-to-half", action="store_true")
    return parser.parse_args()


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    regime_rows: list[dict[str, object]] = []
    for regime_name, positive_bias, negative_bias in REGIMES:
        run_output_dir = output_root / regime_name
        command = [
            args.python_bin,
            str(SCRIPT_PATH),
            "--variant",
            args.variant,
            "--positive-gate-init-bias",
            str(positive_bias),
            "--negative-gate-init-bias",
            str(negative_bias),
            "--output-dir",
            str(run_output_dir),
        ]
        if args.calibrate_validation_best_f1_to_half:
            command.append("--calibrate-validation-best-f1-to-half")

        subprocess.run(command, check=True)

        run_summary_path = run_output_dir / f"core_history_set_gate_x12_{args.variant}" / "run_summary.json"
        run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
        regime_rows.append(
            {
                "regime_name": regime_name,
                "positive_gate_init_bias": positive_bias,
                "negative_gate_init_bias": negative_bias,
                "test_average_precision": float(run_summary["test_average_precision"]),
                "test_top_0.1pct_precision": float(run_summary["test_top_0.1pct_precision"]),
                "test_f1_at_0.5": float(run_summary["test_f1_at_0.5"]),
                "test_positive_gate_mean": float(run_summary["test_positive_gate_mean"]),
                "test_negative_gate_mean": float(run_summary["test_negative_gate_mean"]),
                "validation_average_precision": float(run_summary["validation_average_precision"]),
                "validation_f1_at_0.5": float(run_summary["validation_f1_at_0.5"]),
                "output_dir": str(run_output_dir),
            }
        )

    write_csv(
        output_root / "regime_summary.csv",
        [
            "regime_name",
            "positive_gate_init_bias",
            "negative_gate_init_bias",
            "test_average_precision",
            "test_top_0.1pct_precision",
            "test_f1_at_0.5",
            "test_positive_gate_mean",
            "test_negative_gate_mean",
            "validation_average_precision",
            "validation_f1_at_0.5",
            "output_dir",
        ],
        [
            [
                row["regime_name"],
                row["positive_gate_init_bias"],
                row["negative_gate_init_bias"],
                row["test_average_precision"],
                row["test_top_0.1pct_precision"],
                row["test_f1_at_0.5"],
                row["test_positive_gate_mean"],
                row["test_negative_gate_mean"],
                row["validation_average_precision"],
                row["validation_f1_at_0.5"],
                row["output_dir"],
            ]
            for row in regime_rows
        ],
    )

    best_ap = max(regime_rows, key=lambda row: float(row["test_average_precision"]))
    best_f1 = max(regime_rows, key=lambda row: float(row["test_f1_at_0.5"]))
    report_lines = [
        "# X12 Regime Sweep",
        "",
        f"- variant: `{args.variant}`",
        f"- best test AP regime: `{best_ap['regime_name']}` -> `{best_ap['test_average_precision']}`",
        f"- best test `F1@0.5` regime: `{best_f1['regime_name']}` -> `{best_f1['test_f1_at_0.5']}`",
        "",
        "See `regime_summary.csv` and regime subdirectories for exact outputs.",
    ]
    (output_root / "regime_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("X12 regime sweep completed.")
    for row in sorted(regime_rows, key=lambda item: float(item["test_average_precision"]), reverse=True):
        print(
            f"{row['regime_name']}: test AP={row['test_average_precision']}, "
            f"test top0.1={row['test_top_0.1pct_precision']}, "
            f"test F1@0.5={row['test_f1_at_0.5']}"
        )


if __name__ == "__main__":
    main()
