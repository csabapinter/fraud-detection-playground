from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType


DEFAULT_BASE_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10")
DEFAULT_OFFICIAL_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated")
DEFAULT_X1_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_exp_x1_context_combiner_probe_iter2_core_ablations/core_no_cold_start")
DEFAULT_X3_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_exp_x3_history_encoder_probe_iter3_core_attention_same_pair_only/core_history_attention")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/ratt_gbdt_exp_x1_x3_bridge_probe_iter1")
RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
X1_SCRIPT_PATH = Path("scripts/30_probe_ratt_gbdt_context_combiner_x1.py")
SCRIPT_NAME = "scripts/34_probe_ratt_gbdt_x1_x3_bridge_v1.py"

VARIANT_ORDER = (
    "scores_only",
    "scores_with_base",
    "pair_router",
    "slice_router",
    "slice_router_with_gap",
)


@dataclass(frozen=True)
class BridgeRow:
    tx_id: str
    timestamp: str
    date: str
    label: int
    stacker_score: float
    ratt_score: float
    x1_score: float
    x1_probability: float
    x3_score: float
    x3_probability: float
    feature_values: dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Probe a narrow cross-track X1+X3 bridge combiner over the current X1 leader "
            "and the current X3 same-pair-only leader."
        )
    )
    parser.add_argument("--base-model-dir", type=Path, default=DEFAULT_BASE_MODEL_DIR)
    parser.add_argument("--official-model-dir", type=Path, default=DEFAULT_OFFICIAL_MODEL_DIR)
    parser.add_argument("--x1-model-dir", type=Path, default=DEFAULT_X1_MODEL_DIR)
    parser.add_argument("--x3-model-dir", type=Path, default=DEFAULT_X3_MODEL_DIR)
    parser.add_argument("--context-cache-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--variant",
        action="append",
        choices=VARIANT_ORDER,
        default=[],
        help="Bridge variant to run. Defaults to all declared variants.",
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--l2", type=float, default=0.01)
    parser.add_argument("--random-seed", type=int, default=2026)
    parser.add_argument("--device", choices=("cpu", "auto"), default="cpu")
    parser.add_argument(
        "--calibrate-validation-best-f1-to-half",
        action="store_true",
        help=(
            "Apply the standard intercept-only threshold refresh so the validation-best "
            "F1 threshold becomes probability 0.5."
        ),
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file is missing: {path}")


def load_module(path: Path, module_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_csv_by_tx_id(path: Path) -> dict[str, dict[str, str]]:
    require_file(path)
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        return {str(row["tx_id"]): row for row in reader}


def load_model_split_predictions(model_dir: Path, split_name: str) -> dict[str, dict[str, str]]:
    return load_csv_by_tx_id(model_dir / f"final_{split_name}_predictions.csv")


def attach_bridge_scores(
    context_rows: list[object],
    *,
    x1_predictions: dict[str, dict[str, str]],
    x3_predictions: dict[str, dict[str, str]],
) -> list[BridgeRow]:
    rows: list[BridgeRow] = []
    for row in context_rows:
        x1_row = x1_predictions.get(row.tx_id)
        x3_row = x3_predictions.get(row.tx_id)
        if x1_row is None or x3_row is None:
            raise ValueError(f"Missing joined X1/X3 prediction rows for tx_id={row.tx_id}")
        if int(x1_row["label"]) != int(row.label) or int(x3_row["label"]) != int(row.label):
            raise ValueError(f"Label mismatch while joining X1/X3 predictions for tx_id={row.tx_id}")
        rows.append(
            BridgeRow(
                tx_id=row.tx_id,
                timestamp=row.timestamp,
                date=row.date,
                label=int(row.label),
                stacker_score=float(row.stacker_score),
                ratt_score=float(row.ratt_score),
                x1_score=float(x1_row["score"]),
                x1_probability=float(x1_row["probability"]),
                x3_score=float(x3_row["score"]),
                x3_probability=float(x3_row["probability"]),
                feature_values=dict(row.feature_values),
            )
        )
    return rows


def variant_feature_names(variant_name: str) -> list[str]:
    base = ["x1_logit", "x3_logit"]
    pair_router = [
        "has_prior_pair",
        "pair_log_prior_tx_count",
        "pair_log_active_day_count",
        "x1_logit_x_has_prior_pair",
        "x3_logit_x_has_prior_pair",
        "x1_logit_x_pair_log_prior_tx_count",
        "x3_logit_x_pair_log_prior_tx_count",
        "x1_logit_x_pair_log_active_day_count",
        "x3_logit_x_pair_log_active_day_count",
    ]
    if variant_name == "scores_only":
        return base
    if variant_name == "scores_with_base":
        return base + ["stacker_logit", "ratt_logit"]
    if variant_name == "pair_router":
        return base + pair_router
    if variant_name == "slice_router":
        return base + pair_router + [
            "cold_start_flag",
            "x1_logit_x_cold_start_flag",
            "x3_logit_x_cold_start_flag",
        ]
    if variant_name == "slice_router_with_gap":
        return base + pair_router + [
            "cold_start_flag",
            "x1_logit_x_cold_start_flag",
            "x3_logit_x_cold_start_flag",
            "x3_minus_x1_logit",
            "abs_x3_minus_x1_logit",
        ]
    raise ValueError(f"Unexpected variant: {variant_name}")


def feature_value(row: BridgeRow, feature_name: str) -> float:
    if feature_name == "x1_logit":
        return float(row.x1_score)
    if feature_name == "x3_logit":
        return float(row.x3_score)
    if feature_name == "stacker_logit":
        return float(row.stacker_score)
    if feature_name == "ratt_logit":
        return float(row.ratt_score)
    if feature_name == "x3_minus_x1_logit":
        return float(row.x3_score - row.x1_score)
    if feature_name == "abs_x3_minus_x1_logit":
        return abs(float(row.x3_score - row.x1_score))
    if feature_name.startswith("x1_logit_x_"):
        context_name = feature_name[len("x1_logit_x_") :]
        return float(row.x1_score) * float(row.feature_values[context_name])
    if feature_name.startswith("x3_logit_x_"):
        context_name = feature_name[len("x3_logit_x_") :]
        return float(row.x3_score) * float(row.feature_values[context_name])
    return float(row.feature_values[feature_name])


def build_design_matrix(rows: list[BridgeRow], feature_names: list[str]) -> tuple[list[list[float]], list[int]]:
    matrix: list[list[float]] = []
    labels: list[int] = []
    for row in rows:
        matrix.append([feature_value(row, feature_name) for feature_name in feature_names])
        labels.append(int(row.label))
    return matrix, labels


def predictions_from_scores(rows: list[BridgeRow], scores: list[float], ratt_module: ModuleType, x1_module: ModuleType) -> list[object]:
    predictions: list[object] = []
    for row, score in zip(rows, scores):
        predictions.append(
            ratt_module.MetricPrediction(
                tx_id=row.tx_id,
                timestamp=row.timestamp,
                date=row.date,
                label=row.label,
                score=float(score),
                probability=float(x1_module.sigmoid(score)),
            )
        )
    return predictions


def write_report(*, summary_rows: list[dict[str, object]], selected_variants: list[str], output_path: Path) -> None:
    exploratory_rows = [row for row in summary_rows if row["variant_kind"] == "exploratory"]
    best_ap = max(exploratory_rows, key=lambda row: float(row["test_average_precision"])) if exploratory_rows else None
    best_top = max(exploratory_rows, key=lambda row: float(row["test_top_0.1pct_precision"])) if exploratory_rows else None
    lines = [
        "# X1+X3 Bridge Probe",
        "",
        "This probe trains a narrow validation-fit logistic bridge over the current X1 and X3 leaders,",
        "with a small amount of slice-routing context from the shared X1 context cache.",
        "",
        "Exploratory-only status:",
        "",
        "- these results are for cross-track learning only",
        "- same-window wins here do not change the official canonical line",
        "",
        "Variants run:",
        "",
    ]
    for variant_name in selected_variants:
        lines.append(f"- `{variant_name}`")
    lines.extend(
        [
            "",
            "Reference rows included:",
            "",
            "- `x1_core_no_cold_start`",
            "- `x3_core_history_attention_same_pair_only`",
            "- `official_canonical_w090`",
            "- `parent_stacker_only`",
            "",
        ]
    )
    if best_ap is not None:
        lines.append(f"- best exploratory test AP: `{best_ap['variant_name']}` -> `{best_ap['test_average_precision']}`")
    if best_top is not None:
        lines.append(
            f"- best exploratory test top `0.1%` precision: `{best_top['variant_name']}` -> `{best_top['test_top_0.1pct_precision']}`"
        )
    lines.extend(
        [
            "",
            "See `probe_summary.csv` and the per-variant subdirectories for exact metrics and predictions.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    selected_variants = args.variant or list(VARIANT_ORDER)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    require_file(RATT_SCRIPT_PATH)
    require_file(X1_SCRIPT_PATH)
    require_file(args.base_model_dir / "model.json")
    require_file(args.base_model_dir / "validation_ratt_predictions.csv")
    require_file(args.base_model_dir / "test_ratt_predictions.csv")
    require_file(args.official_model_dir / "final_validation_predictions.csv")
    require_file(args.official_model_dir / "final_test_predictions.csv")
    require_file(args.x1_model_dir / "final_validation_predictions.csv")
    require_file(args.x1_model_dir / "final_test_predictions.csv")
    require_file(args.x3_model_dir / "final_validation_predictions.csv")
    require_file(args.x3_model_dir / "final_test_predictions.csv")

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_x1_x3_bridge")
    x1_module = load_module(X1_SCRIPT_PATH, "x1_context_combiner_x1_x3_bridge")
    context_cache_path = args.context_cache_path or x1_module.default_context_cache_path(args.base_model_dir)
    require_file(context_cache_path)

    print(f"Loading cached X1 context rows from {context_cache_path}...")
    rows_by_split = x1_module.load_context_cache(context_cache_path)

    print("Joining X1 and X3 leader predictions onto the shared context rows...")
    validation_rows = attach_bridge_scores(
        rows_by_split["validation"],
        x1_predictions=load_model_split_predictions(args.x1_model_dir, "validation"),
        x3_predictions=load_model_split_predictions(args.x3_model_dir, "validation"),
    )
    test_rows = attach_bridge_scores(
        rows_by_split["test"],
        x1_predictions=load_model_split_predictions(args.x1_model_dir, "test"),
        x3_predictions=load_model_split_predictions(args.x3_model_dir, "test"),
    )

    summary_rows: list[dict[str, object]] = []
    variant_summaries: dict[str, object] = {}

    reference_dirs = {
        "x1_core_no_cold_start": args.x1_model_dir,
        "x3_core_history_attention_same_pair_only": args.x3_model_dir,
        "official_canonical_w090": args.official_model_dir,
        "parent_stacker_only": args.base_model_dir,
    }
    for reference_name, model_dir in reference_dirs.items():
        split_predictions = {
            "validation": x1_module.load_metric_predictions(model_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(model_dir, "test", ratt_module),
        }
        metrics = ratt_module.compute_metrics(
            split_predictions=split_predictions,
            output_dir=output_dir,
            save_predictions=False,
            include_train=False,
        )
        summary_rows.append(
            x1_module.metric_row(
                variant_name=reference_name,
                variant_kind="reference",
                metrics=metrics,
            )
        )

    for variant_name in selected_variants:
        print(f"Training X1+X3 bridge variant: {variant_name}")
        feature_names = variant_feature_names(variant_name)
        train_matrix_raw, train_labels = build_design_matrix(validation_rows, feature_names)
        test_matrix_raw, test_labels = build_design_matrix(test_rows, feature_names)
        means, stds = x1_module.fit_standardization(train_matrix_raw)
        train_matrix = x1_module.apply_standardization(train_matrix_raw, means, stds)
        test_matrix = x1_module.apply_standardization(test_matrix_raw, means, stds)

        fit_summary = x1_module.fit_logistic_combiner(
            feature_matrix=train_matrix,
            labels=train_labels,
            args=args,
            ratt_module=ratt_module,
        )
        validation_scores = x1_module.scores_from_matrix(train_matrix, fit_summary["weights"], fit_summary["bias"])
        test_scores = x1_module.scores_from_matrix(test_matrix, fit_summary["weights"], fit_summary["bias"])

        split_predictions = {
            "validation": predictions_from_scores(validation_rows, validation_scores, ratt_module, x1_module),
            "test": predictions_from_scores(test_rows, test_scores, ratt_module, x1_module),
        }

        calibration: dict[str, object] = {"enabled": False}
        if args.calibrate_validation_best_f1_to_half:
            initial_metrics = ratt_module.compute_metrics(
                split_predictions=split_predictions,
                output_dir=output_dir,
                save_predictions=False,
                include_train=False,
            )
            threshold = float(initial_metrics["threshold_selection"]["validation_best_f1"]["threshold"])
            split_predictions = x1_module.calibrate_predictions_to_half(
                split_predictions=split_predictions,
                validation_threshold=threshold,
                ratt_module=ratt_module,
            )
            calibration = {
                "enabled": True,
                "method": "intercept_shift_validation_best_f1_threshold_to_probability_0.5",
                "source_validation_threshold": threshold,
            }

        variant_dir = output_dir / variant_name
        variant_dir.mkdir(parents=True, exist_ok=True)
        metrics = ratt_module.compute_metrics(
            split_predictions=split_predictions,
            output_dir=variant_dir,
            save_predictions=False,
            include_train=False,
        )
        x1_module.write_prediction_csv(split_predictions["validation"], variant_dir / "final_validation_predictions.csv")
        x1_module.write_prediction_csv(split_predictions["test"], variant_dir / "final_test_predictions.csv")
        shutil.copy2(args.base_model_dir / "validation_ratt_predictions.csv", variant_dir / "validation_ratt_predictions.csv")
        shutil.copy2(args.base_model_dir / "test_ratt_predictions.csv", variant_dir / "test_ratt_predictions.csv")

        model_payload = {
            "model_type": "ratt_gbdt_x1_x3_bridge_logistic_combiner_v1",
            "script": SCRIPT_NAME,
            "base_model_dir": str(args.base_model_dir),
            "official_model_dir": str(args.official_model_dir),
            "x1_model_dir": str(args.x1_model_dir),
            "x3_model_dir": str(args.x3_model_dir),
            "context_cache_path": str(context_cache_path),
            "variant_name": variant_name,
            "feature_names": feature_names,
            "fit_split": "validation",
            "calibration": calibration,
            "standardization": {
                feature_name: {"mean": means[index], "stddev": stds[index]}
                for index, feature_name in enumerate(feature_names)
            },
            "fit_summary": fit_summary,
        }
        run_summary = {
            "script": SCRIPT_NAME,
            "variant_name": variant_name,
            "fit_split": "validation",
            "context_cache_path": str(context_cache_path),
            "x1_model_dir": str(args.x1_model_dir),
            "x3_model_dir": str(args.x3_model_dir),
            "feature_count": len(feature_names),
            "feature_names": feature_names,
            "fit_summary": fit_summary,
            "calibration": calibration,
            "validation_average_precision": metrics["validation"]["average_precision"],
            "test_average_precision": metrics["test"]["average_precision"],
            "validation_top_0.1pct_precision": metrics["validation"]["top_slices"]["top_0.1pct"]["precision"],
            "test_top_0.1pct_precision": metrics["test"]["top_slices"]["top_0.1pct"]["precision"],
            "validation_f1_at_0.5": x1_module.f1_value(metrics, "validation", "probability_threshold_0_5"),
            "test_f1_at_0.5": x1_module.f1_value(metrics, "test", "probability_threshold_0_5"),
            "fit_row_count": len(train_labels),
            "test_row_count": len(test_labels),
        }
        (variant_dir / "model.json").write_text(json.dumps(model_payload, indent=2) + "\n", encoding="utf-8")
        (variant_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")
        (variant_dir / "stacker_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

        row = x1_module.metric_row(
            variant_name=variant_name,
            variant_kind="exploratory",
            metrics=metrics,
        )
        summary_rows.append(row)
        variant_summaries[variant_name] = run_summary

    summary_rows.sort(key=lambda row: (-float(row["test_average_precision"]), row["variant_name"]))
    probe_summary = {
        "script": SCRIPT_NAME,
        "base_model_dir": str(args.base_model_dir),
        "official_model_dir": str(args.official_model_dir),
        "x1_model_dir": str(args.x1_model_dir),
        "x3_model_dir": str(args.x3_model_dir),
        "context_cache_path": str(context_cache_path),
        "selected_variants": selected_variants,
        "calibrate_validation_best_f1_to_half": args.calibrate_validation_best_f1_to_half,
        "summary_rows": summary_rows,
        "variant_summaries": variant_summaries,
    }
    x1_module.write_summary_csv(summary_rows, output_dir / "probe_summary.csv")
    (output_dir / "probe_summary.json").write_text(json.dumps(probe_summary, indent=2) + "\n", encoding="utf-8")
    write_report(summary_rows=summary_rows, selected_variants=selected_variants, output_path=output_dir / "probe_report.md")

    print("X1+X3 bridge probe completed.")
    for row in summary_rows:
        print(
            f"{row['variant_name']}: test AP={row['test_average_precision']}, "
            f"test top0.1={row['test_top_0.1pct_precision']}, test F1@0.5={row['test_f1_at_0.5']}"
        )


if __name__ == "__main__":
    main()
