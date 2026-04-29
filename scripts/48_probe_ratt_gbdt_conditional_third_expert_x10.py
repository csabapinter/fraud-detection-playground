from __future__ import annotations

import argparse
import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path
from types import ModuleType


DEFAULT_BASE_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10")
DEFAULT_OFFICIAL_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated")
DEFAULT_X1_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x1_context_combiner_probe_iter2_core_ablations/core_no_cold_start")
DEFAULT_X2_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x2_pairwise_ranker_probe_iter3_core_hybrid_uniform/core_no_cold_start__pairwise_hybrid_uniform")
DEFAULT_X3_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x3_history_encoder_probe_iter5_pair_active_repair_cold050/core_history_set")
DEFAULT_X3_GATE_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x3_anchor_gate_probe_iter1_biasm2/core_history_set_gate_x3_current")
DEFAULT_X5_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x5_three_expert_probe_iter2_calibrated/scores_with_gaps")
DEFAULT_X8_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x8_asymmetric_gate_probe_iter1/dual_signed_gap")
DEFAULT_X9_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x9_recency_gate_probe_iter1/core_history_set_gate_x9_recency_stats")
DEFAULT_RETRIEVAL_INDEX_DIR = Path("data/8_graph_export/ratt_retrieval_index_v1_official_full")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/ratt_gbdt_exp_x10_conditional_third_expert_probe_iter1")

RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
X1_SCRIPT_PATH = Path("scripts/30_probe_ratt_gbdt_context_combiner_x1.py")
X3_SCRIPT_PATH = Path("scripts/33_probe_ratt_gbdt_history_encoder_x3.py")
X3_GATE_SCRIPT_PATH = Path("scripts/36_probe_ratt_gbdt_x3_anchor_gate.py")
SCRIPT_NAME = "scripts/48_probe_ratt_gbdt_conditional_third_expert_x10.py"

VARIANT_ORDER = (
    "x2_support_flags",
    "x2_support_gap_router",
    "x2_support_gap_disagreement",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Probe X10 conditional third-expert admission by keeping the current X3 anchor-gate "
            "form and letting X2-style gap features influence the gate only in support-rich / "
            "disagreement regimes."
        )
    )
    parser.add_argument("--base-model-dir", type=Path, default=DEFAULT_BASE_MODEL_DIR)
    parser.add_argument("--official-model-dir", type=Path, default=DEFAULT_OFFICIAL_MODEL_DIR)
    parser.add_argument("--x1-reference-dir", type=Path, default=DEFAULT_X1_REFERENCE_DIR)
    parser.add_argument("--x2-reference-dir", type=Path, default=DEFAULT_X2_REFERENCE_DIR)
    parser.add_argument("--x3-reference-dir", type=Path, default=DEFAULT_X3_REFERENCE_DIR)
    parser.add_argument("--x3-gate-reference-dir", type=Path, default=DEFAULT_X3_GATE_REFERENCE_DIR)
    parser.add_argument("--x5-reference-dir", type=Path, default=DEFAULT_X5_REFERENCE_DIR)
    parser.add_argument("--x8-reference-dir", type=Path, default=DEFAULT_X8_REFERENCE_DIR)
    parser.add_argument("--x9-reference-dir", type=Path, default=DEFAULT_X9_REFERENCE_DIR)
    parser.add_argument("--retrieval-index-dir", type=Path, default=DEFAULT_RETRIEVAL_INDEX_DIR)
    parser.add_argument("--context-cache-path", type=Path, default=None)
    parser.add_argument("--history-cache-path", type=Path, default=None)
    parser.add_argument("--rebuild-history-cache", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--variant",
        action="append",
        choices=VARIANT_ORDER,
        default=[],
        help="X10 variant to run. Defaults to all declared variants.",
    )
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--l2", type=float, default=0.0001)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--base-hidden-dim", type=int, default=16)
    parser.add_argument("--event-hidden-dim", type=int, default=16)
    parser.add_argument("--gate-init-bias", type=float, default=-2.0)
    parser.add_argument("--same-pair-k", type=int, default=6)
    parser.add_argument("--same-source-k", type=int, default=0)
    parser.add_argument("--analog-k", type=int, default=0)
    parser.add_argument("--same-pair-history-cap", type=int, default=64)
    parser.add_argument("--same-source-history-cap", type=int, default=96)
    parser.add_argument("--analog-history-cap", type=int, default=96)
    parser.add_argument("--random-seed", type=int, default=2026)
    parser.add_argument("--device", choices=("cpu", "auto"), default="cpu")
    parser.add_argument("--max-validation-rows", type=int, default=None)
    parser.add_argument("--max-test-rows", type=int, default=None)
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


def load_score_map(model_dir: Path, split_name: str, ratt_module: ModuleType, x1_module: ModuleType) -> dict[str, float]:
    predictions = x1_module.load_metric_predictions(model_dir, split_name, ratt_module)
    return {prediction.tx_id: float(prediction.score) for prediction in predictions}


def approx_pair_count(log_prior_tx_count: float, has_prior_pair: float) -> int:
    if has_prior_pair < 0.5:
        return 0
    return max(1, int(round(math.expm1(float(log_prior_tx_count)))))


def support_flags(row: object) -> tuple[float, float]:
    has_prior_pair = float(row.feature_values["has_prior_pair"])
    count = approx_pair_count(float(row.feature_values["pair_log_prior_tx_count"]), has_prior_pair)
    return (1.0 if count >= 2 else 0.0, 1.0 if count >= 6 else 0.0)


def x10_extra_feature_names(variant_name: str) -> list[str]:
    support_names = [
        "support_mid_flag",
        "support_deep_flag",
        "x2_minus_x1_x_support_mid",
        "x2_minus_x3_x_support_mid",
        "x2_minus_x1_x_support_deep",
        "x2_minus_x3_x_support_deep",
    ]
    if variant_name == "x2_support_flags":
        return support_names
    raw_gap_names = [
        "x2_logit",
        "x2_minus_x1_logit",
        "x2_minus_x3_logit",
        "abs_x2_minus_x1_logit",
        "abs_x2_minus_x3_logit",
        "abs_x3_minus_x1_logit",
    ]
    if variant_name == "x2_support_gap_router":
        return support_names + raw_gap_names
    if variant_name == "x2_support_gap_disagreement":
        return support_names + raw_gap_names + [
            "x2_minus_x1_x_abs_x3_minus_x1",
            "x2_minus_x3_x_abs_x3_minus_x1",
            "x2_minus_x1_x_pair_log_active_day_count",
            "x2_minus_x3_x_pair_log_active_day_count",
        ]
    raise ValueError(f"Unexpected X10 variant: {variant_name}")


def x10_extra_feature_values(
    *,
    row: object,
    x1_score: float,
    x2_score: float,
    x3_score: float,
    variant_name: str,
) -> list[float]:
    support_mid_flag, support_deep_flag = support_flags(row)
    x2_minus_x1 = float(x2_score - x1_score)
    x2_minus_x3 = float(x2_score - x3_score)
    abs_x3_minus_x1 = abs(float(x3_score - x1_score))
    pair_log_active_day_count = float(row.feature_values["pair_log_active_day_count"])

    values = [
        support_mid_flag,
        support_deep_flag,
        x2_minus_x1 * support_mid_flag,
        x2_minus_x3 * support_mid_flag,
        x2_minus_x1 * support_deep_flag,
        x2_minus_x3 * support_deep_flag,
    ]
    if variant_name == "x2_support_flags":
        return values

    values.extend(
        [
            float(x2_score),
            x2_minus_x1,
            x2_minus_x3,
            abs(x2_minus_x1),
            abs(x2_minus_x3),
            abs_x3_minus_x1,
        ]
    )
    if variant_name == "x2_support_gap_router":
        return values

    values.extend(
        [
            x2_minus_x1 * abs_x3_minus_x1,
            x2_minus_x3 * abs_x3_minus_x1,
            x2_minus_x1 * pair_log_active_day_count,
            x2_minus_x3 * pair_log_active_day_count,
        ]
    )
    return values


def build_x10_base_matrix(
    rows: list[object],
    *,
    x1_scores_by_tx_id: dict[str, float],
    x2_scores_by_tx_id: dict[str, float],
    x3_scores_by_tx_id: dict[str, float],
    variant_name: str,
    x1_module: ModuleType,
) -> tuple[list[list[float]], list[int], list[float], list[float], list[str]]:
    base_feature_names = list(x1_module.variant_feature_names("core_no_cold_start"))
    base_matrix, labels = x1_module.build_design_matrix(rows, base_feature_names)
    extra_feature_names = x10_extra_feature_names(variant_name)
    full_feature_names = base_feature_names + extra_feature_names + [
        "x1_anchor_score",
        "x3_candidate_score",
        "x3_candidate_minus_x1_anchor",
    ]

    anchor_scores: list[float] = []
    candidate_deltas: list[float] = []
    combined: list[list[float]] = []
    for row, feature_row in zip(rows, base_matrix):
        x1_score = x1_scores_by_tx_id.get(row.tx_id)
        x2_score = x2_scores_by_tx_id.get(row.tx_id)
        x3_score = x3_scores_by_tx_id.get(row.tx_id)
        if x1_score is None or x2_score is None or x3_score is None:
            raise ValueError(f"Missing X1/X2/X3 score join for tx_id={row.tx_id}")
        candidate_delta = float(x3_score - x1_score)
        extra_values = x10_extra_feature_values(
            row=row,
            x1_score=float(x1_score),
            x2_score=float(x2_score),
            x3_score=float(x3_score),
            variant_name=variant_name,
        )
        combined.append(feature_row + extra_values + [float(x1_score), float(x3_score), candidate_delta])
        anchor_scores.append(float(x1_score))
        candidate_deltas.append(candidate_delta)
    return combined, labels, anchor_scores, candidate_deltas, full_feature_names


def write_report(summary_rows: list[dict[str, object]], output_path: Path) -> None:
    exploratory_rows = [row for row in summary_rows if row["row_kind"] == "exploratory"]
    best_ap = max(exploratory_rows, key=lambda row: float(row["test_average_precision"])) if exploratory_rows else None
    best_top = max(exploratory_rows, key=lambda row: float(row["test_top_0.1pct_precision"])) if exploratory_rows else None
    lines = [
        "# X10 Conditional Third-Expert Probe",
        "",
        "This probe keeps the current anchor-gate family intact and lets X2-style",
        "third-expert gap features influence the gate only through narrow",
        "support-rich / disagreement-aware context extensions.",
        "",
        "Exploratory-only status:",
        "",
        "- these results are for X10 learning only",
        "- same-window wins here do not change the official canonical line",
        "",
    ]
    if best_ap is not None:
        lines.append(f"- best exploratory test AP: `{best_ap['row_name']}` -> `{best_ap['test_average_precision']}`")
    if best_top is not None:
        lines.append(
            f"- best exploratory test top `0.1%` precision: `{best_top['row_name']}` -> `{best_top['test_top_0.1pct_precision']}`"
        )
    lines.extend(["", "See `probe_summary.csv` and per-run subdirectories for exact outputs."])
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    require_file(RATT_SCRIPT_PATH)
    require_file(X1_SCRIPT_PATH)
    require_file(X3_SCRIPT_PATH)
    require_file(X3_GATE_SCRIPT_PATH)
    require_file(args.base_model_dir / "validation_ratt_predictions.csv")
    require_file(args.base_model_dir / "test_ratt_predictions.csv")
    require_file(args.official_model_dir / "final_validation_predictions.csv")
    require_file(args.official_model_dir / "final_test_predictions.csv")
    require_file(args.x1_reference_dir / "final_validation_predictions.csv")
    require_file(args.x1_reference_dir / "final_test_predictions.csv")
    require_file(args.x2_reference_dir / "final_validation_predictions.csv")
    require_file(args.x2_reference_dir / "final_test_predictions.csv")
    require_file(args.x3_reference_dir / "final_validation_predictions.csv")
    require_file(args.x3_reference_dir / "final_test_predictions.csv")
    require_file(args.x3_gate_reference_dir / "final_validation_predictions.csv")
    require_file(args.x3_gate_reference_dir / "final_test_predictions.csv")
    require_file(args.x5_reference_dir / "final_validation_predictions.csv")
    require_file(args.x5_reference_dir / "final_test_predictions.csv")
    require_file(args.x8_reference_dir / "final_validation_predictions.csv")
    require_file(args.x8_reference_dir / "final_test_predictions.csv")
    require_file(args.x9_reference_dir / "final_validation_predictions.csv")
    require_file(args.x9_reference_dir / "final_test_predictions.csv")
    require_file(args.retrieval_index_dir / "episodes.csv")

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_x10_probe")
    x1_module = load_module(X1_SCRIPT_PATH, "x1_context_combiner_x10_probe")
    x3_module = load_module(X3_SCRIPT_PATH, "x3_history_encoder_x10_probe")
    x3_gate_module = load_module(X3_GATE_SCRIPT_PATH, "x3_anchor_gate_x10_probe")
    torch = x3_module.x3_require_torch(ratt_module)

    context_cache_path = args.context_cache_path or x1_module.default_context_cache_path(args.base_model_dir)
    history_cache_path = args.history_cache_path or x3_module.default_history_cache_path(args)
    require_file(context_cache_path)

    rows_by_split = x1_module.load_context_cache(context_cache_path)
    validation_rows = rows_by_split["validation"]
    test_rows = rows_by_split["test"]
    if args.max_validation_rows is not None:
        validation_rows = validation_rows[: args.max_validation_rows]
    if args.max_test_rows is not None:
        test_rows = test_rows[: args.max_test_rows]
    rows_by_split = {"validation": validation_rows, "test": test_rows}

    if history_cache_path.is_file() and not args.rebuild_history_cache:
        history_cache = torch.load(history_cache_path, map_location="cpu")
    else:
        history_cache = x3_module.build_history_cache(
            retrieval_index_dir=args.retrieval_index_dir,
            rows_by_split=rows_by_split,
            args=args,
            ratt_module=ratt_module,
        )
        torch.save(history_cache, history_cache_path)

    reference_predictions = {
        "official_canonical_w090": {
            "validation": x1_module.load_metric_predictions(args.official_model_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.official_model_dir, "test", ratt_module),
        },
        "x1_core_no_cold_start": {
            "validation": x1_module.load_metric_predictions(args.x1_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x1_reference_dir, "test", ratt_module),
        },
        "x2_pairwise_hybrid_uniform": {
            "validation": x1_module.load_metric_predictions(args.x2_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x2_reference_dir, "test", ratt_module),
        },
        "x3_core_history_set_current_best": {
            "validation": x1_module.load_metric_predictions(args.x3_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x3_reference_dir, "test", ratt_module),
        },
        "x3_anchor_gate_current_leader": {
            "validation": x1_module.load_metric_predictions(args.x3_gate_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x3_gate_reference_dir, "test", ratt_module),
        },
        "x5_scores_with_gaps": {
            "validation": x1_module.load_metric_predictions(args.x5_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x5_reference_dir, "test", ratt_module),
        },
        "x8_dual_signed_gap": {
            "validation": x1_module.load_metric_predictions(args.x8_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x8_reference_dir, "test", ratt_module),
        },
        "x9_recency_stats": {
            "validation": x1_module.load_metric_predictions(args.x9_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x9_reference_dir, "test", ratt_module),
        },
        "parent_stacker_only": {
            "validation": x1_module.load_metric_predictions(args.base_model_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.base_model_dir, "test", ratt_module),
        },
    }

    summary_rows: list[dict[str, object]] = []
    for reference_name, split_predictions in reference_predictions.items():
        metrics = ratt_module.compute_metrics(split_predictions, output_dir, save_predictions=False, include_train=False)
        summary_rows.append(x3_module.summary_row(reference_name, "reference", metrics))

    x1_scores_validation = load_score_map(args.x1_reference_dir, "validation", ratt_module, x1_module)
    x1_scores_test = load_score_map(args.x1_reference_dir, "test", ratt_module, x1_module)
    x2_scores_validation = load_score_map(args.x2_reference_dir, "validation", ratt_module, x1_module)
    x2_scores_test = load_score_map(args.x2_reference_dir, "test", ratt_module, x1_module)
    x3_scores_validation = load_score_map(args.x3_reference_dir, "validation", ratt_module, x1_module)
    x3_scores_test = load_score_map(args.x3_reference_dir, "test", ratt_module, x1_module)

    selected_variants = args.variant or list(VARIANT_ORDER)
    for variant_name in selected_variants:
        base_train_raw, train_labels, anchor_train, candidate_delta_train, feature_names = build_x10_base_matrix(
            validation_rows,
            x1_scores_by_tx_id=x1_scores_validation,
            x2_scores_by_tx_id=x2_scores_validation,
            x3_scores_by_tx_id=x3_scores_validation,
            variant_name=variant_name,
            x1_module=x1_module,
        )
        base_test_raw, _test_labels, anchor_test, candidate_delta_test, _ = build_x10_base_matrix(
            test_rows,
            x1_scores_by_tx_id=x1_scores_test,
            x2_scores_by_tx_id=x2_scores_test,
            x3_scores_by_tx_id=x3_scores_test,
            variant_name=variant_name,
            x1_module=x1_module,
        )

        variant_dir = output_dir / f"core_history_set_gate_x10_{variant_name}"
        variant_dir.mkdir(parents=True, exist_ok=True)

        fit_summary, model, base_means, base_stds, history_mean, history_std = x3_gate_module.fit_anchor_gate(
            base_train=base_train_raw,
            anchor_train=anchor_train,
            candidate_delta_train=candidate_delta_train,
            history_train=history_cache["validation_history_features"],
            history_mask_train=history_cache["validation_history_mask"],
            labels=train_labels,
            row_weights=[1.0] * len(train_labels),
            args=args,
            ratt_module=ratt_module,
            x3_module=x3_module,
        )
        validation_scores, validation_gates = x3_gate_module.score_anchor_gate(
            model=model,
            base_matrix=base_train_raw,
            anchor_scores=anchor_train,
            candidate_deltas=candidate_delta_train,
            history_features=history_cache["validation_history_features"],
            history_mask=history_cache["validation_history_mask"],
            base_means=base_means,
            base_stds=base_stds,
            history_mean=history_mean,
            history_std=history_std,
            args=args,
            ratt_module=ratt_module,
            x3_module=x3_module,
        )
        test_scores, test_gates = x3_gate_module.score_anchor_gate(
            model=model,
            base_matrix=base_test_raw,
            anchor_scores=anchor_test,
            candidate_deltas=candidate_delta_test,
            history_features=history_cache["test_history_features"],
            history_mask=history_cache["test_history_mask"],
            base_means=base_means,
            base_stds=base_stds,
            history_mean=history_mean,
            history_std=history_std,
            args=args,
            ratt_module=ratt_module,
            x3_module=x3_module,
        )

        split_predictions = {
            "validation": x3_module.predictions_from_scores(validation_rows, validation_scores, ratt_module),
            "test": x3_module.predictions_from_scores(test_rows, test_scores, ratt_module),
        }
        calibration_summary: dict[str, object] = {"enabled": False}
        if args.calibrate_validation_best_f1_to_half:
            initial_metrics = ratt_module.compute_metrics(
                split_predictions,
                variant_dir,
                save_predictions=False,
                include_train=False,
            )
            threshold = float(initial_metrics["threshold_selection"]["validation_best_f1"]["threshold"])
            split_predictions = x3_module.calibrate_predictions_to_half(split_predictions, threshold, x1_module)
            calibration_summary = {
                "enabled": True,
                "method": "intercept_shift_validation_best_f1_threshold_to_probability_0.5",
                "source_validation_threshold": threshold,
            }

        metrics = ratt_module.compute_metrics(
            split_predictions,
            variant_dir,
            save_predictions=False,
            include_train=False,
        )
        x1_module.write_prediction_csv(split_predictions["validation"], variant_dir / "final_validation_predictions.csv")
        x1_module.write_prediction_csv(split_predictions["test"], variant_dir / "final_test_predictions.csv")
        shutil.copy2(args.base_model_dir / "validation_ratt_predictions.csv", variant_dir / "validation_ratt_predictions.csv")
        shutil.copy2(args.base_model_dir / "test_ratt_predictions.csv", variant_dir / "test_ratt_predictions.csv")
        (variant_dir / "stacker_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        torch.save(
            {
                "variant_name": variant_name,
                "feature_names": feature_names,
                "base_means": base_means,
                "base_stds": base_stds,
                "history_mean": history_mean,
                "history_std": history_std,
                "model_state_dict": model.state_dict(),
                "gate_init_bias": float(args.gate_init_bias),
                "anchor_reference_dir": str(args.x1_reference_dir),
                "x2_reference_dir": str(args.x2_reference_dir),
                "x3_candidate_dir": str(args.x3_reference_dir),
            },
            variant_dir / "model.pt",
        )
        run_summary = {
            "script": SCRIPT_NAME,
            "variant_name": variant_name,
            "feature_names": feature_names,
            "feature_count": len(feature_names),
            "history_feature_names": list(x3_module.HISTORY_FEATURE_NAMES),
            "history_feature_count": len(x3_module.HISTORY_FEATURE_NAMES),
            "context_cache_path": str(context_cache_path),
            "history_cache_path": str(history_cache_path),
            "anchor_reference_dir": str(args.x1_reference_dir),
            "x2_reference_dir": str(args.x2_reference_dir),
            "x3_candidate_dir": str(args.x3_reference_dir),
            "x3_gate_reference_dir": str(args.x3_gate_reference_dir),
            "x5_reference_dir": str(args.x5_reference_dir),
            "x8_reference_dir": str(args.x8_reference_dir),
            "x9_reference_dir": str(args.x9_reference_dir),
            "fit_split": "validation",
            "fit_summary": fit_summary,
            "calibration": calibration_summary,
            "validation_average_precision": metrics["validation"]["average_precision"],
            "test_average_precision": metrics["test"]["average_precision"],
            "validation_top_0.1pct_precision": metrics["validation"]["top_slices"]["top_0.1pct"]["precision"],
            "test_top_0.1pct_precision": metrics["test"]["top_slices"]["top_0.1pct"]["precision"],
            "validation_f1_at_0.5": x3_module.f1_value(metrics, "validation", "probability_threshold_0_5"),
            "test_f1_at_0.5": x3_module.f1_value(metrics, "test", "probability_threshold_0_5"),
            "validation_gate_mean": sum(validation_gates) / len(validation_gates) if validation_gates else 0.0,
            "test_gate_mean": sum(test_gates) / len(test_gates) if test_gates else 0.0,
            "validation_gate_min": min(validation_gates) if validation_gates else 0.0,
            "validation_gate_max": max(validation_gates) if validation_gates else 0.0,
            "test_gate_min": min(test_gates) if test_gates else 0.0,
            "test_gate_max": max(test_gates) if test_gates else 0.0,
        }
        (variant_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")
        summary_rows.append(x3_module.summary_row(variant_dir.name, "exploratory", metrics))

    x3_module.write_summary_csv(summary_rows, output_dir / "probe_summary.csv")
    write_report(summary_rows, output_dir / "probe_report.md")

    print("X10 conditional third-expert probe completed.")
    for row in sorted(summary_rows, key=lambda item: float(item["test_average_precision"]), reverse=True):
        print(
            f"{row['row_name']}: test AP={row['test_average_precision']}, "
            f"test top0.1={row['test_top_0.1pct_precision']}, test F1@0.5={row['test_f1_at_0.5']}"
        )


if __name__ == "__main__":
    main()
