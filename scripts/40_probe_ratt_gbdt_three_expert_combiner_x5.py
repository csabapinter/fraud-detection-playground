from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType


DEFAULT_BASE_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10")
DEFAULT_OFFICIAL_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated")
DEFAULT_X1_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_exp_x1_context_combiner_probe_iter2_core_ablations/core_no_cold_start")
DEFAULT_X2_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_exp_x2_pairwise_ranker_probe_iter3_core_hybrid_uniform/core_no_cold_start__pairwise_hybrid_uniform")
DEFAULT_X3_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_exp_x3_anchor_gate_probe_iter1_biasm2/core_history_set_gate_x3_current")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/ratt_gbdt_exp_x5_three_expert_probe_iter1")

RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
X1_SCRIPT_PATH = Path("scripts/30_probe_ratt_gbdt_context_combiner_x1.py")
X3_SCRIPT_PATH = Path("scripts/33_probe_ratt_gbdt_history_encoder_x3.py")
SCRIPT_NAME = "scripts/40_probe_ratt_gbdt_three_expert_combiner_x5.py"

VARIANT_ORDER = (
    "scores_only",
    "scores_with_gaps",
    "anchored_dual_delta_router",
)


@dataclass(frozen=True)
class ThreeExpertRow:
    tx_id: str
    timestamp: str
    date: str
    label: int
    stacker_score: float
    ratt_score: float
    x1_score: float
    x1_probability: float
    x2_score: float
    x2_probability: float
    x3_score: float
    x3_probability: float
    feature_values: dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Probe X5 three-expert combiners over the fixed X1, X2, and current X3 frontier "
            "scores, using only a small bounded set of score-only and anchored-router forms."
        )
    )
    parser.add_argument("--base-model-dir", type=Path, default=DEFAULT_BASE_MODEL_DIR)
    parser.add_argument("--official-model-dir", type=Path, default=DEFAULT_OFFICIAL_MODEL_DIR)
    parser.add_argument("--x1-model-dir", type=Path, default=DEFAULT_X1_MODEL_DIR)
    parser.add_argument("--x2-model-dir", type=Path, default=DEFAULT_X2_MODEL_DIR)
    parser.add_argument("--x3-model-dir", type=Path, default=DEFAULT_X3_MODEL_DIR)
    parser.add_argument("--context-cache-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--variant",
        action="append",
        choices=VARIANT_ORDER,
        default=[],
        help="X5 variant to run. Defaults to all declared variants.",
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--l2", type=float, default=0.01)
    parser.add_argument(
        "--pair-active-row-weight",
        type=float,
        default=1.0,
        help="Multiplicative row weight for validation-fit rows with has_prior_pair=1.",
    )
    parser.add_argument(
        "--pair-active-positive-bonus",
        type=float,
        default=0.0,
        help="Additive extra weight for positive validation-fit rows with has_prior_pair=1.",
    )
    parser.add_argument(
        "--cold-start-positive-weight",
        type=float,
        default=1.0,
        help="Multiplicative weight for positive validation-fit rows with cold_start_flag=1.",
    )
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


def attach_three_expert_scores(
    context_rows: list[object],
    *,
    x1_predictions: dict[str, dict[str, str]],
    x2_predictions: dict[str, dict[str, str]],
    x3_predictions: dict[str, dict[str, str]],
) -> list[ThreeExpertRow]:
    rows: list[ThreeExpertRow] = []
    for row in context_rows:
        x1_row = x1_predictions.get(row.tx_id)
        x2_row = x2_predictions.get(row.tx_id)
        x3_row = x3_predictions.get(row.tx_id)
        if x1_row is None or x2_row is None or x3_row is None:
            raise ValueError(f"Missing joined X1/X2/X3 prediction rows for tx_id={row.tx_id}")
        if int(x1_row["label"]) != int(row.label) or int(x2_row["label"]) != int(row.label) or int(x3_row["label"]) != int(row.label):
            raise ValueError(f"Label mismatch while joining X1/X2/X3 predictions for tx_id={row.tx_id}")
        rows.append(
            ThreeExpertRow(
                tx_id=row.tx_id,
                timestamp=row.timestamp,
                date=row.date,
                label=int(row.label),
                stacker_score=float(row.stacker_score),
                ratt_score=float(row.ratt_score),
                x1_score=float(x1_row["score"]),
                x1_probability=float(x1_row["probability"]),
                x2_score=float(x2_row["score"]),
                x2_probability=float(x2_row["probability"]),
                x3_score=float(x3_row["score"]),
                x3_probability=float(x3_row["probability"]),
                feature_values=dict(row.feature_values),
            )
        )
    return rows


def score_variant_feature_names(variant_name: str) -> list[str]:
    base = ["x1_logit", "x2_logit", "x3_logit"]
    if variant_name == "scores_only":
        return base
    if variant_name == "scores_with_gaps":
        return base + [
            "x2_minus_x1_logit",
            "x3_minus_x1_logit",
            "x3_minus_x2_logit",
            "abs_x2_minus_x1_logit",
            "abs_x3_minus_x1_logit",
            "abs_x3_minus_x2_logit",
        ]
    raise ValueError(f"Unexpected score-only X5 variant: {variant_name}")


def residual_feature_names() -> list[str]:
    return [
        "x2_minus_x1_logit",
        "x3_minus_x1_logit",
        "x3_minus_x2_logit",
        "abs_x2_minus_x1_logit",
        "abs_x3_minus_x1_logit",
        "abs_x3_minus_x2_logit",
        "x2_minus_x1_logit_x_has_prior_pair",
        "x3_minus_x1_logit_x_has_prior_pair",
        "x2_minus_x1_logit_x_cold_start_flag",
        "x3_minus_x1_logit_x_cold_start_flag",
        "x2_minus_x1_logit_x_pair_log_prior_tx_count",
        "x3_minus_x1_logit_x_pair_log_prior_tx_count",
        "x2_minus_x1_logit_x_pair_log_active_day_count",
        "x3_minus_x1_logit_x_pair_log_active_day_count",
    ]


def feature_value(row: ThreeExpertRow, feature_name: str) -> float:
    if feature_name == "x1_logit":
        return float(row.x1_score)
    if feature_name == "x2_logit":
        return float(row.x2_score)
    if feature_name == "x3_logit":
        return float(row.x3_score)
    if feature_name == "stacker_logit":
        return float(row.stacker_score)
    if feature_name == "ratt_logit":
        return float(row.ratt_score)
    if feature_name == "x2_minus_x1_logit":
        return float(row.x2_score - row.x1_score)
    if feature_name == "x3_minus_x1_logit":
        return float(row.x3_score - row.x1_score)
    if feature_name == "x3_minus_x2_logit":
        return float(row.x3_score - row.x2_score)
    if feature_name == "abs_x2_minus_x1_logit":
        return abs(float(row.x2_score - row.x1_score))
    if feature_name == "abs_x3_minus_x1_logit":
        return abs(float(row.x3_score - row.x1_score))
    if feature_name == "abs_x3_minus_x2_logit":
        return abs(float(row.x3_score - row.x2_score))
    if feature_name.startswith("x2_minus_x1_logit_x_"):
        context_name = feature_name[len("x2_minus_x1_logit_x_") :]
        return float(row.x2_score - row.x1_score) * float(row.feature_values[context_name])
    if feature_name.startswith("x3_minus_x1_logit_x_"):
        context_name = feature_name[len("x3_minus_x1_logit_x_") :]
        return float(row.x3_score - row.x1_score) * float(row.feature_values[context_name])
    return float(row.feature_values[feature_name])


def build_design_matrix(rows: list[ThreeExpertRow], feature_names: list[str]) -> tuple[list[list[float]], list[int]]:
    matrix: list[list[float]] = []
    labels: list[int] = []
    for row in rows:
        matrix.append([feature_value(row, feature_name) for feature_name in feature_names])
        labels.append(int(row.label))
    return matrix, labels


def build_anchor_residual_matrix(rows: list[ThreeExpertRow]) -> tuple[list[list[float]], list[int], list[float]]:
    feature_names = residual_feature_names()
    matrix: list[list[float]] = []
    labels: list[int] = []
    anchors: list[float] = []
    for row in rows:
        matrix.append([feature_value(row, feature_name) for feature_name in feature_names])
        labels.append(int(row.label))
        anchors.append(float(row.x1_score))
    return matrix, labels, anchors


def predictions_from_scores(rows: list[ThreeExpertRow], scores: list[float], ratt_module: ModuleType, x1_module: ModuleType) -> list[object]:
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


def fit_anchored_residual(
    *,
    feature_matrix: list[list[float]],
    labels: list[int],
    anchor_scores: list[float],
    row_weights: list[float],
    args: argparse.Namespace,
    ratt_module: ModuleType,
    x1_module: ModuleType,
) -> tuple[dict[str, object], list[float], list[float], list[float]]:
    ratt_module.require_torch()
    torch = ratt_module.torch
    assert torch is not None

    random = __import__("random")
    random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    device = torch.device("cpu")
    if args.device == "auto" and torch.cuda.is_available():
        device = torch.device("cuda")

    means, stds = x1_module.fit_standardization(feature_matrix)
    standardized = x1_module.apply_standardization(feature_matrix, means, stds)
    x_tensor = torch.tensor(standardized, dtype=torch.float32, device=device)
    anchor_tensor = torch.tensor(anchor_scores, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(labels, dtype=torch.float32, device=device)
    row_weight_tensor = torch.tensor(row_weights, dtype=torch.float32, device=device)

    positive_count = max(1, sum(labels))
    negative_count = max(1, len(labels) - sum(labels))
    pos_weight = torch.tensor([negative_count / positive_count], dtype=torch.float32, device=device)

    weights = torch.zeros(x_tensor.shape[1], dtype=torch.float32, device=device, requires_grad=True)
    bias = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    optimizer = torch.optim.Adam([weights, bias], lr=args.learning_rate)

    best_loss = float("inf")
    best_epoch = -1
    best_weights: list[float] | None = None
    best_bias = 0.0
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad()
        logits = anchor_tensor + x_tensor.matmul(weights) + bias
        per_row_loss = criterion(logits, y_tensor)
        weighted_loss = (per_row_loss * row_weight_tensor).sum() / row_weight_tensor.sum().clamp_min(1e-6)
        loss = weighted_loss + (args.l2 * torch.sum(weights * weights))
        loss.backward()
        optimizer.step()

        loss_value = float(loss.detach().cpu().item())
        if loss_value < best_loss - 1e-10:
            best_loss = loss_value
            best_epoch = epoch
            best_weights = [float(value) for value in weights.detach().cpu().tolist()]
            best_bias = float(bias.detach().cpu().item())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break

    if best_weights is None:
        raise RuntimeError("Failed to fit anchored X5 residual combiner.")

    return (
        {
            "weights": best_weights,
            "bias": best_bias,
            "best_epoch": best_epoch,
            "best_loss": best_loss,
            "fit_row_count": len(labels),
            "fit_positive_count": sum(labels),
            "fit_positive_class_weight": float(negative_count / positive_count),
            "device": str(device),
        },
        means,
        stds,
        best_weights,
    )


def scores_from_anchored_residual(
    *,
    feature_matrix: list[list[float]],
    anchor_scores: list[float],
    means: list[float],
    stds: list[float],
    weights: list[float],
    bias: float,
    x1_module: ModuleType,
) -> list[float]:
    standardized = x1_module.apply_standardization(feature_matrix, means, stds)
    return [
        float(anchor + bias + sum(value * weight for value, weight in zip(row, weights)))
        for anchor, row in zip(anchor_scores, standardized)
    ]


def write_report(*, summary_rows: list[dict[str, object]], selected_variants: list[str], output_path: Path) -> None:
    exploratory_rows = [row for row in summary_rows if row["row_kind"] == "exploratory"]
    best_ap = max(exploratory_rows, key=lambda row: float(row["test_average_precision"])) if exploratory_rows else None
    best_top = max(exploratory_rows, key=lambda row: float(row["test_top_0.1pct_precision"])) if exploratory_rows else None
    lines = [
        "# X5 Three-Expert Probe",
        "",
        "This probe tests a bounded set of three-expert combiners over the fixed X1, X2,",
        "and current X3 frontier scores.",
        "",
        "Exploratory-only status:",
        "",
        "- these results are for X5 learning only",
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
            "- `official_canonical_w090`",
            "- `x1_core_no_cold_start`",
            "- `x2_pairwise_hybrid_uniform`",
            "- `x3_anchor_gate_current_leader`",
            "- `parent_stacker_only`",
            "",
        ]
    )
    if best_ap is not None:
        lines.append(f"- best exploratory test AP: `{best_ap['row_name']}` -> `{best_ap['test_average_precision']}`")
    if best_top is not None:
        lines.append(
            f"- best exploratory test top `0.1%` precision: `{best_top['row_name']}` -> `{best_top['test_top_0.1pct_precision']}`"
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
    require_file(X3_SCRIPT_PATH)
    require_file(args.base_model_dir / "validation_ratt_predictions.csv")
    require_file(args.base_model_dir / "test_ratt_predictions.csv")
    require_file(args.official_model_dir / "final_validation_predictions.csv")
    require_file(args.official_model_dir / "final_test_predictions.csv")
    require_file(args.x1_model_dir / "final_validation_predictions.csv")
    require_file(args.x1_model_dir / "final_test_predictions.csv")
    require_file(args.x2_model_dir / "final_validation_predictions.csv")
    require_file(args.x2_model_dir / "final_test_predictions.csv")
    require_file(args.x3_model_dir / "final_validation_predictions.csv")
    require_file(args.x3_model_dir / "final_test_predictions.csv")

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_x5_probe")
    x1_module = load_module(X1_SCRIPT_PATH, "x1_context_combiner_x5_probe")
    x3_module = load_module(X3_SCRIPT_PATH, "x3_history_encoder_x5_probe")

    context_cache_path = args.context_cache_path or x1_module.default_context_cache_path(args.base_model_dir)
    require_file(context_cache_path)
    rows_by_split = x1_module.load_context_cache(context_cache_path)

    expert_rows = {
        "validation": attach_three_expert_scores(
            rows_by_split["validation"],
            x1_predictions=load_model_split_predictions(args.x1_model_dir, "validation"),
            x2_predictions=load_model_split_predictions(args.x2_model_dir, "validation"),
            x3_predictions=load_model_split_predictions(args.x3_model_dir, "validation"),
        ),
        "test": attach_three_expert_scores(
            rows_by_split["test"],
            x1_predictions=load_model_split_predictions(args.x1_model_dir, "test"),
            x2_predictions=load_model_split_predictions(args.x2_model_dir, "test"),
            x3_predictions=load_model_split_predictions(args.x3_model_dir, "test"),
        ),
    }

    summary_rows: list[dict[str, object]] = []
    reference_predictions = {
        "official_canonical_w090": {
            "validation": x1_module.load_metric_predictions(args.official_model_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.official_model_dir, "test", ratt_module),
        },
        "x1_core_no_cold_start": {
            "validation": x1_module.load_metric_predictions(args.x1_model_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x1_model_dir, "test", ratt_module),
        },
        "x2_pairwise_hybrid_uniform": {
            "validation": x1_module.load_metric_predictions(args.x2_model_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x2_model_dir, "test", ratt_module),
        },
        "x3_anchor_gate_current_leader": {
            "validation": x1_module.load_metric_predictions(args.x3_model_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x3_model_dir, "test", ratt_module),
        },
        "parent_stacker_only": {
            "validation": x1_module.load_metric_predictions(args.base_model_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.base_model_dir, "test", ratt_module),
        },
    }
    for reference_name, split_predictions in reference_predictions.items():
        metrics = ratt_module.compute_metrics(split_predictions, output_dir, save_predictions=False, include_train=False)
        summary_rows.append(x3_module.summary_row(reference_name, "reference", metrics))

    train_row_weights, train_weight_summary = x3_module.build_training_row_weights(expert_rows["validation"], args)

    for variant_name in selected_variants:
        variant_dir = output_dir / variant_name
        variant_dir.mkdir(parents=True, exist_ok=True)

        if variant_name in {"scores_only", "scores_with_gaps"}:
            feature_names = score_variant_feature_names(variant_name)
            validation_matrix, validation_labels = build_design_matrix(expert_rows["validation"], feature_names)
            test_matrix, _test_labels = build_design_matrix(expert_rows["test"], feature_names)
            fit_summary = x1_module.fit_logistic_combiner(
                feature_matrix=validation_matrix,
                labels=validation_labels,
                args=args,
                ratt_module=ratt_module,
            )
            validation_scores = x1_module.scores_from_matrix(validation_matrix, fit_summary["weights"], fit_summary["bias"])
            test_scores = x1_module.scores_from_matrix(test_matrix, fit_summary["weights"], fit_summary["bias"])
            model_summary = {
                "model_form": "direct_logistic_combiner",
                "weights": fit_summary["weights"],
                "bias": fit_summary["bias"],
            }
        elif variant_name == "anchored_dual_delta_router":
            feature_names = residual_feature_names()
            validation_matrix, validation_labels, validation_anchor_scores = build_anchor_residual_matrix(expert_rows["validation"])
            test_matrix, _test_labels, test_anchor_scores = build_anchor_residual_matrix(expert_rows["test"])
            fit_summary, means, stds, weights = fit_anchored_residual(
                feature_matrix=validation_matrix,
                labels=validation_labels,
                anchor_scores=validation_anchor_scores,
                row_weights=train_row_weights,
                args=args,
                ratt_module=ratt_module,
                x1_module=x1_module,
            )
            validation_scores = scores_from_anchored_residual(
                feature_matrix=validation_matrix,
                anchor_scores=validation_anchor_scores,
                means=means,
                stds=stds,
                weights=weights,
                bias=float(fit_summary["bias"]),
                x1_module=x1_module,
            )
            test_scores = scores_from_anchored_residual(
                feature_matrix=test_matrix,
                anchor_scores=test_anchor_scores,
                means=means,
                stds=stds,
                weights=weights,
                bias=float(fit_summary["bias"]),
                x1_module=x1_module,
            )
            model_summary = {
                "model_form": "anchored_dual_delta_router",
                "weights": weights,
                "bias": fit_summary["bias"],
                "means": means,
                "stds": stds,
            }
        else:
            raise ValueError(f"Unexpected X5 variant: {variant_name}")

        split_predictions = {
            "validation": predictions_from_scores(expert_rows["validation"], validation_scores, ratt_module, x1_module),
            "test": predictions_from_scores(expert_rows["test"], test_scores, ratt_module, x1_module),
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

        metrics = ratt_module.compute_metrics(split_predictions, variant_dir, save_predictions=False, include_train=False)
        x1_module.write_prediction_csv(split_predictions["validation"], variant_dir / "final_validation_predictions.csv")
        x1_module.write_prediction_csv(split_predictions["test"], variant_dir / "final_test_predictions.csv")
        shutil.copy2(args.base_model_dir / "validation_ratt_predictions.csv", variant_dir / "validation_ratt_predictions.csv")
        shutil.copy2(args.base_model_dir / "test_ratt_predictions.csv", variant_dir / "test_ratt_predictions.csv")
        (variant_dir / "stacker_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

        run_summary = {
            "script": SCRIPT_NAME,
            "variant_name": variant_name,
            "feature_names": feature_names,
            "feature_count": len(feature_names),
            "context_cache_path": str(context_cache_path),
            "x1_model_dir": str(args.x1_model_dir),
            "x2_model_dir": str(args.x2_model_dir),
            "x3_model_dir": str(args.x3_model_dir),
            "fit_split": "validation",
            "fit_summary": fit_summary,
            "training_row_weights": train_weight_summary,
            "calibration": calibration_summary,
            "validation_average_precision": metrics["validation"]["average_precision"],
            "test_average_precision": metrics["test"]["average_precision"],
            "validation_top_0.1pct_precision": metrics["validation"]["top_slices"]["top_0.1pct"]["precision"],
            "test_top_0.1pct_precision": metrics["test"]["top_slices"]["top_0.1pct"]["precision"],
            "validation_f1_at_0.5": x3_module.f1_value(metrics, "validation", "probability_threshold_0_5"),
            "test_f1_at_0.5": x3_module.f1_value(metrics, "test", "probability_threshold_0_5"),
            "model_summary": model_summary,
        }
        (variant_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")
        summary_rows.append(x3_module.summary_row(variant_name, "exploratory", metrics))

    x3_module.write_summary_csv(summary_rows, output_dir / "probe_summary.csv")
    write_report(summary_rows=summary_rows, selected_variants=selected_variants, output_path=output_dir / "probe_report.md")

    print("X5 three-expert probe completed.")
    for row in sorted(summary_rows, key=lambda item: float(item["test_average_precision"]), reverse=True):
        print(
            f"{row['row_name']}: test AP={row['test_average_precision']}, "
            f"test top0.1={row['test_top_0.1pct_precision']}, test F1@0.5={row['test_f1_at_0.5']}"
        )


if __name__ == "__main__":
    main()
