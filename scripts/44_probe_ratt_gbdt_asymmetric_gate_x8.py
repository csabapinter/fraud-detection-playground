from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import shutil
import sys
from pathlib import Path
from types import ModuleType


DEFAULT_BASE_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10")
DEFAULT_OFFICIAL_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated")
DEFAULT_X1_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x1_context_combiner_probe_iter2_core_ablations/core_no_cold_start")
DEFAULT_X3_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x3_history_encoder_probe_iter5_pair_active_repair_cold050/core_history_set")
DEFAULT_GATE_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x3_anchor_gate_probe_iter1_biasm2/core_history_set_gate_x3_current")
DEFAULT_X4_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x4_structured_router_probe_iter1/bucket_signed_gap")
DEFAULT_X5_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x5_three_expert_probe_iter2_calibrated/scores_with_gaps")
DEFAULT_X6_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x6_same_pair_encoder_probe_iter1/core_history_recency_mix")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/ratt_gbdt_exp_x8_asymmetric_gate_probe_iter1")

RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
X1_SCRIPT_PATH = Path("scripts/30_probe_ratt_gbdt_context_combiner_x1.py")
X3_SCRIPT_PATH = Path("scripts/33_probe_ratt_gbdt_history_encoder_x3.py")
SCRIPT_NAME = "scripts/44_probe_ratt_gbdt_asymmetric_gate_x8.py"

PAIR_HISTORY_BUCKETS = ("0", "1", "2_5", "6_20", "gt_20")
VARIANT_ORDER = (
    "dual_depth_only",
    "dual_signed_gap",
    "dual_signed_gap_piecewise",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Probe X8 asymmetric admission-router variants that keep the X1 anchor "
            "but use separate gates for positive and negative X3 deltas."
        )
    )
    parser.add_argument("--base-model-dir", type=Path, default=DEFAULT_BASE_MODEL_DIR)
    parser.add_argument("--official-model-dir", type=Path, default=DEFAULT_OFFICIAL_MODEL_DIR)
    parser.add_argument("--x1-reference-dir", type=Path, default=DEFAULT_X1_REFERENCE_DIR)
    parser.add_argument("--x3-reference-dir", type=Path, default=DEFAULT_X3_REFERENCE_DIR)
    parser.add_argument("--gate-reference-dir", type=Path, default=DEFAULT_GATE_REFERENCE_DIR)
    parser.add_argument("--x4-reference-dir", type=Path, default=DEFAULT_X4_REFERENCE_DIR)
    parser.add_argument("--x5-reference-dir", type=Path, default=DEFAULT_X5_REFERENCE_DIR)
    parser.add_argument("--x6-reference-dir", type=Path, default=DEFAULT_X6_REFERENCE_DIR)
    parser.add_argument("--context-cache-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--variant",
        action="append",
        choices=VARIANT_ORDER,
        default=[],
        help="Asymmetric-router variant to run. Defaults to all declared variants.",
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--l2", type=float, default=0.01)
    parser.add_argument("--positive-gate-init-bias", type=float, default=-2.5)
    parser.add_argument("--negative-gate-init-bias", type=float, default=-1.5)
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
    parser.add_argument("--max-validation-rows", type=int, default=None)
    parser.add_argument("--max-test-rows", type=int, default=None)
    parser.add_argument(
        "--calibrate-validation-best-f1-to-half",
        action="store_true",
        help=(
            "Apply the same intercept-only threshold refresh used elsewhere so the "
            "validation-best F1 threshold becomes probability 0.5."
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


def pair_history_bucket(log_prior_tx_count: float, has_prior_pair: float) -> str:
    if has_prior_pair < 0.5:
        return "0"
    approx_count = max(1, int(round(math.expm1(float(log_prior_tx_count)))))
    if approx_count == 1:
        return "1"
    if 2 <= approx_count <= 5:
        return "2_5"
    if 6 <= approx_count <= 20:
        return "6_20"
    return "gt_20"


def router_feature_names(variant_name: str) -> list[str]:
    names = [
        "has_prior_pair",
        "cold_start_flag",
        "pair_log_prior_tx_count",
        "pair_log_active_day_count",
        *[f"bucket_{bucket}" for bucket in PAIR_HISTORY_BUCKETS],
    ]
    if variant_name == "dual_depth_only":
        return names
    names.extend(
        [
            "anchor_score",
            "candidate_score",
            "candidate_delta_pos",
            "candidate_delta_neg",
            "candidate_delta_abs",
        ]
    )
    if variant_name == "dual_signed_gap":
        return names
    if variant_name == "dual_signed_gap_piecewise":
        for bucket in PAIR_HISTORY_BUCKETS:
            names.append(f"candidate_delta_pos_x_bucket_{bucket}")
            names.append(f"candidate_delta_neg_x_bucket_{bucket}")
        return names
    raise ValueError(f"Unexpected variant: {variant_name}")


def build_router_row(
    *,
    row: object,
    anchor_score: float,
    candidate_score: float,
    variant_name: str,
) -> list[float]:
    feature_values = row.feature_values
    has_prior_pair = float(feature_values["has_prior_pair"])
    cold_start_flag = float(feature_values["cold_start_flag"])
    pair_log_prior_tx_count = float(feature_values["pair_log_prior_tx_count"])
    pair_log_active_day_count = float(feature_values["pair_log_active_day_count"])
    bucket = pair_history_bucket(pair_log_prior_tx_count, has_prior_pair)
    candidate_delta = candidate_score - anchor_score
    candidate_delta_pos = max(0.0, candidate_delta)
    candidate_delta_neg = max(0.0, -candidate_delta)

    values = [
        has_prior_pair,
        cold_start_flag,
        pair_log_prior_tx_count,
        pair_log_active_day_count,
        *[1.0 if bucket == candidate_bucket else 0.0 for candidate_bucket in PAIR_HISTORY_BUCKETS],
    ]
    if variant_name == "dual_depth_only":
        return values

    values.extend(
        [
            anchor_score,
            candidate_score,
            candidate_delta_pos,
            candidate_delta_neg,
            abs(candidate_delta),
        ]
    )
    if variant_name == "dual_signed_gap":
        return values

    if variant_name == "dual_signed_gap_piecewise":
        for candidate_bucket in PAIR_HISTORY_BUCKETS:
            bucket_indicator = 1.0 if bucket == candidate_bucket else 0.0
            values.append(candidate_delta_pos * bucket_indicator)
            values.append(candidate_delta_neg * bucket_indicator)
        return values
    raise ValueError(f"Unexpected variant: {variant_name}")


def load_score_map(model_dir: Path, split_name: str, ratt_module: ModuleType, x1_module: ModuleType) -> dict[str, float]:
    predictions = x1_module.load_metric_predictions(model_dir, split_name, ratt_module)
    return {prediction.tx_id: float(prediction.score) for prediction in predictions}


def build_router_matrix(
    *,
    rows: list[object],
    anchor_scores_by_tx_id: dict[str, float],
    candidate_scores_by_tx_id: dict[str, float],
    variant_name: str,
) -> tuple[list[list[float]], list[int], list[float], list[float], list[float], list[str]]:
    feature_names = router_feature_names(variant_name)
    matrix: list[list[float]] = []
    labels: list[int] = []
    anchor_scores: list[float] = []
    candidate_delta_pos: list[float] = []
    candidate_delta_neg: list[float] = []
    for row in rows:
        anchor_score = anchor_scores_by_tx_id.get(row.tx_id)
        candidate_score = candidate_scores_by_tx_id.get(row.tx_id)
        if anchor_score is None:
            raise ValueError(f"Missing X1 anchor score for tx_id={row.tx_id}")
        if candidate_score is None:
            raise ValueError(f"Missing X3 candidate score for tx_id={row.tx_id}")
        candidate_delta = candidate_score - anchor_score
        matrix.append(
            build_router_row(
                row=row,
                anchor_score=anchor_score,
                candidate_score=candidate_score,
                variant_name=variant_name,
            )
        )
        labels.append(int(row.label))
        anchor_scores.append(anchor_score)
        candidate_delta_pos.append(max(0.0, candidate_delta))
        candidate_delta_neg.append(max(0.0, -candidate_delta))
    return matrix, labels, anchor_scores, candidate_delta_pos, candidate_delta_neg, feature_names


def fit_standardization(matrix: list[list[float]]) -> tuple[list[float], list[float]]:
    if not matrix:
        return [], []
    means: list[float] = []
    stds: list[float] = []
    column_count = len(matrix[0])
    for column_index in range(column_count):
        values = [row[column_index] for row in matrix]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        stddev = math.sqrt(variance)
        means.append(mean)
        stds.append(1.0 if stddev < 1e-12 else stddev)
    return means, stds


def apply_standardization(matrix: list[list[float]], means: list[float], stds: list[float]) -> list[list[float]]:
    return [
        [
            (row[column_index] - means[column_index]) / stds[column_index]
            for column_index in range(len(row))
        ]
        for row in matrix
    ]


def build_batches(total_count: int, batch_size: int, rng: random.Random) -> list[list[int]]:
    indices = list(range(total_count))
    rng.shuffle(indices)
    return [indices[start : start + batch_size] for start in range(0, total_count, batch_size)]


def fit_asymmetric_router(
    *,
    feature_matrix: list[list[float]],
    labels: list[int],
    anchor_scores: list[float],
    candidate_delta_pos: list[float],
    candidate_delta_neg: list[float],
    row_weights: list[float],
    args: argparse.Namespace,
    ratt_module: ModuleType,
) -> tuple[dict[str, object], dict[str, object]]:
    ratt_module.require_torch()
    torch = ratt_module.torch
    assert torch is not None

    random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    rng = random.Random(args.random_seed)

    device = torch.device("cpu")
    if args.device == "auto" and torch.cuda.is_available():
        device = torch.device("cuda")

    means, stds = fit_standardization(feature_matrix)
    standardized = apply_standardization(feature_matrix, means, stds)
    x_tensor = torch.tensor(standardized, dtype=torch.float32, device=device)
    anchor_tensor = torch.tensor(anchor_scores, dtype=torch.float32, device=device)
    delta_pos_tensor = torch.tensor(candidate_delta_pos, dtype=torch.float32, device=device)
    delta_neg_tensor = torch.tensor(candidate_delta_neg, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(labels, dtype=torch.float32, device=device)
    row_weight_tensor = torch.tensor(row_weights, dtype=torch.float32, device=device)
    positive_count = max(1, sum(labels))
    negative_count = max(1, len(labels) - positive_count)
    pos_weight = torch.tensor([negative_count / positive_count], dtype=torch.float32, device=device)

    positive_weights = torch.zeros(x_tensor.shape[1], dtype=torch.float32, device=device, requires_grad=True)
    negative_weights = torch.zeros(x_tensor.shape[1], dtype=torch.float32, device=device, requires_grad=True)
    positive_bias = torch.tensor([args.positive_gate_init_bias], dtype=torch.float32, device=device, requires_grad=True)
    negative_bias = torch.tensor([args.negative_gate_init_bias], dtype=torch.float32, device=device, requires_grad=True)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    optimizer = torch.optim.Adam(
        [positive_weights, negative_weights, positive_bias, negative_bias],
        lr=args.learning_rate,
        weight_decay=args.l2,
    )

    best_loss = float("inf")
    best_epoch = -1
    best_state: dict[str, object] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        epoch_loss = 0.0
        epoch_row_count = 0
        for batch_indices in build_batches(len(labels), args.batch_size, rng):
            batch_index_tensor = torch.tensor(batch_indices, dtype=torch.long, device=device)
            x_batch = x_tensor[batch_index_tensor]
            anchor_batch = anchor_tensor[batch_index_tensor]
            delta_pos_batch = delta_pos_tensor[batch_index_tensor]
            delta_neg_batch = delta_neg_tensor[batch_index_tensor]
            y_batch = y_tensor[batch_index_tensor]
            row_weight_batch = row_weight_tensor[batch_index_tensor]

            optimizer.zero_grad()
            positive_gate = torch.sigmoid(x_batch.matmul(positive_weights) + positive_bias)
            negative_gate = torch.sigmoid(x_batch.matmul(negative_weights) + negative_bias)
            logits = anchor_batch + positive_gate * delta_pos_batch - negative_gate * delta_neg_batch
            per_row_loss = criterion(logits, y_batch)
            loss = (per_row_loss * row_weight_batch).sum() / row_weight_batch.sum().clamp_min(1e-6)
            loss.backward()
            optimizer.step()

            batch_size = len(batch_indices)
            epoch_loss += float(loss.detach().cpu().item()) * batch_size
            epoch_row_count += batch_size

        average_loss = epoch_loss / max(1, epoch_row_count)
        if average_loss < best_loss - 1e-10:
            best_loss = average_loss
            best_epoch = epoch
            best_state = {
                "positive_weights": positive_weights.detach().cpu().clone(),
                "negative_weights": negative_weights.detach().cpu().clone(),
                "positive_bias": positive_bias.detach().cpu().clone(),
                "negative_bias": negative_bias.detach().cpu().clone(),
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break

    if best_state is None:
        raise RuntimeError("Failed to fit X8 asymmetric router.")

    fit_summary = {
        "best_epoch": best_epoch,
        "best_loss": best_loss,
        "fit_row_count": len(labels),
        "fit_positive_count": sum(labels),
        "fit_positive_class_weight": float(negative_count / positive_count),
        "training_row_weight_mean": float(sum(row_weights) / len(row_weights)) if row_weights else 0.0,
        "training_row_weight_max": float(max(row_weights)) if row_weights else 0.0,
        "device": str(device),
        "batch_size": args.batch_size,
        "positive_gate_init_bias": float(args.positive_gate_init_bias),
        "negative_gate_init_bias": float(args.negative_gate_init_bias),
    }
    model_bundle = {
        "positive_weights": best_state["positive_weights"],
        "negative_weights": best_state["negative_weights"],
        "positive_bias": best_state["positive_bias"],
        "negative_bias": best_state["negative_bias"],
        "means": means,
        "stds": stds,
    }
    return fit_summary, model_bundle


def score_asymmetric_router(
    *,
    feature_matrix: list[list[float]],
    anchor_scores: list[float],
    candidate_delta_pos: list[float],
    candidate_delta_neg: list[float],
    model_bundle: dict[str, object],
    args: argparse.Namespace,
    ratt_module: ModuleType,
) -> tuple[list[float], list[float], list[float]]:
    ratt_module.require_torch()
    torch = ratt_module.torch
    assert torch is not None

    device = torch.device("cpu")
    if args.device == "auto" and torch.cuda.is_available():
        device = torch.device("cuda")

    standardized = apply_standardization(
        feature_matrix,
        [float(value) for value in model_bundle["means"]],
        [float(value) for value in model_bundle["stds"]],
    )
    x_tensor = torch.tensor(standardized, dtype=torch.float32, device=device)
    anchor_tensor = torch.tensor(anchor_scores, dtype=torch.float32, device=device)
    delta_pos_tensor = torch.tensor(candidate_delta_pos, dtype=torch.float32, device=device)
    delta_neg_tensor = torch.tensor(candidate_delta_neg, dtype=torch.float32, device=device)
    positive_weights = model_bundle["positive_weights"].to(device)
    negative_weights = model_bundle["negative_weights"].to(device)
    positive_bias = model_bundle["positive_bias"].to(device)
    negative_bias = model_bundle["negative_bias"].to(device)

    scores: list[float] = []
    positive_gates: list[float] = []
    negative_gates: list[float] = []
    with torch.no_grad():
        for start in range(0, len(feature_matrix), args.batch_size):
            end = min(len(feature_matrix), start + args.batch_size)
            x_batch = x_tensor[start:end]
            anchor_batch = anchor_tensor[start:end]
            delta_pos_batch = delta_pos_tensor[start:end]
            delta_neg_batch = delta_neg_tensor[start:end]
            pos_gate = torch.sigmoid(x_batch.matmul(positive_weights) + positive_bias)
            neg_gate = torch.sigmoid(x_batch.matmul(negative_weights) + negative_bias)
            logits = anchor_batch + pos_gate * delta_pos_batch - neg_gate * delta_neg_batch
            scores.extend(float(value) for value in logits.detach().cpu().tolist())
            positive_gates.extend(float(value) for value in pos_gate.detach().cpu().tolist())
            negative_gates.extend(float(value) for value in neg_gate.detach().cpu().tolist())
    return scores, positive_gates, negative_gates


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def write_report(summary_rows: list[dict[str, object]], output_path: Path) -> None:
    exploratory_rows = [row for row in summary_rows if row["row_kind"] == "exploratory"]
    best_ap = max(exploratory_rows, key=lambda row: float(row["test_average_precision"])) if exploratory_rows else None
    best_top = max(exploratory_rows, key=lambda row: float(row["test_top_0.1pct_precision"])) if exploratory_rows else None
    lines = [
        "# X8 Asymmetric Admission Probe",
        "",
        "This probe keeps the X1 anchor and replaces the single admission gate",
        "with separate positive-delta and negative-delta gates over structured",
        "context and score-gap features.",
        "",
        "Exploratory-only status:",
        "",
        "- these results are for X8 admission learning only",
        "- same-window wins here do not change the official canonical line",
        "",
    ]
    if best_ap is not None:
        lines.append(f"- best exploratory test AP: `{best_ap['row_name']}` -> `{best_ap['test_average_precision']}`")
    if best_top is not None:
        lines.append(
            f"- best exploratory test top `0.1%` precision: `{best_top['row_name']}` -> `{best_top['test_top_0.1pct_precision']}`"
        )
    lines.extend(
        [
            "",
            "See `probe_summary.csv` and per-run subdirectories for exact outputs.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    require_file(RATT_SCRIPT_PATH)
    require_file(X1_SCRIPT_PATH)
    require_file(X3_SCRIPT_PATH)
    require_file(args.base_model_dir / "validation_ratt_predictions.csv")
    require_file(args.base_model_dir / "test_ratt_predictions.csv")
    require_file(args.official_model_dir / "final_validation_predictions.csv")
    require_file(args.official_model_dir / "final_test_predictions.csv")
    require_file(args.x1_reference_dir / "final_validation_predictions.csv")
    require_file(args.x1_reference_dir / "final_test_predictions.csv")
    require_file(args.x3_reference_dir / "final_validation_predictions.csv")
    require_file(args.x3_reference_dir / "final_test_predictions.csv")
    require_file(args.gate_reference_dir / "final_validation_predictions.csv")
    require_file(args.gate_reference_dir / "final_test_predictions.csv")
    require_file(args.x4_reference_dir / "final_validation_predictions.csv")
    require_file(args.x4_reference_dir / "final_test_predictions.csv")
    require_file(args.x5_reference_dir / "final_validation_predictions.csv")
    require_file(args.x5_reference_dir / "final_test_predictions.csv")
    require_file(args.x6_reference_dir / "final_validation_predictions.csv")
    require_file(args.x6_reference_dir / "final_test_predictions.csv")

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_x8_asymmetric_gate")
    x1_module = load_module(X1_SCRIPT_PATH, "x1_context_combiner_x8_asymmetric_gate")
    x3_module = load_module(X3_SCRIPT_PATH, "x3_history_encoder_x8_asymmetric_gate")

    context_cache_path = args.context_cache_path or x1_module.default_context_cache_path(args.base_model_dir)
    require_file(context_cache_path)
    rows_by_split = x1_module.load_context_cache(context_cache_path)
    validation_rows = rows_by_split["validation"]
    test_rows = rows_by_split["test"]
    if args.max_validation_rows is not None:
        validation_rows = validation_rows[: args.max_validation_rows]
    if args.max_test_rows is not None:
        test_rows = test_rows[: args.max_test_rows]

    reference_predictions = {
        "official_canonical_w090": {
            "validation": x1_module.load_metric_predictions(args.official_model_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.official_model_dir, "test", ratt_module),
        },
        "x1_core_no_cold_start": {
            "validation": x1_module.load_metric_predictions(args.x1_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x1_reference_dir, "test", ratt_module),
        },
        "x3_core_history_set_current_best": {
            "validation": x1_module.load_metric_predictions(args.x3_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x3_reference_dir, "test", ratt_module),
        },
        "x3_anchor_gate_current_leader": {
            "validation": x1_module.load_metric_predictions(args.gate_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.gate_reference_dir, "test", ratt_module),
        },
        "x4_bucket_signed_gap": {
            "validation": x1_module.load_metric_predictions(args.x4_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x4_reference_dir, "test", ratt_module),
        },
        "x5_scores_with_gaps": {
            "validation": x1_module.load_metric_predictions(args.x5_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x5_reference_dir, "test", ratt_module),
        },
        "x6_core_history_recency_mix": {
            "validation": x1_module.load_metric_predictions(args.x6_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x6_reference_dir, "test", ratt_module),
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

    anchor_scores_validation = load_score_map(args.x1_reference_dir, "validation", ratt_module, x1_module)
    anchor_scores_test = load_score_map(args.x1_reference_dir, "test", ratt_module, x1_module)
    candidate_scores_validation = load_score_map(args.x3_reference_dir, "validation", ratt_module, x1_module)
    candidate_scores_test = load_score_map(args.x3_reference_dir, "test", ratt_module, x1_module)

    variants = args.variant or list(VARIANT_ORDER)
    train_row_weights, train_weight_summary = x3_module.build_training_row_weights(validation_rows, args)
    for variant_name in variants:
        feature_matrix_validation, train_labels, anchor_validation, candidate_delta_pos_validation, candidate_delta_neg_validation, feature_names = build_router_matrix(
            rows=validation_rows,
            anchor_scores_by_tx_id=anchor_scores_validation,
            candidate_scores_by_tx_id=candidate_scores_validation,
            variant_name=variant_name,
        )
        feature_matrix_test, _test_labels, anchor_test, candidate_delta_pos_test, candidate_delta_neg_test, _ = build_router_matrix(
            rows=test_rows,
            anchor_scores_by_tx_id=anchor_scores_test,
            candidate_scores_by_tx_id=candidate_scores_test,
            variant_name=variant_name,
        )

        variant_dir = output_dir / variant_name
        variant_dir.mkdir(parents=True, exist_ok=True)
        fit_summary, model_bundle = fit_asymmetric_router(
            feature_matrix=feature_matrix_validation,
            labels=train_labels,
            anchor_scores=anchor_validation,
            candidate_delta_pos=candidate_delta_pos_validation,
            candidate_delta_neg=candidate_delta_neg_validation,
            row_weights=train_row_weights,
            args=args,
            ratt_module=ratt_module,
        )
        validation_scores, validation_positive_gates, validation_negative_gates = score_asymmetric_router(
            feature_matrix=feature_matrix_validation,
            anchor_scores=anchor_validation,
            candidate_delta_pos=candidate_delta_pos_validation,
            candidate_delta_neg=candidate_delta_neg_validation,
            model_bundle=model_bundle,
            args=args,
            ratt_module=ratt_module,
        )
        test_scores, test_positive_gates, test_negative_gates = score_asymmetric_router(
            feature_matrix=feature_matrix_test,
            anchor_scores=anchor_test,
            candidate_delta_pos=candidate_delta_pos_test,
            candidate_delta_neg=candidate_delta_neg_test,
            model_bundle=model_bundle,
            args=args,
            ratt_module=ratt_module,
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

        positive_weight_map = {
            feature_name: float(weight)
            for feature_name, weight in zip(feature_names, model_bundle["positive_weights"].detach().cpu().tolist())
        }
        negative_weight_map = {
            feature_name: float(weight)
            for feature_name, weight in zip(feature_names, model_bundle["negative_weights"].detach().cpu().tolist())
        }
        run_summary = {
            "script": SCRIPT_NAME,
            "variant_name": variant_name,
            "feature_names": feature_names,
            "feature_count": len(feature_names),
            "context_cache_path": str(context_cache_path),
            "anchor_reference_dir": str(args.x1_reference_dir),
            "x3_candidate_dir": str(args.x3_reference_dir),
            "gate_reference_dir": str(args.gate_reference_dir),
            "x4_reference_dir": str(args.x4_reference_dir),
            "x5_reference_dir": str(args.x5_reference_dir),
            "x6_reference_dir": str(args.x6_reference_dir),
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
            "validation_positive_gate_mean": mean(validation_positive_gates),
            "test_positive_gate_mean": mean(test_positive_gates),
            "validation_negative_gate_mean": mean(validation_negative_gates),
            "test_negative_gate_mean": mean(test_negative_gates),
            "validation_positive_gate_min": min(validation_positive_gates) if validation_positive_gates else 0.0,
            "validation_positive_gate_max": max(validation_positive_gates) if validation_positive_gates else 0.0,
            "test_positive_gate_min": min(test_positive_gates) if test_positive_gates else 0.0,
            "test_positive_gate_max": max(test_positive_gates) if test_positive_gates else 0.0,
            "validation_negative_gate_min": min(validation_negative_gates) if validation_negative_gates else 0.0,
            "validation_negative_gate_max": max(validation_negative_gates) if validation_negative_gates else 0.0,
            "test_negative_gate_min": min(test_negative_gates) if test_negative_gates else 0.0,
            "test_negative_gate_max": max(test_negative_gates) if test_negative_gates else 0.0,
            "positive_router_weights": positive_weight_map,
            "negative_router_weights": negative_weight_map,
            "positive_router_bias": float(model_bundle["positive_bias"].detach().cpu().item()),
            "negative_router_bias": float(model_bundle["negative_bias"].detach().cpu().item()),
            "router_feature_means": [float(value) for value in model_bundle["means"]],
            "router_feature_stds": [float(value) for value in model_bundle["stds"]],
        }
        (variant_dir / "stacker_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        (variant_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")
        ratt_module.torch.save(
            {
                "variant_name": variant_name,
                "feature_names": feature_names,
                "positive_weights": model_bundle["positive_weights"].detach().cpu().clone(),
                "negative_weights": model_bundle["negative_weights"].detach().cpu().clone(),
                "positive_bias": model_bundle["positive_bias"].detach().cpu().clone(),
                "negative_bias": model_bundle["negative_bias"].detach().cpu().clone(),
                "means": [float(value) for value in model_bundle["means"]],
                "stds": [float(value) for value in model_bundle["stds"]],
                "anchor_reference_dir": str(args.x1_reference_dir),
                "x3_candidate_dir": str(args.x3_reference_dir),
                "gate_reference_dir": str(args.gate_reference_dir),
                "positive_gate_init_bias": float(args.positive_gate_init_bias),
                "negative_gate_init_bias": float(args.negative_gate_init_bias),
            },
            variant_dir / "model.pt",
        )
        summary_rows.append(x3_module.summary_row(variant_name, "exploratory", metrics))

    x3_module.write_summary_csv(summary_rows, output_dir / "probe_summary.csv")
    write_report(summary_rows, output_dir / "probe_report.md")

    print("X8 asymmetric admission probe completed.")
    for row in sorted(summary_rows, key=lambda item: float(item["test_average_precision"]), reverse=True):
        print(
            f"{row['row_name']}: test AP={row['test_average_precision']}, "
            f"test top0.1={row['test_top_0.1pct_precision']}, test F1@0.5={row['test_f1_at_0.5']}"
        )


if __name__ == "__main__":
    main()
