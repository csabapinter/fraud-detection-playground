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
DEFAULT_X2_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x2_pairwise_ranker_probe_iter3_core_hybrid_uniform/core_no_cold_start__pairwise_hybrid_uniform")
DEFAULT_X3_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x3_history_encoder_probe_iter5_pair_active_repair_cold050/core_history_set")
DEFAULT_X3_GATE_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x3_anchor_gate_probe_iter1_biasm2/core_history_set_gate_x3_current")
DEFAULT_X5_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x5_three_expert_probe_iter2_calibrated/scores_with_gaps")
DEFAULT_X8_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x8_asymmetric_gate_probe_iter1/dual_signed_gap")
DEFAULT_X9_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x9_recency_gate_probe_iter1/core_history_set_gate_x9_recency_stats")
DEFAULT_X10_REFERENCE_DIR = Path(
    "data/7_modeling/ratt_gbdt_exp_x10_conditional_third_expert_probe_iter1/"
    "core_history_set_gate_x10_x2_support_gap_router"
)
DEFAULT_X11_REFERENCE_DIR = Path(
    "data/7_modeling/ratt_gbdt_exp_x11_dual_timescale_same_pair_probe_iter1/"
    "core_history_recent_old_set_gate_x3"
)
DEFAULT_RETRIEVAL_INDEX_DIR = Path("data/8_graph_export/ratt_retrieval_index_v1_official_full")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/ratt_gbdt_exp_x12_constrained_router_probe_iter1")

RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
X1_SCRIPT_PATH = Path("scripts/30_probe_ratt_gbdt_context_combiner_x1.py")
X3_SCRIPT_PATH = Path("scripts/33_probe_ratt_gbdt_history_encoder_x3.py")
SCRIPT_NAME = "scripts/51_probe_ratt_gbdt_constrained_router_x12.py"

VARIANT_ORDER = (
    "full_router",
    "full_disagreement",
    "no_x2",
    "no_timescale",
    "no_recency",
)
RECENCY_SCORE_INDEX = 5
RECENT_THRESHOLD = 0.50
VERY_RECENT_THRESHOLD = 0.80


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Probe X12 constrained multi-regime routers by combining the strongest "
            "Phase III gate lessons inside one bounded asymmetric anchored shell."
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
    parser.add_argument("--x10-reference-dir", type=Path, default=DEFAULT_X10_REFERENCE_DIR)
    parser.add_argument("--x11-reference-dir", type=Path, default=DEFAULT_X11_REFERENCE_DIR)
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
        help="X12 variant to run. Defaults to all declared variants.",
    )
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--l2", type=float, default=0.0001)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--base-hidden-dim", type=int, default=16)
    parser.add_argument("--event-hidden-dim", type=int, default=16)
    parser.add_argument("--positive-gate-init-bias", type=float, default=-4.0)
    parser.add_argument("--negative-gate-init-bias", type=float, default=-1.5)
    parser.add_argument("--same-pair-k", type=int, default=6)
    parser.add_argument("--same-source-k", type=int, default=0)
    parser.add_argument("--analog-k", type=int, default=0)
    parser.add_argument("--same-pair-history-cap", type=int, default=64)
    parser.add_argument("--same-source-history-cap", type=int, default=96)
    parser.add_argument("--analog-history-cap", type=int, default=96)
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


def variant_config(variant_name: str) -> dict[str, object]:
    if variant_name == "full_router":
        return {"x2_kind": "router", "use_recency": True, "use_dual_timescale": True}
    if variant_name == "full_disagreement":
        return {"x2_kind": "disagreement", "use_recency": True, "use_dual_timescale": True}
    if variant_name == "no_x2":
        return {"x2_kind": "none", "use_recency": True, "use_dual_timescale": True}
    if variant_name == "no_timescale":
        return {"x2_kind": "disagreement", "use_recency": True, "use_dual_timescale": False}
    if variant_name == "no_recency":
        return {"x2_kind": "disagreement", "use_recency": False, "use_dual_timescale": True}
    raise ValueError(f"Unexpected X12 variant: {variant_name}")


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


def x2_extra_feature_names(kind: str) -> list[str]:
    if kind == "none":
        return []
    support_names = [
        "x2_minus_x1_x_support_mid",
        "x2_minus_x3_x_support_mid",
        "x2_minus_x1_x_support_deep",
        "x2_minus_x3_x_support_deep",
    ]
    raw_gap_names = [
        "x2_logit",
        "x2_minus_x1_logit",
        "x2_minus_x3_logit",
        "abs_x2_minus_x1_logit",
        "abs_x2_minus_x3_logit",
        "abs_x3_minus_x1_logit",
    ]
    if kind == "router":
        return support_names + raw_gap_names
    if kind == "disagreement":
        return support_names + raw_gap_names + [
            "x2_minus_x1_x_abs_x3_minus_x1",
            "x2_minus_x3_x_abs_x3_minus_x1",
            "x2_minus_x1_x_pair_log_active_day_count",
            "x2_minus_x3_x_pair_log_active_day_count",
        ]
    raise ValueError(f"Unexpected X12 x2 feature kind: {kind}")


def x2_extra_feature_values(
    *,
    row: object,
    x1_score: float,
    x2_score: float,
    x3_score: float,
    x2_kind: str,
) -> list[float]:
    if x2_kind == "none":
        return []
    support_mid_flag, support_deep_flag = support_flags(row)
    x2_minus_x1 = float(x2_score - x1_score)
    x2_minus_x3 = float(x2_score - x3_score)
    abs_x3_minus_x1 = abs(float(x3_score - x1_score))
    pair_log_active_day_count = float(row.feature_values["pair_log_active_day_count"])

    values = [
        x2_minus_x1 * support_mid_flag,
        x2_minus_x3 * support_mid_flag,
        x2_minus_x1 * support_deep_flag,
        x2_minus_x3 * support_deep_flag,
        float(x2_score),
        x2_minus_x1,
        x2_minus_x3,
        abs(x2_minus_x1),
        abs(x2_minus_x3),
        abs_x3_minus_x1,
    ]
    if x2_kind == "router":
        return values
    if x2_kind == "disagreement":
        values.extend(
            [
                x2_minus_x1 * abs_x3_minus_x1,
                x2_minus_x3 * abs_x3_minus_x1,
                x2_minus_x1 * pair_log_active_day_count,
                x2_minus_x3 * pair_log_active_day_count,
            ]
        )
        return values
    raise ValueError(f"Unexpected X12 x2 feature kind: {x2_kind}")


def x12_feature_names(variant_name: str) -> list[str]:
    config = variant_config(variant_name)
    common = list(
        (
            "support_mid_flag",
            "support_deep_flag",
            "candidate_delta_pos_x_support_mid",
            "candidate_delta_neg_x_support_mid",
            "candidate_delta_pos_x_support_deep",
            "candidate_delta_neg_x_support_deep",
        )
    )
    return common + x2_extra_feature_names(str(config["x2_kind"]))


def build_x12_base_matrix(
    rows: list[object],
    *,
    x1_scores_by_tx_id: dict[str, float],
    x2_scores_by_tx_id: dict[str, float],
    x3_scores_by_tx_id: dict[str, float],
    variant_name: str,
    x1_module: ModuleType,
) -> tuple[list[list[float]], list[int], list[float], list[float], list[float], list[str]]:
    base_feature_names = list(x1_module.variant_feature_names("core_no_cold_start"))
    base_matrix, labels = x1_module.build_design_matrix(rows, base_feature_names)
    extra_feature_names = x12_feature_names(variant_name)
    full_feature_names = base_feature_names + extra_feature_names + [
        "x1_anchor_score",
        "x3_candidate_score",
        "x3_candidate_delta_pos",
        "x3_candidate_delta_neg",
        "x3_candidate_delta_abs",
    ]
    config = variant_config(variant_name)

    anchor_scores: list[float] = []
    candidate_delta_pos: list[float] = []
    candidate_delta_neg: list[float] = []
    combined: list[list[float]] = []

    for row, feature_row in zip(rows, base_matrix):
        x1_score = x1_scores_by_tx_id.get(row.tx_id)
        x2_score = x2_scores_by_tx_id.get(row.tx_id)
        x3_score = x3_scores_by_tx_id.get(row.tx_id)
        if x1_score is None or x2_score is None or x3_score is None:
            raise ValueError(f"Missing X1/X2/X3 score join for tx_id={row.tx_id}")

        support_mid_flag, support_deep_flag = support_flags(row)
        candidate_delta = float(x3_score - x1_score)
        delta_pos = max(0.0, candidate_delta)
        delta_neg = max(0.0, -candidate_delta)
        extra_values = [
            support_mid_flag,
            support_deep_flag,
            delta_pos * support_mid_flag,
            delta_neg * support_mid_flag,
            delta_pos * support_deep_flag,
            delta_neg * support_deep_flag,
        ] + x2_extra_feature_values(
            row=row,
            x1_score=float(x1_score),
            x2_score=float(x2_score),
            x3_score=float(x3_score),
            x2_kind=str(config["x2_kind"]),
        )
        combined.append(feature_row + extra_values + [float(x1_score), float(x3_score), delta_pos, delta_neg, abs(candidate_delta)])
        anchor_scores.append(float(x1_score))
        candidate_delta_pos.append(delta_pos)
        candidate_delta_neg.append(delta_neg)
    return combined, labels, anchor_scores, candidate_delta_pos, candidate_delta_neg, full_feature_names


def recency_summary_features(raw_history_features: object, history_mask: object, torch_module: object) -> object:
    recency_scores = raw_history_features[:, :, RECENCY_SCORE_INDEX].to(dtype=torch_module.float32)
    mask_float = history_mask.to(dtype=torch_module.float32)
    count = mask_float.sum(dim=1, keepdim=True).clamp_min(1.0)
    recency_mean = (recency_scores * mask_float).sum(dim=1, keepdim=True) / count

    masked_recency = recency_scores.masked_fill(~history_mask, -1e9)
    recency_max = masked_recency.max(dim=1).values.unsqueeze(-1)
    empty_rows = ~history_mask.any(dim=1)
    if empty_rows.any():
        recency_max = recency_max.clone()
        recency_max[empty_rows] = 0.0

    recent_share = ((recency_scores >= RECENT_THRESHOLD).to(dtype=torch_module.float32) * mask_float).sum(dim=1, keepdim=True) / count
    very_recent_share = ((recency_scores >= VERY_RECENT_THRESHOLD).to(dtype=torch_module.float32) * mask_float).sum(dim=1, keepdim=True) / count
    return torch_module.cat([recency_mean, recency_max, recent_share, very_recent_share], dim=1)


def masked_mean_pool(event_repr: object, mask: object, torch_module: object) -> object:
    mask_float = mask.to(dtype=event_repr.dtype).unsqueeze(-1)
    summed = (event_repr * mask_float).sum(dim=1)
    denom = mask_float.sum(dim=1).clamp_min(1.0)
    return summed / denom


def x12_model_factory(
    *,
    variant_name: str,
    base_input_dim: int,
    event_input_dim: int,
    args: argparse.Namespace,
    x3_module: ModuleType,
    torch_module: object,
) -> object:
    nn = torch_module.nn
    functional = torch_module.nn.functional
    config = variant_config(variant_name)
    use_recency = bool(config["use_recency"])
    use_dual_timescale = bool(config["use_dual_timescale"])

    class ConstrainedRouterModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_encoder = nn.Sequential(
                nn.Linear(base_input_dim, args.base_hidden_dim),
                nn.ReLU(),
                nn.Dropout(args.dropout),
                nn.Linear(args.base_hidden_dim, args.base_hidden_dim),
                nn.ReLU(),
            )
            self.event_encoder = nn.Sequential(
                nn.Linear(event_input_dim, args.event_hidden_dim),
                nn.ReLU(),
                nn.Dropout(args.dropout),
                nn.Linear(args.event_hidden_dim, args.event_hidden_dim),
                nn.ReLU(),
            )
            pooled_dim = args.event_hidden_dim * 2
            if use_dual_timescale:
                pooled_dim += args.event_hidden_dim * 4
            recency_dim = 4 if use_recency else 0
            trunk_input_dim = base_input_dim + args.base_hidden_dim + pooled_dim + 4 + recency_dim
            self.output_trunk = nn.Sequential(
                nn.Linear(trunk_input_dim, args.base_hidden_dim * 2),
                nn.ReLU(),
                nn.Dropout(args.dropout),
            )
            self.positive_head = nn.Linear(args.base_hidden_dim * 2, 1)
            self.negative_head = nn.Linear(args.base_hidden_dim * 2, 1)
            nn.init.zeros_(self.positive_head.weight)
            nn.init.zeros_(self.negative_head.weight)
            nn.init.constant_(self.positive_head.bias, args.positive_gate_init_bias)
            nn.init.constant_(self.negative_head.bias, args.negative_gate_init_bias)

        def forward(
            self,
            base_features: object,
            history_features: object,
            history_mask: object,
            anchor_scores: object,
            candidate_delta_pos: object,
            candidate_delta_neg: object,
            raw_history_features: object | None = None,
        ) -> tuple[object, object, object]:
            base_repr = self.base_encoder(base_features)
            masked_history_features = history_features.masked_fill(~history_mask.unsqueeze(-1), 0.0)
            event_repr = self.event_encoder(masked_history_features)
            raw_features = masked_history_features if raw_history_features is None else raw_history_features
            raw_features = raw_features.masked_fill(~history_mask.unsqueeze(-1), 0.0)
            count_features = x3_module.history_count_features(raw_features, history_mask, torch_module)

            pooled_parts = [
                masked_mean_pool(event_repr, history_mask, torch_module),
                x3_module.masked_max(event_repr, history_mask, torch_module),
            ]

            if use_dual_timescale:
                recency_scores = raw_features[:, :, RECENCY_SCORE_INDEX].to(dtype=event_repr.dtype)
                recent_mask = history_mask & (recency_scores >= RECENT_THRESHOLD)
                old_mask = history_mask & ~recent_mask
                pooled_parts.extend(
                    [
                        masked_mean_pool(event_repr, recent_mask, torch_module),
                        x3_module.masked_max(event_repr, recent_mask, torch_module),
                        masked_mean_pool(event_repr, old_mask, torch_module),
                        x3_module.masked_max(event_repr, old_mask, torch_module),
                    ]
                )

            extra_parts = []
            if use_recency:
                extra_parts.append(recency_summary_features(raw_features, history_mask, torch_module))

            output_input = torch_module.cat([base_features, base_repr, *pooled_parts, count_features, *extra_parts], dim=1)
            trunk = self.output_trunk(output_input)
            positive_gate = functional.sigmoid(self.positive_head(trunk)).squeeze(-1)
            negative_gate = functional.sigmoid(self.negative_head(trunk)).squeeze(-1)
            logits = anchor_scores + positive_gate * candidate_delta_pos - negative_gate * candidate_delta_neg
            return logits, positive_gate, negative_gate

    return ConstrainedRouterModel()


def fit_x12_router(
    *,
    variant_name: str,
    base_train: list[list[float]],
    anchor_train: list[float],
    candidate_delta_pos_train: list[float],
    candidate_delta_neg_train: list[float],
    history_train: object,
    history_mask_train: object,
    labels: list[int],
    row_weights: list[float],
    args: argparse.Namespace,
    ratt_module: ModuleType,
    x3_module: ModuleType,
) -> tuple[dict[str, object], object, object, object, object, object]:
    torch = x3_module.x3_require_torch(ratt_module)
    x3_module.set_random_seeds(args, torch)
    device = x3_module.build_device(args, torch)

    base_means, base_stds = x3_module.fit_base_standardization(base_train)
    standardized_base = x3_module.apply_base_standardization(base_train, base_means, base_stds)
    base_tensor = torch.tensor(standardized_base, dtype=torch.float32)
    anchor_tensor = torch.tensor(anchor_train, dtype=torch.float32)
    delta_pos_tensor = torch.tensor(candidate_delta_pos_train, dtype=torch.float32)
    delta_neg_tensor = torch.tensor(candidate_delta_neg_train, dtype=torch.float32)
    label_tensor = torch.tensor(labels, dtype=torch.float32)
    row_weight_tensor = torch.tensor(row_weights, dtype=torch.float32)
    history_mean, history_std = x3_module.fit_history_standardization(history_train, history_mask_train, torch)

    model = x12_model_factory(
        variant_name=variant_name,
        base_input_dim=len(base_train[0]) if base_train else 0,
        event_input_dim=history_train.shape[2],
        args=args,
        x3_module=x3_module,
        torch_module=torch,
    ).to(device)

    positive_count = max(1, sum(labels))
    negative_count = max(1, len(labels) - positive_count)
    pos_weight = torch.tensor([negative_count / positive_count], dtype=torch.float32, device=device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.l2)
    rng = random.Random(args.random_seed)

    best_loss = float("inf")
    best_epoch = -1
    best_state: dict[str, object] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_row_count = 0
        for batch_indices in x3_module.build_batches(len(labels), args.batch_size, rng):
            batch_index_tensor = torch.tensor(batch_indices, dtype=torch.long)
            base_batch = base_tensor[batch_index_tensor].to(device)
            anchor_batch = anchor_tensor[batch_index_tensor].to(device)
            delta_pos_batch = delta_pos_tensor[batch_index_tensor].to(device)
            delta_neg_batch = delta_neg_tensor[batch_index_tensor].to(device)
            raw_history_batch = history_train[batch_index_tensor].to(device=device, dtype=torch.float32)
            history_batch = raw_history_batch.clone()
            mask_batch = history_mask_train[batch_index_tensor].to(device)
            label_batch = label_tensor[batch_index_tensor].to(device)
            row_weight_batch = row_weight_tensor[batch_index_tensor].to(device)

            history_batch = (history_batch - history_mean.to(device=device, dtype=torch.float32)) / history_std.to(
                device=device,
                dtype=torch.float32,
            )

            optimizer.zero_grad()
            history_batch = history_batch.masked_fill(~mask_batch.unsqueeze(-1), 0.0)
            logits, _positive_gate, _negative_gate = model(
                base_batch,
                history_batch,
                mask_batch,
                anchor_batch,
                delta_pos_batch,
                delta_neg_batch,
                raw_history_batch,
            )
            per_row_loss = criterion(logits, label_batch)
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
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break

    if best_state is None:
        raise RuntimeError("Failed to fit X12 constrained router.")

    model.load_state_dict(best_state)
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
        "variant_name": variant_name,
    }
    return (
        fit_summary,
        model.cpu(),
        torch.tensor(base_means, dtype=torch.float32),
        torch.tensor(base_stds, dtype=torch.float32),
        history_mean.detach().cpu().clone(),
        history_std.detach().cpu().clone(),
    )


def score_x12_router(
    *,
    variant_name: str,
    model: object,
    base_matrix: list[list[float]],
    anchor_scores: list[float],
    candidate_delta_pos: list[float],
    candidate_delta_neg: list[float],
    history_features: object,
    history_mask: object,
    base_means: object,
    base_stds: object,
    history_mean: object,
    history_std: object,
    args: argparse.Namespace,
    ratt_module: ModuleType,
    x3_module: ModuleType,
) -> tuple[list[float], list[float], list[float]]:
    torch = x3_module.x3_require_torch(ratt_module)
    device = x3_module.build_device(args, torch)
    model = model.to(device)
    model.eval()

    standardized_base = x3_module.apply_base_standardization(base_matrix, base_means.tolist(), base_stds.tolist())
    base_tensor = torch.tensor(standardized_base, dtype=torch.float32)
    anchor_tensor = torch.tensor(anchor_scores, dtype=torch.float32)
    delta_pos_tensor = torch.tensor(candidate_delta_pos, dtype=torch.float32)
    delta_neg_tensor = torch.tensor(candidate_delta_neg, dtype=torch.float32)
    scores: list[float] = []
    positive_gates: list[float] = []
    negative_gates: list[float] = []
    with torch.no_grad():
        for start in range(0, len(base_matrix), args.batch_size):
            end = min(len(base_matrix), start + args.batch_size)
            base_batch = base_tensor[start:end].to(device)
            anchor_batch = anchor_tensor[start:end].to(device)
            delta_pos_batch = delta_pos_tensor[start:end].to(device)
            delta_neg_batch = delta_neg_tensor[start:end].to(device)
            raw_history_batch = history_features[start:end].to(device=device, dtype=torch.float32)
            history_batch = raw_history_batch.clone()
            mask_batch = history_mask[start:end].to(device)
            history_batch = (history_batch - history_mean.to(device=device, dtype=torch.float32)) / history_std.to(
                device=device,
                dtype=torch.float32,
            )
            history_batch = history_batch.masked_fill(~mask_batch.unsqueeze(-1), 0.0)
            logits, positive_gate, negative_gate = model(
                base_batch,
                history_batch,
                mask_batch,
                anchor_batch,
                delta_pos_batch,
                delta_neg_batch,
                raw_history_batch,
            )
            scores.extend(float(value) for value in logits.detach().cpu().tolist())
            positive_gates.extend(float(value) for value in positive_gate.detach().cpu().tolist())
            negative_gates.extend(float(value) for value in negative_gate.detach().cpu().tolist())
    return scores, positive_gates, negative_gates


def write_report(summary_rows: list[dict[str, object]], output_path: Path) -> None:
    exploratory_rows = [row for row in summary_rows if row["row_kind"] == "exploratory"]
    best_ap = max(exploratory_rows, key=lambda row: float(row["test_average_precision"])) if exploratory_rows else None
    best_top = max(exploratory_rows, key=lambda row: float(row["test_top_0.1pct_precision"])) if exploratory_rows else None
    best_f1 = max(exploratory_rows, key=lambda row: float(row["test_f1_at_0.5"])) if exploratory_rows else None
    lines = [
        "# X12 Constrained Multi-Regime Router Probe",
        "",
        "This probe keeps the X1 anchor and current raw same-pair X3 expert, then",
        "builds a bounded asymmetric router that combines recency-aware context,",
        "dual-timescale same-pair structure, and conditional X2 specialist gaps.",
        "",
        "Exploratory-only status:",
        "",
        "- these results are for X12 synthesis learning only",
        "- same-window wins here do not change the official canonical line",
        "",
    ]
    if best_ap is not None:
        lines.append(f"- best exploratory test AP: `{best_ap['row_name']}` -> `{best_ap['test_average_precision']}`")
    if best_top is not None:
        lines.append(
            f"- best exploratory test top `0.1%` precision: `{best_top['row_name']}` -> `{best_top['test_top_0.1pct_precision']}`"
        )
    if best_f1 is not None:
        lines.append(f"- best exploratory test `F1@0.5`: `{best_f1['row_name']}` -> `{best_f1['test_f1_at_0.5']}`")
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
    require_file(args.x10_reference_dir / "final_validation_predictions.csv")
    require_file(args.x10_reference_dir / "final_test_predictions.csv")
    require_file(args.x11_reference_dir / "final_validation_predictions.csv")
    require_file(args.x11_reference_dir / "final_test_predictions.csv")
    require_file(args.retrieval_index_dir / "episodes.csv")

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_x12_probe")
    x1_module = load_module(X1_SCRIPT_PATH, "x1_context_combiner_x12_probe")
    x3_module = load_module(X3_SCRIPT_PATH, "x3_history_encoder_x12_probe")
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
        "x10_support_gap_router": {
            "validation": x1_module.load_metric_predictions(args.x10_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x10_reference_dir, "test", ratt_module),
        },
        "x11_recent_old_gate": {
            "validation": x1_module.load_metric_predictions(args.x11_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x11_reference_dir, "test", ratt_module),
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
    x2_scores_validation = load_score_map(args.x2_reference_dir, "validation", ratt_module, x1_module)
    x2_scores_test = load_score_map(args.x2_reference_dir, "test", ratt_module, x1_module)
    x3_scores_validation = load_score_map(args.x3_reference_dir, "validation", ratt_module, x1_module)
    x3_scores_test = load_score_map(args.x3_reference_dir, "test", ratt_module, x1_module)

    train_row_weights, train_weight_summary = x3_module.build_training_row_weights(validation_rows, args)
    variants = args.variant or list(VARIANT_ORDER)
    for variant_name in variants:
        variant_dir = output_dir / f"core_history_set_gate_x12_{variant_name}"
        variant_dir.mkdir(parents=True, exist_ok=True)

        base_validation, train_labels, anchor_validation, delta_pos_validation, delta_neg_validation, feature_names = build_x12_base_matrix(
            validation_rows,
            x1_scores_by_tx_id=anchor_scores_validation,
            x2_scores_by_tx_id=x2_scores_validation,
            x3_scores_by_tx_id=x3_scores_validation,
            variant_name=variant_name,
            x1_module=x1_module,
        )
        base_test, _test_labels, anchor_test, delta_pos_test, delta_neg_test, _ = build_x12_base_matrix(
            test_rows,
            x1_scores_by_tx_id=anchor_scores_test,
            x2_scores_by_tx_id=x2_scores_test,
            x3_scores_by_tx_id=x3_scores_test,
            variant_name=variant_name,
            x1_module=x1_module,
        )

        fit_summary, model, base_means, base_stds, history_mean, history_std = fit_x12_router(
            variant_name=variant_name,
            base_train=base_validation,
            anchor_train=anchor_validation,
            candidate_delta_pos_train=delta_pos_validation,
            candidate_delta_neg_train=delta_neg_validation,
            history_train=history_cache["validation_history_features"],
            history_mask_train=history_cache["validation_history_mask"],
            labels=train_labels,
            row_weights=train_row_weights,
            args=args,
            ratt_module=ratt_module,
            x3_module=x3_module,
        )
        validation_scores, validation_positive_gates, validation_negative_gates = score_x12_router(
            variant_name=variant_name,
            model=model,
            base_matrix=base_validation,
            anchor_scores=anchor_validation,
            candidate_delta_pos=delta_pos_validation,
            candidate_delta_neg=delta_neg_validation,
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
        test_scores, test_positive_gates, test_negative_gates = score_x12_router(
            variant_name=variant_name,
            model=model,
            base_matrix=base_test,
            anchor_scores=anchor_test,
            candidate_delta_pos=delta_pos_test,
            candidate_delta_neg=delta_neg_test,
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
                "positive_gate_init_bias": float(args.positive_gate_init_bias),
                "negative_gate_init_bias": float(args.negative_gate_init_bias),
                "x2_reference_dir": str(args.x2_reference_dir),
                "x3_candidate_dir": str(args.x3_reference_dir),
                "x11_reference_dir": str(args.x11_reference_dir),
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
            "x10_reference_dir": str(args.x10_reference_dir),
            "x11_reference_dir": str(args.x11_reference_dir),
            "fit_split": "validation",
            "fit_summary": fit_summary,
            "training_row_weights": train_weight_summary,
            "calibration": calibration_summary,
            "variant_config": variant_config(variant_name),
            "validation_average_precision": metrics["validation"]["average_precision"],
            "test_average_precision": metrics["test"]["average_precision"],
            "validation_top_0.1pct_precision": metrics["validation"]["top_slices"]["top_0.1pct"]["precision"],
            "test_top_0.1pct_precision": metrics["test"]["top_slices"]["top_0.1pct"]["precision"],
            "validation_f1_at_0.5": x3_module.f1_value(metrics, "validation", "probability_threshold_0_5"),
            "test_f1_at_0.5": x3_module.f1_value(metrics, "test", "probability_threshold_0_5"),
            "validation_positive_gate_mean": sum(validation_positive_gates) / len(validation_positive_gates) if validation_positive_gates else 0.0,
            "test_positive_gate_mean": sum(test_positive_gates) / len(test_positive_gates) if test_positive_gates else 0.0,
            "validation_negative_gate_mean": sum(validation_negative_gates) / len(validation_negative_gates) if validation_negative_gates else 0.0,
            "test_negative_gate_mean": sum(test_negative_gates) / len(test_negative_gates) if test_negative_gates else 0.0,
        }
        (variant_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")
        summary_rows.append(x3_module.summary_row(variant_dir.name, "exploratory", metrics))

    x3_module.write_summary_csv(summary_rows, output_dir / "probe_summary.csv")
    write_report(summary_rows, output_dir / "probe_report.md")

    print("X12 constrained multi-regime router probe completed.")
    for row in sorted(summary_rows, key=lambda item: float(item["test_average_precision"]), reverse=True):
        print(
            f"{row['row_name']}: test AP={row['test_average_precision']}, "
            f"test top0.1={row['test_top_0.1pct_precision']}, "
            f"test F1@0.5={row['test_f1_at_0.5']}"
        )


if __name__ == "__main__":
    main()
