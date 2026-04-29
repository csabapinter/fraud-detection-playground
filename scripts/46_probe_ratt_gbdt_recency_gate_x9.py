from __future__ import annotations

import argparse
import importlib.util
import json
import random
import shutil
import sys
from pathlib import Path
from types import ModuleType


DEFAULT_BASE_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10")
DEFAULT_OFFICIAL_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated")
DEFAULT_X1_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x1_context_combiner_probe_iter2_core_ablations/core_no_cold_start")
DEFAULT_X3_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x3_history_encoder_probe_iter5_pair_active_repair_cold050/core_history_set")
DEFAULT_X3_GATE_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x3_anchor_gate_probe_iter1_biasm2/core_history_set_gate_x3_current")
DEFAULT_X4_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x4_structured_router_probe_iter1/bucket_signed_gap")
DEFAULT_X5_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x5_three_expert_probe_iter2_calibrated/scores_with_gaps")
DEFAULT_X6_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x6_same_pair_encoder_probe_iter1/core_history_recency_mix")
DEFAULT_X8_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x8_asymmetric_gate_probe_iter1/dual_signed_gap")
DEFAULT_RETRIEVAL_INDEX_DIR = Path("data/8_graph_export/ratt_retrieval_index_v1_official_full")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/ratt_gbdt_exp_x9_recency_gate_probe_iter1")

RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
X1_SCRIPT_PATH = Path("scripts/30_probe_ratt_gbdt_context_combiner_x1.py")
X3_SCRIPT_PATH = Path("scripts/33_probe_ratt_gbdt_history_encoder_x3.py")
X3_GATE_SCRIPT_PATH = Path("scripts/36_probe_ratt_gbdt_x3_anchor_gate.py")
SCRIPT_NAME = "scripts/46_probe_ratt_gbdt_recency_gate_x9.py"

VARIANT_ORDER = (
    "recency_pool",
    "recency_stats",
    "recency_pool_stats",
)
RECENCY_SCORE_INDEX = 5
RECENCY_RECENT_THRESHOLD = 0.50
RECENCY_VERY_RECENT_THRESHOLD = 0.80


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Probe X9 recency-aware gate variants by keeping the current X3 same-pair expert fixed "
            "and augmenting the anchor-gate with recency-weighted pooling and recency summary features."
        )
    )
    parser.add_argument("--base-model-dir", type=Path, default=DEFAULT_BASE_MODEL_DIR)
    parser.add_argument("--official-model-dir", type=Path, default=DEFAULT_OFFICIAL_MODEL_DIR)
    parser.add_argument("--x1-reference-dir", type=Path, default=DEFAULT_X1_REFERENCE_DIR)
    parser.add_argument("--x3-reference-dir", type=Path, default=DEFAULT_X3_REFERENCE_DIR)
    parser.add_argument("--x3-gate-reference-dir", type=Path, default=DEFAULT_X3_GATE_REFERENCE_DIR)
    parser.add_argument("--x4-reference-dir", type=Path, default=DEFAULT_X4_REFERENCE_DIR)
    parser.add_argument("--x5-reference-dir", type=Path, default=DEFAULT_X5_REFERENCE_DIR)
    parser.add_argument("--x6-reference-dir", type=Path, default=DEFAULT_X6_REFERENCE_DIR)
    parser.add_argument("--x8-reference-dir", type=Path, default=DEFAULT_X8_REFERENCE_DIR)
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
        help="X9 variant to run. Defaults to all declared variants.",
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

    recent_share = ((recency_scores >= RECENCY_RECENT_THRESHOLD).to(dtype=torch_module.float32) * mask_float).sum(dim=1, keepdim=True) / count
    very_recent_share = ((recency_scores >= RECENCY_VERY_RECENT_THRESHOLD).to(dtype=torch_module.float32) * mask_float).sum(dim=1, keepdim=True) / count
    return torch_module.cat([recency_mean, recency_max, recent_share, very_recent_share], dim=1)


def x9_model_factory(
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
    use_recency_pool = variant_name in {"recency_pool", "recency_pool_stats"}
    use_recency_stats = variant_name in {"recency_stats", "recency_pool_stats"}

    class RecencyAwareGateModel(nn.Module):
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
            pooled_dim = args.event_hidden_dim * 2 + (args.event_hidden_dim if use_recency_pool else 0)
            recency_stats_dim = 4 if use_recency_stats else 0
            self.output_trunk = nn.Sequential(
                nn.Linear(base_input_dim + args.base_hidden_dim + pooled_dim + 4 + recency_stats_dim + 2, args.base_hidden_dim * 2),
                nn.ReLU(),
                nn.Dropout(args.dropout),
            )
            self.gate_head = nn.Linear(args.base_hidden_dim * 2, 1)
            nn.init.zeros_(self.gate_head.weight)
            nn.init.constant_(self.gate_head.bias, args.gate_init_bias)

        def forward(
            self,
            base_features: object,
            history_features: object,
            history_mask: object,
            anchor_scores: object,
            candidate_deltas: object,
            raw_history_features: object | None = None,
        ) -> tuple[object, object]:
            base_repr = self.base_encoder(base_features)
            masked_history_features = history_features.masked_fill(~history_mask.unsqueeze(-1), 0.0)
            event_repr = self.event_encoder(masked_history_features)
            raw_features = masked_history_features if raw_history_features is None else raw_history_features
            raw_features = raw_features.masked_fill(~history_mask.unsqueeze(-1), 0.0)
            count_features = x3_module.history_count_features(raw_features, history_mask, torch_module)

            mask_float = history_mask.to(dtype=event_repr.dtype).unsqueeze(-1)
            summed = (event_repr * mask_float).sum(dim=1)
            denom = mask_float.sum(dim=1).clamp_min(1.0)
            mean_pool = summed / denom
            pooled_parts = [mean_pool, x3_module.masked_max(event_repr, history_mask, torch_module)]

            if use_recency_pool:
                recency_weights = raw_features[:, :, RECENCY_SCORE_INDEX].to(dtype=event_repr.dtype)
                recency_weights = recency_weights * history_mask.to(dtype=event_repr.dtype)
                recency_denom = recency_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
                recency_pool = (event_repr * recency_weights.unsqueeze(-1)).sum(dim=1) / recency_denom
                pooled_parts.append(recency_pool)

            extra_parts = []
            if use_recency_stats:
                extra_parts.append(recency_summary_features(raw_features, history_mask, torch_module))

            output_input = torch_module.cat(
                [
                    base_features,
                    base_repr,
                    *pooled_parts,
                    count_features,
                    *extra_parts,
                    anchor_scores.unsqueeze(-1),
                    candidate_deltas.unsqueeze(-1),
                ],
                dim=1,
            )
            trunk = self.output_trunk(output_input)
            gate = functional.sigmoid(self.gate_head(trunk)).squeeze(-1)
            logits = anchor_scores + gate * candidate_deltas
            return logits, gate

    return RecencyAwareGateModel()


def fit_x9_gate(
    *,
    variant_name: str,
    base_train: list[list[float]],
    anchor_train: list[float],
    candidate_delta_train: list[float],
    history_train: object,
    history_mask_train: object,
    labels: list[int],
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
    candidate_delta_tensor = torch.tensor(candidate_delta_train, dtype=torch.float32)
    label_tensor = torch.tensor(labels, dtype=torch.float32)
    history_mean, history_std = x3_module.fit_history_standardization(history_train, history_mask_train, torch)

    model = x9_model_factory(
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
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="mean")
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
            candidate_delta_batch = candidate_delta_tensor[batch_index_tensor].to(device)
            raw_history_batch = history_train[batch_index_tensor].to(device=device, dtype=torch.float32)
            history_batch = raw_history_batch.clone()
            mask_batch = history_mask_train[batch_index_tensor].to(device)
            label_batch = label_tensor[batch_index_tensor].to(device)

            history_batch = (history_batch - history_mean.to(device=device, dtype=torch.float32)) / history_std.to(
                device=device,
                dtype=torch.float32,
            )

            optimizer.zero_grad()
            history_batch = history_batch.masked_fill(~mask_batch.unsqueeze(-1), 0.0)
            logits, _gate = model(base_batch, history_batch, mask_batch, anchor_batch, candidate_delta_batch, raw_history_batch)
            loss = criterion(logits, label_batch)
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
        raise RuntimeError("Failed to fit X9 recency-aware gate.")

    model.load_state_dict(best_state)
    fit_summary = {
        "best_epoch": best_epoch,
        "best_loss": best_loss,
        "fit_row_count": len(labels),
        "fit_positive_count": sum(labels),
        "fit_positive_class_weight": float(negative_count / positive_count),
        "device": str(device),
        "batch_size": args.batch_size,
        "gate_init_bias": float(args.gate_init_bias),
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


def score_x9_gate(
    *,
    variant_name: str,
    model: object,
    base_matrix: list[list[float]],
    anchor_scores: list[float],
    candidate_deltas: list[float],
    history_features: object,
    history_mask: object,
    base_means: object,
    base_stds: object,
    history_mean: object,
    history_std: object,
    args: argparse.Namespace,
    ratt_module: ModuleType,
    x3_module: ModuleType,
) -> tuple[list[float], list[float]]:
    torch = x3_module.x3_require_torch(ratt_module)
    device = x3_module.build_device(args, torch)
    model = model.to(device)
    model.eval()

    standardized_base = x3_module.apply_base_standardization(base_matrix, base_means.tolist(), base_stds.tolist())
    base_tensor = torch.tensor(standardized_base, dtype=torch.float32)
    anchor_tensor = torch.tensor(anchor_scores, dtype=torch.float32)
    candidate_delta_tensor = torch.tensor(candidate_deltas, dtype=torch.float32)
    scores: list[float] = []
    gates: list[float] = []
    with torch.no_grad():
        for start in range(0, len(base_matrix), args.batch_size):
            end = min(len(base_matrix), start + args.batch_size)
            base_batch = base_tensor[start:end].to(device)
            anchor_batch = anchor_tensor[start:end].to(device)
            candidate_delta_batch = candidate_delta_tensor[start:end].to(device)
            raw_history_batch = history_features[start:end].to(device=device, dtype=torch.float32)
            history_batch = raw_history_batch.clone()
            mask_batch = history_mask[start:end].to(device)
            history_batch = (history_batch - history_mean.to(device=device, dtype=torch.float32)) / history_std.to(
                device=device,
                dtype=torch.float32,
            )
            history_batch = history_batch.masked_fill(~mask_batch.unsqueeze(-1), 0.0)
            logits, gate = model(base_batch, history_batch, mask_batch, anchor_batch, candidate_delta_batch, raw_history_batch)
            scores.extend(float(value) for value in logits.detach().cpu().tolist())
            gates.extend(float(value) for value in gate.detach().cpu().tolist())
    return scores, gates


def write_report(summary_rows: list[dict[str, object]], output_path: Path) -> None:
    exploratory_rows = [row for row in summary_rows if row["row_kind"] == "exploratory"]
    best_ap = max(exploratory_rows, key=lambda row: float(row["test_average_precision"])) if exploratory_rows else None
    best_top = max(exploratory_rows, key=lambda row: float(row["test_top_0.1pct_precision"])) if exploratory_rows else None
    lines = [
        "# X9 Recency-Aware Gate Probe",
        "",
        "This probe keeps the current same-pair X3 expert fixed and augments the",
        "current anchor-gate with recency-weighted pooling and compact recency",
        "summary features.",
        "",
        "Exploratory-only status:",
        "",
        "- these results are for X9 learning only",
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
    require_file(X3_GATE_SCRIPT_PATH)
    require_file(args.base_model_dir / "validation_ratt_predictions.csv")
    require_file(args.base_model_dir / "test_ratt_predictions.csv")
    require_file(args.official_model_dir / "final_validation_predictions.csv")
    require_file(args.official_model_dir / "final_test_predictions.csv")
    require_file(args.x1_reference_dir / "final_validation_predictions.csv")
    require_file(args.x1_reference_dir / "final_test_predictions.csv")
    require_file(args.x3_reference_dir / "final_validation_predictions.csv")
    require_file(args.x3_reference_dir / "final_test_predictions.csv")
    require_file(args.x3_gate_reference_dir / "final_validation_predictions.csv")
    require_file(args.x3_gate_reference_dir / "final_test_predictions.csv")
    require_file(args.x4_reference_dir / "final_validation_predictions.csv")
    require_file(args.x4_reference_dir / "final_test_predictions.csv")
    require_file(args.x5_reference_dir / "final_validation_predictions.csv")
    require_file(args.x5_reference_dir / "final_test_predictions.csv")
    require_file(args.x6_reference_dir / "final_validation_predictions.csv")
    require_file(args.x6_reference_dir / "final_test_predictions.csv")
    require_file(args.x8_reference_dir / "final_validation_predictions.csv")
    require_file(args.x8_reference_dir / "final_test_predictions.csv")
    require_file(args.retrieval_index_dir / "episodes.csv")

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_x9_probe")
    x1_module = load_module(X1_SCRIPT_PATH, "x1_context_combiner_x9_probe")
    x3_module = load_module(X3_SCRIPT_PATH, "x3_history_encoder_x9_probe")
    x3_gate_module = load_module(X3_GATE_SCRIPT_PATH, "x3_anchor_gate_x9_probe")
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
        "x3_core_history_set_current_best": {
            "validation": x1_module.load_metric_predictions(args.x3_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x3_reference_dir, "test", ratt_module),
        },
        "x3_anchor_gate_current_leader": {
            "validation": x1_module.load_metric_predictions(args.x3_gate_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x3_gate_reference_dir, "test", ratt_module),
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
        "x8_dual_signed_gap": {
            "validation": x1_module.load_metric_predictions(args.x8_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x8_reference_dir, "test", ratt_module),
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

    anchor_scores_validation = x3_gate_module.load_score_map(args.x1_reference_dir, "validation", ratt_module, x1_module)
    anchor_scores_test = x3_gate_module.load_score_map(args.x1_reference_dir, "test", ratt_module, x1_module)
    candidate_scores_validation = x3_gate_module.load_score_map(args.x3_reference_dir, "validation", ratt_module, x1_module)
    candidate_scores_test = x3_gate_module.load_score_map(args.x3_reference_dir, "test", ratt_module, x1_module)

    base_train_raw, train_labels, anchor_train, candidate_delta_train, feature_names = x3_gate_module.build_anchor_gate_matrix(
        validation_rows,
        anchor_scores_validation,
        candidate_scores_validation,
        x1_module,
    )
    base_test_raw, _test_labels, anchor_test, candidate_delta_test, _ = x3_gate_module.build_anchor_gate_matrix(
        test_rows,
        anchor_scores_test,
        candidate_scores_test,
        x1_module,
    )

    selected_variants = args.variant or list(VARIANT_ORDER)
    for variant_name in selected_variants:
        variant_dir = output_dir / f"core_history_set_gate_x9_{variant_name}"
        variant_dir.mkdir(parents=True, exist_ok=True)

        fit_summary, model, base_means, base_stds, history_mean, history_std = fit_x9_gate(
            variant_name=variant_name,
            base_train=base_train_raw,
            anchor_train=anchor_train,
            candidate_delta_train=candidate_delta_train,
            history_train=history_cache["validation_history_features"],
            history_mask_train=history_cache["validation_history_mask"],
            labels=train_labels,
            args=args,
            ratt_module=ratt_module,
            x3_module=x3_module,
        )
        validation_scores, validation_gates = score_x9_gate(
            variant_name=variant_name,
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
        test_scores, test_gates = score_x9_gate(
            variant_name=variant_name,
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
            "x3_candidate_dir": str(args.x3_reference_dir),
            "x3_gate_reference_dir": str(args.x3_gate_reference_dir),
            "x4_reference_dir": str(args.x4_reference_dir),
            "x5_reference_dir": str(args.x5_reference_dir),
            "x6_reference_dir": str(args.x6_reference_dir),
            "x8_reference_dir": str(args.x8_reference_dir),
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

    print("X9 recency-aware gate probe completed.")
    for row in sorted(summary_rows, key=lambda item: float(item["test_average_precision"]), reverse=True):
        print(
            f"{row['row_name']}: test AP={row['test_average_precision']}, "
            f"test top0.1={row['test_top_0.1pct_precision']}, test F1@0.5={row['test_f1_at_0.5']}"
        )


if __name__ == "__main__":
    main()
