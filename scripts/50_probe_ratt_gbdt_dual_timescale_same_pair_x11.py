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
DEFAULT_X3_GATE_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x3_anchor_gate_probe_iter1_biasm2/core_history_set_gate_x3_current")
DEFAULT_RETRIEVAL_INDEX_DIR = Path("data/8_graph_export/ratt_retrieval_index_v1_official_full")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/ratt_gbdt_exp_x11_dual_timescale_same_pair_probe_iter1")

RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
X1_SCRIPT_PATH = Path("scripts/30_probe_ratt_gbdt_context_combiner_x1.py")
X3_SCRIPT_PATH = Path("scripts/33_probe_ratt_gbdt_history_encoder_x3.py")
X3_GATE_SCRIPT_PATH = Path("scripts/36_probe_ratt_gbdt_x3_anchor_gate.py")
SCRIPT_NAME = "scripts/50_probe_ratt_gbdt_dual_timescale_same_pair_x11.py"

VARIANT_ORDER = (
    "core_history_recent_old_set",
    "core_history_top2_tail_set",
    "core_history_top4_tail_set",
)
RECENCY_SCORE_INDEX = 5
RECENT_THRESHOLD = 0.50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Probe X11 dual-timescale same-pair encoder follow-ups by keeping the "
            "same-pair-only history contract fixed and splitting same-pair support "
            "into compact short-horizon / long-horizon summaries."
        )
    )
    parser.add_argument("--base-model-dir", type=Path, default=DEFAULT_BASE_MODEL_DIR)
    parser.add_argument("--official-model-dir", type=Path, default=DEFAULT_OFFICIAL_MODEL_DIR)
    parser.add_argument("--x1-reference-dir", type=Path, default=DEFAULT_X1_REFERENCE_DIR)
    parser.add_argument("--x3-reference-dir", type=Path, default=DEFAULT_X3_REFERENCE_DIR)
    parser.add_argument("--x3-gate-reference-dir", type=Path, default=DEFAULT_X3_GATE_REFERENCE_DIR)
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
        help="X11 variant to run. Defaults to all declared variants.",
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
    parser.add_argument(
        "--pair-active-row-weight",
        type=float,
        default=1.0,
        help="Multiplicative row weight for validation-fit rows with has_prior_pair=1 in the raw X11 fit.",
    )
    parser.add_argument(
        "--pair-active-positive-bonus",
        type=float,
        default=0.0,
        help="Additive extra weight for positive validation-fit rows with has_prior_pair=1 in the raw X11 fit.",
    )
    parser.add_argument(
        "--cold-start-positive-weight",
        type=float,
        default=0.5,
        help="Multiplicative weight for positive validation-fit rows with cold_start_flag=1 in the raw X11 fit.",
    )
    parser.add_argument("--random-seed", type=int, default=2026)
    parser.add_argument("--device", choices=("cpu", "auto"), default="cpu")
    parser.add_argument("--max-validation-rows", type=int, default=None)
    parser.add_argument("--max-test-rows", type=int, default=None)
    parser.add_argument(
        "--calibrate-validation-best-f1-to-half",
        action="store_true",
        help=(
            "Apply the standard intercept-only threshold refresh to both the raw X11 candidate "
            "and the anchored gate variant so the validation-best F1 threshold becomes probability 0.5."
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


def masked_mean_pool(
    event_repr: object,
    mask: object,
    torch_module: object,
) -> object:
    mask_float = mask.to(dtype=event_repr.dtype).unsqueeze(-1)
    summed = (event_repr * mask_float).sum(dim=1)
    denom = mask_float.sum(dim=1).clamp_min(1.0)
    return summed / denom


def topk_recency_mask(
    recency_scores: object,
    history_mask: object,
    *,
    top_k: int,
    torch_module: object,
) -> object:
    if top_k <= 0:
        return history_mask & False
    masked_scores = recency_scores.masked_fill(~history_mask, -1e9)
    k = min(top_k, int(masked_scores.shape[1]))
    top_values, top_indices = torch_module.topk(masked_scores, k=k, dim=1)
    valid_top = top_values > -1e8
    recent_mask = torch_module.zeros_like(history_mask, dtype=torch_module.bool)
    recent_mask.scatter_(1, top_indices, valid_top)
    return recent_mask & history_mask


def x11_model_factory(
    *,
    variant_name: str,
    base_input_dim: int,
    event_input_dim: int,
    args: argparse.Namespace,
    x3_module: ModuleType,
    torch_module: object,
) -> object:
    nn = torch_module.nn

    class DualTimescaleSamePairModel(nn.Module):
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
            if variant_name in {
                "core_history_recent_old_set",
                "core_history_top2_tail_set",
                "core_history_top4_tail_set",
            }:
                pooled_dim = args.event_hidden_dim * 4
            else:
                raise ValueError(f"Unexpected X11 variant: {variant_name}")
            self.output_head = nn.Sequential(
                nn.Linear(base_input_dim + args.base_hidden_dim + pooled_dim + 4, args.base_hidden_dim * 2),
                nn.ReLU(),
                nn.Dropout(args.dropout),
                nn.Linear(args.base_hidden_dim * 2, 1),
            )

        def forward(
            self,
            base_features: object,
            history_features: object,
            history_mask: object,
            raw_history_features: object,
        ) -> object:
            base_repr = self.base_encoder(base_features)
            masked_history_features = history_features.masked_fill(~history_mask.unsqueeze(-1), 0.0)
            event_repr = self.event_encoder(masked_history_features)
            raw_features = raw_history_features.masked_fill(~history_mask.unsqueeze(-1), 0.0)
            count_features = x3_module.history_count_features(raw_features, history_mask, torch_module)

            recency_weights = raw_features[:, :, RECENCY_SCORE_INDEX].to(dtype=event_repr.dtype)
            if variant_name == "core_history_recent_old_set":
                recent_mask = history_mask & (recency_weights >= RECENT_THRESHOLD)
            elif variant_name == "core_history_top2_tail_set":
                recent_mask = topk_recency_mask(recency_weights, history_mask, top_k=2, torch_module=torch_module)
            else:
                recent_mask = topk_recency_mask(recency_weights, history_mask, top_k=4, torch_module=torch_module)
            old_mask = history_mask & ~recent_mask

            recent_mean = masked_mean_pool(event_repr, recent_mask, torch_module)
            recent_max = x3_module.masked_max(event_repr, recent_mask, torch_module)
            old_mean = masked_mean_pool(event_repr, old_mask, torch_module)
            old_max = x3_module.masked_max(event_repr, old_mask, torch_module)
            pooled = torch_module.cat([recent_mean, recent_max, old_mean, old_max], dim=1)

            output_input = torch_module.cat([base_features, base_repr, pooled, count_features], dim=1)
            return self.output_head(output_input).squeeze(-1)

    return DualTimescaleSamePairModel()


def fit_x11_history_encoder(
    *,
    variant_name: str,
    base_train: list[list[float]],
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
    label_tensor = torch.tensor(labels, dtype=torch.float32)
    row_weight_tensor = torch.tensor(row_weights, dtype=torch.float32)
    history_mean, history_std = x3_module.fit_history_standardization(history_train, history_mask_train, torch)

    model = x11_model_factory(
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
            logits = model(base_batch, history_batch, mask_batch, raw_history_batch)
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
        raise RuntimeError("Failed to fit X11 dual-timescale same-pair encoder.")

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


def score_x11_split(
    *,
    model: object,
    base_matrix: list[list[float]],
    history_features: object,
    history_mask: object,
    base_means: object,
    base_stds: object,
    history_mean: object,
    history_std: object,
    args: argparse.Namespace,
    ratt_module: ModuleType,
    x3_module: ModuleType,
) -> list[float]:
    torch = x3_module.x3_require_torch(ratt_module)
    device = x3_module.build_device(args, torch)
    model = model.to(device)
    model.eval()

    standardized_base = x3_module.apply_base_standardization(base_matrix, base_means.tolist(), base_stds.tolist())
    base_tensor = torch.tensor(standardized_base, dtype=torch.float32)
    scores: list[float] = []
    with torch.no_grad():
        for start in range(0, len(base_matrix), args.batch_size):
            end = min(len(base_matrix), start + args.batch_size)
            base_batch = base_tensor[start:end].to(device)
            raw_history_batch = history_features[start:end].to(device=device, dtype=torch.float32)
            history_batch = raw_history_batch.clone()
            mask_batch = history_mask[start:end].to(device)
            history_batch = (history_batch - history_mean.to(device=device, dtype=torch.float32)) / history_std.to(
                device=device,
                dtype=torch.float32,
            )
            history_batch = history_batch.masked_fill(~mask_batch.unsqueeze(-1), 0.0)
            logits = model(base_batch, history_batch, mask_batch, raw_history_batch)
            scores.extend(float(value) for value in logits.detach().cpu().tolist())
    return scores


def write_report(summary_rows: list[dict[str, object]], output_path: Path) -> None:
    exploratory_rows = [row for row in summary_rows if row["row_kind"] == "exploratory"]
    best_ap = max(exploratory_rows, key=lambda row: float(row["test_average_precision"])) if exploratory_rows else None
    lines = [
        "# X11 Dual-Timescale Same-Pair Probe",
        "",
        "This probe keeps the same-pair-only retrieval contract fixed and tests",
        "compact dual-timescale history summaries, then re-evaluates each",
        "candidate inside the existing anchored-X3 shell.",
        "",
        "Exploratory-only status:",
        "",
        "- these results are for X11 learning only",
        "- same-window wins here do not change the official canonical line",
        "",
    ]
    if best_ap is not None:
        lines.append(f"- best exploratory test AP: `{best_ap['row_name']}` -> `{best_ap['test_average_precision']}`")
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
    require_file(args.retrieval_index_dir / "episodes.csv")

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_x11_probe")
    x1_module = load_module(X1_SCRIPT_PATH, "x1_context_combiner_x11_probe")
    x3_module = load_module(X3_SCRIPT_PATH, "x3_history_encoder_x11_probe")
    x3_gate_module = load_module(X3_GATE_SCRIPT_PATH, "x3_anchor_gate_x11_probe")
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
        "parent_stacker_only": {
            "validation": x1_module.load_metric_predictions(args.base_model_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.base_model_dir, "test", ratt_module),
        },
    }

    summary_rows: list[dict[str, object]] = []
    for reference_name, split_predictions in reference_predictions.items():
        metrics = ratt_module.compute_metrics(split_predictions, output_dir, save_predictions=False, include_train=False)
        summary_rows.append(x3_module.summary_row(reference_name, "reference", metrics))

    base_feature_names = x3_module.selected_history_feature_names("core_history_set", x1_module)
    base_validation, validation_labels = x3_module.build_base_feature_matrix(validation_rows, base_feature_names, x1_module)
    base_test, _test_labels = x3_module.build_base_feature_matrix(test_rows, base_feature_names, x1_module)
    raw_row_weights, raw_weight_summary = x3_module.build_training_row_weights(validation_rows, args)

    anchor_scores_validation = x3_gate_module.load_score_map(args.x1_reference_dir, "validation", ratt_module, x1_module)
    anchor_scores_test = x3_gate_module.load_score_map(args.x1_reference_dir, "test", ratt_module, x1_module)

    selected_variants = args.variant or list(VARIANT_ORDER)
    for variant_name in selected_variants:
        raw_variant_dir = output_dir / variant_name
        raw_variant_dir.mkdir(parents=True, exist_ok=True)

        fit_summary, raw_model, base_means, base_stds, history_mean, history_std = fit_x11_history_encoder(
            variant_name=variant_name,
            base_train=base_validation,
            history_train=history_cache["validation_history_features"],
            history_mask_train=history_cache["validation_history_mask"],
            labels=validation_labels,
            row_weights=raw_row_weights,
            args=args,
            ratt_module=ratt_module,
            x3_module=x3_module,
        )

        validation_scores = score_x11_split(
            model=raw_model,
            base_matrix=base_validation,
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
        test_scores = score_x11_split(
            model=raw_model,
            base_matrix=base_test,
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
        raw_predictions = {
            "validation": x3_module.predictions_from_scores(validation_rows, validation_scores, ratt_module),
            "test": x3_module.predictions_from_scores(test_rows, test_scores, ratt_module),
        }
        raw_calibration_summary: dict[str, object] = {"enabled": False}
        if args.calibrate_validation_best_f1_to_half:
            raw_initial_metrics = ratt_module.compute_metrics(raw_predictions, raw_variant_dir, save_predictions=False, include_train=False)
            threshold = float(raw_initial_metrics["threshold_selection"]["validation_best_f1"]["threshold"])
            raw_predictions = x3_module.calibrate_predictions_to_half(raw_predictions, threshold, x1_module)
            raw_calibration_summary = {
                "enabled": True,
                "method": "intercept_shift_validation_best_f1_threshold_to_probability_0.5",
                "source_validation_threshold": threshold,
            }

        raw_metrics = ratt_module.compute_metrics(raw_predictions, raw_variant_dir, save_predictions=False, include_train=False)
        x1_module.write_prediction_csv(raw_predictions["validation"], raw_variant_dir / "final_validation_predictions.csv")
        x1_module.write_prediction_csv(raw_predictions["test"], raw_variant_dir / "final_test_predictions.csv")
        shutil.copy2(args.base_model_dir / "validation_ratt_predictions.csv", raw_variant_dir / "validation_ratt_predictions.csv")
        shutil.copy2(args.base_model_dir / "test_ratt_predictions.csv", raw_variant_dir / "test_ratt_predictions.csv")
        (raw_variant_dir / "stacker_metrics.json").write_text(json.dumps(raw_metrics, indent=2) + "\n", encoding="utf-8")
        torch.save(
            {
                "variant_name": variant_name,
                "feature_names": base_feature_names,
                "base_means": base_means,
                "base_stds": base_stds,
                "history_mean": history_mean,
                "history_std": history_std,
                "model_state_dict": raw_model.state_dict(),
            },
            raw_variant_dir / "model.pt",
        )
        raw_run_summary = {
            "script": SCRIPT_NAME,
            "variant_name": variant_name,
            "model_form": "raw_dual_timescale_same_pair_encoder",
            "feature_names": base_feature_names,
            "feature_count": len(base_feature_names),
            "history_feature_names": list(x3_module.HISTORY_FEATURE_NAMES),
            "history_feature_count": len(x3_module.HISTORY_FEATURE_NAMES),
            "context_cache_path": str(context_cache_path),
            "history_cache_path": str(history_cache_path),
            "fit_split": "validation",
            "fit_summary": fit_summary,
            "training_row_weights": raw_weight_summary,
            "calibration": raw_calibration_summary,
            "validation_average_precision": raw_metrics["validation"]["average_precision"],
            "test_average_precision": raw_metrics["test"]["average_precision"],
            "validation_top_0.1pct_precision": raw_metrics["validation"]["top_slices"]["top_0.1pct"]["precision"],
            "test_top_0.1pct_precision": raw_metrics["test"]["top_slices"]["top_0.1pct"]["precision"],
            "validation_f1_at_0.5": x3_module.f1_value(raw_metrics, "validation", "probability_threshold_0_5"),
            "test_f1_at_0.5": x3_module.f1_value(raw_metrics, "test", "probability_threshold_0_5"),
        }
        (raw_variant_dir / "run_summary.json").write_text(json.dumps(raw_run_summary, indent=2) + "\n", encoding="utf-8")
        summary_rows.append(x3_module.summary_row(variant_name, "exploratory", raw_metrics))

        raw_validation_scores_by_tx_id = {prediction.tx_id: float(prediction.score) for prediction in raw_predictions["validation"]}
        raw_test_scores_by_tx_id = {prediction.tx_id: float(prediction.score) for prediction in raw_predictions["test"]}

        gate_base_validation, gate_labels, gate_anchor_validation, gate_candidate_delta_validation, gate_feature_names = x3_gate_module.build_anchor_gate_matrix(
            validation_rows,
            anchor_scores_validation,
            raw_validation_scores_by_tx_id,
            x1_module,
        )
        gate_base_test, _gate_test_labels, gate_anchor_test, gate_candidate_delta_test, _ = x3_gate_module.build_anchor_gate_matrix(
            test_rows,
            anchor_scores_test,
            raw_test_scores_by_tx_id,
            x1_module,
        )
        gate_fit_summary, gate_model, gate_base_means, gate_base_stds, gate_history_mean, gate_history_std = x3_gate_module.fit_anchor_gate(
            base_train=gate_base_validation,
            anchor_train=gate_anchor_validation,
            candidate_delta_train=gate_candidate_delta_validation,
            history_train=history_cache["validation_history_features"],
            history_mask_train=history_cache["validation_history_mask"],
            labels=gate_labels,
            row_weights=[1.0] * len(gate_labels),
            args=args,
            ratt_module=ratt_module,
            x3_module=x3_module,
        )
        gate_validation_scores, gate_validation_gates = x3_gate_module.score_anchor_gate(
            model=gate_model,
            base_matrix=gate_base_validation,
            anchor_scores=gate_anchor_validation,
            candidate_deltas=gate_candidate_delta_validation,
            history_features=history_cache["validation_history_features"],
            history_mask=history_cache["validation_history_mask"],
            base_means=gate_base_means,
            base_stds=gate_base_stds,
            history_mean=gate_history_mean,
            history_std=gate_history_std,
            args=args,
            ratt_module=ratt_module,
            x3_module=x3_module,
        )
        gate_test_scores, gate_test_gates = x3_gate_module.score_anchor_gate(
            model=gate_model,
            base_matrix=gate_base_test,
            anchor_scores=gate_anchor_test,
            candidate_deltas=gate_candidate_delta_test,
            history_features=history_cache["test_history_features"],
            history_mask=history_cache["test_history_mask"],
            base_means=gate_base_means,
            base_stds=gate_base_stds,
            history_mean=gate_history_mean,
            history_std=gate_history_std,
            args=args,
            ratt_module=ratt_module,
            x3_module=x3_module,
        )
        gated_variant_name = f"{variant_name}_gate_x3"
        gated_variant_dir = output_dir / gated_variant_name
        gated_variant_dir.mkdir(parents=True, exist_ok=True)
        gated_predictions = {
            "validation": x3_module.predictions_from_scores(validation_rows, gate_validation_scores, ratt_module),
            "test": x3_module.predictions_from_scores(test_rows, gate_test_scores, ratt_module),
        }
        gate_calibration_summary: dict[str, object] = {"enabled": False}
        if args.calibrate_validation_best_f1_to_half:
            gate_initial_metrics = ratt_module.compute_metrics(gated_predictions, gated_variant_dir, save_predictions=False, include_train=False)
            threshold = float(gate_initial_metrics["threshold_selection"]["validation_best_f1"]["threshold"])
            gated_predictions = x3_module.calibrate_predictions_to_half(gated_predictions, threshold, x1_module)
            gate_calibration_summary = {
                "enabled": True,
                "method": "intercept_shift_validation_best_f1_threshold_to_probability_0.5",
                "source_validation_threshold": threshold,
            }

        gated_metrics = ratt_module.compute_metrics(gated_predictions, gated_variant_dir, save_predictions=False, include_train=False)
        x1_module.write_prediction_csv(gated_predictions["validation"], gated_variant_dir / "final_validation_predictions.csv")
        x1_module.write_prediction_csv(gated_predictions["test"], gated_variant_dir / "final_test_predictions.csv")
        shutil.copy2(args.base_model_dir / "validation_ratt_predictions.csv", gated_variant_dir / "validation_ratt_predictions.csv")
        shutil.copy2(args.base_model_dir / "test_ratt_predictions.csv", gated_variant_dir / "test_ratt_predictions.csv")
        (gated_variant_dir / "stacker_metrics.json").write_text(json.dumps(gated_metrics, indent=2) + "\n", encoding="utf-8")
        torch.save(
            {
                "variant_name": gated_variant_name,
                "feature_names": gate_feature_names,
                "base_means": gate_base_means,
                "base_stds": gate_base_stds,
                "history_mean": gate_history_mean,
                "history_std": gate_history_std,
                "model_state_dict": gate_model.state_dict(),
                "gate_init_bias": float(args.gate_init_bias),
                "anchor_reference_dir": str(args.x1_reference_dir),
                "x3_candidate_dir": str(raw_variant_dir),
            },
            gated_variant_dir / "model.pt",
        )
        gated_run_summary = {
            "script": SCRIPT_NAME,
            "variant_name": gated_variant_name,
            "model_form": "anchored_gate_shell",
            "feature_names": gate_feature_names,
            "feature_count": len(gate_feature_names),
            "history_feature_names": list(x3_module.HISTORY_FEATURE_NAMES),
            "history_feature_count": len(x3_module.HISTORY_FEATURE_NAMES),
            "context_cache_path": str(context_cache_path),
            "history_cache_path": str(history_cache_path),
            "anchor_reference_dir": str(args.x1_reference_dir),
            "x3_candidate_dir": str(raw_variant_dir),
            "gate_init_bias": float(args.gate_init_bias),
            "fit_split": "validation",
            "fit_summary": gate_fit_summary,
            "training_row_weights": {"enabled": False},
            "calibration": gate_calibration_summary,
            "validation_average_precision": gated_metrics["validation"]["average_precision"],
            "test_average_precision": gated_metrics["test"]["average_precision"],
            "validation_top_0.1pct_precision": gated_metrics["validation"]["top_slices"]["top_0.1pct"]["precision"],
            "test_top_0.1pct_precision": gated_metrics["test"]["top_slices"]["top_0.1pct"]["precision"],
            "validation_f1_at_0.5": x3_module.f1_value(gated_metrics, "validation", "probability_threshold_0_5"),
            "test_f1_at_0.5": x3_module.f1_value(gated_metrics, "test", "probability_threshold_0_5"),
            "validation_gate_mean": sum(gate_validation_gates) / len(gate_validation_gates) if gate_validation_gates else 0.0,
            "test_gate_mean": sum(gate_test_gates) / len(gate_test_gates) if gate_test_gates else 0.0,
        }
        (gated_variant_dir / "run_summary.json").write_text(json.dumps(gated_run_summary, indent=2) + "\n", encoding="utf-8")
        summary_rows.append(x3_module.summary_row(gated_variant_name, "exploratory", gated_metrics))

    x3_module.write_summary_csv(summary_rows, output_dir / "probe_summary.csv")
    write_report(summary_rows, output_dir / "probe_report.md")

    print("X11 dual-timescale same-pair probe completed.")
    for row in sorted(summary_rows, key=lambda item: float(item["test_average_precision"]), reverse=True):
        print(
            f"{row['row_name']}: test AP={row['test_average_precision']}, "
            f"test top0.1={row['test_top_0.1pct_precision']}, test F1@0.5={row['test_f1_at_0.5']}"
        )


if __name__ == "__main__":
    main()
