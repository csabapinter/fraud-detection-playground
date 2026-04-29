from __future__ import annotations

import argparse
import csv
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
DEFAULT_CONTEXT_CACHE_PATH = Path(
    "data/7_modeling/ratt_gbdt_exp_x1_context_cache_ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10.csv"
)
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/ratt_gbdt_exp_x2_pairwise_ranker_probe_iter1")
RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
X1_SCRIPT_PATH = Path("scripts/30_probe_ratt_gbdt_context_combiner_x1.py")
SCRIPT_NAME = "scripts/32_probe_ratt_gbdt_pairwise_ranker_x2.py"

FEATURE_VARIANTS = ("scores_only", "core_no_cold_start")
OBJECTIVE_VARIANTS = (
    "pairwise_uniform",
    "pairwise_hardneg",
    "pairwise_topslice",
    "pairwise_same_day_hardneg",
    "pairwise_hybrid_uniform",
    "pairwise_hybrid_hardneg",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Probe the X2 learning-to-rank stage using a linear pairwise ranker over "
            "the cached X1 feature/context table."
        )
    )
    parser.add_argument("--base-model-dir", type=Path, default=DEFAULT_BASE_MODEL_DIR)
    parser.add_argument("--official-model-dir", type=Path, default=DEFAULT_OFFICIAL_MODEL_DIR)
    parser.add_argument("--x1-reference-dir", type=Path, default=DEFAULT_X1_REFERENCE_DIR)
    parser.add_argument("--context-cache-path", type=Path, default=DEFAULT_CONTEXT_CACHE_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--feature-variant",
        action="append",
        choices=FEATURE_VARIANTS,
        default=[],
        help="Feature contract to evaluate. Defaults to all declared X2 feature variants.",
    )
    parser.add_argument(
        "--objective",
        action="append",
        choices=OBJECTIVE_VARIANTS,
        default=[],
        help="Ranking objective to evaluate. Defaults to all declared X2 objectives.",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--l2", type=float, default=0.01)
    parser.add_argument("--negative-samples-per-positive", type=int, default=128)
    parser.add_argument("--topslice-negative-quantile", type=float, default=0.90)
    parser.add_argument("--pointwise-weight", type=float, default=0.20)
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


def sigmoid(score: float) -> float:
    if score >= 0.0:
        exp_term = math.exp(-score)
        return 1.0 / (1.0 + exp_term)
    exp_term = math.exp(score)
    return exp_term / (1.0 + exp_term)


def logit(probability: float) -> float:
    probability = min(max(probability, 1e-15), 1.0 - 1e-15)
    return math.log(probability / (1.0 - probability))


def load_metric_predictions(model_dir: Path, split_name: str, ratt_module: ModuleType) -> list[object]:
    path = model_dir / f"final_{split_name}_predictions.csv"
    require_file(path)
    predictions: list[object] = []
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            predictions.append(
                ratt_module.MetricPrediction(
                    tx_id=str(row["tx_id"]),
                    timestamp=str(row["timestamp"]),
                    date=str(row["timestamp"])[:10],
                    label=int(row["label"]),
                    score=float(row["score"]),
                    probability=float(row["probability"]),
                )
            )
    return predictions


def objective_config(objective_name: str) -> dict[str, object]:
    if objective_name == "pairwise_uniform":
        return {"sampling": "uniform", "same_day_only": False, "pointwise_weight": 0.0}
    if objective_name == "pairwise_hardneg":
        return {"sampling": "hardneg", "same_day_only": False, "pointwise_weight": 0.0}
    if objective_name == "pairwise_topslice":
        return {"sampling": "topslice", "same_day_only": False, "pointwise_weight": 0.0}
    if objective_name == "pairwise_same_day_hardneg":
        return {"sampling": "hardneg", "same_day_only": True, "pointwise_weight": 0.0}
    if objective_name == "pairwise_hybrid_uniform":
        return {"sampling": "uniform", "same_day_only": False, "pointwise_weight": "arg"}
    if objective_name == "pairwise_hybrid_hardneg":
        return {"sampling": "hardneg", "same_day_only": False, "pointwise_weight": "arg"}
    raise ValueError(f"Unexpected objective: {objective_name}")


def percentile_weights(values: list[float]) -> list[float]:
    if not values:
        return []
    order = sorted(range(len(values)), key=lambda index: (values[index], index))
    if len(values) == 1:
        return [1.0]
    percentiles = [0.0] * len(values)
    denominator = len(values) - 1
    for rank, index in enumerate(order):
        percentiles[index] = rank / denominator
    return [0.05 + (percentile * percentile) for percentile in percentiles]


def weighted_index_sample(weights: list[float], count: int, rng: random.Random) -> list[int]:
    if not weights:
        return []
    total = sum(weights)
    if total <= 0.0:
        return [rng.randrange(len(weights)) for _ in range(count)]
    cumulative: list[float] = []
    running = 0.0
    for weight in weights:
        running += weight
        cumulative.append(running)
    result: list[int] = []
    for _ in range(count):
        target = rng.random() * running
        left = 0
        right = len(cumulative) - 1
        while left < right:
            middle = (left + right) // 2
            if cumulative[middle] < target:
                left = middle + 1
            else:
                right = middle
        result.append(left)
    return result


def prepare_negative_pools(
    *,
    rows: list[object],
    labels: list[int],
    base_scores: list[float],
    objective_name: str,
    topslice_negative_quantile: float,
) -> dict[str, object]:
    negative_indices = [index for index, label in enumerate(labels) if label == 0]
    negatives_by_date: dict[str, list[int]] = {}
    for index in negative_indices:
        negatives_by_date.setdefault(str(rows[index].date), []).append(index)

    negative_base_scores = [base_scores[index] for index in negative_indices]
    global_weights = percentile_weights(negative_base_scores)

    top_cut = 0.0
    if negative_base_scores:
        ordered_scores = sorted(negative_base_scores)
        cut_index = min(
            len(ordered_scores) - 1,
            max(0, int(math.floor((len(ordered_scores) - 1) * topslice_negative_quantile))),
        )
        top_cut = ordered_scores[cut_index]

    per_day_weights: dict[str, list[float]] = {}
    per_day_top_indices: dict[str, list[int]] = {}
    for day_value, indices in negatives_by_date.items():
        scores = [base_scores[index] for index in indices]
        per_day_weights[day_value] = percentile_weights(scores)
        per_day_top_indices[day_value] = [index for index in indices if base_scores[index] >= top_cut]

    global_top_indices = [index for index in negative_indices if base_scores[index] >= top_cut]

    return {
        "global_negative_indices": negative_indices,
        "global_hardneg_weights": global_weights,
        "global_top_indices": global_top_indices,
        "negatives_by_date": negatives_by_date,
        "per_day_hardneg_weights": per_day_weights,
        "per_day_top_indices": per_day_top_indices,
        "top_cut_score": top_cut,
        "objective_name": objective_name,
    }


def sample_negative_indices(
    *,
    positive_row: object,
    negative_pools: dict[str, object],
    sampling: str,
    same_day_only: bool,
    sample_count: int,
    rng: random.Random,
) -> list[int]:
    if same_day_only:
        pool = list(negative_pools["negatives_by_date"].get(str(positive_row.date), []))
        hardneg_weights = list(negative_pools["per_day_hardneg_weights"].get(str(positive_row.date), []))
        top_indices = list(negative_pools["per_day_top_indices"].get(str(positive_row.date), []))
        if not pool:
            pool = list(negative_pools["global_negative_indices"])
            hardneg_weights = list(negative_pools["global_hardneg_weights"])
            top_indices = list(negative_pools["global_top_indices"])
    else:
        pool = list(negative_pools["global_negative_indices"])
        hardneg_weights = list(negative_pools["global_hardneg_weights"])
        top_indices = list(negative_pools["global_top_indices"])

    if not pool:
        return []

    if sampling == "uniform":
        return [pool[rng.randrange(len(pool))] for _ in range(sample_count)]
    if sampling == "hardneg":
        chosen = weighted_index_sample(hardneg_weights, sample_count, rng)
        return [pool[index] for index in chosen]
    if sampling == "topslice":
        target_pool = top_indices if top_indices else pool
        return [target_pool[rng.randrange(len(target_pool))] for _ in range(sample_count)]
    raise ValueError(f"Unexpected sampling mode: {sampling}")


def fit_pairwise_ranker(
    *,
    rows: list[object],
    feature_matrix: list[list[float]],
    labels: list[int],
    objective_name: str,
    args: argparse.Namespace,
    ratt_module: ModuleType,
) -> dict[str, object]:
    ratt_module.require_torch()
    torch = ratt_module.torch
    assert torch is not None

    random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.random_seed)

    device = torch.device("cpu")
    if args.device == "auto" and torch.cuda.is_available():
        device = torch.device("cuda")

    feature_tensor = torch.tensor(feature_matrix, dtype=torch.float32, device=device)
    label_tensor = torch.tensor(labels, dtype=torch.float32, device=device)
    positive_indices = [index for index, label in enumerate(labels) if label == 1]
    positive_count = len(positive_indices)
    negative_count = len(labels) - positive_count
    if positive_count == 0 or negative_count == 0:
        raise ValueError("Need both positive and negative rows for pairwise ranking.")

    base_scores = [float(row.stacker_score) for row in rows]
    objective = objective_config(objective_name)
    negative_pools = prepare_negative_pools(
        rows=rows,
        labels=labels,
        base_scores=base_scores,
        objective_name=objective_name,
        topslice_negative_quantile=args.topslice_negative_quantile,
    )

    weights = torch.zeros(feature_tensor.shape[1], dtype=torch.float32, device=device, requires_grad=True)
    bias = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([weights, bias], lr=args.learning_rate)
    pos_weight = torch.tensor(
        [max(1, negative_count) / max(1, positive_count)],
        dtype=torch.float32,
        device=device,
    )
    pointwise_criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_loss = float("inf")
    best_epoch = -1
    best_weights: list[float] | None = None
    best_bias = 0.0
    epochs_without_improvement = 0
    rng = random.Random(args.random_seed)
    pointwise_weight = args.pointwise_weight if objective["pointwise_weight"] == "arg" else float(objective["pointwise_weight"])

    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad()
        logits = feature_tensor.matmul(weights) + bias

        pos_index_tensor = torch.tensor(positive_indices, dtype=torch.long, device=device)
        sampled_negative_indices: list[int] = []
        for pos_index in positive_indices:
            sampled_negative_indices.extend(
                sample_negative_indices(
                    positive_row=rows[pos_index],
                    negative_pools=negative_pools,
                    sampling=str(objective["sampling"]),
                    same_day_only=bool(objective["same_day_only"]),
                    sample_count=args.negative_samples_per_positive,
                    rng=rng,
                )
            )
        neg_index_tensor = torch.tensor(sampled_negative_indices, dtype=torch.long, device=device)
        repeated_pos_index_tensor = pos_index_tensor.repeat_interleave(args.negative_samples_per_positive)

        pairwise_margin = logits[repeated_pos_index_tensor] - logits[neg_index_tensor]
        pairwise_loss = torch.nn.functional.softplus(-pairwise_margin).mean()
        total_loss = pairwise_loss
        pointwise_loss_value = 0.0
        if pointwise_weight > 0.0:
            pointwise_loss = pointwise_criterion(logits, label_tensor)
            total_loss = total_loss + (pointwise_weight * pointwise_loss)
            pointwise_loss_value = float(pointwise_loss.detach().cpu().item())
        if args.l2 > 0.0:
            total_loss = total_loss + (args.l2 * torch.sum(weights * weights))
        total_loss.backward()
        optimizer.step()

        loss_value = float(total_loss.detach().cpu().item())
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
        raise RuntimeError("Failed to fit pairwise ranker.")

    return {
        "weights": best_weights,
        "bias": best_bias,
        "best_epoch": best_epoch,
        "best_loss": best_loss,
        "fit_row_count": len(labels),
        "fit_positive_count": positive_count,
        "fit_negative_count": negative_count,
        "negative_samples_per_positive": args.negative_samples_per_positive,
        "device": str(device),
        "objective_name": objective_name,
        "objective_config": objective,
        "top_cut_score": negative_pools["top_cut_score"],
        "pointwise_weight": pointwise_weight,
    }


def scores_from_matrix(matrix: list[list[float]], weights: list[float], bias: float) -> list[float]:
    return [bias + sum(value * weight for value, weight in zip(row, weights)) for row in matrix]


def predictions_from_scores(rows: list[object], scores: list[float], ratt_module: ModuleType) -> list[object]:
    predictions: list[object] = []
    for row, score in zip(rows, scores):
        predictions.append(
            ratt_module.MetricPrediction(
                tx_id=row.tx_id,
                timestamp=row.timestamp,
                date=row.date,
                label=row.label,
                score=float(score),
                probability=float(sigmoid(score)),
            )
        )
    return predictions


def calibrate_predictions_to_half(
    split_predictions: dict[str, list[object]],
    validation_threshold: float,
    ratt_module: ModuleType,
) -> dict[str, list[object]]:
    shift = logit(validation_threshold)
    calibrated: dict[str, list[object]] = {}
    for split_name, predictions in split_predictions.items():
        calibrated_rows: list[object] = []
        for prediction in predictions:
            calibrated_score = float(prediction.score) - shift
            calibrated_rows.append(
                ratt_module.MetricPrediction(
                    tx_id=prediction.tx_id,
                    timestamp=prediction.timestamp,
                    date=prediction.date,
                    label=int(prediction.label),
                    score=calibrated_score,
                    probability=sigmoid(calibrated_score),
                )
            )
        calibrated[split_name] = calibrated_rows
    return calibrated


def f1_value(metrics: dict[str, object], split_name: str, threshold_key: str) -> float | None:
    split_metrics = metrics[split_name]
    assert isinstance(split_metrics, dict)
    classification_metrics = split_metrics["classification_metrics"]
    assert isinstance(classification_metrics, dict)
    threshold_metrics = classification_metrics[threshold_key]
    assert isinstance(threshold_metrics, dict)
    value = threshold_metrics["f1"]
    return None if value is None else float(value)


def summary_row(row_name: str, row_kind: str, metrics: dict[str, object]) -> dict[str, object]:
    return {
        "row_name": row_name,
        "row_kind": row_kind,
        "validation_average_precision": metrics["validation"]["average_precision"],
        "test_average_precision": metrics["test"]["average_precision"],
        "validation_roc_auc": metrics["validation"]["roc_auc"],
        "test_roc_auc": metrics["test"]["roc_auc"],
        "validation_top_0.1pct_precision": metrics["validation"]["top_slices"]["top_0.1pct"]["precision"],
        "test_top_0.1pct_precision": metrics["test"]["top_slices"]["top_0.1pct"]["precision"],
        "validation_top_1pct_precision": metrics["validation"]["top_slices"]["top_1.0pct"]["precision"],
        "test_top_1pct_precision": metrics["test"]["top_slices"]["top_1.0pct"]["precision"],
        "validation_f1_at_0.5": f1_value(metrics, "validation", "probability_threshold_0_5"),
        "test_f1_at_0.5": f1_value(metrics, "test", "probability_threshold_0_5"),
    }


def write_summary_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    fieldnames = [
        "row_name",
        "row_kind",
        "validation_average_precision",
        "test_average_precision",
        "validation_roc_auc",
        "test_roc_auc",
        "validation_top_0.1pct_precision",
        "test_top_0.1pct_precision",
        "validation_top_1pct_precision",
        "test_top_1pct_precision",
        "validation_f1_at_0.5",
        "test_f1_at_0.5",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_report(summary_rows: list[dict[str, object]], output_path: Path) -> None:
    exploratory_rows = [row for row in summary_rows if row["row_kind"] == "exploratory"]
    best_ap = max(exploratory_rows, key=lambda row: float(row["test_average_precision"])) if exploratory_rows else None
    best_top = max(exploratory_rows, key=lambda row: float(row["test_top_0.1pct_precision"])) if exploratory_rows else None
    lines = [
        "# X2 Pairwise Ranker Probe",
        "",
        "This probe keeps the final combiner linear but changes the training objective from pointwise fitting",
        "to pairwise ranking-style losses, including harder negative sampling and a hybrid anchor variant.",
        "",
        "Exploratory-only status:",
        "",
        "- these results are for X2 learning only",
        "- same-window wins here do not change the official canonical line",
        "",
    ]
    if best_ap is not None:
        lines.append(f"- best exploratory test AP: `{best_ap['row_name']}` -> `{best_ap['test_average_precision']}`")
    if best_top is not None:
        lines.append(
            f"- best exploratory test top `0.1%` precision: `{best_top['row_name']}` -> `{best_top['test_top_0.1pct_precision']}`"
        )
    lines.append("")
    lines.append("See `probe_summary.csv` and per-combination subdirectories for exact outputs.")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    require_file(args.base_model_dir / "validation_ratt_predictions.csv")
    require_file(args.base_model_dir / "test_ratt_predictions.csv")
    require_file(args.context_cache_path)
    require_file(RATT_SCRIPT_PATH)
    require_file(X1_SCRIPT_PATH)

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_x2_probe_impl")
    x1_module = load_module(X1_SCRIPT_PATH, "ratt_gbdt_x1_probe_impl_for_x2")

    feature_variants = args.feature_variant or list(FEATURE_VARIANTS)
    objective_variants = args.objective or list(OBJECTIVE_VARIANTS)
    rows_by_split = x1_module.load_context_cache(args.context_cache_path)
    validation_rows = rows_by_split["validation"]
    test_rows = rows_by_split["test"]

    summary_rows: list[dict[str, object]] = []
    combo_summaries: dict[str, object] = {}

    reference_specs = [
        ("official_canonical_w090", args.official_model_dir),
        ("x1_core_no_cold_start", args.x1_reference_dir),
        ("parent_stacker_only", args.base_model_dir),
    ]
    for reference_name, model_dir in reference_specs:
        if model_dir is None:
            continue
        require_file(model_dir / "final_validation_predictions.csv")
        require_file(model_dir / "final_test_predictions.csv")
        predictions = {
            "validation": load_metric_predictions(model_dir, "validation", ratt_module),
            "test": load_metric_predictions(model_dir, "test", ratt_module),
        }
        metrics = ratt_module.compute_metrics(
            split_predictions=predictions,
            output_dir=output_dir,
            save_predictions=False,
            include_train=False,
        )
        summary_rows.append(summary_row(reference_name, "reference", metrics))

    for feature_variant in feature_variants:
        feature_names = list(x1_module.variant_feature_names(feature_variant))
        validation_matrix_raw, validation_labels = x1_module.build_design_matrix(validation_rows, feature_names)
        test_matrix_raw, test_labels = x1_module.build_design_matrix(test_rows, feature_names)
        means, stds = x1_module.fit_standardization(validation_matrix_raw)
        validation_matrix = x1_module.apply_standardization(validation_matrix_raw, means, stds)
        test_matrix = x1_module.apply_standardization(test_matrix_raw, means, stds)

        for objective_name in objective_variants:
            combo_name = f"{feature_variant}__{objective_name}"
            combo_dir = output_dir / combo_name
            combo_dir.mkdir(parents=True, exist_ok=True)
            print(f"Training X2 combo: {combo_name}")

            fit_summary = fit_pairwise_ranker(
                rows=validation_rows,
                feature_matrix=validation_matrix,
                labels=validation_labels,
                objective_name=objective_name,
                args=args,
                ratt_module=ratt_module,
            )
            validation_scores = scores_from_matrix(validation_matrix, fit_summary["weights"], fit_summary["bias"])
            test_scores = scores_from_matrix(test_matrix, fit_summary["weights"], fit_summary["bias"])

            split_predictions = {
                "validation": predictions_from_scores(validation_rows, validation_scores, ratt_module),
                "test": predictions_from_scores(test_rows, test_scores, ratt_module),
            }
            calibration: dict[str, object] = {"enabled": False}
            if args.calibrate_validation_best_f1_to_half:
                initial_metrics = ratt_module.compute_metrics(
                    split_predictions=split_predictions,
                    output_dir=combo_dir,
                    save_predictions=False,
                    include_train=False,
                )
                threshold = float(initial_metrics["threshold_selection"]["validation_best_f1"]["threshold"])
                split_predictions = calibrate_predictions_to_half(
                    split_predictions=split_predictions,
                    validation_threshold=threshold,
                    ratt_module=ratt_module,
                )
                calibration = {
                    "enabled": True,
                    "method": "intercept_shift_validation_best_f1_threshold_to_probability_0.5",
                    "source_validation_threshold": threshold,
                }

            metrics = ratt_module.compute_metrics(
                split_predictions=split_predictions,
                output_dir=combo_dir,
                save_predictions=False,
                include_train=False,
            )
            x1_module.write_prediction_csv(split_predictions["validation"], combo_dir / "final_validation_predictions.csv")
            x1_module.write_prediction_csv(split_predictions["test"], combo_dir / "final_test_predictions.csv")
            shutil.copy2(args.base_model_dir / "validation_ratt_predictions.csv", combo_dir / "validation_ratt_predictions.csv")
            shutil.copy2(args.base_model_dir / "test_ratt_predictions.csv", combo_dir / "test_ratt_predictions.csv")

            model_payload = {
                "model_type": "ratt_gbdt_x2_pairwise_ranker_v1",
                "script": SCRIPT_NAME,
                "base_model_dir": str(args.base_model_dir),
                "official_model_dir": None if args.official_model_dir is None else str(args.official_model_dir),
                "x1_reference_dir": None if args.x1_reference_dir is None else str(args.x1_reference_dir),
                "context_cache_path": str(args.context_cache_path),
                "feature_variant": feature_variant,
                "feature_names": feature_names,
                "objective_name": objective_name,
                "calibration": calibration,
                "standardization": {
                    feature_name: {"mean": means[index], "stddev": stds[index]}
                    for index, feature_name in enumerate(feature_names)
                },
                "fit_summary": fit_summary,
            }
            run_summary = {
                "script": SCRIPT_NAME,
                "feature_variant": feature_variant,
                "objective_name": objective_name,
                "feature_count": len(feature_names),
                "feature_names": feature_names,
                "fit_summary": fit_summary,
                "calibration": calibration,
                "validation_average_precision": metrics["validation"]["average_precision"],
                "test_average_precision": metrics["test"]["average_precision"],
                "validation_top_0.1pct_precision": metrics["validation"]["top_slices"]["top_0.1pct"]["precision"],
                "test_top_0.1pct_precision": metrics["test"]["top_slices"]["top_0.1pct"]["precision"],
                "validation_f1_at_0.5": f1_value(metrics, "validation", "probability_threshold_0_5"),
                "test_f1_at_0.5": f1_value(metrics, "test", "probability_threshold_0_5"),
                "fit_row_count": len(validation_labels),
                "test_row_count": len(test_labels),
            }
            (combo_dir / "model.json").write_text(json.dumps(model_payload, indent=2) + "\n", encoding="utf-8")
            (combo_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")
            (combo_dir / "stacker_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

            summary_rows.append(summary_row(combo_name, "exploratory", metrics))
            combo_summaries[combo_name] = run_summary

    summary_rows.sort(key=lambda row: (-float(row["test_average_precision"]), row["row_name"]))
    probe_summary = {
        "script": SCRIPT_NAME,
        "base_model_dir": str(args.base_model_dir),
        "official_model_dir": None if args.official_model_dir is None else str(args.official_model_dir),
        "x1_reference_dir": None if args.x1_reference_dir is None else str(args.x1_reference_dir),
        "context_cache_path": str(args.context_cache_path),
        "feature_variants": feature_variants,
        "objective_variants": objective_variants,
        "calibrate_validation_best_f1_to_half": args.calibrate_validation_best_f1_to_half,
        "summary_rows": summary_rows,
        "combo_summaries": combo_summaries,
    }
    write_summary_csv(summary_rows, output_dir / "probe_summary.csv")
    (output_dir / "probe_summary.json").write_text(json.dumps(probe_summary, indent=2) + "\n", encoding="utf-8")
    write_report(summary_rows, output_dir / "probe_report.md")

    print("X2 pairwise ranker probe completed.")
    for row in summary_rows:
        print(
            f"{row['row_name']}: test AP={row['test_average_precision']}, "
            f"test top0.1={row['test_top_0.1pct_precision']}, test F1@0.5={row['test_f1_at_0.5']}"
        )


if __name__ == "__main__":
    main()
