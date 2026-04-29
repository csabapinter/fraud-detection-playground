from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType


DEFAULT_BASE_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10")
DEFAULT_OFFICIAL_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/ratt_gbdt_exp_x1_context_combiner_probe_iter1")
RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
SCRIPT_NAME = "scripts/30_probe_ratt_gbdt_context_combiner_x1.py"

VARIANT_ORDER = (
    "scores_only",
    "pair_presence_only",
    "core_context",
    "core_no_cold_start",
    "core_no_pair_depth",
    "extended_context",
)
CONTEXT_CACHE_FEATURE_NAMES = (
    "has_prior_pair",
    "pair_log_prior_tx_count",
    "pair_log_active_day_count",
    "pair_days_since_last_activity_capped_30",
    "pair_prior_amount_mismatch_fraction",
    "pair_prior_currency_mismatch_fraction",
    "pair_log_1d_tx_count",
    "source_log_prior_total_tx_count",
    "target_log_prior_total_tx_count",
    "source_log_active_day_count",
    "target_log_active_day_count",
    "source_new_flag",
    "target_new_flag",
    "cold_start_flag",
    "both_new_flag",
)


@dataclass(frozen=True)
class JoinedPrediction:
    tx_id: str
    timestamp: str
    date: str
    label: int
    stacker_score: float
    stacker_probability: float
    ratt_score: float
    ratt_probability: float


@dataclass(frozen=True)
class ContextualRow:
    tx_id: str
    timestamp: str
    date: str
    label: int
    stacker_score: float
    stacker_probability: float
    ratt_score: float
    ratt_probability: float
    feature_values: dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Probe the first X1 context-aware final combiner over stacker and direct-RATT "
            "scores using a narrow prior-pair and cold-start context block."
        )
    )
    parser.add_argument("--base-model-dir", type=Path, default=DEFAULT_BASE_MODEL_DIR)
    parser.add_argument("--official-model-dir", type=Path, default=DEFAULT_OFFICIAL_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--benchmark-dir", type=Path, default=None)
    parser.add_argument("--context-cache-path", type=Path, default=None)
    parser.add_argument("--rebuild-context-cache", action="store_true")
    parser.add_argument(
        "--variant",
        action="append",
        choices=VARIANT_ORDER,
        default=[],
        help="Variant to run. Repeat to run multiple. Defaults to all X1 variants.",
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


def clamp_probability(value: float) -> float:
    return min(max(value, 1e-15), 1.0 - 1e-15)


def sigmoid(score: float) -> float:
    if score >= 0.0:
        exp_term = math.exp(-score)
        return 1.0 / (1.0 + exp_term)
    exp_term = math.exp(score)
    return exp_term / (1.0 + exp_term)


def logit(probability: float) -> float:
    probability = clamp_probability(probability)
    return math.log(probability / (1.0 - probability))


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv_by_tx_id(path: Path) -> dict[str, dict[str, str]]:
    require_file(path)
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        return {str(row["tx_id"]): row for row in reader}


def load_joined_split(model_dir: Path, split_name: str) -> list[JoinedPrediction]:
    final_rows = load_csv_by_tx_id(model_dir / f"final_{split_name}_predictions.csv")
    ratt_rows = load_csv_by_tx_id(model_dir / f"{split_name}_ratt_predictions.csv")
    missing_in_ratt = sorted(set(final_rows) - set(ratt_rows))
    missing_in_final = sorted(set(ratt_rows) - set(final_rows))
    if missing_in_ratt or missing_in_final:
        raise ValueError(
            f"Prediction tx_id mismatch for {split_name}: "
            f"{len(missing_in_ratt)} missing in RATT, {len(missing_in_final)} missing in final."
        )

    joined: list[JoinedPrediction] = []
    for tx_id, final_row in final_rows.items():
        ratt_row = ratt_rows[tx_id]
        final_label = int(final_row["label"])
        ratt_label = int(ratt_row["label"])
        if final_label != ratt_label:
            raise ValueError(f"Label mismatch for {tx_id}: final={final_label}, ratt={ratt_label}")
        timestamp = str(final_row["timestamp"])
        joined.append(
            JoinedPrediction(
                tx_id=tx_id,
                timestamp=timestamp,
                date=timestamp[:10],
                label=final_label,
                stacker_score=float(final_row["score"]),
                stacker_probability=float(final_row["probability"]),
                ratt_score=float(ratt_row["score"]),
                ratt_probability=float(ratt_row["probability"]),
            )
        )
    return joined


def load_metric_predictions(model_dir: Path, split_name: str, ratt_module: ModuleType) -> list[object]:
    rows = load_csv_by_tx_id(model_dir / f"final_{split_name}_predictions.csv")
    predictions: list[object] = []
    for row in rows.values():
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


def default_context_cache_path(base_model_dir: Path) -> Path:
    return Path("data/7_modeling") / f"ratt_gbdt_exp_x1_context_cache_{base_model_dir.name}.csv"


def resolve_benchmark_dir(args: argparse.Namespace, base_model: dict[str, object]) -> Path:
    benchmark_dir = args.benchmark_dir or Path(str(base_model["benchmark_dir"]))
    require_file(benchmark_dir / "shared_sample_manifest.csv")
    require_file(benchmark_dir / "pair_feature_lookup.csv")
    require_file(benchmark_dir / "account_dynamic_features_by_day.csv")
    return benchmark_dir


def load_pair_feature_rows(benchmark_dir: Path) -> dict[str, dict[str, str]]:
    pair_lookup_path = benchmark_dir / "pair_feature_lookup.csv"
    require_file(pair_lookup_path)
    rows_by_tx_id: dict[str, dict[str, str]] = {}
    with pair_lookup_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            rows_by_tx_id[str(row["tx_id"])] = row
    return rows_by_tx_id


def build_context_feature_maps(
    *,
    benchmark_dir: Path,
    ratt_module: ModuleType,
) -> dict[str, dict[str, float]]:
    _rows_by_split, manifest_by_tx_id = ratt_module.load_manifest(benchmark_dir)
    local_dynamic_rows = ratt_module.load_local_dynamic_rows(benchmark_dir, manifest_by_tx_id)
    pair_feature_rows = load_pair_feature_rows(benchmark_dir)
    context_by_tx_id: dict[str, dict[str, float]] = {}
    for tx_id, manifest in manifest_by_tx_id.items():
        pair_row = pair_feature_rows.get(tx_id)
        if pair_row is None:
            raise ValueError(f"Missing pair-feature row for tx_id={tx_id}")
        source_dynamic_values = local_dynamic_rows[(manifest.snapshot_day, manifest.source_node_id)]
        target_dynamic_values = local_dynamic_rows[(manifest.snapshot_day, manifest.target_node_id)]
        source_dynamic_map = {
            feature_name: float(value)
            for feature_name, value in zip(ratt_module.LOCAL_DYNAMIC_FEATURE_FIELDS, source_dynamic_values)
        }
        target_dynamic_map = {
            feature_name: float(value)
            for feature_name, value in zip(ratt_module.LOCAL_DYNAMIC_FEATURE_FIELDS, target_dynamic_values)
        }

        source_new_flag = 1.0 if source_dynamic_map["has_prior_activity"] < 0.5 else 0.0
        target_new_flag = 1.0 if target_dynamic_map["has_prior_activity"] < 0.5 else 0.0
        context_by_tx_id[tx_id] = {
            "has_prior_pair": float(pair_row["has_prior_pair"]),
            "pair_log_prior_tx_count": math.log1p(max(0.0, float(pair_row["pair__prior_tx_count"]))),
            "pair_log_active_day_count": math.log1p(max(0.0, float(pair_row["pair__pair_active_day_count"]))),
            "pair_days_since_last_activity_capped_30": min(
                30.0,
                max(0.0, float(pair_row["pair__pair_days_since_last_activity"])),
            ),
            "pair_prior_amount_mismatch_fraction": float(pair_row["pair__prior_amount_mismatch_fraction"]),
            "pair_prior_currency_mismatch_fraction": float(pair_row["pair__prior_currency_mismatch_fraction"]),
            "pair_log_1d_tx_count": math.log1p(max(0.0, float(pair_row["pair__prior_1d_tx_count"]))),
            "source_log_prior_total_tx_count": math.log1p(max(0.0, source_dynamic_map["prior_total_tx_count"])),
            "target_log_prior_total_tx_count": math.log1p(max(0.0, target_dynamic_map["prior_total_tx_count"])),
            "source_log_active_day_count": math.log1p(max(0.0, source_dynamic_map["active_day_count"])),
            "target_log_active_day_count": math.log1p(max(0.0, target_dynamic_map["active_day_count"])),
            "source_new_flag": source_new_flag,
            "target_new_flag": target_new_flag,
            "cold_start_flag": 1.0 if source_new_flag > 0.5 or target_new_flag > 0.5 else 0.0,
            "both_new_flag": 1.0 if source_new_flag > 0.5 and target_new_flag > 0.5 else 0.0,
        }
    return context_by_tx_id


def attach_context(rows: list[JoinedPrediction], context_by_tx_id: dict[str, dict[str, float]]) -> list[ContextualRow]:
    contextual_rows: list[ContextualRow] = []
    for row in rows:
        feature_values = context_by_tx_id.get(row.tx_id)
        if feature_values is None:
            raise ValueError(f"Missing context row for tx_id={row.tx_id}")
        contextual_rows.append(
            ContextualRow(
                tx_id=row.tx_id,
                timestamp=row.timestamp,
                date=row.date,
                label=row.label,
                stacker_score=row.stacker_score,
                stacker_probability=row.stacker_probability,
                ratt_score=row.ratt_score,
                ratt_probability=row.ratt_probability,
                feature_values=feature_values,
            )
        )
    return contextual_rows


def write_context_cache(rows_by_split: dict[str, list[ContextualRow]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "split_name",
        "tx_id",
        "timestamp",
        "date",
        "label",
        "stacker_score",
        "stacker_probability",
        "ratt_score",
        "ratt_probability",
        *CONTEXT_CACHE_FEATURE_NAMES,
    ]
    with output_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for split_name in ("validation", "test"):
            for row in rows_by_split.get(split_name, []):
                cache_row = {
                    "split_name": split_name,
                    "tx_id": row.tx_id,
                    "timestamp": row.timestamp,
                    "date": row.date,
                    "label": row.label,
                    "stacker_score": row.stacker_score,
                    "stacker_probability": row.stacker_probability,
                    "ratt_score": row.ratt_score,
                    "ratt_probability": row.ratt_probability,
                }
                for feature_name in CONTEXT_CACHE_FEATURE_NAMES:
                    cache_row[feature_name] = row.feature_values[feature_name]
                writer.writerow(cache_row)


def load_context_cache(cache_path: Path) -> dict[str, list[ContextualRow]]:
    require_file(cache_path)
    rows_by_split: dict[str, list[ContextualRow]] = {"validation": [], "test": []}
    with cache_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            split_name = str(row["split_name"])
            if split_name not in rows_by_split:
                continue
            rows_by_split[split_name].append(
                ContextualRow(
                    tx_id=str(row["tx_id"]),
                    timestamp=str(row["timestamp"]),
                    date=str(row["date"]),
                    label=int(row["label"]),
                    stacker_score=float(row["stacker_score"]),
                    stacker_probability=float(row["stacker_probability"]),
                    ratt_score=float(row["ratt_score"]),
                    ratt_probability=float(row["ratt_probability"]),
                    feature_values={
                        feature_name: float(row[feature_name])
                        for feature_name in CONTEXT_CACHE_FEATURE_NAMES
                    },
                )
            )
    return rows_by_split


def variant_feature_names(variant_name: str) -> list[str]:
    base = ["stacker_logit", "ratt_logit"]
    if variant_name == "scores_only":
        return base

    pair_presence_only = [
        "has_prior_pair",
        "stacker_logit_x_has_prior_pair",
        "ratt_logit_x_has_prior_pair",
    ]
    if variant_name == "pair_presence_only":
        return base + pair_presence_only

    core_context = [
        "has_prior_pair",
        "cold_start_flag",
        "pair_log_prior_tx_count",
        "pair_log_active_day_count",
        "stacker_logit_x_has_prior_pair",
        "ratt_logit_x_has_prior_pair",
        "stacker_logit_x_cold_start_flag",
        "ratt_logit_x_cold_start_flag",
        "stacker_logit_x_pair_log_prior_tx_count",
        "ratt_logit_x_pair_log_prior_tx_count",
        "stacker_logit_x_pair_log_active_day_count",
        "ratt_logit_x_pair_log_active_day_count",
    ]
    if variant_name == "core_context":
        return base + core_context

    if variant_name == "core_no_cold_start":
        return base + [
            "has_prior_pair",
            "pair_log_prior_tx_count",
            "pair_log_active_day_count",
            "stacker_logit_x_has_prior_pair",
            "ratt_logit_x_has_prior_pair",
            "stacker_logit_x_pair_log_prior_tx_count",
            "ratt_logit_x_pair_log_prior_tx_count",
            "stacker_logit_x_pair_log_active_day_count",
            "ratt_logit_x_pair_log_active_day_count",
        ]

    if variant_name == "core_no_pair_depth":
        return base + [
            "has_prior_pair",
            "cold_start_flag",
            "stacker_logit_x_has_prior_pair",
            "ratt_logit_x_has_prior_pair",
            "stacker_logit_x_cold_start_flag",
            "ratt_logit_x_cold_start_flag",
        ]

    if variant_name == "extended_context":
        extended = [
            "source_new_flag",
            "target_new_flag",
            "both_new_flag",
            "pair_days_since_last_activity_capped_30",
            "pair_prior_amount_mismatch_fraction",
            "pair_prior_currency_mismatch_fraction",
            "pair_log_1d_tx_count",
            "source_log_prior_total_tx_count",
            "target_log_prior_total_tx_count",
            "source_log_active_day_count",
            "target_log_active_day_count",
            "stacker_logit_x_source_new_flag",
            "ratt_logit_x_target_new_flag",
            "stacker_logit_x_both_new_flag",
            "ratt_logit_x_pair_days_since_last_activity_capped_30",
            "stacker_logit_x_pair_prior_amount_mismatch_fraction",
            "ratt_logit_x_pair_prior_currency_mismatch_fraction",
            "stacker_logit_x_pair_log_1d_tx_count",
            "ratt_logit_x_source_log_prior_total_tx_count",
            "stacker_logit_x_target_log_prior_total_tx_count",
        ]
        return base + core_context + extended

    raise ValueError(f"Unexpected variant: {variant_name}")


def feature_value(row: ContextualRow, feature_name: str) -> float:
    if feature_name == "stacker_logit":
        return float(row.stacker_score)
    if feature_name == "ratt_logit":
        return float(row.ratt_score)
    if feature_name.startswith("stacker_logit_x_"):
        context_name = feature_name[len("stacker_logit_x_") :]
        return float(row.stacker_score) * float(row.feature_values[context_name])
    if feature_name.startswith("ratt_logit_x_"):
        context_name = feature_name[len("ratt_logit_x_") :]
        return float(row.ratt_score) * float(row.feature_values[context_name])
    return float(row.feature_values[feature_name])


def build_design_matrix(rows: list[ContextualRow], feature_names: list[str]) -> tuple[list[list[float]], list[int]]:
    matrix: list[list[float]] = []
    labels: list[int] = []
    for row in rows:
        matrix.append([feature_value(row, feature_name) for feature_name in feature_names])
        labels.append(int(row.label))
    return matrix, labels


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


def fit_logistic_combiner(
    *,
    feature_matrix: list[list[float]],
    labels: list[int],
    args: argparse.Namespace,
    ratt_module: ModuleType,
) -> dict[str, object]:
    ratt_module.require_torch()
    torch = ratt_module.torch
    assert torch is not None
    random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    device = torch.device("cpu")
    if args.device == "auto" and torch.cuda.is_available():
        device = torch.device("cuda")

    x_tensor = torch.tensor(feature_matrix, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(labels, dtype=torch.float32, device=device)
    positive_count = max(1, sum(labels))
    negative_count = max(1, len(labels) - sum(labels))
    pos_weight = torch.tensor([negative_count / positive_count], dtype=torch.float32, device=device)

    weights = torch.zeros(x_tensor.shape[1], dtype=torch.float32, device=device, requires_grad=True)
    bias = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam([weights, bias], lr=args.learning_rate)

    best_loss = float("inf")
    best_epoch = -1
    best_weights: list[float] | None = None
    best_bias = 0.0
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad()
        logits = x_tensor.matmul(weights) + bias
        loss = criterion(logits, y_tensor) + (args.l2 * torch.sum(weights * weights))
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
        raise RuntimeError("Failed to fit logistic combiner.")

    return {
        "weights": best_weights,
        "bias": best_bias,
        "best_epoch": best_epoch,
        "best_loss": best_loss,
        "fit_row_count": len(labels),
        "fit_positive_count": sum(labels),
        "fit_positive_class_weight": float(negative_count / positive_count),
        "device": str(device),
    }


def scores_from_matrix(
    matrix: list[list[float]],
    weights: list[float],
    bias: float,
) -> list[float]:
    return [
        bias + sum(value * weight for value, weight in zip(row, weights))
        for row in matrix
    ]


def predictions_from_scores(rows: list[ContextualRow], scores: list[float], ratt_module: ModuleType) -> list[object]:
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


def write_prediction_csv(predictions: list[object], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["tx_id", "timestamp", "label", "score", "probability"])
        for prediction in sorted(predictions, key=lambda row: (-float(row.score), str(row.tx_id))):
            writer.writerow(
                [
                    prediction.tx_id,
                    prediction.timestamp,
                    int(prediction.label),
                    float(prediction.score),
                    float(prediction.probability),
                ]
            )


def top_point_one_precision(metrics: dict[str, object], split_name: str) -> float | None:
    split_metrics = metrics[split_name]
    assert isinstance(split_metrics, dict)
    top_slices = split_metrics["top_slices"]
    assert isinstance(top_slices, dict)
    return top_slices["top_0.1pct"]["precision"]


def f1_value(metrics: dict[str, object], split_name: str, threshold_key: str) -> float | None:
    split_metrics = metrics[split_name]
    assert isinstance(split_metrics, dict)
    classification_metrics = split_metrics["classification_metrics"]
    assert isinstance(classification_metrics, dict)
    threshold_metrics = classification_metrics[threshold_key]
    assert isinstance(threshold_metrics, dict)
    value = threshold_metrics["f1"]
    return None if value is None else float(value)


def metric_row(
    *,
    variant_name: str,
    variant_kind: str,
    metrics: dict[str, object],
) -> dict[str, object]:
    return {
        "variant_name": variant_name,
        "variant_kind": variant_kind,
        "validation_average_precision": metrics["validation"]["average_precision"],
        "test_average_precision": metrics["test"]["average_precision"],
        "validation_roc_auc": metrics["validation"]["roc_auc"],
        "test_roc_auc": metrics["test"]["roc_auc"],
        "validation_top_0.1pct_precision": top_point_one_precision(metrics, "validation"),
        "test_top_0.1pct_precision": top_point_one_precision(metrics, "test"),
        "validation_top_1pct_precision": metrics["validation"]["top_slices"]["top_1.0pct"]["precision"],
        "test_top_1pct_precision": metrics["test"]["top_slices"]["top_1.0pct"]["precision"],
        "validation_f1_at_0.5": f1_value(metrics, "validation", "probability_threshold_0_5"),
        "test_f1_at_0.5": f1_value(metrics, "test", "probability_threshold_0_5"),
    }


def write_summary_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    fieldnames = [
        "variant_name",
        "variant_kind",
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


def write_report(
    *,
    summary_rows: list[dict[str, object]],
    selected_variants: list[str],
    output_path: Path,
) -> None:
    exploratory_rows = [row for row in summary_rows if row["variant_kind"] == "exploratory"]
    best_ap = max(exploratory_rows, key=lambda row: float(row["test_average_precision"])) if exploratory_rows else None
    best_top = max(exploratory_rows, key=lambda row: float(row["test_top_0.1pct_precision"])) if exploratory_rows else None
    lines = [
        "# X1 Context Combiner Probe",
        "",
        "This probe trains narrow validation-fit logistic combiners over the stacker and direct `RATT` logits,",
        "with progressively richer context around prior-pair support and cold-start behavior.",
        "",
        "Exploratory-only status:",
        "",
        "- these results are for X1 learning only",
        "- same-window wins here do not change the official canonical line",
        "",
        "Variants run:",
        "",
    ]
    for variant_name in selected_variants:
        lines.append(f"- `{variant_name}`")
    lines.extend(["", "Reference rows included:", "", "- `parent_stacker_only`", "- `official_canonical_w090`", ""])
    if best_ap is not None:
        lines.append(
            f"- best exploratory test AP: `{best_ap['variant_name']}` -> `{best_ap['test_average_precision']}`"
        )
    if best_top is not None:
        lines.append(
            f"- best exploratory test top `0.1%` precision: `{best_top['variant_name']}` -> `{best_top['test_top_0.1pct_precision']}`"
        )
    lines.append("")
    lines.append("See `probe_summary.csv` and the per-variant subdirectories for exact metrics and predictions.")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    selected_variants = args.variant or list(VARIANT_ORDER)
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    require_file(args.base_model_dir / "model.json")
    require_file(args.base_model_dir / "final_validation_predictions.csv")
    require_file(args.base_model_dir / "final_test_predictions.csv")
    require_file(args.base_model_dir / "validation_ratt_predictions.csv")
    require_file(args.base_model_dir / "test_ratt_predictions.csv")

    if args.official_model_dir is not None:
        require_file(args.official_model_dir / "final_validation_predictions.csv")
        require_file(args.official_model_dir / "final_test_predictions.csv")

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_x1_probe_impl")
    base_model = load_json(args.base_model_dir / "model.json")
    benchmark_dir = resolve_benchmark_dir(args, base_model)
    context_cache_path = args.context_cache_path or default_context_cache_path(args.base_model_dir)

    if context_cache_path.is_file() and not args.rebuild_context_cache:
        print(f"Loading cached X1 context rows from {context_cache_path}...")
        rows_by_split = load_context_cache(context_cache_path)
    else:
        print("Loading benchmark context for X1...")
        context_by_tx_id = build_context_feature_maps(
            benchmark_dir=benchmark_dir,
            ratt_module=ratt_module,
        )

        print("Joining base-model predictions with context rows...")
        rows_by_split = {
            "validation": attach_context(load_joined_split(args.base_model_dir, "validation"), context_by_tx_id),
            "test": attach_context(load_joined_split(args.base_model_dir, "test"), context_by_tx_id),
        }
        print(f"Writing X1 context cache to {context_cache_path}...")
        write_context_cache(rows_by_split, context_cache_path)

    validation_rows = rows_by_split["validation"]
    test_rows = rows_by_split["test"]

    summary_rows: list[dict[str, object]] = []
    variant_summaries: dict[str, object] = {}

    parent_predictions = {
        "validation": load_metric_predictions(args.base_model_dir, "validation", ratt_module),
        "test": load_metric_predictions(args.base_model_dir, "test", ratt_module),
    }
    parent_metrics = ratt_module.compute_metrics(
        split_predictions=parent_predictions,
        output_dir=output_dir,
        save_predictions=False,
        include_train=False,
    )
    summary_rows.append(
        metric_row(
            variant_name="parent_stacker_only",
            variant_kind="reference",
            metrics=parent_metrics,
        )
    )

    if args.official_model_dir is not None:
        official_predictions = {
            "validation": load_metric_predictions(args.official_model_dir, "validation", ratt_module),
            "test": load_metric_predictions(args.official_model_dir, "test", ratt_module),
        }
        official_metrics = ratt_module.compute_metrics(
            split_predictions=official_predictions,
            output_dir=output_dir,
            save_predictions=False,
            include_train=False,
        )
        summary_rows.append(
            metric_row(
                variant_name="official_canonical_w090",
                variant_kind="reference",
                metrics=official_metrics,
            )
        )
    else:
        official_metrics = None

    for variant_name in selected_variants:
        print(f"Training X1 variant: {variant_name}")
        feature_names = variant_feature_names(variant_name)
        train_matrix_raw, train_labels = build_design_matrix(validation_rows, feature_names)
        test_matrix_raw, test_labels = build_design_matrix(test_rows, feature_names)
        means, stds = fit_standardization(train_matrix_raw)
        train_matrix = apply_standardization(train_matrix_raw, means, stds)
        test_matrix = apply_standardization(test_matrix_raw, means, stds)

        fit_summary = fit_logistic_combiner(
            feature_matrix=train_matrix,
            labels=train_labels,
            args=args,
            ratt_module=ratt_module,
        )
        validation_scores = scores_from_matrix(train_matrix, fit_summary["weights"], fit_summary["bias"])
        test_scores = scores_from_matrix(test_matrix, fit_summary["weights"], fit_summary["bias"])

        split_predictions = {
            "validation": predictions_from_scores(validation_rows, validation_scores, ratt_module),
            "test": predictions_from_scores(test_rows, test_scores, ratt_module),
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

        variant_dir = output_dir / variant_name
        variant_dir.mkdir(parents=True, exist_ok=True)
        metrics = ratt_module.compute_metrics(
            split_predictions=split_predictions,
            output_dir=variant_dir,
            save_predictions=False,
            include_train=False,
        )
        write_prediction_csv(split_predictions["validation"], variant_dir / "final_validation_predictions.csv")
        write_prediction_csv(split_predictions["test"], variant_dir / "final_test_predictions.csv")
        shutil.copy2(args.base_model_dir / "validation_ratt_predictions.csv", variant_dir / "validation_ratt_predictions.csv")
        shutil.copy2(args.base_model_dir / "test_ratt_predictions.csv", variant_dir / "test_ratt_predictions.csv")

        model_payload = {
            "model_type": "ratt_gbdt_x1_context_logistic_combiner_v1",
            "script": SCRIPT_NAME,
            "base_model_dir": str(args.base_model_dir),
            "official_model_dir": None if args.official_model_dir is None else str(args.official_model_dir),
            "benchmark_dir": str(benchmark_dir),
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
            "fit_row_count": len(train_labels),
            "test_row_count": len(test_labels),
        }
        (variant_dir / "model.json").write_text(json.dumps(model_payload, indent=2) + "\n", encoding="utf-8")
        (variant_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")
        (variant_dir / "stacker_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

        row = metric_row(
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
        "official_model_dir": None if args.official_model_dir is None else str(args.official_model_dir),
        "benchmark_dir": str(benchmark_dir),
        "context_cache_path": str(context_cache_path),
        "selected_variants": selected_variants,
        "calibrate_validation_best_f1_to_half": args.calibrate_validation_best_f1_to_half,
        "summary_rows": summary_rows,
        "variant_summaries": variant_summaries,
    }
    write_summary_csv(summary_rows, output_dir / "probe_summary.csv")
    (output_dir / "probe_summary.json").write_text(json.dumps(probe_summary, indent=2) + "\n", encoding="utf-8")
    write_report(
        summary_rows=summary_rows,
        selected_variants=selected_variants,
        output_path=output_dir / "probe_report.md",
    )

    print("X1 context combiner probe completed.")
    for row in summary_rows:
        print(
            f"{row['variant_name']}: test AP={row['test_average_precision']}, "
            f"test top0.1={row['test_top_0.1pct_precision']}, test F1@0.5={row['test_f1_at_0.5']}"
        )


if __name__ == "__main__":
    main()
