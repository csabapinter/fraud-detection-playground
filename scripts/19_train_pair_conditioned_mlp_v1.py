from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path


"""
Train the pair-conditioned non-GNN control for the next graph research phase.

This model is intentionally parallel to the planned edge-aware GNN candidate,
but it has no graph message-passing step. Each scored transaction is modeled
from:

- raw source account state at the correct snapshot day
- raw target account state at the correct snapshot day
- a shared node encoder applied independently to source and target
- explicit prior-only pair features with `has_prior_pair`
- current transaction features

The benchmark rows come from the shared sample manifest prepared by
`scripts/18_prepare_pair_conditioned_benchmark_v1.py`. That keeps the local
control directly comparable to the later pair-conditioned GNN.
"""


DEFAULT_BENCHMARK_DIR = Path("data/8_graph_export/pair_conditioned_benchmark_v1_debug")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/pair_conditioned_mlp_v1")
SCRIPT_NAME = "scripts/19_train_pair_conditioned_mlp_v1.py"

SPLIT_ORDER = ("train", "validation", "test")
ALERT_RATES = (0.001, 0.005, 0.01)

ACCOUNT_DYNAMIC_NON_FEATURE_COLUMNS = {"snapshot_day", "node_id"}
SCORED_TRANSACTION_NON_FEATURE_COLUMNS = {
    "tx_id",
    "row_number",
    "timestamp",
    "date",
    "split_name",
    "snapshot_day",
    "source_node_id",
    "target_node_id",
    "is_laundering",
}
PAIR_LOOKUP_NON_FEATURE_COLUMNS = {
    "tx_id",
    "row_number",
    "timestamp",
    "date",
    "split_name",
    "snapshot_day",
    "source_node_id",
    "target_node_id",
}
TRANSACTION_CATEGORICAL_FEATURES = (
    "payment_format",
    "payment_currency",
    "receiving_currency",
)
ENTITY_TYPE_FEATURE = "entity_type"


TORCH_IMPORT_ERROR: Exception | None = None
try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except ModuleNotFoundError as exc:  # pragma: no cover
    torch = None
    F = None
    nn = None
    TORCH_IMPORT_ERROR = exc


@dataclass
class ManifestRow:
    split_name: str
    date: str
    snapshot_day: str
    tx_id: str
    row_number: int
    timestamp: str
    source_node_id: int
    target_node_id: int
    is_laundering: int
    sample_rank: int


@dataclass
class RawJoinedSample:
    tx_id: str
    row_number: int
    timestamp: str
    date: str
    split_name: str
    label: int
    source_dynamic_values: list[float]
    source_entity_type: str
    target_dynamic_values: list[float]
    target_entity_type: str
    pair_numeric_values: list[float]
    tx_numeric_values: list[float]
    tx_categorical_values: list[str]


@dataclass
class PreparedSplit:
    tx_ids: list[str]
    timestamps: list[str]
    dates: list[str]
    labels: object
    source_raw: object
    target_raw: object
    pair_features: object
    tx_features: object


@dataclass
class MetricPrediction:
    tx_id: str
    timestamp: str
    date: str
    label: int
    score: float
    probability: float


def require_torch() -> None:
    if TORCH_IMPORT_ERROR is not None:
        raise ImportError(
            "pair_conditioned_mlp_v1 requires PyTorch. Install it in the project venv before running this script."
        )


if torch is not None:
    class SmallEncoder(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
            super().__init__()
            self.linear1 = nn.Linear(input_dim, hidden_dim)
            self.linear2 = nn.Linear(hidden_dim, hidden_dim)
            self.dropout = dropout

        def forward(self, x: object) -> object:
            x = self.linear1(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.linear2(x)
            x = F.relu(x)
            return x


    class PairConditionedMLP(nn.Module):
        def __init__(
            self,
            raw_node_dim: int,
            pair_feature_dim: int,
            tx_feature_dim: int,
            hidden_dim: int,
            scorer_hidden_dim: int,
            dropout: float,
        ) -> None:
            super().__init__()
            self.node_encoder = SmallEncoder(raw_node_dim, hidden_dim, dropout)
            self.pair_encoder = SmallEncoder(pair_feature_dim, hidden_dim, dropout)
            self.tx_encoder = SmallEncoder(tx_feature_dim, hidden_dim, dropout)
            scorer_input_dim = (2 * raw_node_dim) + (2 * hidden_dim) + hidden_dim + hidden_dim
            self.scorer_linear1 = nn.Linear(scorer_input_dim, scorer_hidden_dim)
            self.scorer_linear2 = nn.Linear(scorer_hidden_dim, 1)
            self.dropout = dropout

        def forward(
            self,
            source_raw: object,
            target_raw: object,
            pair_features: object,
            tx_features: object,
        ) -> object:
            source_base = self.node_encoder(source_raw)
            target_base = self.node_encoder(target_raw)
            pair_repr = self.pair_encoder(pair_features)
            tx_repr = self.tx_encoder(tx_features)
            combined = torch.cat(
                [source_raw, target_raw, source_base, target_base, pair_repr, tx_repr],
                dim=1,
            )
            hidden = self.scorer_linear1(combined)
            hidden = F.relu(hidden)
            hidden = F.dropout(hidden, p=self.dropout, training=self.training)
            logits = self.scorer_linear2(hidden)
            return logits.squeeze(-1)
else:
    class PairConditionedMLP:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the pair-conditioned non-GNN control on the redesigned benchmark.")
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help="Prepared benchmark directory from scripts/18_prepare_pair_conditioned_benchmark_v1.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where model artifacts and metrics should be written.",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=64,
        help="Working hidden width for the node, pair, and transaction encoders.",
    )
    parser.add_argument(
        "--scorer-hidden-dim",
        type=int,
        default=64,
        help="Hidden width of the final scorer MLP.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="Dropout used inside the encoders and final scorer.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Maximum number of Adam epochs.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
        help="Adam learning rate.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-5,
        help="Adam weight decay.",
    )
    parser.add_argument(
        "--positive-class-weight",
        type=float,
        default=None,
        help="Optional manual weight for positive examples. Defaults to neg/pos on the loaded train split.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8192,
        help="Training minibatch size.",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=32768,
        help="Evaluation minibatch size.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Early stopping patience on validation average precision.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use: auto, cpu, or cuda.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=2026,
        help="Random seed for initialization and minibatch shuffling.",
    )
    parser.add_argument(
        "--drop-feature",
        action="append",
        default=[],
        help=(
            "Drop a feature family member by name. Valid names include dynamic node features, "
            "`entity_type`, pair features such as `has_prior_pair` or `pair__prior_tx_count`, "
            "and transaction features such as `payment_format`."
        ),
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Write per-split prediction CSVs for validation and test.",
    )
    parser.add_argument(
        "--report-train-metrics",
        action="store_true",
        help="Include train metrics in the written artifacts.",
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file is missing: {path}")


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def clamp_probability(value: float) -> float:
    return min(max(value, 1e-15), 1.0 - 1e-15)


def average_precision_and_top_slices(predictions: list[MetricPrediction]) -> tuple[float | None, dict[str, dict[str, float | int]]]:
    total_count = len(predictions)
    positive_count = sum(prediction.label for prediction in predictions)
    if total_count == 0 or positive_count == 0:
        return None, {}

    ranked = sorted(predictions, key=lambda item: (-item.score, item.tx_id))
    top_counts = {rate: max(1, math.ceil(total_count * rate)) for rate in ALERT_RATES}
    top_metrics: dict[str, dict[str, float | int]] = {}
    positive_so_far = 0
    rank = 0
    average_precision_sum = 0.0

    for prediction in ranked:
        rank += 1
        if prediction.label == 1:
            positive_so_far += 1
            average_precision_sum += positive_so_far / rank

        for rate, cutoff in top_counts.items():
            key = f"top_{rate * 100:.1f}pct"
            if rank == cutoff:
                top_metrics[key] = {
                    "k": cutoff,
                    "precision": positive_so_far / cutoff,
                    "recall": positive_so_far / positive_count,
                    "true_positives": positive_so_far,
                }

    for rate, cutoff in top_counts.items():
        key = f"top_{rate * 100:.1f}pct"
        if key not in top_metrics:
            top_metrics[key] = {
                "k": total_count,
                "precision": positive_so_far / total_count,
                "recall": positive_so_far / positive_count,
                "true_positives": positive_so_far,
            }

    return average_precision_sum / positive_count, top_metrics


def roc_auc(predictions: list[MetricPrediction]) -> float | None:
    total_count = len(predictions)
    positive_count = sum(prediction.label for prediction in predictions)
    negative_count = total_count - positive_count
    if total_count == 0 or positive_count == 0 or negative_count == 0:
        return None

    ranked = sorted(predictions, key=lambda item: (item.score, item.tx_id))
    negative_before_group = 0
    auc_pairs = 0.0
    current_score: float | None = None
    group_positive = 0
    group_negative = 0

    def flush_group() -> int:
        nonlocal auc_pairs, group_positive, group_negative
        auc_pairs += (group_positive * negative_before_group) + (0.5 * group_positive * group_negative)
        return group_negative

    for prediction in ranked:
        if current_score is None:
            current_score = prediction.score
        elif prediction.score != current_score:
            negative_before_group += flush_group()
            group_positive = 0
            group_negative = 0
            current_score = prediction.score

        if prediction.label == 1:
            group_positive += 1
        else:
            group_negative += 1

    if current_score is not None:
        negative_before_group += flush_group()

    return auc_pairs / (positive_count * negative_count)


def classification_metrics_from_counts(
    total_count: int,
    positive_count: int,
    threshold: float,
    true_positive_count: int,
    false_positive_count: int,
) -> dict[str, float | int | None]:
    negative_count = total_count - positive_count
    predicted_positive_count = true_positive_count + false_positive_count
    false_negative_count = positive_count - true_positive_count
    true_negative_count = negative_count - false_positive_count
    precision = 0.0 if predicted_positive_count == 0 else true_positive_count / predicted_positive_count
    recall = None if positive_count == 0 else true_positive_count / positive_count
    f1 = None if recall is None else (0.0 if precision + recall == 0.0 else (2.0 * precision * recall) / (precision + recall))
    return {
        "threshold": threshold,
        "predicted_positive_count": predicted_positive_count,
        "true_positive_count": true_positive_count,
        "false_positive_count": false_positive_count,
        "true_negative_count": true_negative_count,
        "false_negative_count": false_negative_count,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def classification_metrics_at_probability_threshold(
    predictions: list[MetricPrediction],
    threshold: float,
) -> dict[str, float | int | None]:
    total_count = len(predictions)
    positive_count = sum(prediction.label for prediction in predictions)
    true_positive_count = 0
    false_positive_count = 0
    for prediction in predictions:
        if prediction.probability >= threshold:
            if prediction.label == 1:
                true_positive_count += 1
            else:
                false_positive_count += 1
    return classification_metrics_from_counts(
        total_count=total_count,
        positive_count=positive_count,
        threshold=threshold,
        true_positive_count=true_positive_count,
        false_positive_count=false_positive_count,
    )


def best_f1_probability_threshold(predictions: list[MetricPrediction]) -> dict[str, float | int | None] | None:
    total_count = len(predictions)
    positive_count = sum(prediction.label for prediction in predictions)
    if total_count == 0 or positive_count == 0:
        return None

    ranked = sorted(predictions, key=lambda item: (-item.probability, item.tx_id))
    predicted_positive_count = 0
    true_positive_count = 0
    current_probability: float | None = None
    group_count = 0
    group_true_positive_count = 0
    best_metrics: dict[str, float | int | None] | None = None
    best_f1 = -1.0

    def evaluate_group(threshold: float) -> None:
        nonlocal predicted_positive_count, true_positive_count, best_metrics, best_f1
        predicted_positive_count += group_count
        true_positive_count += group_true_positive_count
        precision = true_positive_count / predicted_positive_count
        recall = true_positive_count / positive_count
        f1 = 0.0 if precision + recall == 0.0 else (2.0 * precision * recall) / (precision + recall)
        if f1 > best_f1 + 1e-15:
            best_f1 = f1
            best_metrics = classification_metrics_from_counts(
                total_count=total_count,
                positive_count=positive_count,
                threshold=threshold,
                true_positive_count=true_positive_count,
                false_positive_count=predicted_positive_count - true_positive_count,
            )

    for prediction in ranked:
        probability = float(prediction.probability)
        if current_probability is None:
            current_probability = probability
        elif probability != current_probability:
            evaluate_group(current_probability)
            group_count = 0
            group_true_positive_count = 0
            current_probability = probability

        group_count += 1
        if prediction.label == 1:
            group_true_positive_count += 1

    if current_probability is not None:
        evaluate_group(current_probability)

    return best_metrics


def logloss(predictions: list[MetricPrediction]) -> float | None:
    if not predictions:
        return None
    total = 0.0
    for prediction in predictions:
        probability = clamp_probability(prediction.probability)
        if prediction.label == 1:
            total -= math.log(probability)
        else:
            total -= math.log(1.0 - probability)
    return total / len(predictions)


def save_prediction_csv(predictions: list[MetricPrediction], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["tx_id", "timestamp", "date", "label", "score", "probability"])
        for prediction in sorted(predictions, key=lambda item: (-item.score, item.tx_id)):
            writer.writerow(
                [
                    prediction.tx_id,
                    prediction.timestamp,
                    prediction.date,
                    prediction.label,
                    prediction.score,
                    prediction.probability,
                ]
            )


def standardize(values: list[float], means: list[float], stds: list[float]) -> list[float]:
    return [
        (value - means[index]) / stds[index]
        for index, value in enumerate(values)
    ]


def one_hot(code: int, size: int) -> list[float]:
    vector = [0.0] * size
    if 0 <= code < size:
        vector[code] = 1.0
    return vector


def positive_rate_from_labels(labels: list[int]) -> float | None:
    if not labels:
        return None
    return sum(labels) / len(labels)


def torch_device_from_arg(device_name: str) -> object:
    require_torch()
    if device_name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_name)


def set_random_seed(seed: int) -> None:
    require_torch()
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def shuffled_batches(size: int, batch_size: int, rng: random.Random) -> list[list[int]]:
    indices = list(range(size))
    rng.shuffle(indices)
    return [indices[start : start + batch_size] for start in range(0, size, batch_size)]


def metrics_from_predictions(predictions: list[MetricPrediction]) -> dict[str, object]:
    row_count = len(predictions)
    positive_count = sum(prediction.label for prediction in predictions)
    average_precision, top_slices = average_precision_and_top_slices(predictions)
    return {
        "row_count": row_count,
        "positive_count": positive_count,
        "positive_rate": (positive_count / row_count) if row_count else None,
        "average_precision": average_precision,
        "roc_auc": roc_auc(predictions),
        "logloss": logloss(predictions),
        "top_slices": top_slices,
        "classification_metrics": {
            "probability_threshold_0_5": classification_metrics_at_probability_threshold(predictions, 0.5),
        },
    }


def compute_metrics(
    split_predictions: dict[str, list[MetricPrediction]],
    output_dir: Path,
    save_predictions: bool,
    include_train: bool,
) -> dict[str, object]:
    metrics: dict[str, object] = {}
    metric_splits = SPLIT_ORDER if include_train else ("validation", "test")
    validation_best_f1_metrics = best_f1_probability_threshold(split_predictions.get("validation", []))
    if validation_best_f1_metrics is not None:
        metrics["threshold_selection"] = {
            "validation_best_f1": {
                "selection_split": "validation",
                **validation_best_f1_metrics,
            }
        }
    

    for split_name in metric_splits:
        predictions = split_predictions.get(split_name, [])
        split_metrics = metrics_from_predictions(predictions)
        if validation_best_f1_metrics is not None:
            split_metrics["classification_metrics"]["validation_best_f1_threshold"] = (
                classification_metrics_at_probability_threshold(
                    predictions,
                    float(validation_best_f1_metrics["threshold"]),
                )
            )
        per_day_predictions: dict[str, list[MetricPrediction]] = {}
        for prediction in predictions:
            per_day_predictions.setdefault(prediction.date, []).append(prediction)
        split_metrics["per_day"] = {
            day_value: metrics_from_predictions(day_predictions)
            for day_value, day_predictions in sorted(per_day_predictions.items())
        }
        metrics[split_name] = split_metrics

        if save_predictions and predictions:
            save_prediction_csv(predictions, output_dir / f"{split_name}_predictions.csv")

    if "validation" in metrics and "test" in metrics:
        metrics["validation_to_test_gap"] = {
            "average_precision_delta": (
                None
                if metrics["validation"]["average_precision"] is None or metrics["test"]["average_precision"] is None
                else metrics["test"]["average_precision"] - metrics["validation"]["average_precision"]
            ),
            "roc_auc_delta": (
                None
                if metrics["validation"]["roc_auc"] is None or metrics["test"]["roc_auc"] is None
                else metrics["test"]["roc_auc"] - metrics["validation"]["roc_auc"]
            ),
        }

    return metrics


def selection_metric_name(split_samples: dict[str, list[RawJoinedSample]]) -> str:
    if split_samples["validation"]:
        return "validation_average_precision"
    return "train_logloss"


def select_metric_value(
    metric_name: str,
    validation_predictions: list[MetricPrediction],
    train_predictions: list[MetricPrediction],
) -> float:
    if metric_name == "validation_average_precision":
        ap, _ = average_precision_and_top_slices(validation_predictions)
        return -1.0 if ap is None else ap
    train_logloss = logloss(train_predictions)
    return float("-inf") if train_logloss is None else -train_logloss


def dynamic_feature_names(feature_schema: dict[str, object], dropped_features: set[str]) -> list[str]:
    return [
        name
        for name in feature_schema["tables"]["account_dynamic_features_by_day"]["columns"]
        if name not in ACCOUNT_DYNAMIC_NON_FEATURE_COLUMNS and name not in dropped_features
    ]


def pair_feature_names(benchmark_feature_schema: dict[str, object], dropped_features: set[str]) -> list[str]:
    return [
        name
        for name in benchmark_feature_schema["tables"]["pair_feature_lookup"]["columns"]
        if name not in PAIR_LOOKUP_NON_FEATURE_COLUMNS and name not in dropped_features
    ]


def transaction_feature_names(feature_schema: dict[str, object], dropped_features: set[str]) -> tuple[list[str], list[str]]:
    numeric = [
        name
        for name in feature_schema["tables"]["scored_transactions"]["columns"]
        if name not in SCORED_TRANSACTION_NON_FEATURE_COLUMNS
        and name not in TRANSACTION_CATEGORICAL_FEATURES
        and name not in dropped_features
    ]
    categorical = [
        name
        for name in TRANSACTION_CATEGORICAL_FEATURES
        if name in feature_schema["tables"]["scored_transactions"]["columns"] and name not in dropped_features
    ]
    return numeric, categorical


def load_manifest(benchmark_dir: Path) -> tuple[dict[str, list[ManifestRow]], dict[str, ManifestRow], dict[str, set[int]], set[int]]:
    manifest_path = benchmark_dir / "shared_sample_manifest.csv"
    require_file(manifest_path)

    rows_by_split: dict[str, list[ManifestRow]] = {split_name: [] for split_name in SPLIT_ORDER}
    manifest_by_tx_id: dict[str, ManifestRow] = {}
    needed_nodes_by_day: dict[str, set[int]] = {}
    needed_node_ids: set[int] = set()

    with manifest_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            split_name = row["split_name"]
            if split_name not in rows_by_split:
                continue

            manifest = ManifestRow(
                split_name=split_name,
                date=row["date"],
                snapshot_day=row["snapshot_day"],
                tx_id=row["tx_id"],
                row_number=int(row["row_number"]),
                timestamp=row["timestamp"],
                source_node_id=int(row["source_node_id"]),
                target_node_id=int(row["target_node_id"]),
                is_laundering=int(row["is_laundering"]),
                sample_rank=int(row["sample_rank"]),
            )
            rows_by_split[split_name].append(manifest)
            manifest_by_tx_id[manifest.tx_id] = manifest
            needed_nodes_by_day.setdefault(manifest.snapshot_day, set()).add(manifest.source_node_id)
            needed_nodes_by_day.setdefault(manifest.snapshot_day, set()).add(manifest.target_node_id)
            needed_node_ids.add(manifest.source_node_id)
            needed_node_ids.add(manifest.target_node_id)

    for split_name in rows_by_split:
        rows_by_split[split_name].sort(key=lambda item: item.sample_rank)

    return rows_by_split, manifest_by_tx_id, needed_nodes_by_day, needed_node_ids


def load_entity_types(
    benchmark_dir: Path,
    needed_node_ids: set[int],
) -> dict[int, str]:
    static_path = benchmark_dir / "account_static_features.csv"
    require_file(static_path)

    result: dict[int, str] = {}
    with static_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            node_id = int(row["node_id"])
            if node_id not in needed_node_ids:
                continue
            result[node_id] = row["entity_type"]

    missing = needed_node_ids - set(result)
    if missing:
        raise ValueError(f"Missing entity_type rows for {len(missing)} needed nodes.")
    return result


def load_dynamic_rows(
    benchmark_dir: Path,
    dynamic_names: list[str],
    needed_nodes_by_day: dict[str, set[int]],
) -> dict[tuple[str, int], list[float]]:
    dynamic_path = benchmark_dir / "account_dynamic_features_by_day.csv"
    require_file(dynamic_path)

    result: dict[tuple[str, int], list[float]] = {}
    with dynamic_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            snapshot_day = row["snapshot_day"]
            if snapshot_day not in needed_nodes_by_day:
                continue
            node_id = int(row["node_id"])
            if node_id not in needed_nodes_by_day[snapshot_day]:
                continue
            result[(snapshot_day, node_id)] = [float(row[name]) for name in dynamic_names]

    expected_keys = {
        (snapshot_day, node_id)
        for snapshot_day, nodes in needed_nodes_by_day.items()
        for node_id in nodes
    }
    missing = expected_keys - set(result)
    if missing:
        raise ValueError(f"Missing dynamic rows for {len(missing)} needed (snapshot_day, node_id) combinations.")
    return result


def load_scored_transaction_rows(
    benchmark_dir: Path,
    manifest_by_tx_id: dict[str, ManifestRow],
    tx_numeric_names: list[str],
    tx_categorical_names: list[str],
) -> dict[str, tuple[list[float], list[str]]]:
    scored_path = benchmark_dir / "scored_transactions.csv"
    require_file(scored_path)

    result: dict[str, tuple[list[float], list[str]]] = {}
    with scored_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            tx_id = row["tx_id"]
            if tx_id not in manifest_by_tx_id:
                continue
            manifest = manifest_by_tx_id[tx_id]
            if (
                row["split_name"] != manifest.split_name
                or row["snapshot_day"] != manifest.snapshot_day
                or int(row["source_node_id"]) != manifest.source_node_id
                or int(row["target_node_id"]) != manifest.target_node_id
            ):
                raise ValueError(f"Scored transaction row does not match the sample manifest for tx_id={tx_id}.")

            result[tx_id] = (
                [float(row[name]) for name in tx_numeric_names],
                [row[name] for name in tx_categorical_names],
            )

    missing = set(manifest_by_tx_id) - set(result)
    if missing:
        raise ValueError(f"Missing scored transaction rows for {len(missing)} selected tx_ids.")
    return result


def load_pair_rows(
    benchmark_dir: Path,
    manifest_by_tx_id: dict[str, ManifestRow],
    pair_names: list[str],
) -> dict[str, list[float]]:
    pair_path = benchmark_dir / "pair_feature_lookup.csv"
    require_file(pair_path)

    result: dict[str, list[float]] = {}
    with pair_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            tx_id = row["tx_id"]
            if tx_id not in manifest_by_tx_id:
                continue
            manifest = manifest_by_tx_id[tx_id]
            if (
                row["split_name"] != manifest.split_name
                or row["snapshot_day"] != manifest.snapshot_day
                or int(row["source_node_id"]) != manifest.source_node_id
                or int(row["target_node_id"]) != manifest.target_node_id
            ):
                raise ValueError(f"Pair lookup row does not match the sample manifest for tx_id={tx_id}.")

            result[tx_id] = [float(row[name]) for name in pair_names]

    missing = set(manifest_by_tx_id) - set(result)
    if missing:
        raise ValueError(f"Missing pair lookup rows for {len(missing)} selected tx_ids.")
    return result


def join_samples(
    rows_by_split: dict[str, list[ManifestRow]],
    dynamic_rows: dict[tuple[str, int], list[float]],
    entity_types: dict[int, str],
    pair_rows: dict[str, list[float]],
    scored_rows: dict[str, tuple[list[float], list[str]]],
) -> dict[str, list[RawJoinedSample]]:
    split_samples: dict[str, list[RawJoinedSample]] = {split_name: [] for split_name in SPLIT_ORDER}

    for split_name, manifest_rows in rows_by_split.items():
        for manifest in manifest_rows:
            tx_numeric_values, tx_categorical_values = scored_rows[manifest.tx_id]
            split_samples[split_name].append(
                RawJoinedSample(
                    tx_id=manifest.tx_id,
                    row_number=manifest.row_number,
                    timestamp=manifest.timestamp,
                    date=manifest.date,
                    split_name=manifest.split_name,
                    label=manifest.is_laundering,
                    source_dynamic_values=dynamic_rows[(manifest.snapshot_day, manifest.source_node_id)],
                    source_entity_type=entity_types[manifest.source_node_id],
                    target_dynamic_values=dynamic_rows[(manifest.snapshot_day, manifest.target_node_id)],
                    target_entity_type=entity_types[manifest.target_node_id],
                    pair_numeric_values=pair_rows[manifest.tx_id],
                    tx_numeric_values=tx_numeric_values,
                    tx_categorical_values=tx_categorical_values,
                )
            )

    return split_samples


def numeric_means_and_stds(rows: list[list[float]]) -> tuple[list[float], list[float]]:
    if not rows:
        return [], []

    feature_count = len(rows[0])
    sums = [0.0] * feature_count
    sum_squares = [0.0] * feature_count
    for values in rows:
        for index, value in enumerate(values):
            sums[index] += value
            sum_squares[index] += value * value

    means = [value / len(rows) for value in sums]
    stds: list[float] = []
    for index, mean in enumerate(means):
        variance = (sum_squares[index] / len(rows)) - (mean * mean)
        if variance <= 1e-12:
            stds.append(1.0)
        else:
            stds.append(math.sqrt(variance))
    return means, stds


def category_mapping(values: list[str]) -> dict[str, int]:
    ordered = sorted(set(values))
    mapping = {value: index for index, value in enumerate(ordered)}
    mapping["__UNK__"] = len(ordered)
    return mapping


def build_prepared_splits(
    split_samples: dict[str, list[RawJoinedSample]],
    dynamic_names: list[str],
    pair_names: list[str],
    tx_numeric_names: list[str],
    tx_categorical_names: list[str],
    dropped_features: set[str],
) -> tuple[
    dict[str, PreparedSplit],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    dict[str, int],
    list[dict[str, int]],
]:
    require_torch()

    train_samples = split_samples["train"]
    if not train_samples:
        raise ValueError("The shared benchmark manifest does not contain any train rows.")

    train_node_rows: list[list[float]] = []
    train_pair_rows: list[list[float]] = []
    train_tx_rows: list[list[float]] = []
    train_entity_values: list[str] = []
    train_tx_categorical_values: list[list[str]] = [[] for _ in tx_categorical_names]

    for sample in train_samples:
        train_node_rows.append(sample.source_dynamic_values)
        train_node_rows.append(sample.target_dynamic_values)
        train_pair_rows.append(sample.pair_numeric_values)
        train_tx_rows.append(sample.tx_numeric_values)
        if ENTITY_TYPE_FEATURE not in dropped_features:
            train_entity_values.extend([sample.source_entity_type, sample.target_entity_type])
        for index, value in enumerate(sample.tx_categorical_values):
            train_tx_categorical_values[index].append(value)

    node_means, node_stds = numeric_means_and_stds(train_node_rows)
    pair_means, pair_stds = numeric_means_and_stds(train_pair_rows)
    tx_means, tx_stds = numeric_means_and_stds(train_tx_rows)

    entity_mapping = {} if ENTITY_TYPE_FEATURE in dropped_features else category_mapping(train_entity_values)
    tx_category_mappings = [category_mapping(values) for values in train_tx_categorical_values]

    entity_feature_size = 0 if ENTITY_TYPE_FEATURE in dropped_features else (entity_mapping["__UNK__"] + 1)

    prepared: dict[str, PreparedSplit] = {}
    for split_name, samples in split_samples.items():
        tx_ids: list[str] = []
        timestamps: list[str] = []
        dates: list[str] = []
        labels: list[float] = []
        source_raw_rows: list[list[float]] = []
        target_raw_rows: list[list[float]] = []
        pair_rows: list[list[float]] = []
        tx_rows: list[list[float]] = []

        for sample in samples:
            source_row = standardize(sample.source_dynamic_values, node_means, node_stds)
            target_row = standardize(sample.target_dynamic_values, node_means, node_stds)
            if entity_feature_size > 0:
                source_code = entity_mapping.get(sample.source_entity_type, entity_mapping["__UNK__"])
                target_code = entity_mapping.get(sample.target_entity_type, entity_mapping["__UNK__"])
                source_row.extend(one_hot(source_code, entity_feature_size))
                target_row.extend(one_hot(target_code, entity_feature_size))

            pair_row = standardize(sample.pair_numeric_values, pair_means, pair_stds)

            tx_row = standardize(sample.tx_numeric_values, tx_means, tx_stds)
            for feature_index, mapping in enumerate(tx_category_mappings):
                code = mapping.get(sample.tx_categorical_values[feature_index], mapping["__UNK__"])
                tx_row.extend(one_hot(code, mapping["__UNK__"] + 1))

            tx_ids.append(sample.tx_id)
            timestamps.append(sample.timestamp)
            dates.append(sample.date)
            labels.append(float(sample.label))
            source_raw_rows.append(source_row)
            target_raw_rows.append(target_row)
            pair_rows.append(pair_row)
            tx_rows.append(tx_row)

        prepared[split_name] = PreparedSplit(
            tx_ids=tx_ids,
            timestamps=timestamps,
            dates=dates,
            labels=torch.tensor(labels, dtype=torch.float32),
            source_raw=torch.tensor(source_raw_rows, dtype=torch.float32),
            target_raw=torch.tensor(target_raw_rows, dtype=torch.float32),
            pair_features=torch.tensor(pair_rows, dtype=torch.float32),
            tx_features=torch.tensor(tx_rows, dtype=torch.float32),
        )

    return (
        prepared,
        node_means,
        node_stds,
        pair_means,
        pair_stds,
        tx_means,
        tx_stds,
        entity_mapping,
        tx_category_mappings,
    )


def train_epoch(
    model: PairConditionedMLP,
    split: PreparedSplit,
    optimizer: object,
    batch_size: int,
    device: object,
    positive_class_weight: float,
    rng: random.Random,
) -> float | None:
    require_torch()
    if len(split.tx_ids) == 0:
        return None

    model.train()
    pos_weight = torch.tensor([positive_class_weight], dtype=torch.float32, device=device)
    total_loss = 0.0
    total_examples = 0

    for batch_indices in shuffled_batches(len(split.tx_ids), batch_size, rng):
        batch_index_tensor = torch.tensor(batch_indices, dtype=torch.long)
        source_raw = split.source_raw[batch_index_tensor].to(device)
        target_raw = split.target_raw[batch_index_tensor].to(device)
        pair_features = split.pair_features[batch_index_tensor].to(device)
        tx_features = split.tx_features[batch_index_tensor].to(device)
        labels = split.labels[batch_index_tensor].to(device)

        optimizer.zero_grad()
        logits = model(source_raw, target_raw, pair_features, tx_features)
        loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * len(batch_indices)
        total_examples += len(batch_indices)

    if total_examples == 0:
        return None
    return total_loss / total_examples


def predict_split(
    model: PairConditionedMLP,
    split: PreparedSplit,
    batch_size: int,
    device: object,
) -> list[MetricPrediction]:
    require_torch()
    predictions: list[MetricPrediction] = []
    model.eval()

    with torch.no_grad():
        for start in range(0, len(split.tx_ids), batch_size):
            end = min(start + batch_size, len(split.tx_ids))
            source_raw = split.source_raw[start:end].to(device)
            target_raw = split.target_raw[start:end].to(device)
            pair_features = split.pair_features[start:end].to(device)
            tx_features = split.tx_features[start:end].to(device)
            logits = model(source_raw, target_raw, pair_features, tx_features)
            probabilities = torch.sigmoid(logits).cpu().tolist()
            scores = logits.cpu().tolist()

            for offset, score, probability in zip(range(start, end), scores, probabilities):
                predictions.append(
                    MetricPrediction(
                        tx_id=split.tx_ids[offset],
                        timestamp=split.timestamps[offset],
                        date=split.dates[offset],
                        label=int(split.labels[offset].item()),
                        score=float(score),
                        probability=float(probability),
                    )
                )

    return predictions


def model_json(
    benchmark_dir: Path,
    args: argparse.Namespace,
    dynamic_names: list[str],
    pair_names: list[str],
    tx_numeric_names: list[str],
    tx_categorical_names: list[str],
    entity_mapping: dict[str, int],
    tx_category_mappings: list[dict[str, int]],
    node_means: list[float],
    node_stds: list[float],
    pair_means: list[float],
    pair_stds: list[float],
    tx_means: list[float],
    tx_stds: list[float],
    raw_node_dim: int,
    pair_feature_dim: int,
    tx_feature_dim: int,
    positive_class_weight: float,
    best_epoch: int,
    selection_metric: str,
    device_name: str,
) -> dict[str, object]:
    return {
        "model_type": "pair_conditioned_mlp_v1",
        "script": SCRIPT_NAME,
        "benchmark_dir": str(benchmark_dir),
        "library": {
            "torch_required": True,
            "torch_geometric_required": False,
        },
        "input_contract": {
            "source_dynamic_features": dynamic_names,
            "target_dynamic_features": dynamic_names,
            "static_model_feature": [] if ENTITY_TYPE_FEATURE in args.drop_feature else [ENTITY_TYPE_FEATURE],
            "pair_features": pair_names,
            "transaction_numeric_features": tx_numeric_names,
            "transaction_categorical_features": tx_categorical_names,
        },
        "category_mappings": {
            "entity_type": entity_mapping,
            "transaction_categories": {
                name: mapping
                for name, mapping in zip(tx_categorical_names, tx_category_mappings)
            },
        },
        "standardization": {
            "node_dynamic_means": node_means,
            "node_dynamic_stds": node_stds,
            "pair_feature_means": pair_means,
            "pair_feature_stds": pair_stds,
            "transaction_numeric_means": tx_means,
            "transaction_numeric_stds": tx_stds,
        },
        "tensor_dimensions": {
            "raw_node_dim": raw_node_dim,
            "pair_feature_dim": pair_feature_dim,
            "transaction_feature_dim": tx_feature_dim,
        },
        "params": {
            "hidden_dim": args.hidden_dim,
            "scorer_hidden_dim": args.scorer_hidden_dim,
            "dropout": args.dropout,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "positive_class_weight": positive_class_weight,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "patience": args.patience,
            "device": device_name,
            "random_seed": args.random_seed,
            "drop_feature": args.drop_feature,
            "save_predictions": args.save_predictions,
            "report_train_metrics": args.report_train_metrics,
            "limit_sampling_strategy": "shared_sample_manifest",
            "sample_manifest": str(benchmark_dir / "shared_sample_manifest.csv"),
        },
        "selection_metric": selection_metric,
        "best_epoch": best_epoch,
        "checkpoint_path": "model.pt",
    }


def main() -> None:
    require_torch()
    args = parse_args()
    benchmark_dir: Path = args.benchmark_dir
    output_dir: Path = args.output_dir
    dropped_features = set(args.drop_feature)

    if args.hidden_dim <= 0 or args.scorer_hidden_dim <= 0:
        raise ValueError("--hidden-dim and --scorer-hidden-dim must be positive.")
    if args.dropout < 0.0 or args.dropout >= 1.0:
        raise ValueError("--dropout must be in [0, 1).")
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive.")
    if args.learning_rate <= 0.0:
        raise ValueError("--learning-rate must be positive.")
    if args.weight_decay < 0.0:
        raise ValueError("--weight-decay must be non-negative.")
    if args.positive_class_weight is not None and args.positive_class_weight <= 0.0:
        raise ValueError("--positive-class-weight must be positive when provided.")
    if args.batch_size <= 0 or args.eval_batch_size <= 0:
        raise ValueError("--batch-size and --eval-batch-size must be positive.")
    if args.patience < 0:
        raise ValueError("--patience must be non-negative.")

    require_file(benchmark_dir / "feature_schema.json")
    require_file(benchmark_dir / "benchmark_feature_schema.json")
    require_file(benchmark_dir / "shared_sample_manifest.csv")
    require_file(benchmark_dir / "pair_conditioned_split_manifest.json")
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_schema = load_json(benchmark_dir / "feature_schema.json")
    benchmark_feature_schema = load_json(benchmark_dir / "benchmark_feature_schema.json")
    benchmark_split_manifest = load_json(benchmark_dir / "pair_conditioned_split_manifest.json")
    benchmark_metadata = load_json(benchmark_dir / "pair_conditioned_benchmark_metadata.json")

    if feature_schema["table_format"] != "csv" or benchmark_feature_schema["table_format"] != "csv":
        raise ValueError("The current implementation expects CSV benchmark artifacts.")

    dynamic_names = dynamic_feature_names(feature_schema, dropped_features)
    pair_names = pair_feature_names(benchmark_feature_schema, dropped_features)
    tx_numeric_names, tx_categorical_names = transaction_feature_names(feature_schema, dropped_features)

    print("Loading the shared benchmark manifest...")
    rows_by_split, manifest_by_tx_id, needed_nodes_by_day, needed_node_ids = load_manifest(benchmark_dir)

    print("Loading filtered node, pair, and transaction features...")
    entity_types = load_entity_types(benchmark_dir, needed_node_ids)
    dynamic_rows = load_dynamic_rows(benchmark_dir, dynamic_names, needed_nodes_by_day)
    scored_rows = load_scored_transaction_rows(
        benchmark_dir=benchmark_dir,
        manifest_by_tx_id=manifest_by_tx_id,
        tx_numeric_names=tx_numeric_names,
        tx_categorical_names=tx_categorical_names,
    )
    pair_rows = load_pair_rows(
        benchmark_dir=benchmark_dir,
        manifest_by_tx_id=manifest_by_tx_id,
        pair_names=pair_names,
    )

    print("Joining the pair-conditioned benchmark samples...")
    split_samples = join_samples(
        rows_by_split=rows_by_split,
        dynamic_rows=dynamic_rows,
        entity_types=entity_types,
        pair_rows=pair_rows,
        scored_rows=scored_rows,
    )

    train_samples = split_samples["train"]
    train_positive_count = sum(sample.label for sample in train_samples)
    if train_positive_count == 0 or train_positive_count == len(train_samples):
        raise ValueError("The shared train benchmark contains only one class.")

    (
        prepared_splits,
        node_means,
        node_stds,
        pair_means,
        pair_stds,
        tx_means,
        tx_stds,
        entity_mapping,
        tx_category_mappings,
    ) = build_prepared_splits(
        split_samples=split_samples,
        dynamic_names=dynamic_names,
        pair_names=pair_names,
        tx_numeric_names=tx_numeric_names,
        tx_categorical_names=tx_categorical_names,
        dropped_features=dropped_features,
    )

    raw_node_dim = prepared_splits["train"].source_raw.shape[1]
    pair_feature_dim = prepared_splits["train"].pair_features.shape[1]
    tx_feature_dim = prepared_splits["train"].tx_features.shape[1]
    if raw_node_dim == 0 or pair_feature_dim == 0 or tx_feature_dim == 0:
        raise ValueError("The prepared benchmark tensors contain an empty feature family.")

    base_probability = positive_rate_from_labels([sample.label for sample in train_samples])
    assert base_probability is not None
    if args.positive_class_weight is None:
        negative_count = len(train_samples) - train_positive_count
        positive_class_weight = negative_count / train_positive_count
    else:
        positive_class_weight = args.positive_class_weight

    device = torch_device_from_arg(args.device)
    device_name = str(device)
    set_random_seed(args.random_seed)
    rng = random.Random(args.random_seed)

    model = PairConditionedMLP(
        raw_node_dim=raw_node_dim,
        pair_feature_dim=pair_feature_dim,
        tx_feature_dim=tx_feature_dim,
        hidden_dim=args.hidden_dim,
        scorer_hidden_dim=args.scorer_hidden_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    best_state_dict = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_without_improvement = 0
    selection_metric = selection_metric_name(split_samples)
    best_metric_value = float("-inf")
    epoch_history: list[dict[str, object]] = []

    print("")
    print("Training pair_conditioned_mlp_v1...")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            model=model,
            split=prepared_splits["train"],
            optimizer=optimizer,
            batch_size=args.batch_size,
            device=device,
            positive_class_weight=positive_class_weight,
            rng=rng,
        )

        epoch_predictions = {
            "train": predict_split(model, prepared_splits["train"], args.eval_batch_size, device),
        }
        if prepared_splits["validation"].tx_ids:
            epoch_predictions["validation"] = predict_split(
                model,
                prepared_splits["validation"],
                args.eval_batch_size,
                device,
            )

        metric_value = select_metric_value(
            metric_name=selection_metric,
            validation_predictions=epoch_predictions.get("validation", []),
            train_predictions=epoch_predictions["train"],
        )
        validation_ap = None
        if "validation" in epoch_predictions:
            validation_ap, _ = average_precision_and_top_slices(epoch_predictions["validation"])

        epoch_history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_logloss": logloss(epoch_predictions["train"]),
                "validation_average_precision": validation_ap,
                "selection_metric": selection_metric,
                "selection_value": metric_value,
            }
        )

        print(
            f"Epoch {epoch}/{args.epochs}: "
            f"train_loss={train_loss}, "
            f"validation_ap={validation_ap}"
        )

        if metric_value > best_metric_value:
            best_metric_value = metric_value
            best_state_dict = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if args.patience and epochs_without_improvement >= args.patience:
                print(
                    f"Early stopping after epoch {epoch} with no {selection_metric} improvement "
                    f"for {epochs_without_improvement} consecutive epochs."
                )
                break

    model.load_state_dict(best_state_dict)

    split_predictions = {
        split_name: predict_split(model, prepared_split, args.eval_batch_size, device)
        for split_name, prepared_split in prepared_splits.items()
    }
    metrics = compute_metrics(
        split_predictions=split_predictions,
        output_dir=output_dir,
        save_predictions=args.save_predictions,
        include_train=args.report_train_metrics,
    )

    run_summary = {
        "benchmark_dir": str(benchmark_dir),
        "sample_manifest": str(benchmark_dir / "shared_sample_manifest.csv"),
        "limit_sampling_strategy": "shared_sample_manifest",
        "train_row_count": len(train_samples),
        "train_positive_count": train_positive_count,
        "train_positive_rate": base_probability,
        "best_epoch": best_epoch,
        "selection_metric": selection_metric,
        "positive_class_weight": positive_class_weight,
        "split_row_counts": {
            split_name: len(samples)
            for split_name, samples in split_samples.items()
        },
        "split_positive_counts": {
            split_name: sum(sample.label for sample in samples)
            for split_name, samples in split_samples.items()
        },
        "benchmark_split_manifest": benchmark_split_manifest,
        "benchmark_metadata": benchmark_metadata,
        "epoch_history": epoch_history,
    }

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_type": "pair_conditioned_mlp_v1",
            "benchmark_dir": str(benchmark_dir),
            "params": {
                "hidden_dim": args.hidden_dim,
                "scorer_hidden_dim": args.scorer_hidden_dim,
                "dropout": args.dropout,
            },
        },
        output_dir / "model.pt",
    )
    (output_dir / "model.json").write_text(
        json.dumps(
            model_json(
                benchmark_dir=benchmark_dir,
                args=args,
                dynamic_names=dynamic_names,
                pair_names=pair_names,
                tx_numeric_names=tx_numeric_names,
                tx_categorical_names=tx_categorical_names,
                entity_mapping=entity_mapping,
                tx_category_mappings=tx_category_mappings,
                node_means=node_means,
                node_stds=node_stds,
                pair_means=pair_means,
                pair_stds=pair_stds,
                tx_means=tx_means,
                tx_stds=tx_stds,
                raw_node_dim=raw_node_dim,
                pair_feature_dim=pair_feature_dim,
                tx_feature_dim=tx_feature_dim,
                positive_class_weight=positive_class_weight,
                best_epoch=best_epoch,
                selection_metric=selection_metric,
                device_name=device_name,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (output_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")

    print("")
    print("Training completed.")
    print(f"Benchmark directory: {benchmark_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Best epoch: {best_epoch}")
    for split_name in ("validation", "test"):
        split_metrics = metrics[split_name]
        print(
            f"{split_name}: "
            f"AP={split_metrics['average_precision']}, "
            f"ROC-AUC={split_metrics['roc_auc']}, "
            f"rows={split_metrics['row_count']}, "
            f"positives={split_metrics['positive_count']}"
        )


if __name__ == "__main__":
    main()
