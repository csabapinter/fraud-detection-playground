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
Train the first pair-conditioned, edge-aware GNN candidate on the redesigned benchmark.

This model keeps the transaction prediction unit fixed, but adds one shallow
directed contextual graph step on top of the same source/target/pair/current-
transaction contract used by `pair_conditioned_mlp_v1`.

The graph contribution is intentionally narrow:

- shared node encoder over raw node features
- one shallow residual edge-aware contextual step
- separate incoming and outgoing message aggregation
- compact edge-feature subset for the graph step
- raw node features still bypass directly to the final scorer
"""


DEFAULT_BENCHMARK_DIR = Path("data/8_graph_export/pair_conditioned_benchmark_v1_debug")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/pair_conditioned_edge_aware_gnn_v1")
SCRIPT_NAME = "scripts/20_train_pair_conditioned_edge_aware_gnn_v1.py"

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

EDGE_UPDATE_FEATURE_SPECS = [
    ("has_prior_pair", None),
    ("pair__prior_tx_count", "prior_tx_count"),
    ("pair__prior_1d_tx_count", "prior_1d_tx_count"),
    ("pair__prior_seconds_since_previous_tx_clean", "prior_seconds_since_previous_tx_clean"),
    ("pair__prior_total_amount_paid", "prior_total_amount_paid"),
    ("pair__prior_total_amount_received", "prior_total_amount_received"),
    ("pair__prior_amount_mismatch_fraction", "prior_amount_mismatch_fraction"),
    ("pair__prior_currency_mismatch_fraction", "prior_currency_mismatch_fraction"),
    ("pair__is_cross_bank_edge", "is_cross_bank_edge"),
    ("pair__is_self_loop_edge", "is_self_loop_edge"),
]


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
class RawTransactionSample:
    tx_id: str
    row_number: int
    timestamp: str
    date: str
    split_name: str
    snapshot_day: str
    source_node_id: int
    target_node_id: int
    label: int
    pair_numeric_values: list[float]
    tx_numeric_values: list[float]
    tx_categorical_values: list[str]


@dataclass
class SnapshotGraph:
    snapshot_day: str
    split_name: str
    raw_node_features: object
    edge_index: object
    edge_features: object
    node_count: int
    edge_count: int


@dataclass
class SnapshotTransactions:
    tx_ids: list[str]
    timestamps: list[str]
    dates: list[str]
    source_indices: object
    target_indices: object
    labels: object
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
            "pair_conditioned_edge_aware_gnn_v1 requires PyTorch. Install it in the project venv before running this script."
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


    class DirectedEdgeAwareContext(nn.Module):
        def __init__(self, hidden_dim: int, edge_feature_dim: int, dropout: float) -> None:
            super().__init__()
            message_input_dim = (2 * hidden_dim) + edge_feature_dim
            self.incoming_message_mlp = SmallEncoder(message_input_dim, hidden_dim, dropout)
            self.outgoing_message_mlp = SmallEncoder(message_input_dim, hidden_dim, dropout)
            self.update_linear1 = nn.Linear(3 * hidden_dim, hidden_dim)
            self.update_linear2 = nn.Linear(hidden_dim, hidden_dim)
            self.dropout = dropout

        @staticmethod
        def mean_aggregate(messages: object, indices: object, node_count: int) -> object:
            hidden_dim = messages.shape[1]
            aggregated = torch.zeros((node_count, hidden_dim), dtype=messages.dtype, device=messages.device)
            counts = torch.zeros((node_count, 1), dtype=messages.dtype, device=messages.device)
            aggregated.index_add_(0, indices, messages)
            counts.index_add_(0, indices, torch.ones((messages.shape[0], 1), dtype=messages.dtype, device=messages.device))
            counts = torch.clamp(counts, min=1.0)
            return aggregated / counts

        def forward(self, base_node_repr: object, edge_index: object, edge_features: object) -> object:
            source_indices = edge_index[0]
            target_indices = edge_index[1]

            incoming_inputs = torch.cat(
                [base_node_repr[target_indices], base_node_repr[source_indices], edge_features],
                dim=1,
            )
            outgoing_inputs = torch.cat(
                [base_node_repr[source_indices], base_node_repr[target_indices], edge_features],
                dim=1,
            )

            incoming_messages = self.incoming_message_mlp(incoming_inputs)
            outgoing_messages = self.outgoing_message_mlp(outgoing_inputs)

            incoming_context = self.mean_aggregate(incoming_messages, target_indices, base_node_repr.shape[0])
            outgoing_context = self.mean_aggregate(outgoing_messages, source_indices, base_node_repr.shape[0])

            update_input = torch.cat([base_node_repr, incoming_context, outgoing_context], dim=1)
            delta = self.update_linear1(update_input)
            delta = F.relu(delta)
            delta = F.dropout(delta, p=self.dropout, training=self.training)
            delta = self.update_linear2(delta)
            return base_node_repr + delta


    class PairConditionedEdgeAwareGNN(nn.Module):
        def __init__(
            self,
            raw_node_dim: int,
            pair_feature_dim: int,
            tx_feature_dim: int,
            edge_feature_dim: int,
            hidden_dim: int,
            scorer_hidden_dim: int,
            dropout: float,
        ) -> None:
            super().__init__()
            self.node_encoder = SmallEncoder(raw_node_dim, hidden_dim, dropout)
            self.pair_encoder = SmallEncoder(pair_feature_dim, hidden_dim, dropout)
            self.tx_encoder = SmallEncoder(tx_feature_dim, hidden_dim, dropout)
            self.context_step = DirectedEdgeAwareContext(hidden_dim, edge_feature_dim, dropout)
            scorer_input_dim = (2 * raw_node_dim) + (2 * hidden_dim) + hidden_dim + hidden_dim
            self.scorer_linear1 = nn.Linear(scorer_input_dim, scorer_hidden_dim)
            self.scorer_linear2 = nn.Linear(scorer_hidden_dim, 1)
            self.dropout = dropout

        def encode_nodes(self, raw_node_features: object, edge_index: object, edge_features: object) -> object:
            base_node_repr = self.node_encoder(raw_node_features)
            return self.context_step(base_node_repr, edge_index, edge_features)

        def classify(
            self,
            raw_node_features: object,
            contextual_node_repr: object,
            source_indices: object,
            target_indices: object,
            pair_features: object,
            tx_features: object,
        ) -> object:
            pair_repr = self.pair_encoder(pair_features)
            tx_repr = self.tx_encoder(tx_features)
            combined = torch.cat(
                [
                    raw_node_features[source_indices],
                    raw_node_features[target_indices],
                    contextual_node_repr[source_indices],
                    contextual_node_repr[target_indices],
                    pair_repr,
                    tx_repr,
                ],
                dim=1,
            )
            hidden = self.scorer_linear1(combined)
            hidden = F.relu(hidden)
            hidden = F.dropout(hidden, p=self.dropout, training=self.training)
            logits = self.scorer_linear2(hidden)
            return logits.squeeze(-1)
else:
    class PairConditionedEdgeAwareGNN:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the first pair-conditioned edge-aware GNN candidate.")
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
        help="Working hidden width for node, pair, transaction, and contextual representations.",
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
        help="Dropout used throughout the model.",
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
        default=4096,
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
            "edge-update pair features such as `pair__prior_1d_tx_count`, and transaction features."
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


def selection_metric_name(split_transactions: dict[str, dict[str, SnapshotTransactions]]) -> str:
    validation_row_count = sum(len(day.tx_ids) for day in split_transactions.get("validation", {}).values())
    if validation_row_count > 0:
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


def edge_update_feature_specs(dropped_features: set[str]) -> list[tuple[str, str | None]]:
    return [
        spec for spec in EDGE_UPDATE_FEATURE_SPECS
        if spec[0] not in dropped_features
    ]


def load_manifest(benchmark_dir: Path) -> tuple[dict[str, list[ManifestRow]], dict[str, ManifestRow], set[int]]:
    manifest_path = benchmark_dir / "shared_sample_manifest.csv"
    require_file(manifest_path)

    rows_by_split: dict[str, list[ManifestRow]] = {split_name: [] for split_name in SPLIT_ORDER}
    manifest_by_tx_id: dict[str, ManifestRow] = {}
    benchmark_days: set[str] = set()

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
            benchmark_days.add(manifest.snapshot_day)

    for split_name in rows_by_split:
        rows_by_split[split_name].sort(key=lambda item: item.sample_rank)

    return rows_by_split, manifest_by_tx_id, benchmark_days


def build_local_node_mapping(benchmark_dir: Path) -> tuple[dict[int, int], list[int]]:
    node_id_map_path = benchmark_dir / "node_id_map.csv"
    require_file(node_id_map_path)

    local_index_by_node_id: dict[int, int] = {}
    ordered_node_ids: list[int] = []
    with node_id_map_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for local_index, row in enumerate(reader):
            node_id = int(row["node_id"])
            local_index_by_node_id[node_id] = local_index
            ordered_node_ids.append(node_id)
    return local_index_by_node_id, ordered_node_ids


def load_entity_types(
    benchmark_dir: Path,
    ordered_node_ids: list[int],
    dropped_features: set[str],
) -> tuple[list[int], dict[str, int]]:
    static_path = benchmark_dir / "account_static_features.csv"
    require_file(static_path)

    entity_types_by_local_index = [""] * len(ordered_node_ids)
    all_entity_types: set[str] = set()
    local_index_by_node_id = {node_id: local_index for local_index, node_id in enumerate(ordered_node_ids)}

    with static_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            node_id = int(row["node_id"])
            local_index = local_index_by_node_id[node_id]
            entity_type = row["entity_type"]
            entity_types_by_local_index[local_index] = entity_type
            all_entity_types.add(entity_type)

    if ENTITY_TYPE_FEATURE in dropped_features:
        return [0 for _ in entity_types_by_local_index], {}

    mapping = {entity_type: index for index, entity_type in enumerate(sorted(all_entity_types))}
    encoded = [mapping[entity_type] for entity_type in entity_types_by_local_index]
    return encoded, mapping


def load_dynamic_graph_rows(
    benchmark_dir: Path,
    dynamic_names: list[str],
    benchmark_days: set[str],
    train_days: set[str],
    local_index_by_node_id: dict[int, int],
) -> tuple[dict[str, list[list[float]]], list[float], list[float]]:
    dynamic_path = benchmark_dir / "account_dynamic_features_by_day.csv"
    require_file(dynamic_path)

    day_to_features = {day: [None] * len(local_index_by_node_id) for day in benchmark_days}
    sums = [0.0] * len(dynamic_names)
    sum_squares = [0.0] * len(dynamic_names)
    train_row_count = 0

    with dynamic_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            snapshot_day = row["snapshot_day"]
            if snapshot_day not in day_to_features:
                continue
            local_index = local_index_by_node_id[int(row["node_id"])]
            values = [float(row[name]) for name in dynamic_names]
            day_to_features[snapshot_day][local_index] = values

            if snapshot_day in train_days:
                train_row_count += 1
                for feature_index, value in enumerate(values):
                    sums[feature_index] += value
                    sum_squares[feature_index] += value * value

    for snapshot_day, rows in day_to_features.items():
        if any(value is None for value in rows):
            raise ValueError(f"Snapshot day {snapshot_day} is missing dynamic rows for at least one included node.")

    if train_row_count == 0:
        return day_to_features, [0.0] * len(dynamic_names), [1.0] * len(dynamic_names)

    means = [value / train_row_count for value in sums]
    stds: list[float] = []
    for feature_index, mean in enumerate(means):
        variance = (sum_squares[feature_index] / train_row_count) - (mean * mean)
        if variance <= 1e-12:
            stds.append(1.0)
        else:
            stds.append(math.sqrt(variance))
    return day_to_features, means, stds


def load_edge_graph_rows(
    benchmark_dir: Path,
    benchmark_days: set[str],
    train_days: set[str],
    local_index_by_node_id: dict[int, int],
    edge_feature_specs: list[tuple[str, str | None]],
) -> tuple[dict[str, tuple[list[int], list[int], list[list[float]]]], list[float], list[float]]:
    edge_path = benchmark_dir / "account_pair_edges_by_day.csv"
    require_file(edge_path)

    day_to_edge_lists = {day: ([], [], []) for day in benchmark_days}
    sums = [0.0] * len(edge_feature_specs)
    sum_squares = [0.0] * len(edge_feature_specs)
    train_row_count = 0

    with edge_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            snapshot_day = row["snapshot_day"]
            if snapshot_day not in day_to_edge_lists:
                continue

            source_indices, target_indices, feature_rows = day_to_edge_lists[snapshot_day]
            source_indices.append(local_index_by_node_id[int(row["source_node_id"])])
            target_indices.append(local_index_by_node_id[int(row["target_node_id"])])

            feature_values: list[float] = []
            for public_name, base_name in edge_feature_specs:
                if base_name is None:
                    value = 1.0
                else:
                    value = float(row[base_name])
                feature_values.append(value)
            feature_rows.append(feature_values)

            if snapshot_day in train_days:
                train_row_count += 1
                for feature_index, value in enumerate(feature_values):
                    sums[feature_index] += value
                    sum_squares[feature_index] += value * value

    if train_row_count == 0:
        return day_to_edge_lists, [0.0] * len(edge_feature_specs), [1.0] * len(edge_feature_specs)

    means = [value / train_row_count for value in sums]
    stds: list[float] = []
    for feature_index, mean in enumerate(means):
        variance = (sum_squares[feature_index] / train_row_count) - (mean * mean)
        if variance <= 1e-12:
            stds.append(1.0)
        else:
            stds.append(math.sqrt(variance))
    return day_to_edge_lists, means, stds


def build_snapshot_graphs(
    day_to_dynamic_values: dict[str, list[list[float]]],
    dynamic_means: list[float],
    dynamic_stds: list[float],
    entity_type_codes: list[int],
    entity_type_mapping: dict[str, int],
    day_to_edge_lists: dict[str, tuple[list[int], list[int], list[list[float]]]],
    edge_means: list[float],
    edge_stds: list[float],
    split_by_snapshot_day: dict[str, str],
) -> dict[str, SnapshotGraph]:
    require_torch()

    entity_feature_size = len(entity_type_mapping)
    graphs: dict[str, SnapshotGraph] = {}

    for snapshot_day, rows in day_to_dynamic_values.items():
        node_feature_rows: list[list[float]] = []
        for local_index, values in enumerate(rows):
            standardized_dynamic = standardize(values, dynamic_means, dynamic_stds)
            if entity_feature_size > 0:
                standardized_dynamic.extend(one_hot(entity_type_codes[local_index], entity_feature_size))
            node_feature_rows.append(standardized_dynamic)

        source_indices, target_indices, feature_rows = day_to_edge_lists.get(snapshot_day, ([], [], []))
        standardized_edge_rows = [standardize(row, edge_means, edge_stds) for row in feature_rows]

        if source_indices:
            edge_index = torch.tensor([source_indices, target_indices], dtype=torch.long)
            edge_features = torch.tensor(standardized_edge_rows, dtype=torch.float32)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_features = torch.empty((0, len(edge_means)), dtype=torch.float32)

        graphs[snapshot_day] = SnapshotGraph(
            snapshot_day=snapshot_day,
            split_name=split_by_snapshot_day[snapshot_day],
            raw_node_features=torch.tensor(node_feature_rows, dtype=torch.float32),
            edge_index=edge_index,
            edge_features=edge_features,
            node_count=len(node_feature_rows),
            edge_count=len(source_indices),
        )

    return graphs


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


def build_transaction_tensors(
    rows_by_split: dict[str, list[ManifestRow]],
    local_index_by_node_id: dict[int, int],
    pair_rows: dict[str, list[float]],
    scored_rows: dict[str, tuple[list[float], list[str]]],
    tx_numeric_names: list[str],
    tx_categorical_names: list[str],
) -> tuple[
    dict[str, dict[str, SnapshotTransactions]],
    list[float],
    list[float],
    list[float],
    list[float],
    list[dict[str, int]],
]:
    require_torch()

    train_pair_rows = [pair_rows[row.tx_id] for row in rows_by_split["train"]]
    train_tx_numeric_rows = [scored_rows[row.tx_id][0] for row in rows_by_split["train"]]
    train_tx_categorical_values = [[] for _ in tx_categorical_names]
    for row in rows_by_split["train"]:
        _numeric_values, categorical_values = scored_rows[row.tx_id]
        for feature_index, value in enumerate(categorical_values):
            train_tx_categorical_values[feature_index].append(value)

    pair_means, pair_stds = numeric_means_and_stds(train_pair_rows)
    tx_means, tx_stds = numeric_means_and_stds(train_tx_numeric_rows)
    tx_category_mappings = [category_mapping(values) for values in train_tx_categorical_values]

    result = {split_name: {} for split_name in SPLIT_ORDER}
    for split_name, manifest_rows in rows_by_split.items():
        by_day: dict[str, list[ManifestRow]] = {}
        for row in manifest_rows:
            by_day.setdefault(row.snapshot_day, []).append(row)

        for snapshot_day, day_rows in by_day.items():
            tx_ids: list[str] = []
            timestamps: list[str] = []
            dates: list[str] = []
            source_indices: list[int] = []
            target_indices: list[int] = []
            labels: list[float] = []
            pair_feature_rows: list[list[float]] = []
            tx_feature_rows: list[list[float]] = []

            for row in day_rows:
                pair_feature_rows.append(standardize(pair_rows[row.tx_id], pair_means, pair_stds))
                tx_numeric_values, tx_categorical_values = scored_rows[row.tx_id]
                tx_row = standardize(tx_numeric_values, tx_means, tx_stds)
                for feature_index, mapping in enumerate(tx_category_mappings):
                    code = mapping.get(tx_categorical_values[feature_index], mapping["__UNK__"])
                    tx_row.extend(one_hot(code, mapping["__UNK__"] + 1))
                tx_feature_rows.append(tx_row)

                tx_ids.append(row.tx_id)
                timestamps.append(row.timestamp)
                dates.append(row.date)
                source_indices.append(local_index_by_node_id[row.source_node_id])
                target_indices.append(local_index_by_node_id[row.target_node_id])
                labels.append(float(row.is_laundering))

            result[split_name][snapshot_day] = SnapshotTransactions(
                tx_ids=tx_ids,
                timestamps=timestamps,
                dates=dates,
                source_indices=torch.tensor(source_indices, dtype=torch.long),
                target_indices=torch.tensor(target_indices, dtype=torch.long),
                labels=torch.tensor(labels, dtype=torch.float32),
                pair_features=torch.tensor(pair_feature_rows, dtype=torch.float32),
                tx_features=torch.tensor(tx_feature_rows, dtype=torch.float32),
            )

    return result, pair_means, pair_stds, tx_means, tx_stds, tx_category_mappings


def train_epoch(
    model: PairConditionedEdgeAwareGNN,
    graphs: dict[str, SnapshotGraph],
    train_transactions: dict[str, SnapshotTransactions],
    optimizer: object,
    batch_size: int,
    device: object,
    positive_class_weight: float,
    rng: random.Random,
) -> float | None:
    require_torch()
    model.train()
    pos_weight = torch.tensor([positive_class_weight], dtype=torch.float32, device=device)
    total_loss = 0.0
    total_examples = 0

    for snapshot_day in sorted(train_transactions):
        graph = graphs[snapshot_day]
        day_transactions = train_transactions[snapshot_day]
        graph_raw_node_features = graph.raw_node_features.to(device)
        graph_edge_index = graph.edge_index.to(device)
        graph_edge_features = graph.edge_features.to(device)

        for batch_indices in shuffled_batches(len(day_transactions.tx_ids), batch_size, rng):
            batch_index_tensor = torch.tensor(batch_indices, dtype=torch.long)
            source_indices = day_transactions.source_indices[batch_index_tensor].to(device)
            target_indices = day_transactions.target_indices[batch_index_tensor].to(device)
            pair_features = day_transactions.pair_features[batch_index_tensor].to(device)
            tx_features = day_transactions.tx_features[batch_index_tensor].to(device)
            labels = day_transactions.labels[batch_index_tensor].to(device)

            optimizer.zero_grad()
            contextual_node_repr = model.encode_nodes(graph_raw_node_features, graph_edge_index, graph_edge_features)
            logits = model.classify(
                raw_node_features=graph_raw_node_features,
                contextual_node_repr=contextual_node_repr,
                source_indices=source_indices,
                target_indices=target_indices,
                pair_features=pair_features,
                tx_features=tx_features,
            )
            loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()) * len(batch_indices)
            total_examples += len(batch_indices)

    if total_examples == 0:
        return None
    return total_loss / total_examples


def predict_split(
    model: PairConditionedEdgeAwareGNN,
    graphs: dict[str, SnapshotGraph],
    split_transactions: dict[str, SnapshotTransactions],
    batch_size: int,
    device: object,
) -> list[MetricPrediction]:
    require_torch()
    predictions: list[MetricPrediction] = []
    model.eval()

    with torch.no_grad():
        for snapshot_day in sorted(split_transactions):
            graph = graphs[snapshot_day]
            day_transactions = split_transactions[snapshot_day]
            graph_raw_node_features = graph.raw_node_features.to(device)
            graph_edge_index = graph.edge_index.to(device)
            graph_edge_features = graph.edge_features.to(device)
            contextual_node_repr = model.encode_nodes(graph_raw_node_features, graph_edge_index, graph_edge_features)

            for start in range(0, len(day_transactions.tx_ids), batch_size):
                end = min(start + batch_size, len(day_transactions.tx_ids))
                source_indices = day_transactions.source_indices[start:end].to(device)
                target_indices = day_transactions.target_indices[start:end].to(device)
                pair_features = day_transactions.pair_features[start:end].to(device)
                tx_features = day_transactions.tx_features[start:end].to(device)
                logits = model.classify(
                    raw_node_features=graph_raw_node_features,
                    contextual_node_repr=contextual_node_repr,
                    source_indices=source_indices,
                    target_indices=target_indices,
                    pair_features=pair_features,
                    tx_features=tx_features,
                )
                probabilities = torch.sigmoid(logits).cpu().tolist()
                scores = logits.cpu().tolist()

                for offset, score, probability in zip(range(start, end), scores, probabilities):
                    predictions.append(
                        MetricPrediction(
                            tx_id=day_transactions.tx_ids[offset],
                            timestamp=day_transactions.timestamps[offset],
                            date=day_transactions.dates[offset],
                            label=int(day_transactions.labels[offset].item()),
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
    edge_feature_names: list[str],
    entity_mapping: dict[str, int],
    tx_category_mappings: list[dict[str, int]],
    dynamic_means: list[float],
    dynamic_stds: list[float],
    pair_means: list[float],
    pair_stds: list[float],
    tx_means: list[float],
    tx_stds: list[float],
    edge_means: list[float],
    edge_stds: list[float],
    graphs: dict[str, SnapshotGraph],
    split_transactions: dict[str, dict[str, SnapshotTransactions]],
    raw_node_dim: int,
    pair_feature_dim: int,
    tx_feature_dim: int,
    edge_feature_dim: int,
    positive_class_weight: float,
    best_epoch: int,
    selection_metric: str,
    device_name: str,
) -> dict[str, object]:
    return {
        "model_type": "pair_conditioned_edge_aware_gnn_v1",
        "script": SCRIPT_NAME,
        "benchmark_dir": str(benchmark_dir),
        "library": {
            "torch_required": True,
            "torch_geometric_required": False,
        },
        "graph_contract": {
            "node_feature_sources": ["account_dynamic_features_by_day", "account_static_features.entity_type"],
            "edge_source": "account_pair_edges_by_day",
            "edge_features_used_by_context_step": edge_feature_names,
            "pair_feature_source_for_scorer": "pair_feature_lookup",
            "transaction_feature_source": "scored_transactions",
            "raw_node_bypass_into_scorer": True,
            "context_step_type": "single_shallow_directed_residual_edge_aware_step",
        },
        "feature_names": {
            "dynamic_node_features": dynamic_names,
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
            "dynamic_node_means": dynamic_means,
            "dynamic_node_stds": dynamic_stds,
            "pair_feature_means": pair_means,
            "pair_feature_stds": pair_stds,
            "transaction_numeric_means": tx_means,
            "transaction_numeric_stds": tx_stds,
            "edge_feature_means": edge_means,
            "edge_feature_stds": edge_stds,
        },
        "tensor_dimensions": {
            "raw_node_dim": raw_node_dim,
            "pair_feature_dim": pair_feature_dim,
            "transaction_feature_dim": tx_feature_dim,
            "edge_feature_dim": edge_feature_dim,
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
        "snapshot_graphs": {
            snapshot_day: {
                "split_name": graph.split_name,
                "node_count": graph.node_count,
                "edge_count": graph.edge_count,
            }
            for snapshot_day, graph in graphs.items()
        },
        "split_transaction_counts": {
            split_name: {
                snapshot_day: len(snapshot.tx_ids)
                for snapshot_day, snapshot in day_map.items()
            }
            for split_name, day_map in split_transactions.items()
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
    edge_feature_specs = edge_update_feature_specs(dropped_features)
    edge_feature_names = [name for name, _base_name in edge_feature_specs]

    print("Loading the shared benchmark manifest and graph schema...")
    rows_by_split, manifest_by_tx_id, benchmark_days = load_manifest(benchmark_dir)
    train_days = set(benchmark_split_manifest["benchmark_split_days"]["train"])
    split_by_snapshot_day = {}
    for split_name, days in benchmark_split_manifest["benchmark_split_days"].items():
        for day in days:
            if day in benchmark_days:
                split_by_snapshot_day[day] = split_name

    print("Loading full node and edge snapshots for the benchmark days...")
    local_index_by_node_id, ordered_node_ids = build_local_node_mapping(benchmark_dir)
    entity_type_codes, entity_mapping = load_entity_types(benchmark_dir, ordered_node_ids, dropped_features)
    day_to_dynamic_values, dynamic_means, dynamic_stds = load_dynamic_graph_rows(
        benchmark_dir=benchmark_dir,
        dynamic_names=dynamic_names,
        benchmark_days=benchmark_days,
        train_days=train_days,
        local_index_by_node_id=local_index_by_node_id,
    )
    day_to_edge_lists, edge_means, edge_stds = load_edge_graph_rows(
        benchmark_dir=benchmark_dir,
        benchmark_days=benchmark_days,
        train_days=train_days,
        local_index_by_node_id=local_index_by_node_id,
        edge_feature_specs=edge_feature_specs,
    )
    graphs = build_snapshot_graphs(
        day_to_dynamic_values=day_to_dynamic_values,
        dynamic_means=dynamic_means,
        dynamic_stds=dynamic_stds,
        entity_type_codes=entity_type_codes,
        entity_type_mapping=entity_mapping,
        day_to_edge_lists=day_to_edge_lists,
        edge_means=edge_means,
        edge_stds=edge_stds,
        split_by_snapshot_day=split_by_snapshot_day,
    )

    print("Loading selected pair and transaction rows for the shared benchmark manifest...")
    pair_rows = load_pair_rows(benchmark_dir, manifest_by_tx_id, pair_names)
    scored_rows = load_scored_transaction_rows(
        benchmark_dir=benchmark_dir,
        manifest_by_tx_id=manifest_by_tx_id,
        tx_numeric_names=tx_numeric_names,
        tx_categorical_names=tx_categorical_names,
    )
    (
        split_transactions,
        pair_means,
        pair_stds,
        tx_means,
        tx_stds,
        tx_category_mappings,
    ) = build_transaction_tensors(
        rows_by_split=rows_by_split,
        local_index_by_node_id=local_index_by_node_id,
        pair_rows=pair_rows,
        scored_rows=scored_rows,
        tx_numeric_names=tx_numeric_names,
        tx_categorical_names=tx_categorical_names,
    )

    train_row_count = sum(len(day.tx_ids) for day in split_transactions["train"].values())
    train_positive_count = sum(int(day.labels.sum().item()) for day in split_transactions["train"].values())
    if train_positive_count == 0 or train_positive_count == train_row_count:
        raise ValueError("The shared train benchmark contains only one class.")

    raw_node_dim = graphs[next(iter(graphs))].raw_node_features.shape[1]
    pair_feature_dim = next(iter(split_transactions["train"].values())).pair_features.shape[1]
    tx_feature_dim = next(iter(split_transactions["train"].values())).tx_features.shape[1]
    edge_feature_dim = graphs[next(iter(graphs))].edge_features.shape[1]

    train_labels = []
    for day_transactions in split_transactions["train"].values():
        train_labels.extend(int(value) for value in day_transactions.labels.tolist())
    base_probability = positive_rate_from_labels(train_labels)
    assert base_probability is not None
    if args.positive_class_weight is None:
        negative_count = train_row_count - train_positive_count
        positive_class_weight = negative_count / train_positive_count
    else:
        positive_class_weight = args.positive_class_weight

    device = torch_device_from_arg(args.device)
    device_name = str(device)
    set_random_seed(args.random_seed)
    rng = random.Random(args.random_seed)

    model = PairConditionedEdgeAwareGNN(
        raw_node_dim=raw_node_dim,
        pair_feature_dim=pair_feature_dim,
        tx_feature_dim=tx_feature_dim,
        edge_feature_dim=edge_feature_dim,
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
    selection_metric = selection_metric_name(split_transactions)
    best_metric_value = float("-inf")
    epoch_history: list[dict[str, object]] = []

    print("")
    print("Training pair_conditioned_edge_aware_gnn_v1...")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            model=model,
            graphs=graphs,
            train_transactions=split_transactions["train"],
            optimizer=optimizer,
            batch_size=args.batch_size,
            device=device,
            positive_class_weight=positive_class_weight,
            rng=rng,
        )

        epoch_predictions = {
            "train": predict_split(model, graphs, split_transactions["train"], args.eval_batch_size, device),
        }
        if split_transactions["validation"]:
            epoch_predictions["validation"] = predict_split(
                model,
                graphs,
                split_transactions["validation"],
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
        split_name: predict_split(model, graphs, day_map, args.eval_batch_size, device)
        for split_name, day_map in split_transactions.items()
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
        "train_row_count": train_row_count,
        "train_positive_count": train_positive_count,
        "train_positive_rate": base_probability,
        "best_epoch": best_epoch,
        "selection_metric": selection_metric,
        "positive_class_weight": positive_class_weight,
        "split_row_counts": {
            split_name: sum(len(snapshot.tx_ids) for snapshot in day_map.values())
            for split_name, day_map in split_transactions.items()
        },
        "split_positive_counts": {
            split_name: sum(int(snapshot.labels.sum().item()) for snapshot in day_map.values())
            for split_name, day_map in split_transactions.items()
        },
        "graph_row_counts_by_day": {
            snapshot_day: {
                "node_count": graph.node_count,
                "edge_count": graph.edge_count,
            }
            for snapshot_day, graph in graphs.items()
        },
        "benchmark_split_manifest": benchmark_split_manifest,
        "benchmark_metadata": benchmark_metadata,
        "epoch_history": epoch_history,
    }

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_type": "pair_conditioned_edge_aware_gnn_v1",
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
                edge_feature_names=edge_feature_names,
                entity_mapping=entity_mapping,
                tx_category_mappings=tx_category_mappings,
                dynamic_means=dynamic_means,
                dynamic_stds=dynamic_stds,
                pair_means=pair_means,
                pair_stds=pair_stds,
                tx_means=tx_means,
                tx_stds=tx_stds,
                edge_means=edge_means,
                edge_stds=edge_stds,
                graphs=graphs,
                split_transactions=split_transactions,
                raw_node_dim=raw_node_dim,
                pair_feature_dim=pair_feature_dim,
                tx_feature_dim=tx_feature_dim,
                edge_feature_dim=edge_feature_dim,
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
