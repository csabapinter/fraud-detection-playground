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
Train the first GraphSAGE account-graph baseline under the locked GNN contract.

The model uses:

- node features from `account_dynamic_features_by_day`
- the one allowed static node feature: `entity_type`
- directed account-pair edges from `account_pair_edges_by_day`
- current transaction features from `scored_transactions`

It predicts one scored transaction at a time from:

- source account embedding
- target account embedding
- current transaction feature vector

This implementation is intentionally the simplest faithful version of the
agreed first GNN:

- 2-layer GraphSAGE
- no edge attributes in the encoder
- weighted BCE loss
- full-batch graph forward per snapshot day
- transaction minibatches inside each snapshot day

It requires `torch` and `torch_geometric`. The current local environment does
not include those packages, so this script is implemented and documented here,
but cannot be executed in this workspace until the PyTorch stack is installed.

For GNN debugging, this trainer also supports:

- tiny overfit checks via class-stratified train sampling
- edge ablations via `real`, `self_loops_only`, and `shuffled` graph modes
- optional train metric reporting
"""


DEFAULT_EXPORT_DIR = Path("data/8_graph_export/graph_export_v1_debug_train_validation")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/gnn_baseline_v1")
SCRIPT_NAME = "scripts/15_train_gnn_baseline_v1.py"

SPLIT_ORDER = ("train", "validation", "test", "anomaly_holdout")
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
TRANSACTION_CATEGORICAL_FEATURES = (
    "payment_format",
    "payment_currency",
    "receiving_currency",
)
ENTITY_TYPE_FEATURE = "entity_type"
EDGE_MODE_CHOICES = ("real", "self_loops_only", "shuffled")


TORCH_IMPORT_ERROR: Exception | None = None
try:
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch_geometric.nn import SAGEConv
except ModuleNotFoundError as exc:  # pragma: no cover - exercised by local environment, not syntax
    torch = None
    F = None
    nn = None
    SAGEConv = None
    TORCH_IMPORT_ERROR = exc


@dataclass
class MetricPrediction:
    tx_id: str
    timestamp: str
    label: int
    score: float
    probability: float


@dataclass
class RawTransactionSample:
    tx_id: str
    row_number: int
    timestamp: str
    split_name: str
    snapshot_day: str
    source_index: int
    target_index: int
    label: int
    numeric_values: list[float]
    categorical_values: list[str]


@dataclass
class SnapshotGraph:
    snapshot_day: str
    split_name: str
    x: object
    edge_index: object
    node_count: int
    edge_count: int


@dataclass
class SnapshotTransactions:
    tx_ids: list[str]
    timestamps: list[str]
    source_indices: object
    target_indices: object
    labels: object
    tx_features: object


def require_torch_stack() -> None:
    if TORCH_IMPORT_ERROR is not None:
        raise ImportError(
            "gnn_baseline_v1 requires PyTorch and PyTorch Geometric, but they are not installed in "
            "this environment. Install them in the project venv before running this script. "
            "The rest of the repository can stay dependency-light."
        )


if torch is not None:
    class GraphSAGEEncoder(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, dropout: float) -> None:
            super().__init__()
            if num_layers < 1:
                raise ValueError("num_layers must be positive.")
            self.convs = nn.ModuleList()
            self.convs.append(SAGEConv(input_dim, hidden_dim))
            for _ in range(num_layers - 1):
                self.convs.append(SAGEConv(hidden_dim, hidden_dim))
            self.dropout = dropout

        def forward(self, x: object, edge_index: object) -> object:
            for layer_index, conv in enumerate(self.convs):
                x = conv(x, edge_index)
                if layer_index != len(self.convs) - 1:
                    x = F.relu(x)
                    x = F.dropout(x, p=self.dropout, training=self.training)
            return x


    class TransactionHead(nn.Module):
        def __init__(
            self,
            embedding_dim: int,
            tx_feature_dim: int,
            raw_node_feature_dim: int,
            include_raw_node_features_in_head: bool,
            hidden_dim: int,
            dropout: float,
        ) -> None:
            super().__init__()
            input_dim = (2 * embedding_dim) + tx_feature_dim
            if include_raw_node_features_in_head:
                input_dim += (2 * raw_node_feature_dim)
            self.include_raw_node_features_in_head = include_raw_node_features_in_head
            self.linear1 = nn.Linear(input_dim, hidden_dim)
            self.linear2 = nn.Linear(hidden_dim, 1)
            self.dropout = dropout

        def forward(
            self,
            source_embedding: object,
            target_embedding: object,
            tx_features: object,
            source_raw_features: object | None = None,
            target_raw_features: object | None = None,
        ) -> object:
            combined_parts = [source_embedding, target_embedding, tx_features]
            if self.include_raw_node_features_in_head:
                assert source_raw_features is not None
                assert target_raw_features is not None
                combined_parts.extend((source_raw_features, target_raw_features))
            combined = torch.cat(combined_parts, dim=1)
            hidden = self.linear1(combined)
            hidden = F.relu(hidden)
            hidden = F.dropout(hidden, p=self.dropout, training=self.training)
            logits = self.linear2(hidden)
            return logits.squeeze(-1)


    class GraphSAGETransactionModel(nn.Module):
        def __init__(
            self,
            node_feature_dim: int,
            tx_feature_dim: int,
            hidden_dim: int,
            num_layers: int,
            classifier_hidden_dim: int,
            dropout: float,
            include_raw_node_features_in_head: bool,
        ) -> None:
            super().__init__()
            self.include_raw_node_features_in_head = include_raw_node_features_in_head
            self.encoder = GraphSAGEEncoder(
                input_dim=node_feature_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
            )
            self.head = TransactionHead(
                embedding_dim=hidden_dim,
                tx_feature_dim=tx_feature_dim,
                raw_node_feature_dim=node_feature_dim,
                include_raw_node_features_in_head=include_raw_node_features_in_head,
                hidden_dim=classifier_hidden_dim,
                dropout=dropout,
            )

        def encode(self, x: object, edge_index: object) -> object:
            return self.encoder(x, edge_index)

        def classify(
            self,
            embeddings: object,
            source_indices: object,
            target_indices: object,
            tx_features: object,
            raw_node_features: object | None = None,
        ) -> object:
            source_embedding = embeddings[source_indices]
            target_embedding = embeddings[target_indices]
            if self.include_raw_node_features_in_head:
                assert raw_node_features is not None
                source_raw_features = raw_node_features[source_indices]
                target_raw_features = raw_node_features[target_indices]
                return self.head(
                    source_embedding,
                    target_embedding,
                    tx_features,
                    source_raw_features=source_raw_features,
                    target_raw_features=target_raw_features,
                )
            return self.head(source_embedding, target_embedding, tx_features)

        def forward(
            self,
            x: object,
            edge_index: object,
            source_indices: object,
            target_indices: object,
            tx_features: object,
        ) -> object:
            embeddings = self.encode(x, edge_index)
            return self.classify(embeddings, source_indices, target_indices, tx_features, raw_node_features=x)
else:
    class GraphSAGETransactionModel:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the first GraphSAGE transaction-level GNN baseline.")
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=DEFAULT_EXPORT_DIR,
        help="Path to a graph_export_v1 directory.",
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
        default=128,
        help="GraphSAGE hidden width.",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=2,
        help="Number of GraphSAGE layers.",
    )
    parser.add_argument(
        "--classifier-hidden-dim",
        type=int,
        default=128,
        help="Hidden width of the transaction classification head.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="Dropout used in the encoder and classifier head.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Maximum number of training epochs.",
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
        help="Transaction minibatch size within each snapshot day during training.",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=32768,
        help="Transaction minibatch size used during evaluation.",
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
        help=(
            "Legacy shared seed used for both sampling randomness and model randomness "
            "unless overridden by --sampling-seed and/or --model-seed."
        ),
    )
    parser.add_argument(
        "--sampling-seed",
        type=int,
        default=None,
        help=(
            "Optional seed for row sampling and graph-perturbation randomness. "
            "Defaults to --random-seed."
        ),
    )
    parser.add_argument(
        "--model-seed",
        type=int,
        default=None,
        help=(
            "Optional seed for parameter initialization and training-time shuffling. "
            "Defaults to --random-seed."
        ),
    )
    parser.add_argument(
        "--train-limit",
        type=int,
        default=None,
        help="Optional cap on train transactions loaded from the export.",
    )
    parser.add_argument(
        "--validation-limit",
        type=int,
        default=None,
        help="Optional cap on validation transactions loaded from the export.",
    )
    parser.add_argument(
        "--test-limit",
        type=int,
        default=None,
        help="Optional cap on test transactions loaded from the export.",
    )
    parser.add_argument(
        "--anomaly-holdout-limit",
        type=int,
        default=None,
        help="Optional cap on anomaly-holdout transactions loaded from the export.",
    )
    parser.add_argument(
        "--drop-feature",
        action="append",
        default=[],
        help=(
            "Drop a node or transaction feature by name. "
            "Valid names include dynamic node features, `entity_type`, and direct "
            "transaction features such as `payment_format`."
        ),
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Write per-split prediction CSVs for validation, test, and anomaly holdout.",
    )
    parser.add_argument(
        "--include-raw-node-features-in-head",
        action="store_true",
        help=(
            "Concatenate raw source and target node features into the transaction head "
            "alongside the learned GraphSAGE embeddings."
        ),
    )
    parser.add_argument(
        "--report-train-metrics",
        action="store_true",
        help="Include train metrics and optional train predictions in the written artifacts.",
    )
    parser.add_argument(
        "--edge-mode",
        type=str,
        default="real",
        choices=EDGE_MODE_CHOICES,
        help="Graph structure mode: real edges, self-loops only, or shuffled targets.",
    )
    parser.add_argument(
        "--train-positive-limit",
        type=int,
        default=None,
        help=(
            "Optional class-stratified cap on positive train transactions. "
            "Use together with --train-negative-limit for tiny overfit checks."
        ),
    )
    parser.add_argument(
        "--train-negative-limit",
        type=int,
        default=None,
        help=(
            "Optional class-stratified cap on negative train transactions. "
            "Use together with --train-positive-limit for tiny overfit checks."
        ),
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file is missing: {path}")


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def split_limits_from_args(args: argparse.Namespace) -> dict[str, int | None]:
    return {
        "train": args.train_limit,
        "validation": args.validation_limit,
        "test": args.test_limit,
        "anomaly_holdout": args.anomaly_holdout_limit,
    }


def validate_sampling_args(args: argparse.Namespace) -> None:
    if (args.train_positive_limit is None) != (args.train_negative_limit is None):
        raise ValueError(
            "--train-positive-limit and --train-negative-limit must be provided together."
        )
    if args.train_positive_limit is not None and args.train_limit is not None:
        raise ValueError(
            "Do not combine --train-limit with class-stratified train limits. "
            "Use either --train-limit or the positive/negative train limits."
        )
    if args.train_positive_limit is not None and args.train_positive_limit <= 0:
        raise ValueError("--train-positive-limit must be positive.")
    if args.train_negative_limit is not None and args.train_negative_limit <= 0:
        raise ValueError("--train-negative-limit must be positive.")


def resolve_seeds(args: argparse.Namespace) -> tuple[int, int]:
    sampling_seed = args.random_seed if args.sampling_seed is None else args.sampling_seed
    model_seed = args.random_seed if args.model_seed is None else args.model_seed
    return sampling_seed, model_seed


def set_model_random_seed(model_seed: int) -> None:
    require_torch_stack()
    random.seed(model_seed)
    torch.manual_seed(model_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(model_seed)


def positive_rate_from_labels(labels: list[int]) -> float | None:
    if not labels:
        return None
    return sum(labels) / len(labels)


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
        writer.writerow(["tx_id", "timestamp", "label", "score", "probability"])
        for prediction in sorted(predictions, key=lambda item: (-item.score, item.tx_id)):
            writer.writerow(
                [
                    prediction.tx_id,
                    prediction.timestamp,
                    prediction.label,
                    prediction.score,
                    prediction.probability,
                ]
            )


def build_local_node_mapping(export_dir: Path) -> tuple[dict[int, int], list[int]]:
    node_id_map_path = export_dir / "node_id_map.csv"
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


def load_entity_types(export_dir: Path, local_index_by_node_id: dict[int, int], dropped_features: set[str]) -> tuple[list[int], dict[str, int]]:
    static_path = export_dir / "account_static_features.csv"
    require_file(static_path)

    entity_types_by_local_index = [""] * len(local_index_by_node_id)
    all_entity_types: set[str] = set()
    with static_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            local_index = local_index_by_node_id[int(row["node_id"])]
            entity_type = row["entity_type"]
            entity_types_by_local_index[local_index] = entity_type
            all_entity_types.add(entity_type)

    if ENTITY_TYPE_FEATURE in dropped_features:
        return [0 for _ in entity_types_by_local_index], {}

    mapping = {entity_type: index for index, entity_type in enumerate(sorted(all_entity_types))}
    encoded = [mapping[entity_type] for entity_type in entity_types_by_local_index]
    return encoded, mapping


def one_hot(code: int, size: int) -> list[float]:
    vector = [0.0] * size
    if 0 <= code < size:
        vector[code] = 1.0
    return vector


def dynamic_feature_names(feature_schema: dict[str, object], dropped_features: set[str]) -> list[str]:
    return [
        name
        for name in feature_schema["tables"]["account_dynamic_features_by_day"]["columns"]
        if name not in ACCOUNT_DYNAMIC_NON_FEATURE_COLUMNS and name not in dropped_features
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


def snapshot_days_by_split(split_manifest: dict[str, object]) -> dict[str, list[str]]:
    result = {split_name: [] for split_name in SPLIT_ORDER}
    for day, split_name in split_manifest["scored_day_split_names"].items():
        result[split_name].append(day)
    for split_name in result:
        result[split_name].sort()
    return result


def load_raw_dynamic_features(
    export_dir: Path,
    feature_names: list[str],
    snapshot_days: set[str],
    train_days: set[str],
    local_index_by_node_id: dict[int, int],
) -> tuple[dict[str, list[list[float]]], list[float], list[float]]:
    dynamic_path = export_dir / "account_dynamic_features_by_day.csv"
    require_file(dynamic_path)

    day_to_features = {day: [None] * len(local_index_by_node_id) for day in snapshot_days}
    sums = [0.0] * len(feature_names)
    sum_squares = [0.0] * len(feature_names)
    train_row_count = 0

    with dynamic_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            snapshot_day = row["snapshot_day"]
            if snapshot_day not in day_to_features:
                continue

            local_index = local_index_by_node_id[int(row["node_id"])]
            values = [float(row[name]) for name in feature_names]
            day_to_features[snapshot_day][local_index] = values

            if snapshot_day in train_days:
                train_row_count += 1
                for feature_index, value in enumerate(values):
                    sums[feature_index] += value
                    sum_squares[feature_index] += value * value

    for snapshot_day, rows in day_to_features.items():
        if any(value is None for value in rows):
            raise ValueError(
                f"Snapshot day {snapshot_day} is missing dynamic node rows for at least one included node."
            )

    if train_row_count == 0:
        means = [0.0] * len(feature_names)
        stds = [1.0] * len(feature_names)
        return day_to_features, means, stds

    means = [value / train_row_count for value in sums]
    stds: list[float] = []
    for feature_index, mean in enumerate(means):
        variance = (sum_squares[feature_index] / train_row_count) - (mean * mean)
        if variance <= 1e-12:
            stds.append(1.0)
        else:
            stds.append(math.sqrt(variance))
    return day_to_features, means, stds


def load_edges_by_day(
    export_dir: Path,
    snapshot_days: set[str],
    local_index_by_node_id: dict[int, int],
) -> dict[str, tuple[list[int], list[int]]]:
    edge_path = export_dir / "account_pair_edges_by_day.csv"
    require_file(edge_path)

    day_to_edge_lists = {day: ([], []) for day in snapshot_days}
    with edge_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            snapshot_day = row["snapshot_day"]
            if snapshot_day not in day_to_edge_lists:
                continue
            sources, targets = day_to_edge_lists[snapshot_day]
            sources.append(local_index_by_node_id[int(row["source_node_id"])])
            targets.append(local_index_by_node_id[int(row["target_node_id"])])
    return day_to_edge_lists


def apply_edge_mode(
    day_to_edge_lists: dict[str, tuple[list[int], list[int]]],
    node_count: int,
    edge_mode: str,
    random_seed: int,
) -> dict[str, tuple[list[int], list[int]]]:
    if edge_mode == "real":
        return day_to_edge_lists

    transformed: dict[str, tuple[list[int], list[int]]] = {}
    for offset, snapshot_day in enumerate(sorted(day_to_edge_lists)):
        sources, targets = day_to_edge_lists[snapshot_day]

        if edge_mode == "self_loops_only":
            local_nodes = list(range(node_count))
            transformed[snapshot_day] = (local_nodes[:], local_nodes[:])
            continue

        if edge_mode == "shuffled":
            shuffled_targets = targets[:]
            rng = random.Random(random_seed + (10_000 * (offset + 1)))
            rng.shuffle(shuffled_targets)
            transformed[snapshot_day] = (sources[:], shuffled_targets)
            continue

        raise ValueError(f"Unexpected edge mode: {edge_mode}")

    return transformed


def reservoir_append(sample_list: list[RawTransactionSample], sample: RawTransactionSample, limit: int | None, seen_count: int, rng: random.Random) -> None:
    if limit is None:
        sample_list.append(sample)
        return

    if len(sample_list) < limit:
        sample_list.append(sample)
        return

    replacement_index = rng.randint(0, seen_count - 1)
    if replacement_index < limit:
        sample_list[replacement_index] = sample


def load_transaction_samples(
    export_dir: Path,
    numeric_feature_names: list[str],
    categorical_feature_names: list[str],
    local_index_by_node_id: dict[int, int],
    split_limits: dict[str, int | None],
    random_seed: int,
    train_positive_limit: int | None,
    train_negative_limit: int | None,
) -> dict[str, list[RawTransactionSample]]:
    scored_path = export_dir / "scored_transactions.csv"
    require_file(scored_path)

    split_samples = {split_name: [] for split_name in SPLIT_ORDER}
    seen_counts = {split_name: 0 for split_name in SPLIT_ORDER}
    split_rngs = {
        split_name: random.Random(random_seed + (1000 * (index + 1)))
        for index, split_name in enumerate(SPLIT_ORDER)
    }
    train_positive_samples: list[RawTransactionSample] = []
    train_negative_samples: list[RawTransactionSample] = []
    train_positive_seen = 0
    train_negative_seen = 0
    use_stratified_train_sampling = train_positive_limit is not None and train_negative_limit is not None

    with scored_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            split_name = row["split_name"]
            if split_name not in split_samples:
                continue

            seen_counts[split_name] += 1
            sample = RawTransactionSample(
                tx_id=row["tx_id"],
                row_number=int(row["row_number"]),
                timestamp=row["timestamp"],
                split_name=split_name,
                snapshot_day=row["snapshot_day"],
                source_index=local_index_by_node_id[int(row["source_node_id"])],
                target_index=local_index_by_node_id[int(row["target_node_id"])],
                label=int(row["is_laundering"]),
                numeric_values=[float(row[name]) for name in numeric_feature_names],
                categorical_values=[row[name] for name in categorical_feature_names],
            )

            if split_name == "train" and use_stratified_train_sampling:
                if sample.label == 1:
                    train_positive_seen += 1
                    reservoir_append(
                        sample_list=train_positive_samples,
                        sample=sample,
                        limit=train_positive_limit,
                        seen_count=train_positive_seen,
                        rng=split_rngs[split_name],
                    )
                else:
                    train_negative_seen += 1
                    reservoir_append(
                        sample_list=train_negative_samples,
                        sample=sample,
                        limit=train_negative_limit,
                        seen_count=train_negative_seen,
                        rng=split_rngs[split_name],
                    )
                continue

            reservoir_append(
                sample_list=split_samples[split_name],
                sample=sample,
                limit=split_limits[split_name],
                seen_count=seen_counts[split_name],
                rng=split_rngs[split_name],
            )

    for split_name in split_samples:
        split_samples[split_name].sort(key=lambda item: (item.timestamp, item.row_number))

    if use_stratified_train_sampling:
        split_samples["train"] = train_positive_samples + train_negative_samples
        split_samples["train"].sort(key=lambda item: (item.timestamp, item.row_number))

    return split_samples


def numeric_means_and_stds(samples: list[RawTransactionSample], feature_count: int) -> tuple[list[float], list[float]]:
    if not samples:
        return [0.0] * feature_count, [1.0] * feature_count

    sums = [0.0] * feature_count
    sum_squares = [0.0] * feature_count
    for sample in samples:
        for feature_index, value in enumerate(sample.numeric_values):
            sums[feature_index] += value
            sum_squares[feature_index] += value * value

    means = [value / len(samples) for value in sums]
    stds: list[float] = []
    for feature_index, mean in enumerate(means):
        variance = (sum_squares[feature_index] / len(samples)) - (mean * mean)
        if variance <= 1e-12:
            stds.append(1.0)
        else:
            stds.append(math.sqrt(variance))
    return means, stds


def category_mapping(samples: list[RawTransactionSample], feature_index: int) -> dict[str, int]:
    values = sorted({sample.categorical_values[feature_index] for sample in samples})
    mapping = {value: index for index, value in enumerate(values)}
    mapping["__UNK__"] = len(values)
    return mapping


def standardize(values: list[float], means: list[float], stds: list[float]) -> list[float]:
    return [
        (value - means[index]) / stds[index]
        for index, value in enumerate(values)
    ]


def build_snapshot_graphs(
    day_to_dynamic_values: dict[str, list[list[float]]],
    dynamic_means: list[float],
    dynamic_stds: list[float],
    entity_type_codes: list[int],
    entity_type_mapping: dict[str, int],
    day_to_edge_lists: dict[str, tuple[list[int], list[int]]],
    split_by_snapshot_day: dict[str, str],
) -> dict[str, SnapshotGraph]:
    require_torch_stack()

    entity_feature_size = len(entity_type_mapping)
    graphs: dict[str, SnapshotGraph] = {}

    for snapshot_day, rows in day_to_dynamic_values.items():
        node_feature_rows: list[list[float]] = []
        for local_index, values in enumerate(rows):
            standardized_dynamic = standardize(values, dynamic_means, dynamic_stds)
            if entity_feature_size > 0:
                standardized_dynamic.extend(one_hot(entity_type_codes[local_index], entity_feature_size))
            node_feature_rows.append(standardized_dynamic)

        source_indices, target_indices = day_to_edge_lists.get(snapshot_day, ([], []))
        if source_indices:
            edge_index = torch.tensor([source_indices, target_indices], dtype=torch.long)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)

        graphs[snapshot_day] = SnapshotGraph(
            snapshot_day=snapshot_day,
            split_name=split_by_snapshot_day[snapshot_day],
            x=torch.tensor(node_feature_rows, dtype=torch.float32),
            edge_index=edge_index,
            node_count=len(node_feature_rows),
            edge_count=len(source_indices),
        )
    return graphs


def build_transaction_tensors(
    split_samples: dict[str, list[RawTransactionSample]],
    numeric_means: list[float],
    numeric_stds: list[float],
    categorical_mappings: list[dict[str, int]],
) -> dict[str, dict[str, SnapshotTransactions]]:
    require_torch_stack()

    result = {split_name: {} for split_name in SPLIT_ORDER}

    for split_name, samples in split_samples.items():
        by_day: dict[str, list[RawTransactionSample]] = {}
        for sample in samples:
            by_day.setdefault(sample.snapshot_day, []).append(sample)

        for snapshot_day, day_samples in by_day.items():
            tx_feature_rows: list[list[float]] = []
            tx_ids: list[str] = []
            timestamps: list[str] = []
            source_indices: list[int] = []
            target_indices: list[int] = []
            labels: list[float] = []

            for sample in day_samples:
                tx_feature_row = standardize(sample.numeric_values, numeric_means, numeric_stds)
                for feature_index, mapping in enumerate(categorical_mappings):
                    code = mapping.get(sample.categorical_values[feature_index], mapping["__UNK__"])
                    tx_feature_row.extend(one_hot(code, mapping["__UNK__"] + 1))

                tx_feature_rows.append(tx_feature_row)
                tx_ids.append(sample.tx_id)
                timestamps.append(sample.timestamp)
                source_indices.append(sample.source_index)
                target_indices.append(sample.target_index)
                labels.append(float(sample.label))

            result[split_name][snapshot_day] = SnapshotTransactions(
                tx_ids=tx_ids,
                timestamps=timestamps,
                source_indices=torch.tensor(source_indices, dtype=torch.long),
                target_indices=torch.tensor(target_indices, dtype=torch.long),
                labels=torch.tensor(labels, dtype=torch.float32),
                tx_features=torch.tensor(tx_feature_rows, dtype=torch.float32),
            )

    return result


def torch_device_from_arg(device_name: str) -> object:
    require_torch_stack()
    if device_name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_name)


def shuffled_batches(size: int, batch_size: int, rng: random.Random) -> list[list[int]]:
    indices = list(range(size))
    rng.shuffle(indices)
    return [indices[start : start + batch_size] for start in range(0, size, batch_size)]


def train_epoch(
    model: GraphSAGETransactionModel,
    optimizer: object,
    graphs: dict[str, SnapshotGraph],
    train_transactions: dict[str, SnapshotTransactions],
    batch_size: int,
    device: object,
    positive_class_weight: float,
    rng: random.Random,
) -> float | None:
    model.train()
    total_loss = 0.0
    total_examples = 0

    pos_weight = torch.tensor([positive_class_weight], dtype=torch.float32, device=device)

    for snapshot_day in sorted(train_transactions):
        graph = graphs[snapshot_day]
        day_transactions = train_transactions[snapshot_day]
        graph_x = graph.x.to(device)
        graph_edge_index = graph.edge_index.to(device)

        for batch_indices in shuffled_batches(len(day_transactions.tx_ids), batch_size, rng):
            batch_index_tensor = torch.tensor(batch_indices, dtype=torch.long)
            source_indices = day_transactions.source_indices[batch_index_tensor].to(device)
            target_indices = day_transactions.target_indices[batch_index_tensor].to(device)
            labels = day_transactions.labels[batch_index_tensor].to(device)
            tx_features = day_transactions.tx_features[batch_index_tensor].to(device)

            optimizer.zero_grad()
            logits = model(
                x=graph_x,
                edge_index=graph_edge_index,
                source_indices=source_indices,
                target_indices=target_indices,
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
    model: GraphSAGETransactionModel,
    graphs: dict[str, SnapshotGraph],
    split_transactions: dict[str, SnapshotTransactions],
    batch_size: int,
    device: object,
) -> list[MetricPrediction]:
    predictions: list[MetricPrediction] = []
    model.eval()

    with torch.no_grad():
        for snapshot_day in sorted(split_transactions):
            graph = graphs[snapshot_day]
            day_transactions = split_transactions[snapshot_day]
            graph_x = graph.x.to(device)
            graph_edge_index = graph.edge_index.to(device)
            embeddings = model.encode(graph_x, graph_edge_index)

            for start in range(0, len(day_transactions.tx_ids), batch_size):
                end = min(start + batch_size, len(day_transactions.tx_ids))
                source_indices = day_transactions.source_indices[start:end].to(device)
                target_indices = day_transactions.target_indices[start:end].to(device)
                tx_features = day_transactions.tx_features[start:end].to(device)
                logits = model.classify(
                    embeddings,
                    source_indices,
                    target_indices,
                    tx_features,
                    raw_node_features=graph_x,
                )
                probabilities = torch.sigmoid(logits).cpu().tolist()
                scores = logits.cpu().tolist()

                for offset, score, probability in zip(range(start, end), scores, probabilities):
                    predictions.append(
                        MetricPrediction(
                            tx_id=day_transactions.tx_ids[offset],
                            timestamp=day_transactions.timestamps[offset],
                            label=int(day_transactions.labels[offset].item()),
                            score=float(score),
                            probability=float(probability),
                        )
                    )

    return predictions


def compute_metrics(
    split_transactions: dict[str, dict[str, SnapshotTransactions]],
    split_predictions: dict[str, list[MetricPrediction]],
    output_dir: Path,
    save_predictions: bool,
    include_train: bool,
) -> dict[str, object]:
    metrics: dict[str, object] = {}

    metric_splits = ("train", "validation", "test", "anomaly_holdout") if include_train else ("validation", "test", "anomaly_holdout")
    for split_name in metric_splits:
        predictions = split_predictions.get(split_name, [])
        row_count = len(predictions)
        positive_count = sum(prediction.label for prediction in predictions)
        average_precision, top_slices = average_precision_and_top_slices(predictions)
        split_roc_auc = roc_auc(predictions)
        split_logloss = logloss(predictions)

        metrics[split_name] = {
            "row_count": row_count,
            "positive_count": positive_count,
            "positive_rate": (positive_count / row_count) if row_count else None,
            "average_precision": average_precision,
            "roc_auc": split_roc_auc,
            "logloss": split_logloss,
            "top_slices": top_slices,
        }

        if save_predictions and predictions:
            save_prediction_csv(predictions, output_dir / f"{split_name}_predictions.csv")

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
    if train_logloss is None:
        return float("-inf")
    return -train_logloss


def model_json(
    export_dir: Path,
    args: argparse.Namespace,
    sampling_seed: int,
    model_seed: int,
    dynamic_feature_names: list[str],
    transaction_numeric_feature_names: list[str],
    transaction_categorical_feature_names: list[str],
    entity_type_mapping: dict[str, int],
    transaction_category_mappings: list[dict[str, int]],
    dynamic_means: list[float],
    dynamic_stds: list[float],
    transaction_means: list[float],
    transaction_stds: list[float],
    graphs: dict[str, SnapshotGraph],
    split_transactions: dict[str, dict[str, SnapshotTransactions]],
    best_epoch: int,
    positive_class_weight: float,
    selection_metric: str,
    device_name: str,
) -> dict[str, object]:
    return {
        "model_type": "graphsage_transaction_classifier_v1",
        "script": SCRIPT_NAME,
        "export_dir": str(export_dir),
        "library": {
            "torch_required": True,
            "torch_geometric_required": True,
        },
        "graph_contract": {
            "node_feature_sources": ["account_dynamic_features_by_day", "account_static_features.entity_type"],
            "edge_source": "account_pair_edges_by_day",
            "edge_attributes_used_by_encoder": [],
            "transaction_feature_source": "scored_transactions",
            "classifier_head_uses_raw_source_target_node_features": args.include_raw_node_features_in_head,
        },
        "feature_names": {
            "dynamic_node_features": dynamic_feature_names,
            "transaction_numeric_features": transaction_numeric_feature_names,
            "transaction_categorical_features": transaction_categorical_feature_names,
        },
        "category_mappings": {
            "entity_type": entity_type_mapping,
            "transaction_categories": {
                name: mapping
                for name, mapping in zip(transaction_categorical_feature_names, transaction_category_mappings)
            },
        },
        "standardization": {
            "dynamic_node_means": dynamic_means,
            "dynamic_node_stds": dynamic_stds,
            "transaction_numeric_means": transaction_means,
            "transaction_numeric_stds": transaction_stds,
        },
        "params": {
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "classifier_hidden_dim": args.classifier_hidden_dim,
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
            "sampling_seed": sampling_seed,
            "model_seed": model_seed,
            "train_limit": args.train_limit,
            "validation_limit": args.validation_limit,
            "test_limit": args.test_limit,
            "anomaly_holdout_limit": args.anomaly_holdout_limit,
            "drop_feature": args.drop_feature,
            "include_raw_node_features_in_head": args.include_raw_node_features_in_head,
            "report_train_metrics": args.report_train_metrics,
            "edge_mode": args.edge_mode,
            "train_positive_limit": args.train_positive_limit,
            "train_negative_limit": args.train_negative_limit,
            "limit_sampling_strategy": (
                "deterministic_class_stratified_train_reservoir_sampling"
                if args.train_positive_limit is not None
                else "deterministic_reservoir_sampling_per_split"
            ),
        },
        "snapshot_graphs": {
            snapshot_day: {
                "split_name": graph.split_name,
                "node_count": graph.node_count,
                "edge_count": graph.edge_count,
            }
            for snapshot_day, graph in graphs.items()
        },
        "split_transaction_counts_after_limits": {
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
    args = parse_args()
    export_dir: Path = args.export_dir
    output_dir: Path = args.output_dir
    split_limits = split_limits_from_args(args)
    sampling_seed, model_seed = resolve_seeds(args)

    if args.hidden_dim <= 0 or args.classifier_hidden_dim <= 0:
        raise ValueError("Hidden dimensions must be positive.")
    if args.num_layers <= 0:
        raise ValueError("--num-layers must be positive.")
    if args.dropout < 0.0 or args.dropout >= 1.0:
        raise ValueError("--dropout must be in [0, 1).")
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive.")
    if args.batch_size <= 0 or args.eval_batch_size <= 0:
        raise ValueError("Batch sizes must be positive.")
    if args.patience < 0:
        raise ValueError("--patience must be non-negative.")
    validate_sampling_args(args)

    require_torch_stack()
    require_file(export_dir / "feature_schema.json")
    require_file(export_dir / "split_manifest.json")
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_schema = load_json(export_dir / "feature_schema.json")
    split_manifest = load_json(export_dir / "split_manifest.json")
    if feature_schema["table_format"] != "csv":
        raise ValueError(
            "The current dependency-light GNN trainer expects CSV graph exports. "
            f"Found table_format={feature_schema['table_format']!r}."
        )

    dropped_features = set(args.drop_feature)
    split_days = snapshot_days_by_split(split_manifest)
    split_by_snapshot_day = dict(split_manifest["scored_day_split_names"])
    snapshot_day_set = set(split_by_snapshot_day)
    train_day_set = set(split_days["train"])

    dynamic_names = dynamic_feature_names(feature_schema, dropped_features)
    transaction_numeric_names, transaction_categorical_names = transaction_feature_names(feature_schema, dropped_features)

    if not dynamic_names and ENTITY_TYPE_FEATURE in dropped_features:
        raise ValueError("At least one node feature must remain after --drop-feature filters.")

    print("Loading graph export...")
    local_index_by_node_id, ordered_node_ids = build_local_node_mapping(export_dir)
    entity_type_codes, entity_type_mapping = load_entity_types(
        export_dir=export_dir,
        local_index_by_node_id=local_index_by_node_id,
        dropped_features=dropped_features,
    )
    day_to_dynamic_values, dynamic_means, dynamic_stds = load_raw_dynamic_features(
        export_dir=export_dir,
        feature_names=dynamic_names,
        snapshot_days=snapshot_day_set,
        train_days=train_day_set,
        local_index_by_node_id=local_index_by_node_id,
    )
    day_to_edge_lists = load_edges_by_day(
        export_dir=export_dir,
        snapshot_days=snapshot_day_set,
        local_index_by_node_id=local_index_by_node_id,
    )
    day_to_edge_lists = apply_edge_mode(
        day_to_edge_lists=day_to_edge_lists,
        node_count=len(ordered_node_ids),
        edge_mode=args.edge_mode,
        random_seed=sampling_seed,
    )
    split_samples = load_transaction_samples(
        export_dir=export_dir,
        numeric_feature_names=transaction_numeric_names,
        categorical_feature_names=transaction_categorical_names,
        local_index_by_node_id=local_index_by_node_id,
        split_limits=split_limits,
        random_seed=sampling_seed,
        train_positive_limit=args.train_positive_limit,
        train_negative_limit=args.train_negative_limit,
    )

    train_samples = split_samples["train"]
    train_positive_count = sum(sample.label for sample in train_samples)
    if not train_samples:
        raise ValueError(
            "The loaded export contains no train transactions after limits. "
            "Use a train-bearing graph export before training gnn_baseline_v1."
        )
    if train_positive_count == 0 or train_positive_count == len(train_samples):
        raise ValueError(
            "The loaded train transactions contain only one class. "
            "Increase or remove the train-row limit."
        )

    transaction_means, transaction_stds = numeric_means_and_stds(train_samples, len(transaction_numeric_names))
    transaction_category_mappings = [
        category_mapping(train_samples, feature_index)
        for feature_index in range(len(transaction_categorical_names))
    ]

    graphs = build_snapshot_graphs(
        day_to_dynamic_values=day_to_dynamic_values,
        dynamic_means=dynamic_means,
        dynamic_stds=dynamic_stds,
        entity_type_codes=entity_type_codes,
        entity_type_mapping=entity_type_mapping,
        day_to_edge_lists=day_to_edge_lists,
        split_by_snapshot_day=split_by_snapshot_day,
    )
    split_transactions = build_transaction_tensors(
        split_samples=split_samples,
        numeric_means=transaction_means,
        numeric_stds=transaction_stds,
        categorical_mappings=transaction_category_mappings,
    )

    print("Loaded split sizes after limits:")
    for split_name in SPLIT_ORDER:
        samples = split_samples[split_name]
        positive_count = sum(sample.label for sample in samples)
        positive_rate = positive_rate_from_labels([sample.label for sample in samples]) or 0.0
        print(f"- {split_name}: rows={len(samples)}, positives={positive_count}, rate={positive_rate:.8f}")

    node_feature_dim = int(graphs[next(iter(graphs))].x.shape[1])
    tx_feature_dim = int(next(iter(split_transactions["train"].values())).tx_features.shape[1])
    device = torch_device_from_arg(args.device)

    if args.positive_class_weight is None:
        negative_count = len(train_samples) - train_positive_count
        positive_class_weight = negative_count / train_positive_count
    else:
        positive_class_weight = args.positive_class_weight

    print("")
    print(f"Node feature dim: {node_feature_dim}")
    print(f"Transaction feature dim: {tx_feature_dim}")
    print(f"Snapshot days loaded: {', '.join(sorted(graphs))}")
    print(f"Training device: {device}")
    print(f"Edge mode: {args.edge_mode}")
    print(f"Include raw node features in head: {args.include_raw_node_features_in_head}")
    print(f"Sampling seed: {sampling_seed}")
    print(f"Model seed: {model_seed}")

    set_model_random_seed(model_seed)
    model = GraphSAGETransactionModel(
        node_feature_dim=node_feature_dim,
        tx_feature_dim=tx_feature_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        classifier_hidden_dim=args.classifier_hidden_dim,
        dropout=args.dropout,
        include_raw_node_features_in_head=args.include_raw_node_features_in_head,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    selection_metric = selection_metric_name(split_transactions)
    best_metric_value = float("-inf")
    best_epoch = 0
    epochs_without_improvement = 0
    best_state_dict = copy.deepcopy(model.state_dict())
    epoch_history: list[dict[str, object]] = []
    epoch_rng = random.Random(model_seed)

    print("")
    print("Training gnn_baseline_v1...")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            model=model,
            optimizer=optimizer,
            graphs=graphs,
            train_transactions=split_transactions["train"],
            batch_size=args.batch_size,
            device=device,
            positive_class_weight=positive_class_weight,
            rng=epoch_rng,
        )

        train_predictions = predict_split(
            model=model,
            graphs=graphs,
            split_transactions=split_transactions["train"],
            batch_size=args.eval_batch_size,
            device=device,
        )
        validation_predictions = predict_split(
            model=model,
            graphs=graphs,
            split_transactions=split_transactions["validation"],
            batch_size=args.eval_batch_size,
            device=device,
        )
        validation_ap, _ = average_precision_and_top_slices(validation_predictions)
        metric_value = select_metric_value(
            metric_name=selection_metric,
            validation_predictions=validation_predictions,
            train_predictions=train_predictions,
        )

        epoch_history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_logloss": logloss(train_predictions),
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
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state_dict = copy.deepcopy(model.state_dict())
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
        split_name: predict_split(
            model=model,
            graphs=graphs,
            split_transactions=split_transactions[split_name],
            batch_size=args.eval_batch_size,
            device=device,
        )
        for split_name in SPLIT_ORDER
    }
    metrics = compute_metrics(
        split_transactions=split_transactions,
        split_predictions=split_predictions,
        output_dir=output_dir,
        save_predictions=args.save_predictions,
        include_train=args.report_train_metrics,
    )

    run_summary = {
        "train_row_count": len(train_samples),
        "train_positive_count": train_positive_count,
        "train_positive_rate": positive_rate_from_labels([sample.label for sample in train_samples]),
        "node_count": len(ordered_node_ids),
        "snapshot_count": len(graphs),
        "node_feature_dim": node_feature_dim,
        "transaction_feature_dim": tx_feature_dim,
        "best_epoch": best_epoch,
        "selection_metric": selection_metric,
        "positive_class_weight": positive_class_weight,
        "edge_mode": args.edge_mode,
        "random_seed": args.random_seed,
        "sampling_seed": sampling_seed,
        "model_seed": model_seed,
        "include_raw_node_features_in_head": args.include_raw_node_features_in_head,
        "limit_sampling_strategy": (
            "deterministic_class_stratified_train_reservoir_sampling"
            if args.train_positive_limit is not None
            else "deterministic_reservoir_sampling_per_split"
        ),
        "epoch_history": epoch_history,
        "split_row_counts_after_limits": {
            split_name: len(split_samples[split_name])
            for split_name in SPLIT_ORDER
        },
        "split_positive_counts_after_limits": {
            split_name: sum(sample.label for sample in split_samples[split_name])
            for split_name in SPLIT_ORDER
        },
    }

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "best_epoch": best_epoch,
            "selection_metric": selection_metric,
        },
        output_dir / "model.pt",
    )
    (output_dir / "model.json").write_text(
        json.dumps(
            model_json(
                export_dir=export_dir,
                args=args,
                sampling_seed=sampling_seed,
                model_seed=model_seed,
                dynamic_feature_names=dynamic_names,
                transaction_numeric_feature_names=transaction_numeric_names,
                transaction_categorical_feature_names=transaction_categorical_names,
                entity_type_mapping=entity_type_mapping,
                transaction_category_mappings=transaction_category_mappings,
                dynamic_means=dynamic_means,
                dynamic_stds=dynamic_stds,
                transaction_means=transaction_means,
                transaction_stds=transaction_stds,
                graphs=graphs,
                split_transactions=split_transactions,
                best_epoch=best_epoch,
                positive_class_weight=positive_class_weight,
                selection_metric=selection_metric,
                device_name=str(device),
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
    print(f"Export directory: {export_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Best epoch: {best_epoch}")
    printed_splits = ("train", "validation", "test", "anomaly_holdout") if args.report_train_metrics else ("validation", "test", "anomaly_holdout")
    for split_name in printed_splits:
        split_metrics = metrics[split_name]
        print(
            f"{split_name}: "
            f"AP={split_metrics['average_precision']}, "
            f"ROC-AUC={split_metrics['roc_auc']}, "
            f"rows={split_metrics['row_count']}, "
            f"positives={split_metrics['positive_count']}"
        )


if __name__ == "__main__":
    try:
        main()
    except ImportError as exc:
        message = str(exc)
        if message.startswith("gnn_baseline_v1 requires PyTorch and PyTorch Geometric"):
            raise SystemExit(message)
        raise
