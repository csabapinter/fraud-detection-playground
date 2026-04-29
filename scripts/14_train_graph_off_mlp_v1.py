from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path


"""
Train the first graph-off control under the locked GNN phase contract.

This model uses the same transaction prediction unit as the future GNN, but it
deliberately removes graph message passing. Each scored transaction is modeled
from:

- source account dynamic features at the correct snapshot day
- target account dynamic features at the correct snapshot day
- the one allowed static node feature on each side: `entity_type`
- current transaction features from `scored_transactions`

The implementation stays dependency-free for the current environment. It uses a
small pure-Python single-hidden-layer MLP with ReLU activations, weighted BCE,
and early stopping on validation average precision when validation rows are
available.

When per-split row limits are provided, the loader uses deterministic reservoir
sampling rather than taking the first N chronological rows. That keeps debug
runs more representative on extremely imbalanced splits.
"""


DEFAULT_EXPORT_DIR = Path("data/8_graph_export/graph_export_v1_debug")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/graph_off_mlp_v1")
SCRIPT_NAME = "scripts/14_train_graph_off_mlp_v1.py"

SPLIT_ORDER = ("train", "validation", "test", "anomaly_holdout")
ALERT_RATES = (0.001, 0.005, 0.01)

STATIC_CATEGORICAL_FEATURES = ("source_entity_type", "target_entity_type")
TRANSACTION_CATEGORICAL_FEATURES = (
    "payment_format",
    "payment_currency",
    "receiving_currency",
)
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
ACCOUNT_DYNAMIC_NON_FEATURE_COLUMNS = {
    "snapshot_day",
    "node_id",
}


@dataclass
class Sample:
    tx_id: str
    row_number: int
    timestamp: str
    date: str
    split_name: str
    label: int
    numeric_values: list[float]
    categorical_values: list[str]
    categorical_codes: list[int] | None = None


@dataclass
class MetricPrediction:
    tx_id: str
    timestamp: str
    date: str
    label: int
    score: float
    probability: float


@dataclass
class MLPModel:
    numeric_weights: list[list[float]]
    categorical_weights: list[list[list[float]]]
    hidden_bias: list[float]
    output_weights: list[float]
    output_bias: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the first graph-off MLP control from graph_export_v1 artifacts.")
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
        "--sample-manifest",
        type=Path,
        default=None,
        help=(
            "Optional shared sample manifest CSV. When provided, the trainer loads the exact "
            "rows listed there instead of sampling independently inside each split."
        ),
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=12,
        help="Hidden width of the single-hidden-layer MLP.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=6,
        help="Maximum number of SGD epochs.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.01,
        help="SGD learning rate.",
    )
    parser.add_argument(
        "--l2-regularization",
        type=float,
        default=1e-5,
        help="L2 penalty applied to trainable weights.",
    )
    parser.add_argument(
        "--positive-class-weight",
        type=float,
        default=None,
        help="Optional manual weight for positive examples. Defaults to neg/pos on the loaded train split.",
    )
    parser.add_argument(
        "--gradient-clip",
        type=float,
        default=5.0,
        help="Absolute gradient clip applied to the output derivative.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=2,
        help="How many epochs without validation AP improvement before early stopping.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=2026,
        help="Random seed for initialization and epoch shuffling.",
    )
    parser.add_argument(
        "--train-limit",
        type=int,
        default=None,
        help="Optional cap on train rows loaded from the export.",
    )
    parser.add_argument(
        "--validation-limit",
        type=int,
        default=None,
        help="Optional cap on validation rows loaded from the export.",
    )
    parser.add_argument(
        "--test-limit",
        type=int,
        default=None,
        help="Optional cap on test rows loaded from the export.",
    )
    parser.add_argument(
        "--anomaly-holdout-limit",
        type=int,
        default=None,
        help="Optional cap on anomaly-holdout rows loaded from the export.",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Write per-split prediction CSVs for non-train splits.",
    )
    parser.add_argument(
        "--drop-feature",
        action="append",
        default=[],
        help=(
            "Drop a feature by name after graph export assembly. "
            "Valid names include prefixed dynamic features such as "
            "`source__prior_total_tx_count`, static features such as "
            "`source_entity_type`, and direct transaction features such as "
            "`payment_format`."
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


def split_logloss(samples: list[Sample], predictions: list[MetricPrediction]) -> float | None:
    if not samples:
        return None

    total = 0.0
    for prediction in predictions:
        probability = clamp_probability(prediction.probability)
        if prediction.label == 1:
            total -= math.log(probability)
        else:
            total -= math.log(1.0 - probability)
    return total / len(predictions)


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


def sanitize_identifier(name: str) -> str:
    return name.replace("/", "_").replace("-", "_")


def create_csv_table(connection: sqlite3.Connection, table_name: str, csv_path: Path) -> list[str]:
    with csv_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header row: {csv_path}")
        columns = list(reader.fieldnames)
        quoted_columns = ", ".join(f'"{column}" TEXT' for column in columns)
        connection.execute(f'DROP TABLE IF EXISTS "{table_name}"')
        connection.execute(f'CREATE TABLE "{table_name}" ({quoted_columns})')

        placeholders = ", ".join("?" for _ in columns)
        quoted_names = ", ".join(f'"{column}"' for column in columns)
        insert_sql = f'INSERT INTO "{table_name}" ({quoted_names}) VALUES ({placeholders})'

        batch: list[tuple[str, ...]] = []
        for row in reader:
            batch.append(tuple(row[column] for column in columns))
            if len(batch) >= 10_000:
                connection.executemany(insert_sql, batch)
                batch.clear()

        if batch:
            connection.executemany(insert_sql, batch)

    return columns


def build_sqlite_export_database(
    export_dir: Path,
    feature_schema: dict[str, object],
    sample_manifest_path: Path | None = None,
) -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA journal_mode = OFF")
    connection.execute("PRAGMA synchronous = OFF")
    connection.execute("PRAGMA temp_store = MEMORY")

    tables = feature_schema["tables"]
    for table_name in ("account_static_features", "account_dynamic_features_by_day", "scored_transactions"):
        table_path = export_dir / tables[table_name]["path"]
        create_csv_table(connection, table_name, table_path)

    connection.execute(
        'CREATE INDEX idx_dynamic_snapshot_node ON "account_dynamic_features_by_day" ("snapshot_day", "node_id")'
    )
    connection.execute('CREATE INDEX idx_static_node ON "account_static_features" ("node_id")')
    connection.execute(
        'CREATE INDEX idx_scored_split_time ON "scored_transactions" ("split_name", "timestamp", "row_number")'
    )

    if sample_manifest_path is not None:
        create_csv_table(connection, "shared_sample_manifest", sample_manifest_path)
        connection.execute(
            'CREATE INDEX idx_shared_manifest_split_rank ON "shared_sample_manifest" ("split_name", "sample_rank")'
        )
        connection.execute('CREATE INDEX idx_shared_manifest_tx_id ON "shared_sample_manifest" ("tx_id")')

    connection.commit()
    return connection


def feature_layout(feature_schema: dict[str, object], dropped_features: set[str]) -> tuple[list[str], list[str]]:
    dynamic_columns = [
        column
        for column in feature_schema["tables"]["account_dynamic_features_by_day"]["columns"]
        if column not in ACCOUNT_DYNAMIC_NON_FEATURE_COLUMNS
    ]
    tx_numeric_columns = [
        column
        for column in feature_schema["tables"]["scored_transactions"]["columns"]
        if column not in SCORED_TRANSACTION_NON_FEATURE_COLUMNS
        and column not in TRANSACTION_CATEGORICAL_FEATURES
    ]

    numeric_feature_names = [f"source__{column}" for column in dynamic_columns] + [
        f"target__{column}" for column in dynamic_columns
    ] + tx_numeric_columns
    categorical_feature_names = list(STATIC_CATEGORICAL_FEATURES) + list(TRANSACTION_CATEGORICAL_FEATURES)

    numeric_feature_names = [name for name in numeric_feature_names if name not in dropped_features]
    categorical_feature_names = [name for name in categorical_feature_names if name not in dropped_features]
    return numeric_feature_names, categorical_feature_names


def joined_query(
    dynamic_columns: list[str],
    tx_numeric_columns: list[str],
    split_name: str,
    use_shared_sample_manifest: bool,
) -> tuple[str, list[object]]:
    select_parts = [
        'st."tx_id" AS "tx_id"',
        'st."row_number" AS "row_number"',
        'st."timestamp" AS "timestamp"',
        'st."date" AS "date"',
        'st."split_name" AS "split_name"',
        'st."is_laundering" AS "is_laundering"',
        'src."entity_type" AS "source_entity_type"',
        'tgt."entity_type" AS "target_entity_type"',
    ]
    for column in dynamic_columns:
        select_parts.append(f'srcd."{column}" AS "source__{column}"')
    for column in dynamic_columns:
        select_parts.append(f'tgtd."{column}" AS "target__{column}"')
    for column in tx_numeric_columns:
        select_parts.append(f'st."{column}" AS "{column}"')
    for column in TRANSACTION_CATEGORICAL_FEATURES:
        select_parts.append(f'st."{column}" AS "{column}"')

    if use_shared_sample_manifest:
        sql = f"""
            SELECT
                {", ".join(select_parts)}
            FROM "shared_sample_manifest" sm
            JOIN "scored_transactions" st
              ON st."tx_id" = sm."tx_id"
            JOIN "account_dynamic_features_by_day" srcd
              ON srcd."snapshot_day" = st."snapshot_day"
             AND srcd."node_id" = st."source_node_id"
            JOIN "account_dynamic_features_by_day" tgtd
              ON tgtd."snapshot_day" = st."snapshot_day"
             AND tgtd."node_id" = st."target_node_id"
            JOIN "account_static_features" src
              ON src."node_id" = st."source_node_id"
            JOIN "account_static_features" tgt
              ON tgt."node_id" = st."target_node_id"
            WHERE sm."split_name" = ?
            ORDER BY CAST(sm."sample_rank" AS INTEGER)
        """
    else:
        sql = f"""
            SELECT
                {", ".join(select_parts)}
            FROM "scored_transactions" st
            JOIN "account_dynamic_features_by_day" srcd
              ON srcd."snapshot_day" = st."snapshot_day"
             AND srcd."node_id" = st."source_node_id"
            JOIN "account_dynamic_features_by_day" tgtd
              ON tgtd."snapshot_day" = st."snapshot_day"
             AND tgtd."node_id" = st."target_node_id"
            JOIN "account_static_features" src
              ON src."node_id" = st."source_node_id"
            JOIN "account_static_features" tgt
              ON tgt."node_id" = st."target_node_id"
            WHERE st."split_name" = ?
            ORDER BY st."timestamp", CAST(st."row_number" AS INTEGER)
        """
    params: list[object] = [split_name]
    return sql, params


def load_split_samples(
    connection: sqlite3.Connection,
    feature_schema: dict[str, object],
    split_name: str,
    limit: int | None,
    numeric_feature_names: list[str],
    categorical_feature_names: list[str],
    rng: random.Random,
    use_shared_sample_manifest: bool,
) -> list[Sample]:
    dynamic_columns = [
        column
        for column in feature_schema["tables"]["account_dynamic_features_by_day"]["columns"]
        if column not in ACCOUNT_DYNAMIC_NON_FEATURE_COLUMNS
    ]
    tx_numeric_columns = [
        column
        for column in feature_schema["tables"]["scored_transactions"]["columns"]
        if column not in SCORED_TRANSACTION_NON_FEATURE_COLUMNS
        and column not in TRANSACTION_CATEGORICAL_FEATURES
    ]
    sql, params = joined_query(dynamic_columns, tx_numeric_columns, split_name, use_shared_sample_manifest)
    cursor = connection.execute(sql, params)

    samples: list[Sample] = []
    seen_count = 0

    for row in cursor:
        row_map = {description[0]: value for description, value in zip(cursor.description, row)}
        sample = Sample(
            tx_id=str(row_map["tx_id"]),
            row_number=int(row_map["row_number"]),
            timestamp=str(row_map["timestamp"]),
            date=str(row_map["date"]),
            split_name=str(row_map["split_name"]),
            label=int(row_map["is_laundering"]),
            numeric_values=[float(row_map[name]) for name in numeric_feature_names],
            categorical_values=[str(row_map[name]) for name in categorical_feature_names],
        )

        if limit is None:
            samples.append(sample)
            continue

        seen_count += 1
        if len(samples) < limit:
            samples.append(sample)
            continue

        replacement_index = rng.randint(0, seen_count - 1)
        if replacement_index < limit:
            samples[replacement_index] = sample

    if limit is not None:
        samples.sort(key=lambda sample: (sample.timestamp, sample.row_number))

    return samples


def numeric_stats(train_samples: list[Sample], numeric_feature_count: int) -> tuple[list[float], list[float]]:
    means = [0.0] * numeric_feature_count
    stds = [1.0] * numeric_feature_count
    if not train_samples:
        return means, stds

    for sample in train_samples:
        for index, value in enumerate(sample.numeric_values):
            means[index] += value
    sample_count = len(train_samples)
    means = [value / sample_count for value in means]

    variances = [0.0] * numeric_feature_count
    for sample in train_samples:
        for index, value in enumerate(sample.numeric_values):
            diff = value - means[index]
            variances[index] += diff * diff

    for index, value in enumerate(variances):
        variance = value / sample_count
        std = math.sqrt(variance)
        stds[index] = std if std > 1e-12 else 1.0

    return means, stds


def standardize_samples(samples: list[Sample], means: list[float], stds: list[float]) -> None:
    for sample in samples:
        sample.numeric_values = [
            (value - means[index]) / stds[index]
            for index, value in enumerate(sample.numeric_values)
        ]


def category_maps(train_samples: list[Sample], categorical_feature_names: list[str]) -> list[dict[str, int]]:
    value_sets = [set() for _ in categorical_feature_names]
    for sample in train_samples:
        for index, value in enumerate(sample.categorical_values):
            value_sets[index].add(value)

    mappings: list[dict[str, int]] = []
    for values in value_sets:
        ordered = sorted(values)
        mapping = {value: index for index, value in enumerate(ordered)}
        mapping["__UNK__"] = len(ordered)
        mappings.append(mapping)
    return mappings


def encode_categories(samples: list[Sample], mappings: list[dict[str, int]]) -> None:
    for sample in samples:
        codes: list[int] = []
        for index, value in enumerate(sample.categorical_values):
            mapping = mappings[index]
            codes.append(mapping.get(value, mapping["__UNK__"]))
        sample.categorical_codes = codes


def initialize_model(
    numeric_feature_count: int,
    category_sizes: list[int],
    hidden_dim: int,
    base_probability: float,
    rng: random.Random,
) -> MLPModel:
    numeric_scale = 1.0 / math.sqrt(max(1, numeric_feature_count))
    categorical_scale = 0.05
    output_scale = 0.05

    numeric_weights = [
        [rng.uniform(-numeric_scale, numeric_scale) for _ in range(hidden_dim)]
        for _ in range(numeric_feature_count)
    ]
    categorical_weights = [
        [
            [rng.uniform(-categorical_scale, categorical_scale) for _ in range(hidden_dim)]
            for _ in range(size)
        ]
        for size in category_sizes
    ]
    hidden_bias = [0.0 for _ in range(hidden_dim)]
    output_weights = [rng.uniform(-output_scale, output_scale) for _ in range(hidden_dim)]
    output_bias = logit(base_probability)

    return MLPModel(
        numeric_weights=numeric_weights,
        categorical_weights=categorical_weights,
        hidden_bias=hidden_bias,
        output_weights=output_weights,
        output_bias=output_bias,
    )


def copy_model(model: MLPModel) -> MLPModel:
    return MLPModel(
        numeric_weights=[weights[:] for weights in model.numeric_weights],
        categorical_weights=[
            [weights[:] for weights in feature_weights]
            for feature_weights in model.categorical_weights
        ],
        hidden_bias=model.hidden_bias[:],
        output_weights=model.output_weights[:],
        output_bias=model.output_bias,
    )


def forward_pass(model: MLPModel, sample: Sample) -> tuple[list[float], list[float], float, float]:
    hidden_linear = model.hidden_bias[:]
    hidden_dim = len(hidden_linear)

    for feature_index, value in enumerate(sample.numeric_values):
        weights = model.numeric_weights[feature_index]
        for hidden_index in range(hidden_dim):
            hidden_linear[hidden_index] += value * weights[hidden_index]

    assert sample.categorical_codes is not None
    for feature_index, code in enumerate(sample.categorical_codes):
        weights = model.categorical_weights[feature_index][code]
        for hidden_index in range(hidden_dim):
            hidden_linear[hidden_index] += weights[hidden_index]

    hidden_values = [value if value > 0.0 else 0.0 for value in hidden_linear]
    score = model.output_bias
    for hidden_index, hidden_value in enumerate(hidden_values):
        score += hidden_value * model.output_weights[hidden_index]
    probability = sigmoid(score)
    return hidden_linear, hidden_values, score, probability


def train_epoch(
    model: MLPModel,
    train_samples: list[Sample],
    learning_rate: float,
    l2_regularization: float,
    positive_class_weight: float,
    gradient_clip: float,
    rng: random.Random,
) -> None:
    indices = list(range(len(train_samples)))
    rng.shuffle(indices)

    hidden_dim = len(model.hidden_bias)

    for sample_index in indices:
        sample = train_samples[sample_index]
        hidden_linear, hidden_values, _score, probability = forward_pass(model, sample)

        sample_weight = positive_class_weight if sample.label == 1 else 1.0
        output_gradient = sample_weight * (probability - sample.label)
        if output_gradient > gradient_clip:
            output_gradient = gradient_clip
        elif output_gradient < -gradient_clip:
            output_gradient = -gradient_clip

        output_weights_before = model.output_weights[:]

        for hidden_index in range(hidden_dim):
            gradient = (output_gradient * hidden_values[hidden_index]) + (
                l2_regularization * model.output_weights[hidden_index]
            )
            model.output_weights[hidden_index] -= learning_rate * gradient
        model.output_bias -= learning_rate * output_gradient

        for hidden_index in range(hidden_dim):
            if hidden_linear[hidden_index] <= 0.0:
                continue

            hidden_gradient = output_gradient * output_weights_before[hidden_index]
            model.hidden_bias[hidden_index] -= learning_rate * hidden_gradient

            for feature_index, value in enumerate(sample.numeric_values):
                gradient = (hidden_gradient * value) + (
                    l2_regularization * model.numeric_weights[feature_index][hidden_index]
                )
                model.numeric_weights[feature_index][hidden_index] -= learning_rate * gradient

            assert sample.categorical_codes is not None
            for feature_index, code in enumerate(sample.categorical_codes):
                gradient = hidden_gradient + (
                    l2_regularization * model.categorical_weights[feature_index][code][hidden_index]
                )
                model.categorical_weights[feature_index][code][hidden_index] -= learning_rate * gradient


def score_samples(model: MLPModel, samples: list[Sample]) -> list[MetricPrediction]:
    predictions: list[MetricPrediction] = []
    for sample in samples:
        _hidden_linear, _hidden_values, score, probability = forward_pass(model, sample)
        predictions.append(
            MetricPrediction(
                tx_id=sample.tx_id,
                timestamp=sample.timestamp,
                date=sample.date,
                label=sample.label,
                score=score,
                probability=probability,
            )
        )
    return predictions


def positive_rate(samples: list[Sample]) -> float | None:
    if not samples:
        return None
    return sum(sample.label for sample in samples) / len(samples)


def logloss_from_predictions(predictions: list[MetricPrediction]) -> float | None:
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


def metrics_from_predictions(predictions: list[MetricPrediction]) -> dict[str, object]:
    row_count = len(predictions)
    positive_count = sum(prediction.label for prediction in predictions)
    average_precision, top_slices = average_precision_and_top_slices(predictions)
    split_roc_auc = roc_auc(predictions)
    positive_rate_value = (positive_count / row_count) if row_count else None
    return {
        "row_count": row_count,
        "positive_count": positive_count,
        "positive_rate": positive_rate_value,
        "average_precision": average_precision,
        "roc_auc": split_roc_auc,
        "logloss": logloss_from_predictions(predictions),
        "top_slices": top_slices,
        "classification_metrics": {
            "probability_threshold_0_5": classification_metrics_at_probability_threshold(predictions, 0.5),
        },
    }


def compute_metrics_for_splits(
    split_samples: dict[str, list[Sample]],
    split_predictions: dict[str, list[MetricPrediction]],
    save_predictions: bool,
    output_dir: Path,
) -> dict[str, object]:
    metrics: dict[str, object] = {}
    validation_best_f1_metrics = best_f1_probability_threshold(split_predictions.get("validation", []))
    if validation_best_f1_metrics is not None:
        metrics["threshold_selection"] = {
            "validation_best_f1": {
                "selection_split": "validation",
                **validation_best_f1_metrics,
            }
        }

    for split_name in SPLIT_ORDER:
        if split_name == "train" or split_name not in split_samples:
            continue

        predictions = split_predictions[split_name]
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
        if save_predictions:
            save_prediction_csv(predictions, output_dir / f"{split_name}_predictions.csv")

    validation_metrics = metrics.get("validation")
    test_metrics = metrics.get("test")
    if validation_metrics and test_metrics:
        validation_ap = validation_metrics["average_precision"]
        test_ap = test_metrics["average_precision"]
        validation_roc_auc = validation_metrics["roc_auc"]
        test_roc_auc = test_metrics["roc_auc"]
        metrics["validation_to_test_gap"] = {
            "average_precision_delta": (
                None if validation_ap is None or test_ap is None else test_ap - validation_ap
            ),
            "roc_auc_delta": (
                None if validation_roc_auc is None or test_roc_auc is None else test_roc_auc - validation_roc_auc
            ),
        }

    return metrics


def select_early_stopping_score(
    split_predictions: dict[str, list[MetricPrediction]],
    split_samples: dict[str, list[Sample]],
) -> tuple[str, float]:
    if split_predictions.get("validation"):
        ap, _ = average_precision_and_top_slices(split_predictions["validation"])
        return "validation_average_precision", -1.0 if ap is None else ap

    train_logloss = split_logloss(split_samples["train"], split_predictions["train"])
    return "train_logloss", float("inf") if train_logloss is None else -train_logloss


def model_json(
    export_dir: Path,
    args: argparse.Namespace,
    numeric_feature_names: list[str],
    categorical_feature_names: list[str],
    category_mappings: list[dict[str, int]],
    numeric_means: list[float],
    numeric_stds: list[float],
    model: MLPModel,
    positive_class_weight: float,
    early_stopping_metric: str,
    best_epoch: int,
) -> dict[str, object]:
    return {
        "model_type": "pure_python_single_hidden_layer_graph_off_mlp",
        "script": SCRIPT_NAME,
        "export_dir": str(export_dir),
        "numeric_feature_names": numeric_feature_names,
        "categorical_feature_names": categorical_feature_names,
        "category_mappings": category_mappings,
        "numeric_standardization": {
            "means": numeric_means,
            "stds": numeric_stds,
        },
        "params": {
            "hidden_dim": args.hidden_dim,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "l2_regularization": args.l2_regularization,
            "positive_class_weight": positive_class_weight,
            "gradient_clip": args.gradient_clip,
            "patience": args.patience,
            "random_seed": args.random_seed,
            "sample_manifest": None if args.sample_manifest is None else str(args.sample_manifest),
            "train_limit": args.train_limit,
            "validation_limit": args.validation_limit,
            "test_limit": args.test_limit,
            "anomaly_holdout_limit": args.anomaly_holdout_limit,
            "drop_feature": args.drop_feature,
            "limit_sampling_strategy": (
                "shared_sample_manifest"
                if args.sample_manifest is not None
                else "deterministic_reservoir_sampling_per_split"
            ),
        },
        "early_stopping_metric": early_stopping_metric,
        "best_epoch": best_epoch,
        "weights": {
            "numeric_weights": model.numeric_weights,
            "categorical_weights": model.categorical_weights,
            "hidden_bias": model.hidden_bias,
            "output_weights": model.output_weights,
            "output_bias": model.output_bias,
        },
    }


def main() -> None:
    args = parse_args()
    export_dir: Path = args.export_dir
    output_dir: Path = args.output_dir
    split_limits = split_limits_from_args(args)
    sample_manifest_path: Path | None = args.sample_manifest

    if args.hidden_dim <= 0:
        raise ValueError("--hidden-dim must be positive.")
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive.")
    if args.learning_rate <= 0.0:
        raise ValueError("--learning-rate must be positive.")
    if args.patience < 0:
        raise ValueError("--patience must be non-negative.")

    require_file(export_dir / "feature_schema.json")
    require_file(export_dir / "split_manifest.json")
    if sample_manifest_path is not None:
        require_file(sample_manifest_path)
        if any(limit is not None for limit in split_limits.values()):
            raise ValueError(
                "Do not combine --sample-manifest with per-split limits. "
                "The shared sample manifest already fixes the loaded rows."
            )
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_schema = load_json(export_dir / "feature_schema.json")
    split_manifest = load_json(export_dir / "split_manifest.json")
    if feature_schema["table_format"] != "csv":
        raise ValueError(
            "The current dependency-free graph-off trainer only supports CSV graph exports. "
            f"Found table_format={feature_schema['table_format']!r}."
        )

    dropped_features = set(args.drop_feature)
    numeric_feature_names, categorical_feature_names = feature_layout(
        feature_schema=feature_schema,
        dropped_features=dropped_features,
    )

    print("Preparing graph export database...")
    connection = build_sqlite_export_database(
        export_dir=export_dir,
        feature_schema=feature_schema,
        sample_manifest_path=sample_manifest_path,
    )
    try:
        split_samples: dict[str, list[Sample]] = {}
        print("Loading split samples...")
        for split_index, split_name in enumerate(SPLIT_ORDER):
            split_samples[split_name] = load_split_samples(
                connection=connection,
                feature_schema=feature_schema,
                split_name=split_name,
                limit=split_limits[split_name],
                numeric_feature_names=numeric_feature_names,
                categorical_feature_names=categorical_feature_names,
                rng=random.Random(args.random_seed + (1000 * (split_index + 1))),
                use_shared_sample_manifest=sample_manifest_path is not None,
            )
            positive_count = sum(sample.label for sample in split_samples[split_name])
            rate = (positive_count / len(split_samples[split_name])) if split_samples[split_name] else 0.0
            print(
                f"- {split_name}: rows={len(split_samples[split_name])}, "
                f"positives={positive_count}, rate={rate:.8f}"
            )
    finally:
        connection.close()

    train_samples = split_samples["train"]
    if not train_samples:
        raise ValueError(
            "The export does not contain any train rows after limits. "
            "Use a train-bearing debug export before training graph_off_mlp_v1."
        )

    train_positive_count = sum(sample.label for sample in train_samples)
    if train_positive_count == 0 or train_positive_count == len(train_samples):
        raise ValueError(
            "The loaded train split contains only one class. "
            "Increase or remove the train-row limit or use a broader debug export."
        )

    numeric_means, numeric_stds = numeric_stats(train_samples, len(numeric_feature_names))
    standardize_samples(train_samples, numeric_means, numeric_stds)
    category_mappings = category_maps(train_samples, categorical_feature_names)
    encode_categories(train_samples, category_mappings)

    for split_name in ("validation", "test", "anomaly_holdout"):
        standardize_samples(split_samples[split_name], numeric_means, numeric_stds)
        encode_categories(split_samples[split_name], category_mappings)

    base_probability = positive_rate(train_samples)
    assert base_probability is not None
    if args.positive_class_weight is None:
        negative_count = len(train_samples) - train_positive_count
        positive_class_weight = negative_count / train_positive_count
    else:
        positive_class_weight = args.positive_class_weight

    category_sizes = [mapping["__UNK__"] + 1 for mapping in category_mappings]
    rng = random.Random(args.random_seed)
    model = initialize_model(
        numeric_feature_count=len(numeric_feature_names),
        category_sizes=category_sizes,
        hidden_dim=args.hidden_dim,
        base_probability=base_probability,
        rng=rng,
    )

    best_model = copy_model(model)
    best_epoch = 0
    epochs_without_improvement = 0
    early_stopping_metric = "validation_average_precision" if split_samples["validation"] else "train_logloss"
    best_metric_value = float("-inf")
    epoch_history: list[dict[str, object]] = []

    print("")
    print("Training graph_off_mlp_v1...")
    for epoch in range(1, args.epochs + 1):
        train_epoch(
            model=model,
            train_samples=train_samples,
            learning_rate=args.learning_rate,
            l2_regularization=args.l2_regularization,
            positive_class_weight=positive_class_weight,
            gradient_clip=args.gradient_clip,
            rng=rng,
        )

        epoch_predictions = {
            "train": score_samples(model, train_samples),
        }
        if split_samples["validation"]:
            epoch_predictions["validation"] = score_samples(model, split_samples["validation"])

        metric_name, metric_value = select_early_stopping_score(epoch_predictions, split_samples)
        train_logloss = split_logloss(train_samples, epoch_predictions["train"])
        validation_ap = None
        if "validation" in epoch_predictions:
            validation_ap, _ = average_precision_and_top_slices(epoch_predictions["validation"])

        epoch_history.append(
            {
                "epoch": epoch,
                "train_logloss": train_logloss,
                "validation_average_precision": validation_ap,
                "selection_metric": metric_name,
                "selection_value": metric_value,
            }
        )

        print(
            f"Epoch {epoch}/{args.epochs}: "
            f"train_logloss={train_logloss}, "
            f"validation_ap={validation_ap}"
        )

        if metric_value > best_metric_value:
            best_metric_value = metric_value
            best_model = copy_model(model)
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if args.patience and epochs_without_improvement >= args.patience:
                print(
                    f"Early stopping after epoch {epoch} with no {metric_name} improvement "
                    f"for {epochs_without_improvement} consecutive epochs."
                )
                break

    final_model = best_model
    split_predictions = {split_name: score_samples(final_model, samples) for split_name, samples in split_samples.items()}
    metrics = compute_metrics_for_splits(
        split_samples=split_samples,
        split_predictions=split_predictions,
        save_predictions=args.save_predictions,
        output_dir=output_dir,
    )

    run_summary = {
        "train_row_count": len(train_samples),
        "train_positive_count": train_positive_count,
        "train_positive_rate": base_probability,
        "numeric_feature_count": len(numeric_feature_names),
        "categorical_feature_count": len(categorical_feature_names),
        "best_epoch": best_epoch,
        "early_stopping_metric": early_stopping_metric,
        "positive_class_weight": positive_class_weight,
        "split_row_counts_after_limits": {
            split_name: len(samples)
            for split_name, samples in split_samples.items()
        },
        "split_positive_counts_after_limits": {
            split_name: sum(sample.label for sample in samples)
            for split_name, samples in split_samples.items()
        },
        "limit_sampling_strategy": (
            "shared_sample_manifest"
            if sample_manifest_path is not None
            else "deterministic_reservoir_sampling_per_split"
        ),
        "sample_manifest": None if sample_manifest_path is None else str(sample_manifest_path),
        "epoch_history": epoch_history,
        "export_split_manifest": split_manifest,
    }

    (output_dir / "model.json").write_text(
        json.dumps(
            model_json(
                export_dir=export_dir,
                args=args,
                numeric_feature_names=numeric_feature_names,
                categorical_feature_names=categorical_feature_names,
                category_mappings=category_mappings,
                numeric_means=numeric_means,
                numeric_stds=numeric_stds,
                model=final_model,
                positive_class_weight=positive_class_weight,
                early_stopping_metric=early_stopping_metric,
                best_epoch=best_epoch,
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
    for split_name in SPLIT_ORDER:
        if split_name == "train" or split_name not in metrics:
            continue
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
