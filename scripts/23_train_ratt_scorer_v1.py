from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


"""
Train the first summary-first RATT scorer on top of the retrieval index.

The canonical `v1` scorer remains pair-first:

- source and target point-in-time state
- explicit prior-only pair features
- current transaction features
- deterministic retrieval summaries from strictly historical analogs

The retrieval path is deliberately subordinate:

- canonical tiers: same-pair, same-source, analog
- capped per-tier retrieval
- deterministic similarity
- explicit empty/low-retrieval indicators
- learned gate with an upper bound on retrieval contribution
"""


DEFAULT_BENCHMARK_DIR = Path("data/8_graph_export/pair_conditioned_benchmark_v1_debug")
DEFAULT_RETRIEVAL_INDEX_DIR = Path("data/8_graph_export/ratt_retrieval_index_v1_sampled_debug")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/ratt_scorer_v1_sampled_debug")
SCRIPT_NAME = "scripts/23_train_ratt_scorer_v1.py"

SPLIT_ORDER = ("train", "validation", "test")
ALERT_RATES = (0.001, 0.005, 0.01)
BENCHMARK_SCOPE_CHOICES = ("sampled_debug", "official_full")

TRANSACTION_CATEGORICAL_FEATURES = (
    "payment_format",
    "payment_currency",
    "receiving_currency",
)
ENTITY_TYPE_FEATURE = "entity_type"

LOCAL_DYNAMIC_FEATURE_FIELDS = (
    "has_prior_activity",
    "has_prior_outbound",
    "has_prior_inbound",
    "prior_outbound_tx_count",
    "prior_inbound_tx_count",
    "prior_total_tx_count",
    "prior_outbound_total_amount_paid",
    "prior_inbound_total_amount_received",
    "prior_outbound_avg_amount_paid",
    "prior_inbound_avg_amount_received",
    "prior_outbound_max_amount_paid",
    "prior_inbound_max_amount_received",
    "prior_net_amount_flow",
    "prior_absolute_net_amount_flow",
    "prior_distinct_outbound_counterparty_count",
    "prior_distinct_inbound_counterparty_count",
    "prior_distinct_outbound_bank_count",
    "prior_distinct_inbound_bank_count",
    "prior_outbound_payment_format_diversity",
    "prior_inbound_payment_format_diversity",
    "prior_outbound_payment_currency_diversity",
    "prior_inbound_receiving_currency_diversity",
    "prior_outbound_cross_bank_fraction",
    "prior_inbound_cross_bank_fraction",
    "prior_self_loop_tx_fraction",
    "prior_outbound_repeat_counterparty_tx_fraction",
    "prior_inbound_repeat_counterparty_tx_fraction",
    "prior_outbound_1d_tx_count",
    "prior_inbound_1d_tx_count",
    "prior_outbound_seconds_since_previous_tx_clean",
    "prior_inbound_seconds_since_previous_tx_clean",
    "active_day_count",
    "days_since_first_activity",
)

PAIR_FEATURE_FIELDS = (
    "has_prior_pair",
    "pair__is_cross_bank_edge",
    "pair__is_self_loop_edge",
    "pair__prior_tx_count",
    "pair__prior_total_amount_paid",
    "pair__prior_total_amount_received",
    "pair__prior_avg_amount_paid",
    "pair__prior_avg_amount_received",
    "pair__prior_max_amount_paid",
    "pair__prior_max_amount_received",
    "pair__prior_payment_format_diversity",
    "pair__prior_payment_currency_diversity",
    "pair__prior_receiving_currency_diversity",
    "pair__prior_amount_mismatch_fraction",
    "pair__prior_currency_mismatch_fraction",
    "pair__prior_whole_amount_fraction",
    "pair__prior_1d_tx_count",
    "pair__prior_seconds_since_previous_tx_clean",
    "pair__pair_active_day_count",
    "pair__pair_days_since_first_seen",
    "pair__pair_days_since_last_activity",
)

TRANSACTION_NUMERIC_FEATURES = (
    "amount_paid",
    "amount_received",
    "log_amount_paid",
    "log_amount_received",
    "absolute_amount_difference",
    "received_to_paid_ratio",
    "is_cross_bank",
    "is_self_loop",
    "is_amount_mismatch",
    "is_currency_mismatch",
    "is_whole_amount_paid",
    "distance_to_nearest_100_paid",
    "distance_to_nearest_1000_paid",
    "hour_of_day",
)

TIER_ORDER = ("same_pair", "same_source", "analog")
DEFAULT_TIER_CAPS = {
    "same_pair": 16,
    "same_source": 6,
    "analog": 0,
}
DEFAULT_HISTORY_CAPS = {
    "same_pair": 64,
    "same_source": 96,
    "analog": 96,
}
LOW_RETRIEVAL_THRESHOLD = 4

RETRIEVAL_SUMMARY_FIELDS = (
    "same_pair__available_count",
    "same_pair__selected_count",
    "same_pair__hit_flag",
    "same_pair__mean_similarity",
    "same_pair__max_similarity",
    "same_pair__mean_age_seconds",
    "same_pair__min_age_seconds",
    "same_pair__mean_abs_log_amount_paid_diff",
    "same_pair__mean_pair_prior_tx_count",
    "same_pair__unique_target_count",
    "same_pair__top_target_share",
    "same_pair__fill_rate",
    "same_pair__mean_recency_score",
    "same_pair__support_quality",
    "same_pair__diversity_ratio",
    "same_source__available_count",
    "same_source__selected_count",
    "same_source__hit_flag",
    "same_source__mean_similarity",
    "same_source__max_similarity",
    "same_source__mean_age_seconds",
    "same_source__min_age_seconds",
    "same_source__mean_abs_log_amount_paid_diff",
    "same_source__mean_pair_prior_tx_count",
    "same_source__unique_target_count",
    "same_source__top_target_share",
    "same_source__fill_rate",
    "same_source__mean_recency_score",
    "same_source__support_quality",
    "same_source__diversity_ratio",
    "analog__available_count",
    "analog__selected_count",
    "analog__hit_flag",
    "analog__mean_similarity",
    "analog__max_similarity",
    "analog__mean_age_seconds",
    "analog__min_age_seconds",
    "analog__mean_abs_log_amount_paid_diff",
    "analog__mean_pair_prior_tx_count",
    "analog__unique_target_count",
    "analog__top_target_share",
    "analog__fill_rate",
    "analog__mean_recency_score",
    "analog__support_quality",
    "analog__diversity_ratio",
    "retrieval_total_selected_count",
    "retrieval_nonempty_tier_count",
    "retrieval_any_flag",
    "retrieval_low_support_flag",
    "retrieval_same_pair_share",
    "retrieval_same_source_share",
    "retrieval_analog_share",
    "retrieval_pair_advantage_over_source",
    "retrieval_pair_advantage_over_analog",
    "retrieval_cross_tier_concentration_penalty",
)

STACKER_RETRIEVAL_FEATURE_FIELDS = (
    "same_pair__hit_flag",
    "same_pair__selected_count",
    "same_pair__max_similarity",
    "same_pair__min_age_seconds",
    "same_pair__fill_rate",
    "same_pair__mean_recency_score",
    "same_pair__support_quality",
    "same_source__hit_flag",
    "same_source__selected_count",
    "same_source__max_similarity",
    "same_source__min_age_seconds",
    "same_source__fill_rate",
    "same_source__mean_recency_score",
    "same_source__support_quality",
    "same_source__diversity_ratio",
    "analog__hit_flag",
    "analog__selected_count",
    "analog__max_similarity",
    "analog__min_age_seconds",
    "analog__fill_rate",
    "analog__mean_recency_score",
    "analog__support_quality",
    "analog__diversity_ratio",
    "retrieval_total_selected_count",
    "retrieval_nonempty_tier_count",
    "retrieval_low_support_flag",
    "retrieval_same_pair_share",
    "retrieval_same_source_share",
    "retrieval_analog_share",
    "retrieval_pair_advantage_over_source",
    "retrieval_pair_advantage_over_analog",
    "retrieval_cross_tier_concentration_penalty",
)

UNIX_EPOCH = datetime(1970, 1, 1)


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
class QuerySignature:
    timestamp_seconds: int
    log_amount_paid: float
    received_to_paid_ratio: float
    source_prior_total_tx_count: float
    target_prior_total_tx_count: float
    pair_prior_tx_count: float
    payment_format: str
    payment_currency: str
    receiving_currency: str
    is_cross_bank: int


@dataclass
class BaseQueryRow:
    manifest: ManifestRow
    source_account_key: str
    target_account_key: str
    pair_key: str
    analog_bucket: str
    source_entity_type: str
    target_entity_type: str
    source_dynamic_values: list[float]
    target_dynamic_values: list[float]
    pair_numeric_values: list[float]
    tx_numeric_values: list[float]
    tx_categorical_values: list[str]
    signature: QuerySignature


@dataclass
class RetrievalCandidate:
    episode_id: str
    tx_id: str
    timestamp_seconds: int
    row_number: int
    source_account_key: str
    target_account_key: str
    pair_key: str
    log_amount_paid: float
    received_to_paid_ratio: float
    source_prior_total_tx_count: float
    target_prior_total_tx_count: float
    pair_prior_tx_count: float
    payment_format: str
    payment_currency: str
    receiving_currency: str
    is_cross_bank: int


@dataclass
class RawQuerySample:
    tx_id: str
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
    retrieval_summary_values: list[float]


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
    retrieval_features: object
    retrieval_gate_support: object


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
            "ratt_scorer_v1 requires PyTorch. Use the project venv or install torch before running this script."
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


    class RATTSummaryMLP(nn.Module):
        def __init__(
            self,
            raw_node_dim: int,
            pair_feature_dim: int,
            tx_feature_dim: int,
            retrieval_feature_dim: int,
            hidden_dim: int,
            scorer_hidden_dim: int,
            dropout: float,
            retrieval_gate_cap: float,
            retrieval_delta_scale: float,
        ) -> None:
            super().__init__()
            self.node_encoder = SmallEncoder(raw_node_dim, hidden_dim, dropout)
            self.pair_encoder = SmallEncoder(pair_feature_dim, hidden_dim, dropout)
            self.tx_encoder = SmallEncoder(tx_feature_dim, hidden_dim, dropout)
            # Keep the local path initialization order aligned with pair_conditioned_mlp_v1.
            self.local_linear = nn.Linear((2 * raw_node_dim) + (4 * hidden_dim), scorer_hidden_dim)
            self.local_output_linear = nn.Linear(scorer_hidden_dim, 1)
            self.retrieval_encoder = SmallEncoder(retrieval_feature_dim, hidden_dim, dropout)
            self.retrieval_delta_linear = nn.Linear(scorer_hidden_dim + hidden_dim + retrieval_feature_dim, scorer_hidden_dim)
            self.retrieval_delta_output_linear = nn.Linear(scorer_hidden_dim, 1)
            self.gate_linear = nn.Linear(scorer_hidden_dim + hidden_dim + retrieval_feature_dim, 1)
            self.dropout = dropout
            self.retrieval_gate_cap = retrieval_gate_cap
            self.retrieval_delta_scale = retrieval_delta_scale

        def forward(
            self,
            source_raw: object,
            target_raw: object,
            pair_features: object,
            tx_features: object,
            retrieval_features: object,
            retrieval_gate_support: object,
            retrieval_mix_scale: float = 1.0,
        ) -> tuple[object, object, object, object]:
            source_base = self.node_encoder(source_raw)
            target_base = self.node_encoder(target_raw)
            pair_repr = self.pair_encoder(pair_features)
            tx_repr = self.tx_encoder(tx_features)
            retrieval_repr = self.retrieval_encoder(retrieval_features)

            local_input = torch.cat(
                [source_raw, target_raw, source_base, target_base, pair_repr, tx_repr],
                dim=1,
            )
            local_hidden = self.local_linear(local_input)
            local_hidden = F.relu(local_hidden)
            local_hidden = F.dropout(local_hidden, p=self.dropout, training=self.training)
            local_logits = self.local_output_linear(local_hidden).squeeze(-1)

            gate_input = torch.cat([local_hidden, retrieval_repr, retrieval_features], dim=1)
            gate = torch.sigmoid(self.gate_linear(gate_input)) * self.retrieval_gate_cap
            gate = gate * retrieval_gate_support.unsqueeze(1)
            retrieval_delta_hidden = self.retrieval_delta_linear(gate_input)
            retrieval_delta_hidden = F.relu(retrieval_delta_hidden)
            retrieval_delta_hidden = F.dropout(retrieval_delta_hidden, p=self.dropout, training=self.training)
            retrieval_delta = self.retrieval_delta_output_linear(retrieval_delta_hidden).squeeze(-1)
            retrieval_delta = self.retrieval_delta_scale * torch.tanh(retrieval_delta)

            effective_gate = gate.squeeze(-1) * retrieval_mix_scale
            logits = local_logits + (effective_gate * retrieval_delta)
            return logits, effective_gate, local_logits, retrieval_delta
else:
    class RATTSummaryMLP:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the summary-first RATT scorer on top of a prepared retrieval index.")
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help="Prepared pair-conditioned benchmark directory containing the shared sample manifest.",
    )
    parser.add_argument(
        "--retrieval-index-dir",
        type=Path,
        default=DEFAULT_RETRIEVAL_INDEX_DIR,
        help="Retrieval index directory created by scripts/22_prepare_retrieval_index_v1.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where RATT scorer artifacts should be written.",
    )
    parser.add_argument(
        "--benchmark-scope",
        choices=BENCHMARK_SCOPE_CHOICES,
        default="sampled_debug",
        help="Benchmark scope label to record in artifacts.",
    )
    parser.add_argument("--hidden-dim", type=int, default=64, help="Working hidden width for the encoders.")
    parser.add_argument("--scorer-hidden-dim", type=int, default=64, help="Hidden width of the scorer MLP.")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout used throughout the model.")
    parser.add_argument(
        "--retrieval-gate-cap",
        type=float,
        default=0.35,
        help="Upper bound on the learned retrieval contribution gate.",
    )
    parser.add_argument(
        "--retrieval-delta-scale",
        type=float,
        default=2.0,
        help="Maximum scale of the bounded retrieval residual before gating.",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Maximum number of Adam epochs.")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Adam learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-5, help="Adam weight decay.")
    parser.add_argument(
        "--positive-class-weight",
        type=float,
        default=None,
        help="Optional manual positive class weight. Defaults to neg/pos on the loaded train split.",
    )
    parser.add_argument("--batch-size", type=int, default=8192, help="Training minibatch size.")
    parser.add_argument("--eval-batch-size", type=int, default=32768, help="Evaluation minibatch size.")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience on validation AP.")
    parser.add_argument(
        "--local-loss-weight",
        type=float,
        default=1.0,
        help="Auxiliary BCE weight applied to the local pair-conditioned head during training.",
    )
    parser.add_argument(
        "--local-warmup-epochs",
        type=int,
        default=2,
        help="Number of initial epochs that train only the local path before enabling retrieval.",
    )
    parser.add_argument(
        "--retrieval-ramp-epochs",
        type=int,
        default=2,
        help="Number of epochs used to ramp retrieval from 0 to full strength after local warmup.",
    )
    parser.add_argument("--device", type=str, default="auto", help="Device to use: auto, cpu, or cuda.")
    parser.add_argument("--random-seed", type=int, default=2026, help="Random seed for initialization and shuffling.")
    parser.add_argument(
        "--same-pair-k",
        type=int,
        default=DEFAULT_TIER_CAPS["same_pair"],
        help="Top-k cap for same-pair retrieval.",
    )
    parser.add_argument(
        "--same-source-k",
        type=int,
        default=DEFAULT_TIER_CAPS["same_source"],
        help="Top-k cap for same-source retrieval.",
    )
    parser.add_argument(
        "--analog-k",
        type=int,
        default=DEFAULT_TIER_CAPS["analog"],
        help="Top-k cap for analog retrieval.",
    )
    parser.add_argument(
        "--same-pair-history-cap",
        type=int,
        default=DEFAULT_HISTORY_CAPS["same_pair"],
        help="Maximum retained recent same-pair history per key during merge-scan retrieval.",
    )
    parser.add_argument(
        "--same-source-history-cap",
        type=int,
        default=DEFAULT_HISTORY_CAPS["same_source"],
        help="Maximum retained recent same-source history per key during merge-scan retrieval.",
    )
    parser.add_argument(
        "--analog-history-cap",
        type=int,
        default=DEFAULT_HISTORY_CAPS["analog"],
        help="Maximum retained recent analog-bucket history per key during merge-scan retrieval.",
    )
    parser.add_argument(
        "--no-transaction-categories",
        action="store_true",
        help="Drop transaction-category features from the local path and the similarity bonus function.",
    )
    parser.add_argument("--save-predictions", action="store_true", help="Write per-split prediction CSVs for validation and test.")
    parser.add_argument("--report-train-metrics", action="store_true", help="Include train metrics in written artifacts.")
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file is missing: {path}")


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_timestamp_seconds(raw_timestamp: str) -> int:
    parsed = datetime.fromisoformat(raw_timestamp)
    return int((parsed - UNIX_EPOCH).total_seconds())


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


def selection_metric_name(split_samples: dict[str, list[RawQuerySample]]) -> str:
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


def load_manifest(benchmark_dir: Path) -> tuple[dict[str, list[ManifestRow]], dict[str, ManifestRow]]:
    manifest_path = benchmark_dir / "shared_sample_manifest.csv"
    require_file(manifest_path)

    rows_by_split: dict[str, list[ManifestRow]] = {split_name: [] for split_name in SPLIT_ORDER}
    manifest_by_tx_id: dict[str, ManifestRow] = {}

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

    for split_name in rows_by_split:
        rows_by_split[split_name].sort(key=lambda item: item.sample_rank)
    return rows_by_split, manifest_by_tx_id


def drop_tx_categories_if_requested(args: argparse.Namespace) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if args.no_transaction_categories:
        return TRANSACTION_NUMERIC_FEATURES, ()
    return TRANSACTION_NUMERIC_FEATURES, TRANSACTION_CATEGORICAL_FEATURES


def load_local_dynamic_rows(
    benchmark_dir: Path,
    manifest_by_tx_id: dict[str, ManifestRow],
) -> dict[tuple[str, int], list[float]]:
    dynamic_path = benchmark_dir / "account_dynamic_features_by_day.csv"
    require_file(dynamic_path)

    needed_nodes_by_day: dict[str, set[int]] = defaultdict(set)
    for manifest in manifest_by_tx_id.values():
        needed_nodes_by_day[manifest.snapshot_day].add(manifest.source_node_id)
        needed_nodes_by_day[manifest.snapshot_day].add(manifest.target_node_id)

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
            result[(snapshot_day, node_id)] = [float(row[name]) for name in LOCAL_DYNAMIC_FEATURE_FIELDS]

    expected_keys = {
        (manifest.snapshot_day, manifest.source_node_id)
        for manifest in manifest_by_tx_id.values()
    } | {
        (manifest.snapshot_day, manifest.target_node_id)
        for manifest in manifest_by_tx_id.values()
    }
    missing = expected_keys - set(result)
    if missing:
        raise ValueError(
            f"Missing full dynamic account-state rows for {len(missing)} needed (snapshot_day, node_id) combinations."
        )
    return result


def build_base_query_rows(
    retrieval_index_dir: Path,
    manifest_by_tx_id: dict[str, ManifestRow],
    local_dynamic_rows: dict[tuple[str, int], list[float]],
    tx_numeric_fields: tuple[str, ...],
    tx_categorical_fields: tuple[str, ...],
) -> tuple[dict[str, BaseQueryRow], set[str], set[str], set[str]]:
    episodes_path = retrieval_index_dir / "episodes.csv"
    require_file(episodes_path)

    base_queries: dict[str, BaseQueryRow] = {}
    relevant_pair_keys: set[str] = set()
    relevant_source_keys: set[str] = set()
    relevant_analog_buckets: set[str] = set()

    with episodes_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            tx_id = row["tx_id"]
            manifest = manifest_by_tx_id.get(tx_id)
            if manifest is None:
                continue

            if (
                row["split_name"] != manifest.split_name
                or row["date"] != manifest.date
                or row["snapshot_day"] != manifest.snapshot_day
                or int(row["row_number"]) != manifest.row_number
                or row["timestamp"] != manifest.timestamp
            ):
                raise ValueError(f"Episode row does not match shared sample manifest for tx_id={tx_id}.")

            source_dynamic_values = local_dynamic_rows[(manifest.snapshot_day, manifest.source_node_id)]
            target_dynamic_values = local_dynamic_rows[(manifest.snapshot_day, manifest.target_node_id)]
            pair_numeric_values = [float(row[name]) for name in PAIR_FEATURE_FIELDS]
            tx_numeric_values = [float(row[name]) for name in tx_numeric_fields]
            tx_categorical_values = [row[name] for name in tx_categorical_fields]

            signature = QuerySignature(
                timestamp_seconds=parse_timestamp_seconds(row["timestamp"]),
                log_amount_paid=float(row["log_amount_paid"]),
                received_to_paid_ratio=float(row["received_to_paid_ratio"]),
                source_prior_total_tx_count=float(row["source__prior_total_tx_count"]),
                target_prior_total_tx_count=float(row["target__prior_total_tx_count"]),
                pair_prior_tx_count=float(row["pair__prior_tx_count"]),
                payment_format=row["payment_format"],
                payment_currency=row["payment_currency"],
                receiving_currency=row["receiving_currency"],
                is_cross_bank=int(row["is_cross_bank"]),
            )

            base_query = BaseQueryRow(
                manifest=manifest,
                source_account_key=row["source_account_key"],
                target_account_key=row["target_account_key"],
                pair_key=row["pair_key"],
                analog_bucket=row["analog_bucket"],
                source_entity_type=row["source_entity_type"],
                target_entity_type=row["target_entity_type"],
                source_dynamic_values=source_dynamic_values,
                target_dynamic_values=target_dynamic_values,
                pair_numeric_values=pair_numeric_values,
                tx_numeric_values=tx_numeric_values,
                tx_categorical_values=tx_categorical_values,
                signature=signature,
            )
            base_queries[tx_id] = base_query
            relevant_pair_keys.add(base_query.pair_key)
            relevant_source_keys.add(base_query.source_account_key)
            relevant_analog_buckets.add(base_query.analog_bucket)

    missing = set(manifest_by_tx_id) - set(base_queries)
    if missing:
        raise ValueError(f"Missing base query rows in episodes.csv for {len(missing)} sampled tx_ids.")

    return base_queries, relevant_pair_keys, relevant_source_keys, relevant_analog_buckets


def similarity_score(query: QuerySignature, candidate: RetrievalCandidate, use_tx_categories: bool) -> float:
    score = 0.0
    score -= abs(candidate.log_amount_paid - query.log_amount_paid)
    score -= 0.5 * abs(candidate.received_to_paid_ratio - query.received_to_paid_ratio)
    score -= 0.1 * abs(math.log1p(candidate.source_prior_total_tx_count) - math.log1p(query.source_prior_total_tx_count))
    score -= 0.1 * abs(math.log1p(candidate.target_prior_total_tx_count) - math.log1p(query.target_prior_total_tx_count))
    score -= 0.1 * abs(math.log1p(candidate.pair_prior_tx_count) - math.log1p(query.pair_prior_tx_count))

    if use_tx_categories:
        if candidate.payment_format == query.payment_format:
            score += 0.20
        if candidate.payment_currency == query.payment_currency:
            score += 0.10
        if candidate.receiving_currency == query.receiving_currency:
            score += 0.10

    if candidate.is_cross_bank == query.is_cross_bank:
        score += 0.05
    return score


def recency_score(age_seconds: float) -> float:
    return 1.0 / (1.0 + math.log1p(max(age_seconds, 0.0)))


def candidate_is_eligible_for_tier(
    tier_name: str,
    query_row: BaseQueryRow,
    candidate: RetrievalCandidate,
) -> bool:
    if tier_name == "same_pair":
        return candidate.pair_key == query_row.pair_key
    if tier_name == "same_source":
        return (
            candidate.source_account_key == query_row.source_account_key
            and candidate.target_account_key != query_row.target_account_key
            and candidate.pair_key != query_row.pair_key
        )
    if tier_name == "analog":
        return (
            candidate.pair_key != query_row.pair_key
            and candidate.source_account_key != query_row.source_account_key
            and candidate.target_account_key != query_row.target_account_key
        )
    raise ValueError(f"Unexpected retrieval tier: {tier_name}")


def select_top_candidates(
    tier_name: str,
    query_row: BaseQueryRow,
    query: QuerySignature,
    candidates: deque[RetrievalCandidate] | None,
    k: int,
    excluded_episode_ids: set[str],
    use_tx_categories: bool,
) -> tuple[list[tuple[RetrievalCandidate, float]], int]:
    if k <= 0 or not candidates:
        return [], 0

    scored: list[tuple[RetrievalCandidate, float]] = []
    available_count = 0
    for candidate in candidates:
        if candidate.episode_id in excluded_episode_ids:
            continue
        if not candidate_is_eligible_for_tier(tier_name, query_row, candidate):
            continue
        available_count += 1
        scored.append((candidate, similarity_score(query, candidate, use_tx_categories)))

    scored.sort(key=lambda item: (-item[1], -item[0].timestamp_seconds, -item[0].row_number, item[0].tx_id))
    return scored[:k], available_count


def tier_summary(
    query: QuerySignature,
    selected: list[tuple[RetrievalCandidate, float]],
    available_count: int,
    tier_cap: int,
) -> dict[str, float]:
    if tier_cap <= 0:
        return {
            "available_count": 0.0,
            "selected_count": 0.0,
            "hit_flag": 0.0,
            "mean_similarity": 0.0,
            "max_similarity": 0.0,
            "mean_age_seconds": 0.0,
            "min_age_seconds": 0.0,
            "mean_abs_log_amount_paid_diff": 0.0,
            "mean_pair_prior_tx_count": 0.0,
            "unique_target_count": 0.0,
            "top_target_share": 0.0,
            "fill_rate": 0.0,
            "mean_recency_score": 0.0,
            "support_quality": 0.0,
            "diversity_ratio": 0.0,
        }
    if not selected:
        return {
            "available_count": float(available_count),
            "selected_count": 0.0,
            "hit_flag": 0.0,
            "mean_similarity": 0.0,
            "max_similarity": 0.0,
            "mean_age_seconds": 0.0,
            "min_age_seconds": 0.0,
            "mean_abs_log_amount_paid_diff": 0.0,
            "mean_pair_prior_tx_count": 0.0,
            "unique_target_count": 0.0,
            "top_target_share": 0.0,
            "fill_rate": 0.0,
            "mean_recency_score": 0.0,
            "support_quality": 0.0,
            "diversity_ratio": 0.0,
        }

    similarities = [score for _candidate, score in selected]
    age_seconds = [float(query.timestamp_seconds - candidate.timestamp_seconds) for candidate, _score in selected]
    recency_scores = [recency_score(age_value) for age_value in age_seconds]
    log_amount_diffs = [abs(candidate.log_amount_paid - query.log_amount_paid) for candidate, _score in selected]
    pair_prior_counts = [candidate.pair_prior_tx_count for candidate, _score in selected]
    target_counts = Counter(candidate.target_account_key for candidate, _score in selected)
    selected_count = len(selected)
    top_target_share = max(target_counts.values()) / selected_count
    fill_rate = selected_count / max(1, tier_cap)
    mean_recency = sum(recency_scores) / selected_count
    diversity_ratio = len(target_counts) / selected_count
    support_quality = max(similarities) * mean_recency * fill_rate

    return {
        "available_count": float(available_count),
        "selected_count": float(selected_count),
        "hit_flag": 1.0,
        "mean_similarity": sum(similarities) / selected_count,
        "max_similarity": max(similarities),
        "mean_age_seconds": sum(age_seconds) / selected_count,
        "min_age_seconds": min(age_seconds),
        "mean_abs_log_amount_paid_diff": sum(log_amount_diffs) / selected_count,
        "mean_pair_prior_tx_count": sum(pair_prior_counts) / selected_count,
        "unique_target_count": float(len(target_counts)),
        "top_target_share": float(top_target_share),
        "fill_rate": float(fill_rate),
        "mean_recency_score": float(mean_recency),
        "support_quality": float(support_quality),
        "diversity_ratio": float(diversity_ratio),
    }


def build_retrieval_summary_values(summary_by_tier: dict[str, dict[str, float]]) -> list[float]:
    values: list[float] = []
    total_selected_count = 0.0
    nonempty_tier_count = 0.0

    for tier_name in TIER_ORDER:
        summary = summary_by_tier[tier_name]
        values.extend(
            [
                summary["available_count"],
                summary["selected_count"],
                summary["hit_flag"],
                summary["mean_similarity"],
                summary["max_similarity"],
                summary["mean_age_seconds"],
                summary["min_age_seconds"],
                summary["mean_abs_log_amount_paid_diff"],
                summary["mean_pair_prior_tx_count"],
                summary["unique_target_count"],
                summary["top_target_share"],
                summary["fill_rate"],
                summary["mean_recency_score"],
                summary["support_quality"],
                summary["diversity_ratio"],
            ]
        )
        total_selected_count += summary["selected_count"]
        nonempty_tier_count += summary["hit_flag"]

    same_pair_share = 0.0 if total_selected_count <= 0.0 else summary_by_tier["same_pair"]["selected_count"] / total_selected_count
    same_source_share = 0.0 if total_selected_count <= 0.0 else summary_by_tier["same_source"]["selected_count"] / total_selected_count
    analog_share = 0.0 if total_selected_count <= 0.0 else summary_by_tier["analog"]["selected_count"] / total_selected_count
    pair_advantage_over_source = summary_by_tier["same_pair"]["max_similarity"] - summary_by_tier["same_source"]["max_similarity"]
    pair_advantage_over_analog = summary_by_tier["same_pair"]["max_similarity"] - summary_by_tier["analog"]["max_similarity"]
    cross_tier_concentration_penalty = max(
        summary_by_tier["same_source"]["top_target_share"],
        summary_by_tier["analog"]["top_target_share"],
    )

    values.extend(
        [
            total_selected_count,
            nonempty_tier_count,
            1.0 if total_selected_count > 0.0 else 0.0,
            1.0 if 0.0 < total_selected_count < LOW_RETRIEVAL_THRESHOLD else 0.0,
            same_pair_share,
            same_source_share,
            analog_share,
            pair_advantage_over_source,
            pair_advantage_over_analog,
            cross_tier_concentration_penalty,
        ]
    )
    return values


def retrieval_feature_value_map(values: list[float]) -> dict[str, float]:
    return {
        feature_name: float(values[index])
        for index, feature_name in enumerate(RETRIEVAL_SUMMARY_FIELDS)
    }


def retrieval_gate_support_value(retrieval_values: list[float]) -> float:
    feature_map = retrieval_feature_value_map(retrieval_values)
    if feature_map["retrieval_any_flag"] <= 0.0:
        return 0.0

    same_pair_component = (0.55 * feature_map["same_pair__hit_flag"]) + (0.45 * feature_map["same_pair__fill_rate"])
    same_source_component = (0.30 * feature_map["same_source__hit_flag"]) + (0.70 * feature_map["same_source__fill_rate"])
    analog_component = (0.20 * feature_map["analog__hit_flag"]) + (0.80 * feature_map["analog__fill_rate"])
    support = max(
        same_pair_component,
        0.70 * same_source_component,
        0.45 * analog_component,
    )
    if feature_map["retrieval_low_support_flag"] > 0.5:
        support *= 0.60
    return float(min(max(support, 0.0), 1.0))


def retrieval_mix_scale_for_epoch(epoch: int, local_warmup_epochs: int, retrieval_ramp_epochs: int) -> float:
    if epoch <= local_warmup_epochs:
        return 0.0
    if retrieval_ramp_epochs <= 0:
        return 1.0
    return float(min(1.0, max(0.0, (epoch - local_warmup_epochs) / retrieval_ramp_epochs)))


def build_query_samples_and_diagnostics(
    retrieval_index_dir: Path,
    base_queries: dict[str, BaseQueryRow],
    relevant_pair_keys: set[str],
    relevant_source_keys: set[str],
    relevant_analog_buckets: set[str],
    tier_caps: dict[str, int],
    history_caps: dict[str, int],
    use_tx_categories: bool,
) -> tuple[dict[str, list[RawQuerySample]], dict[str, object]]:
    episodes_path = retrieval_index_dir / "episodes.csv"
    require_file(episodes_path)

    history_by_pair: dict[str, deque[RetrievalCandidate]] = {}
    history_by_source: dict[str, deque[RetrievalCandidate]] = {}
    history_by_analog: dict[str, deque[RetrievalCandidate]] = {}

    split_samples: dict[str, list[RawQuerySample]] = {split_name: [] for split_name in SPLIT_ORDER}

    diagnostics_by_split: dict[str, dict[str, float]] = {
        split_name: defaultdict(float) for split_name in SPLIT_ORDER
    }
    diagnostics_by_day: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    def get_history(container: dict[str, deque[RetrievalCandidate]], key: str, maxlen: int) -> deque[RetrievalCandidate]:
        existing = container.get(key)
        if existing is not None:
            return existing
        created: deque[RetrievalCandidate] = deque(maxlen=maxlen)
        container[key] = created
        return created

    with episodes_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            tx_id = row["tx_id"]
            query_row = base_queries.get(tx_id)

            source_key = row["source_account_key"]
            pair_key_value = row["pair_key"]
            analog_bucket = row["analog_bucket"]

            if query_row is not None:
                excluded_episode_ids: set[str] = set()
                summary_by_tier: dict[str, dict[str, float]] = {}

                same_pair_selected, same_pair_available = select_top_candidates(
                    "same_pair",
                    query_row,
                    query_row.signature,
                    history_by_pair.get(pair_key_value),
                    tier_caps["same_pair"],
                    excluded_episode_ids,
                    use_tx_categories,
                )
                excluded_episode_ids.update(candidate.episode_id for candidate, _score in same_pair_selected)
                summary_by_tier["same_pair"] = tier_summary(
                    query_row.signature,
                    same_pair_selected,
                    same_pair_available,
                    tier_caps["same_pair"],
                )

                same_source_selected, same_source_available = select_top_candidates(
                    "same_source",
                    query_row,
                    query_row.signature,
                    history_by_source.get(source_key),
                    tier_caps["same_source"],
                    excluded_episode_ids,
                    use_tx_categories,
                )
                excluded_episode_ids.update(candidate.episode_id for candidate, _score in same_source_selected)
                summary_by_tier["same_source"] = tier_summary(
                    query_row.signature,
                    same_source_selected,
                    same_source_available,
                    tier_caps["same_source"],
                )

                analog_selected, analog_available = select_top_candidates(
                    "analog",
                    query_row,
                    query_row.signature,
                    history_by_analog.get(analog_bucket),
                    tier_caps["analog"],
                    excluded_episode_ids,
                    use_tx_categories,
                )
                excluded_episode_ids.update(candidate.episode_id for candidate, _score in analog_selected)
                summary_by_tier["analog"] = tier_summary(
                    query_row.signature,
                    analog_selected,
                    analog_available,
                    tier_caps["analog"],
                )

                retrieval_summary_values = build_retrieval_summary_values(summary_by_tier)
                retrieval_summary_map = retrieval_feature_value_map(retrieval_summary_values)
                raw_query_sample = RawQuerySample(
                    tx_id=query_row.manifest.tx_id,
                    timestamp=query_row.manifest.timestamp,
                    date=query_row.manifest.date,
                    split_name=query_row.manifest.split_name,
                    label=query_row.manifest.is_laundering,
                    source_dynamic_values=query_row.source_dynamic_values,
                    source_entity_type=query_row.source_entity_type,
                    target_dynamic_values=query_row.target_dynamic_values,
                    target_entity_type=query_row.target_entity_type,
                    pair_numeric_values=query_row.pair_numeric_values,
                    tx_numeric_values=query_row.tx_numeric_values,
                    tx_categorical_values=query_row.tx_categorical_values,
                    retrieval_summary_values=retrieval_summary_values,
                )
                split_samples[query_row.manifest.split_name].append(raw_query_sample)

                split_diag = diagnostics_by_split[query_row.manifest.split_name]
                day_diag = diagnostics_by_day[query_row.manifest.date]
                split_diag["row_count"] += 1.0
                day_diag["row_count"] += 1.0
                for tier_name in TIER_ORDER:
                    summary = summary_by_tier[tier_name]
                    for metric_name in ("available_count", "selected_count", "hit_flag", "top_target_share"):
                        split_diag[f"{tier_name}__{metric_name}_sum"] += summary[metric_name]
                        day_diag[f"{tier_name}__{metric_name}_sum"] += summary[metric_name]
                split_diag["retrieval_any_sum"] += retrieval_summary_map["retrieval_any_flag"]
                split_diag["retrieval_low_support_sum"] += retrieval_summary_map["retrieval_low_support_flag"]
                day_diag["retrieval_any_sum"] += retrieval_summary_map["retrieval_any_flag"]
                day_diag["retrieval_low_support_sum"] += retrieval_summary_map["retrieval_low_support_flag"]

            candidate = RetrievalCandidate(
                episode_id=row["episode_id"],
                tx_id=tx_id,
                timestamp_seconds=parse_timestamp_seconds(row["timestamp"]),
                row_number=int(row["row_number"]),
                source_account_key=row["source_account_key"],
                target_account_key=row["target_account_key"],
                pair_key=row["pair_key"],
                log_amount_paid=float(row["log_amount_paid"]),
                received_to_paid_ratio=float(row["received_to_paid_ratio"]),
                source_prior_total_tx_count=float(row["source__prior_total_tx_count"]),
                target_prior_total_tx_count=float(row["target__prior_total_tx_count"]),
                pair_prior_tx_count=float(row["pair__prior_tx_count"]),
                payment_format=row["payment_format"],
                payment_currency=row["payment_currency"],
                receiving_currency=row["receiving_currency"],
                is_cross_bank=int(row["is_cross_bank"]),
            )

            if pair_key_value in relevant_pair_keys:
                get_history(history_by_pair, pair_key_value, history_caps["same_pair"]).append(candidate)
            if source_key in relevant_source_keys:
                get_history(history_by_source, source_key, history_caps["same_source"]).append(candidate)
            if analog_bucket in relevant_analog_buckets:
                get_history(history_by_analog, analog_bucket, history_caps["analog"]).append(candidate)

    diagnostics = {
        "by_split": {},
        "by_day": {},
        "tier_caps": tier_caps,
        "history_caps": history_caps,
        "low_retrieval_threshold": LOW_RETRIEVAL_THRESHOLD,
    }
    for split_name, summary in diagnostics_by_split.items():
        row_count = summary.get("row_count", 0.0)
        if row_count <= 0.0:
            diagnostics["by_split"][split_name] = {"row_count": 0}
            continue
        diagnostics["by_split"][split_name] = {
            "row_count": int(row_count),
            "retrieval_any_rate": summary["retrieval_any_sum"] / row_count,
            "retrieval_low_support_rate": summary["retrieval_low_support_sum"] / row_count,
            **{
                f"{tier_name}__avg_available_count": summary[f"{tier_name}__available_count_sum"] / row_count
                for tier_name in TIER_ORDER
            },
            **{
                f"{tier_name}__avg_selected_count": summary[f"{tier_name}__selected_count_sum"] / row_count
                for tier_name in TIER_ORDER
            },
            **{
                f"{tier_name}__hit_rate": summary[f"{tier_name}__hit_flag_sum"] / row_count
                for tier_name in TIER_ORDER
            },
            **{
                f"{tier_name}__avg_top_target_share": summary[f"{tier_name}__top_target_share_sum"] / row_count
                for tier_name in TIER_ORDER
            },
        }
    for day_value, summary in sorted(diagnostics_by_day.items()):
        row_count = summary.get("row_count", 0.0)
        if row_count <= 0.0:
            continue
        diagnostics["by_day"][day_value] = {
            "row_count": int(row_count),
            "retrieval_any_rate": summary["retrieval_any_sum"] / row_count,
            "retrieval_low_support_rate": summary["retrieval_low_support_sum"] / row_count,
            **{
                f"{tier_name}__avg_available_count": summary[f"{tier_name}__available_count_sum"] / row_count
                for tier_name in TIER_ORDER
            },
            **{
                f"{tier_name}__avg_selected_count": summary[f"{tier_name}__selected_count_sum"] / row_count
                for tier_name in TIER_ORDER
            },
            **{
                f"{tier_name}__hit_rate": summary[f"{tier_name}__hit_flag_sum"] / row_count
                for tier_name in TIER_ORDER
            },
            **{
                f"{tier_name}__avg_top_target_share": summary[f"{tier_name}__top_target_share_sum"] / row_count
                for tier_name in TIER_ORDER
            },
        }

    return split_samples, diagnostics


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
    split_samples: dict[str, list[RawQuerySample]],
    tx_categorical_fields: tuple[str, ...],
) -> tuple[
    dict[str, PreparedSplit],
    list[float],
    list[float],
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
    train_retrieval_rows: list[list[float]] = []
    train_entity_values: list[str] = []
    train_tx_categorical_values: list[list[str]] = [[] for _ in tx_categorical_fields]

    for sample in train_samples:
        train_node_rows.append(sample.source_dynamic_values)
        train_node_rows.append(sample.target_dynamic_values)
        train_pair_rows.append(sample.pair_numeric_values)
        train_tx_rows.append(sample.tx_numeric_values)
        train_retrieval_rows.append(sample.retrieval_summary_values)
        train_entity_values.extend([sample.source_entity_type, sample.target_entity_type])
        for index, value in enumerate(sample.tx_categorical_values):
            train_tx_categorical_values[index].append(value)

    node_means, node_stds = numeric_means_and_stds(train_node_rows)
    pair_means, pair_stds = numeric_means_and_stds(train_pair_rows)
    tx_means, tx_stds = numeric_means_and_stds(train_tx_rows)
    retrieval_means, retrieval_stds = numeric_means_and_stds(train_retrieval_rows)

    entity_mapping = category_mapping(train_entity_values)
    tx_category_mappings = [category_mapping(values) for values in train_tx_categorical_values]
    entity_feature_size = entity_mapping["__UNK__"] + 1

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
        retrieval_rows: list[list[float]] = []
        retrieval_gate_support_rows: list[float] = []

        for sample in samples:
            source_row = standardize(sample.source_dynamic_values, node_means, node_stds)
            target_row = standardize(sample.target_dynamic_values, node_means, node_stds)
            source_code = entity_mapping.get(sample.source_entity_type, entity_mapping["__UNK__"])
            target_code = entity_mapping.get(sample.target_entity_type, entity_mapping["__UNK__"])
            source_row.extend(one_hot(source_code, entity_feature_size))
            target_row.extend(one_hot(target_code, entity_feature_size))

            pair_row = standardize(sample.pair_numeric_values, pair_means, pair_stds)
            tx_row = standardize(sample.tx_numeric_values, tx_means, tx_stds)
            for feature_index, mapping in enumerate(tx_category_mappings):
                code = mapping.get(sample.tx_categorical_values[feature_index], mapping["__UNK__"])
                tx_row.extend(one_hot(code, mapping["__UNK__"] + 1))

            retrieval_row = standardize(sample.retrieval_summary_values, retrieval_means, retrieval_stds)
            retrieval_gate_support_rows.append(retrieval_gate_support_value(sample.retrieval_summary_values))

            tx_ids.append(sample.tx_id)
            timestamps.append(sample.timestamp)
            dates.append(sample.date)
            labels.append(float(sample.label))
            source_raw_rows.append(source_row)
            target_raw_rows.append(target_row)
            pair_rows.append(pair_row)
            tx_rows.append(tx_row)
            retrieval_rows.append(retrieval_row)

        prepared[split_name] = PreparedSplit(
            tx_ids=tx_ids,
            timestamps=timestamps,
            dates=dates,
            labels=torch.tensor(labels, dtype=torch.float32),
            source_raw=torch.tensor(source_raw_rows, dtype=torch.float32),
            target_raw=torch.tensor(target_raw_rows, dtype=torch.float32),
            pair_features=torch.tensor(pair_rows, dtype=torch.float32),
            tx_features=torch.tensor(tx_rows, dtype=torch.float32),
            retrieval_features=torch.tensor(retrieval_rows, dtype=torch.float32),
            retrieval_gate_support=torch.tensor(retrieval_gate_support_rows, dtype=torch.float32),
        )

    return (
        prepared,
        node_means,
        node_stds,
        pair_means,
        pair_stds,
        tx_means,
        tx_stds,
        retrieval_means,
        retrieval_stds,
        entity_mapping,
        tx_category_mappings,
    )


def train_epoch(
    model: RATTSummaryMLP,
    split: PreparedSplit,
    optimizer: object,
    batch_size: int,
    device: object,
    positive_class_weight: float,
    local_loss_weight: float,
    retrieval_mix_scale: float,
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
        retrieval_features = split.retrieval_features[batch_index_tensor].to(device)
        retrieval_gate_support = split.retrieval_gate_support[batch_index_tensor].to(device)
        labels = split.labels[batch_index_tensor].to(device)

        optimizer.zero_grad()
        logits, _gates, local_logits, _retrieval_delta = model(
            source_raw,
            target_raw,
            pair_features,
            tx_features,
            retrieval_features,
            retrieval_gate_support,
            retrieval_mix_scale=retrieval_mix_scale,
        )
        final_loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
        local_loss = F.binary_cross_entropy_with_logits(local_logits, labels, pos_weight=pos_weight)
        if retrieval_mix_scale <= 0.0 or float(retrieval_gate_support.max().item()) <= 0.0:
            loss = final_loss
        else:
            loss = final_loss + (local_loss_weight * local_loss)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * len(batch_indices)
        total_examples += len(batch_indices)

    if total_examples == 0:
        return None
    return total_loss / total_examples


def predict_split_detailed(
    model: RATTSummaryMLP,
    split: PreparedSplit,
    batch_size: int,
    device: object,
    retrieval_mix_scale: float = 1.0,
) -> tuple[list[MetricPrediction], list[float], list[MetricPrediction]]:
    require_torch()
    predictions: list[MetricPrediction] = []
    local_predictions: list[MetricPrediction] = []
    gates: list[float] = []
    model.eval()

    with torch.no_grad():
        for start in range(0, len(split.tx_ids), batch_size):
            end = min(start + batch_size, len(split.tx_ids))
            source_raw = split.source_raw[start:end].to(device)
            target_raw = split.target_raw[start:end].to(device)
            pair_features = split.pair_features[start:end].to(device)
            tx_features = split.tx_features[start:end].to(device)
            retrieval_features = split.retrieval_features[start:end].to(device)
            retrieval_gate_support = split.retrieval_gate_support[start:end].to(device)
            logits, batch_gates, local_logits, _retrieval_delta = model(
                source_raw,
                target_raw,
                pair_features,
                tx_features,
                retrieval_features,
                retrieval_gate_support,
                retrieval_mix_scale=retrieval_mix_scale,
            )
            probabilities = torch.sigmoid(logits).cpu().tolist()
            scores = logits.cpu().tolist()
            local_probabilities = torch.sigmoid(local_logits).cpu().tolist()
            local_scores = local_logits.cpu().tolist()
            gate_values = batch_gates.cpu().tolist()

            for offset, score, probability, local_score, local_probability, gate_value in zip(
                range(start, end),
                scores,
                probabilities,
                local_scores,
                local_probabilities,
                gate_values,
            ):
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
                local_predictions.append(
                    MetricPrediction(
                        tx_id=split.tx_ids[offset],
                        timestamp=split.timestamps[offset],
                        date=split.dates[offset],
                        label=int(split.labels[offset].item()),
                        score=float(local_score),
                        probability=float(local_probability),
                    )
                )
                gates.append(float(gate_value))

    return predictions, gates, local_predictions


def predict_split(
    model: RATTSummaryMLP,
    split: PreparedSplit,
    batch_size: int,
    device: object,
    retrieval_mix_scale: float = 1.0,
) -> tuple[list[MetricPrediction], list[float]]:
    predictions, gates, _local_predictions = predict_split_detailed(
        model=model,
        split=split,
        batch_size=batch_size,
        device=device,
        retrieval_mix_scale=retrieval_mix_scale,
    )
    return predictions, gates


def main() -> None:
    require_torch()
    args = parse_args()
    benchmark_dir: Path = args.benchmark_dir
    retrieval_index_dir: Path = args.retrieval_index_dir
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    require_file(benchmark_dir / "shared_sample_manifest.csv")
    require_file(retrieval_index_dir / "episodes.csv")
    require_file(retrieval_index_dir / "metadata.json")
    require_file(retrieval_index_dir / "validation_report.json")

    retrieval_metadata = load_json(retrieval_index_dir / "metadata.json")
    retrieval_validation = load_json(retrieval_index_dir / "validation_report.json")
    if not bool(retrieval_validation.get("passed")):
        raise ValueError("The retrieval index validation report is not passing; scorer training cannot continue.")

    tx_numeric_fields, tx_categorical_fields = drop_tx_categories_if_requested(args)
    rows_by_split, manifest_by_tx_id = load_manifest(benchmark_dir)
    local_dynamic_rows = load_local_dynamic_rows(benchmark_dir, manifest_by_tx_id)

    print("Pass 1/2: collecting sampled query rows and relevant retrieval keys...")
    base_queries, relevant_pair_keys, relevant_source_keys, relevant_analog_buckets = build_base_query_rows(
        retrieval_index_dir,
        manifest_by_tx_id,
        local_dynamic_rows,
        tx_numeric_fields,
        tx_categorical_fields,
    )

    tier_caps = {
        "same_pair": args.same_pair_k,
        "same_source": args.same_source_k,
        "analog": args.analog_k,
    }
    history_caps = {
        "same_pair": args.same_pair_history_cap,
        "same_source": args.same_source_history_cap,
        "analog": args.analog_history_cap,
    }
    use_tx_categories_in_similarity = not args.no_transaction_categories

    print("Pass 2/2: building deterministic retrieval summaries for sampled rows...")
    split_samples, retrieval_diagnostics = build_query_samples_and_diagnostics(
        retrieval_index_dir=retrieval_index_dir,
        base_queries=base_queries,
        relevant_pair_keys=relevant_pair_keys,
        relevant_source_keys=relevant_source_keys,
        relevant_analog_buckets=relevant_analog_buckets,
        tier_caps=tier_caps,
        history_caps=history_caps,
        use_tx_categories=use_tx_categories_in_similarity,
    )

    # Preserve manifest ordering inside each split.
    rank_by_tx_id = {manifest.tx_id: manifest.sample_rank for manifest in manifest_by_tx_id.values()}
    for split_name in split_samples:
        split_samples[split_name].sort(key=lambda item: rank_by_tx_id[item.tx_id])

    print("Preparing tensors...")
    (
        prepared_splits,
        node_means,
        node_stds,
        pair_means,
        pair_stds,
        tx_means,
        tx_stds,
        retrieval_means,
        retrieval_stds,
        entity_mapping,
        tx_category_mappings,
    ) = build_prepared_splits(split_samples, tx_categorical_fields)

    train_labels = [sample.label for sample in split_samples["train"]]
    positive_count = sum(train_labels)
    negative_count = len(train_labels) - positive_count
    if positive_count == 0 or negative_count == 0:
        raise ValueError("Train split contains only one class; scorer training cannot continue.")

    positive_class_weight = (
        args.positive_class_weight
        if args.positive_class_weight is not None
        else (negative_count / positive_count)
    )

    device = torch_device_from_arg(args.device)
    set_random_seed(args.random_seed)

    train_split = prepared_splits["train"]
    model = RATTSummaryMLP(
        raw_node_dim=train_split.source_raw.shape[1],
        pair_feature_dim=train_split.pair_features.shape[1],
        tx_feature_dim=train_split.tx_features.shape[1],
        retrieval_feature_dim=train_split.retrieval_features.shape[1],
        hidden_dim=args.hidden_dim,
        scorer_hidden_dim=args.scorer_hidden_dim,
        dropout=args.dropout,
        retrieval_gate_cap=args.retrieval_gate_cap,
        retrieval_delta_scale=args.retrieval_delta_scale,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    rng = random.Random(args.random_seed)
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_retrieval_mix_scale = 0.0
    best_selection_value = float("-inf")
    epochs_without_improvement = 0
    metric_name = selection_metric_name(split_samples)
    epoch_history: list[dict[str, object]] = []

    print("Training RATT scorer...")
    for epoch in range(1, args.epochs + 1):
        retrieval_mix_scale = retrieval_mix_scale_for_epoch(
            epoch=epoch,
            local_warmup_epochs=args.local_warmup_epochs,
            retrieval_ramp_epochs=args.retrieval_ramp_epochs,
        )
        train_loss = train_epoch(
            model=model,
            split=train_split,
            optimizer=optimizer,
            batch_size=args.batch_size,
            device=device,
            positive_class_weight=positive_class_weight,
            local_loss_weight=args.local_loss_weight,
            retrieval_mix_scale=retrieval_mix_scale,
            rng=rng,
        )

        train_predictions, _train_gates = predict_split(
            model,
            train_split,
            args.eval_batch_size,
            device,
            retrieval_mix_scale=retrieval_mix_scale,
        )
        validation_predictions, _validation_gates = predict_split(
            model,
            prepared_splits["validation"],
            args.eval_batch_size,
            device,
            retrieval_mix_scale=retrieval_mix_scale,
        )
        selection_value = select_metric_value(metric_name, validation_predictions, train_predictions)

        epoch_history.append(
            {
                "epoch": epoch,
                "train_logloss": train_loss,
                "validation_average_precision": average_precision_and_top_slices(validation_predictions)[0],
                "selection_metric": metric_name,
                "selection_value": selection_value,
                "retrieval_mix_scale": retrieval_mix_scale,
            }
        )

        print(
            f"Epoch {epoch}/{args.epochs}: train_loss={train_loss:.6f} "
            f"validation_ap={epoch_history[-1]['validation_average_precision']:.6f} "
            f"selection_value={selection_value:.6f}"
        )

        if selection_value > best_selection_value:
            best_selection_value = selection_value
            best_epoch = epoch
            best_retrieval_mix_scale = retrieval_mix_scale
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            if retrieval_mix_scale > 0.0:
                epochs_without_improvement += 1
            if retrieval_mix_scale > 0.0 and epochs_without_improvement >= args.patience:
                break

    model.load_state_dict(best_state)

    split_predictions: dict[str, list[MetricPrediction]] = {}
    local_only_predictions: dict[str, list[MetricPrediction]] = {}
    split_gate_stats: dict[str, dict[str, float | int | None]] = {}
    for split_name in SPLIT_ORDER:
        predictions, gates, local_predictions = predict_split_detailed(
            model,
            prepared_splits[split_name],
            args.eval_batch_size,
            device,
            retrieval_mix_scale=best_retrieval_mix_scale,
        )
        split_predictions[split_name] = predictions
        local_only_predictions[split_name] = local_predictions
        if gates:
            split_gate_stats[split_name] = {
                "row_count": len(gates),
                "mean_gate": sum(gates) / len(gates),
                "max_gate": max(gates),
                "min_gate": min(gates),
            }
        else:
            split_gate_stats[split_name] = {"row_count": 0, "mean_gate": None, "max_gate": None, "min_gate": None}

    metrics = compute_metrics(
        split_predictions=split_predictions,
        output_dir=output_dir,
        save_predictions=args.save_predictions,
        include_train=args.report_train_metrics,
    )
    metrics["local_only"] = compute_metrics(
        split_predictions=local_only_predictions,
        output_dir=output_dir,
        save_predictions=False,
        include_train=args.report_train_metrics,
    )
    retrieval_diagnostics["gate_statistics"] = split_gate_stats

    model_json = {
        "model_type": "ratt_summary_first_mlp_v1",
        "script": SCRIPT_NAME,
        "benchmark_dir": str(benchmark_dir),
        "retrieval_index_dir": str(retrieval_index_dir),
        "benchmark_scope": args.benchmark_scope,
        "retrieval_index_metadata": {
            "benchmark_scope": retrieval_metadata.get("benchmark_scope"),
            "row_counts": retrieval_metadata.get("row_counts"),
            "selected_descriptor_columns": retrieval_metadata.get("selected_descriptor_columns"),
        },
        "feature_contract": {
            "source_dynamic_features": list(LOCAL_DYNAMIC_FEATURE_FIELDS),
            "target_dynamic_features": list(LOCAL_DYNAMIC_FEATURE_FIELDS),
            "pair_features": list(PAIR_FEATURE_FIELDS),
            "transaction_numeric_features": list(tx_numeric_fields),
            "transaction_categorical_features": list(tx_categorical_fields),
            "retrieval_summary_features": list(RETRIEVAL_SUMMARY_FIELDS),
        },
        "category_mappings": {
            "entity_type": entity_mapping,
            "transaction_categories": {
                tx_categorical_fields[index]: mapping
                for index, mapping in enumerate(tx_category_mappings)
            },
        },
        "standardization": {
            "node_means": node_means,
            "node_stds": node_stds,
            "pair_means": pair_means,
            "pair_stds": pair_stds,
            "tx_means": tx_means,
            "tx_stds": tx_stds,
            "retrieval_means": retrieval_means,
            "retrieval_stds": retrieval_stds,
        },
        "params": {
            "hidden_dim": args.hidden_dim,
            "scorer_hidden_dim": args.scorer_hidden_dim,
            "dropout": args.dropout,
            "retrieval_gate_cap": args.retrieval_gate_cap,
            "retrieval_delta_scale": args.retrieval_delta_scale,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "positive_class_weight": positive_class_weight,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "patience": args.patience,
            "local_loss_weight": args.local_loss_weight,
            "local_warmup_epochs": args.local_warmup_epochs,
            "retrieval_ramp_epochs": args.retrieval_ramp_epochs,
            "random_seed": args.random_seed,
            "same_pair_k": args.same_pair_k,
            "same_source_k": args.same_source_k,
            "analog_k": args.analog_k,
            "same_pair_history_cap": args.same_pair_history_cap,
            "same_source_history_cap": args.same_source_history_cap,
            "analog_history_cap": args.analog_history_cap,
            "no_transaction_categories": args.no_transaction_categories,
        },
        "best_retrieval_mix_scale": best_retrieval_mix_scale,
    }

    run_summary = {
        "benchmark_scope": args.benchmark_scope,
        "benchmark_dir": str(benchmark_dir),
        "retrieval_index_dir": str(retrieval_index_dir),
        "train_row_count": len(split_samples["train"]),
        "train_positive_count": positive_count,
        "train_positive_rate": positive_rate_from_labels(train_labels),
        "split_row_counts": {split_name: len(samples) for split_name, samples in split_samples.items()},
        "split_positive_counts": {
            split_name: sum(sample.label for sample in samples)
            for split_name, samples in split_samples.items()
        },
        "best_epoch": best_epoch,
        "best_retrieval_mix_scale": best_retrieval_mix_scale,
        "selection_metric": metric_name,
        "epoch_history": epoch_history,
        "positive_class_weight": positive_class_weight,
        "tier_caps": tier_caps,
        "history_caps": history_caps,
    }

    (output_dir / "model.json").write_text(json.dumps(model_json, indent=2) + "\n", encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (output_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")
    (output_dir / "retrieval_diagnostics.json").write_text(
        json.dumps(retrieval_diagnostics, indent=2) + "\n",
        encoding="utf-8",
    )

    print("")
    print("RATT scorer training completed.")
    print(f"Output dir: {output_dir}")
    print(f"Best epoch: {best_epoch}")
    if "validation" in metrics and "test" in metrics:
        print(
            f"Validation AP: {metrics['validation']['average_precision']:.6f} | "
            f"Test AP: {metrics['test']['average_precision']:.6f}"
        )


if __name__ == "__main__":
    main()
