from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import shutil
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType


DEFAULT_BASE_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10")
DEFAULT_OFFICIAL_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated")
DEFAULT_X1_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x1_context_combiner_probe_iter2_core_ablations/core_no_cold_start")
DEFAULT_RETRIEVAL_INDEX_DIR = Path("data/8_graph_export/ratt_retrieval_index_v1_official_full")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/ratt_gbdt_exp_x3_history_encoder_probe_iter1")
RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
X1_SCRIPT_PATH = Path("scripts/30_probe_ratt_gbdt_context_combiner_x1.py")
SCRIPT_NAME = "scripts/33_probe_ratt_gbdt_history_encoder_x3.py"

VARIANT_ORDER = (
    "scores_history_set",
    "core_history_set",
    "core_history_attention",
)

HISTORY_FEATURE_NAMES = (
    "tier_same_pair",
    "tier_same_source",
    "tier_analog",
    "similarity_score",
    "log_age_seconds",
    "recency_score",
    "abs_log_amount_paid_diff",
    "abs_received_to_paid_ratio_diff",
    "candidate_log_pair_prior_tx_count",
    "candidate_log_source_prior_total_tx_count",
    "candidate_log_target_prior_total_tx_count",
    "payment_format_match",
    "payment_currency_match",
    "receiving_currency_match",
    "cross_bank_match",
    "target_match",
)


@dataclass(frozen=True)
class HistoryQueryRow:
    tx_id: str
    split_name: str
    pair_key: str
    source_account_key: str
    target_account_key: str
    analog_bucket: str
    signature: object


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Probe the first X3 retrieved-history encoder family by adding a small learned "
            "episode-set encoder on top of the X1-style final combiner inputs."
        )
    )
    parser.add_argument("--base-model-dir", type=Path, default=DEFAULT_BASE_MODEL_DIR)
    parser.add_argument("--official-model-dir", type=Path, default=DEFAULT_OFFICIAL_MODEL_DIR)
    parser.add_argument("--x1-reference-dir", type=Path, default=DEFAULT_X1_REFERENCE_DIR)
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
        help="X3 variant to run. Defaults to all declared variants.",
    )
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--l2", type=float, default=0.0001)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--base-hidden-dim", type=int, default=16)
    parser.add_argument("--event-hidden-dim", type=int, default=16)
    parser.add_argument("--same-pair-k", type=int, default=6)
    parser.add_argument("--same-source-k", type=int, default=4)
    parser.add_argument("--analog-k", type=int, default=2)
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


def finite_float(value: object, clip: float = 60_000.0) -> float:
    numeric = float(value)
    if math.isnan(numeric):
        return 0.0
    if numeric == math.inf:
        return clip
    if numeric == -math.inf:
        return -clip
    return max(min(numeric, clip), -clip)


def default_history_cache_path(args: argparse.Namespace) -> Path:
    return (
        Path("data/7_modeling")
        / (
            f"ratt_gbdt_exp_x3_history_cache_{args.base_model_dir.name}"
            f"_sp{args.same_pair_k}_ss{args.same_source_k}_an{args.analog_k}.pt"
        )
    )


def selected_history_feature_names(variant_name: str, x1_module: ModuleType) -> list[str]:
    if variant_name == "scores_history_set":
        return x1_module.variant_feature_names("scores_only")
    return x1_module.variant_feature_names("core_no_cold_start")


def build_base_feature_matrix(
    rows: list[object],
    feature_names: list[str],
    x1_module: ModuleType,
) -> tuple[list[list[float]], list[int]]:
    return x1_module.build_design_matrix(rows, feature_names)


def build_query_rows_for_requested_tx_ids(
    retrieval_index_dir: Path,
    requested_tx_ids: set[str],
    ratt_module: ModuleType,
) -> tuple[dict[str, HistoryQueryRow], set[str], set[str], set[str]]:
    episodes_path = retrieval_index_dir / "episodes.csv"
    require_file(episodes_path)

    query_rows: dict[str, HistoryQueryRow] = {}
    relevant_pair_keys: set[str] = set()
    relevant_source_keys: set[str] = set()
    relevant_analog_buckets: set[str] = set()

    with episodes_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            tx_id = str(row["tx_id"])
            if tx_id not in requested_tx_ids:
                continue
            signature = ratt_module.QuerySignature(
                timestamp_seconds=ratt_module.parse_timestamp_seconds(row["timestamp"]),
                log_amount_paid=finite_float(row["log_amount_paid"]),
                received_to_paid_ratio=finite_float(row["received_to_paid_ratio"]),
                source_prior_total_tx_count=finite_float(row["source__prior_total_tx_count"]),
                target_prior_total_tx_count=finite_float(row["target__prior_total_tx_count"]),
                pair_prior_tx_count=finite_float(row["pair__prior_tx_count"]),
                payment_format=row["payment_format"],
                payment_currency=row["payment_currency"],
                receiving_currency=row["receiving_currency"],
                is_cross_bank=int(row["is_cross_bank"]),
            )
            query_row = HistoryQueryRow(
                tx_id=tx_id,
                split_name=str(row["split_name"]),
                pair_key=row["pair_key"],
                source_account_key=row["source_account_key"],
                target_account_key=row["target_account_key"],
                analog_bucket=row["analog_bucket"],
                signature=signature,
            )
            query_rows[tx_id] = query_row
            relevant_pair_keys.add(query_row.pair_key)
            relevant_source_keys.add(query_row.source_account_key)
            relevant_analog_buckets.add(query_row.analog_bucket)

    missing = sorted(requested_tx_ids - set(query_rows))
    if missing:
        raise ValueError(f"Missing retrieval-index rows for {len(missing)} requested tx_ids.")
    return query_rows, relevant_pair_keys, relevant_source_keys, relevant_analog_buckets


def episode_feature_vector(
    *,
    tier_name: str,
    query_row: HistoryQueryRow,
    candidate: object,
    score: float,
    ratt_module: ModuleType,
) -> list[float]:
    age_seconds = max(0.0, float(query_row.signature.timestamp_seconds - candidate.timestamp_seconds))
    return [
        1.0 if tier_name == "same_pair" else 0.0,
        1.0 if tier_name == "same_source" else 0.0,
        1.0 if tier_name == "analog" else 0.0,
        finite_float(score),
        math.log1p(age_seconds),
        float(ratt_module.recency_score(age_seconds)),
        finite_float(abs(finite_float(candidate.log_amount_paid) - finite_float(query_row.signature.log_amount_paid))),
        finite_float(
            abs(
                finite_float(candidate.received_to_paid_ratio)
                - finite_float(query_row.signature.received_to_paid_ratio)
            )
        ),
        math.log1p(max(0.0, finite_float(candidate.pair_prior_tx_count))),
        math.log1p(max(0.0, finite_float(candidate.source_prior_total_tx_count))),
        math.log1p(max(0.0, finite_float(candidate.target_prior_total_tx_count))),
        1.0 if candidate.payment_format == query_row.signature.payment_format else 0.0,
        1.0 if candidate.payment_currency == query_row.signature.payment_currency else 0.0,
        1.0 if candidate.receiving_currency == query_row.signature.receiving_currency else 0.0,
        1.0 if int(candidate.is_cross_bank) == int(query_row.signature.is_cross_bank) else 0.0,
        1.0 if candidate.target_account_key == query_row.target_account_key else 0.0,
    ]


def build_history_cache(
    *,
    retrieval_index_dir: Path,
    rows_by_split: dict[str, list[object]],
    args: argparse.Namespace,
    ratt_module: ModuleType,
) -> dict[str, object]:
    requested_tx_ids = {
        row.tx_id
        for split_name in ("validation", "test")
        for row in rows_by_split.get(split_name, [])
    }
    query_rows, relevant_pair_keys, relevant_source_keys, relevant_analog_buckets = build_query_rows_for_requested_tx_ids(
        retrieval_index_dir=retrieval_index_dir,
        requested_tx_ids=requested_tx_ids,
        ratt_module=ratt_module,
    )

    split_orders = {
        split_name: [row.tx_id for row in rows_by_split[split_name]]
        for split_name in ("validation", "test")
    }
    split_indices = {
        split_name: {tx_id: index for index, tx_id in enumerate(tx_ids)}
        for split_name, tx_ids in split_orders.items()
    }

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
    max_events = sum(tier_caps.values())
    feature_dim = len(HISTORY_FEATURE_NAMES)

    torch = ratt_module.torch
    assert torch is not None
    cache: dict[str, object] = {
        "metadata": {
            "script": SCRIPT_NAME,
            "history_feature_names": list(HISTORY_FEATURE_NAMES),
            "tier_caps": tier_caps,
            "history_caps": history_caps,
            "retrieval_index_dir": str(retrieval_index_dir),
        }
    }
    for split_name in ("validation", "test"):
        row_count = len(split_orders[split_name])
        cache[f"{split_name}_tx_ids"] = list(split_orders[split_name])
        cache[f"{split_name}_history_features"] = torch.zeros((row_count, max_events, feature_dim), dtype=torch.float16)
        cache[f"{split_name}_history_mask"] = torch.zeros((row_count, max_events), dtype=torch.bool)

    history_by_pair: dict[str, deque[object]] = {}
    history_by_source: dict[str, deque[object]] = {}
    history_by_analog: dict[str, deque[object]] = {}

    def get_history(container: dict[str, deque[object]], key: str, maxlen: int) -> deque[object]:
        existing = container.get(key)
        if existing is not None:
            return existing
        created: deque[object] = deque(maxlen=maxlen)
        container[key] = created
        return created

    episodes_path = retrieval_index_dir / "episodes.csv"
    require_file(episodes_path)

    with episodes_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            tx_id = str(row["tx_id"])
            query_row = query_rows.get(tx_id)

            source_key = row["source_account_key"]
            pair_key_value = row["pair_key"]
            analog_bucket = row["analog_bucket"]

            if query_row is not None and query_row.split_name in split_indices:
                excluded_episode_ids: set[str] = set()
                selected_vectors: list[list[float]] = []
                for tier_name in ratt_module.TIER_ORDER:
                    selected, _available_count = ratt_module.select_top_candidates(
                        tier_name,
                        query_row,
                        query_row.signature,
                        {
                            "same_pair": history_by_pair.get(pair_key_value),
                            "same_source": history_by_source.get(source_key),
                            "analog": history_by_analog.get(analog_bucket),
                        }[tier_name],
                        tier_caps[tier_name],
                        excluded_episode_ids,
                        True,
                    )
                    excluded_episode_ids.update(candidate.episode_id for candidate, _score in selected)
                    for candidate, score in selected:
                        selected_vectors.append(
                            episode_feature_vector(
                                tier_name=tier_name,
                                query_row=query_row,
                                candidate=candidate,
                                score=score,
                                ratt_module=ratt_module,
                            )
                        )

                split_name = query_row.split_name
                row_index = split_indices[split_name][tx_id]
                if selected_vectors:
                    vector_tensor = torch.tensor(selected_vectors, dtype=torch.float16)
                    cache[f"{split_name}_history_features"][row_index, : len(selected_vectors), :] = vector_tensor
                    cache[f"{split_name}_history_mask"][row_index, : len(selected_vectors)] = True

            candidate = ratt_module.RetrievalCandidate(
                episode_id=row["episode_id"],
                tx_id=tx_id,
                timestamp_seconds=ratt_module.parse_timestamp_seconds(row["timestamp"]),
                row_number=int(row["row_number"]),
                source_account_key=row["source_account_key"],
                target_account_key=row["target_account_key"],
                pair_key=row["pair_key"],
                log_amount_paid=finite_float(row["log_amount_paid"]),
                received_to_paid_ratio=finite_float(row["received_to_paid_ratio"]),
                source_prior_total_tx_count=finite_float(row["source__prior_total_tx_count"]),
                target_prior_total_tx_count=finite_float(row["target__prior_total_tx_count"]),
                pair_prior_tx_count=finite_float(row["pair__prior_tx_count"]),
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

    return cache


def fit_base_standardization(matrix: list[list[float]]) -> tuple[list[float], list[float]]:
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


def apply_base_standardization(matrix: list[list[float]], means: list[float], stds: list[float]) -> list[list[float]]:
    return [
        [
            (row[column_index] - means[column_index]) / stds[column_index]
            for column_index in range(len(row))
        ]
        for row in matrix
    ]


def fit_history_standardization(features: object, mask: object, torch_module: object) -> tuple[object, object]:
    feature_tensor = features.to(dtype=torch_module.float32)
    mask_tensor = mask.to(dtype=torch_module.float32).unsqueeze(-1)
    count = mask_tensor.sum(dim=(0, 1)).clamp_min(1.0)
    mean = (feature_tensor * mask_tensor).sum(dim=(0, 1)) / count
    centered = (feature_tensor - mean) * mask_tensor
    variance = (centered * centered).sum(dim=(0, 1)) / count
    std = torch_module.sqrt(variance)
    std = torch_module.where(std < 1e-6, torch_module.ones_like(std), std)
    return mean, std


if "torch" not in globals():
    pass


def masked_max(event_repr: object, mask: object, torch_module: object) -> object:
    masked = event_repr.masked_fill(~mask.unsqueeze(-1), -1e9)
    values = masked.max(dim=1).values
    empty_rows = ~mask.any(dim=1)
    if empty_rows.any():
        values = values.clone()
        values[empty_rows] = 0.0
    return values


def history_count_features(history_features: object, history_mask: object, torch_module: object) -> object:
    mask_float = history_mask.to(dtype=torch_module.float32).unsqueeze(-1)
    tier_counts = (history_features[:, :, :3] * mask_float).sum(dim=1)
    total_count = history_mask.to(dtype=torch_module.float32).sum(dim=1, keepdim=True)
    return torch_module.log1p(torch_module.cat([total_count, tier_counts], dim=1))


def build_training_row_weights(rows: list[object], args: argparse.Namespace) -> tuple[list[float], dict[str, object]]:
    weights: list[float] = []
    pair_active_count = 0
    pair_active_positive_count = 0
    cold_start_count = 0
    cold_start_positive_count = 0
    for row in rows:
        has_prior_pair = float(row.feature_values.get("has_prior_pair", 0.0)) > 0.5
        cold_start_flag = float(row.feature_values.get("cold_start_flag", 0.0)) > 0.5
        label = int(row.label)
        weight = 1.0
        if has_prior_pair:
            pair_active_count += 1
            if args.pair_active_row_weight > 1.0:
                weight *= args.pair_active_row_weight
            if label > 0:
                pair_active_positive_count += 1
                if args.pair_active_positive_bonus > 0.0:
                    weight += args.pair_active_positive_bonus
        if cold_start_flag:
            cold_start_count += 1
            if label > 0:
                cold_start_positive_count += 1
                weight *= args.cold_start_positive_weight
        weights.append(weight)
    summary = {
        "enabled": (
            args.pair_active_row_weight > 1.0
            or args.pair_active_positive_bonus > 0.0
            or abs(args.cold_start_positive_weight - 1.0) > 1e-12
        ),
        "pair_active_row_weight": float(args.pair_active_row_weight),
        "pair_active_positive_bonus": float(args.pair_active_positive_bonus),
        "cold_start_positive_weight": float(args.cold_start_positive_weight),
        "pair_active_row_count": pair_active_count,
        "pair_active_positive_count": pair_active_positive_count,
        "cold_start_row_count": cold_start_count,
        "cold_start_positive_count": cold_start_positive_count,
        "weighted_row_mean": float(sum(weights) / len(weights)) if weights else 0.0,
        "weighted_row_max": float(max(weights)) if weights else 0.0,
    }
    return weights, summary


def x3_require_torch(ratt_module: ModuleType) -> object:
    ratt_module.require_torch()
    torch = ratt_module.torch
    assert torch is not None
    return torch


def build_device(args: argparse.Namespace, torch_module: object) -> object:
    device = torch_module.device("cpu")
    if args.device == "auto" and torch_module.cuda.is_available():
        device = torch_module.device("cuda")
    return device


def set_random_seeds(args: argparse.Namespace, torch_module: object) -> None:
    random.seed(args.random_seed)
    torch_module.manual_seed(args.random_seed)
    if torch_module.cuda.is_available():
        torch_module.cuda.manual_seed_all(args.random_seed)


def build_batches(row_count: int, batch_size: int, rng: random.Random) -> list[list[int]]:
    indices = list(range(row_count))
    rng.shuffle(indices)
    return [indices[start : start + batch_size] for start in range(0, row_count, batch_size)]


def x3_model_factory(
    *,
    variant_name: str,
    base_input_dim: int,
    event_input_dim: int,
    args: argparse.Namespace,
    torch_module: object,
) -> object:
    nn = torch_module.nn
    functional = torch_module.nn.functional

    class HistoryEncoderModel(nn.Module):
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
            self.use_attention = variant_name == "core_history_attention"
            if self.use_attention:
                self.query_projection = nn.Linear(args.base_hidden_dim, args.event_hidden_dim)
                pooled_dim = args.event_hidden_dim * 2
            else:
                pooled_dim = args.event_hidden_dim * 2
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
            raw_history_features: object | None = None,
        ) -> object:
            base_repr = self.base_encoder(base_features)
            masked_history_features = history_features.masked_fill(~history_mask.unsqueeze(-1), 0.0)
            event_repr = self.event_encoder(masked_history_features)
            raw_features = masked_history_features if raw_history_features is None else raw_history_features
            raw_features = raw_features.masked_fill(~history_mask.unsqueeze(-1), 0.0)
            count_features = history_count_features(raw_features, history_mask, torch_module)

            if self.use_attention:
                query = self.query_projection(base_repr)
                scores = (event_repr * query.unsqueeze(1)).sum(dim=-1) / math.sqrt(args.event_hidden_dim)
                scores = scores.masked_fill(~history_mask, -1e9)
                weights = functional.softmax(scores, dim=1)
                weights = weights * history_mask.to(dtype=weights.dtype)
                weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
                pooled = (weights.unsqueeze(-1) * event_repr).sum(dim=1)
                pooled = torch_module.cat([pooled, masked_max(event_repr, history_mask, torch_module)], dim=1)
            else:
                mask_float = history_mask.to(dtype=event_repr.dtype).unsqueeze(-1)
                summed = (event_repr * mask_float).sum(dim=1)
                denom = mask_float.sum(dim=1).clamp_min(1.0)
                mean_pool = summed / denom
                pooled = torch_module.cat([mean_pool, masked_max(event_repr, history_mask, torch_module)], dim=1)

            output_input = torch_module.cat([base_features, base_repr, pooled, count_features], dim=1)
            return self.output_head(output_input).squeeze(-1)

    return HistoryEncoderModel()


def fit_history_encoder(
    *,
    variant_name: str,
    base_train: list[list[float]],
    history_train: object,
    history_mask_train: object,
    labels: list[int],
    row_weights: list[float],
    args: argparse.Namespace,
    ratt_module: ModuleType,
) -> tuple[dict[str, object], object, object, object, object, object]:
    torch = x3_require_torch(ratt_module)
    set_random_seeds(args, torch)
    device = build_device(args, torch)

    base_means, base_stds = fit_base_standardization(base_train)
    standardized_base = apply_base_standardization(base_train, base_means, base_stds)
    base_tensor = torch.tensor(standardized_base, dtype=torch.float32)
    label_tensor = torch.tensor(labels, dtype=torch.float32)
    row_weight_tensor = torch.tensor(row_weights, dtype=torch.float32)
    history_mean, history_std = fit_history_standardization(history_train, history_mask_train, torch)

    model = x3_model_factory(
        variant_name=variant_name,
        base_input_dim=len(base_train[0]) if base_train else 0,
        event_input_dim=history_train.shape[2],
        args=args,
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
        for batch_indices in build_batches(len(labels), args.batch_size, rng):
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
        raise RuntimeError("Failed to fit X3 history encoder.")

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


def score_split(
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
) -> list[float]:
    torch = x3_require_torch(ratt_module)
    device = build_device(args, torch)
    model = model.to(device)
    model.eval()

    standardized_base = apply_base_standardization(base_matrix, base_means.tolist(), base_stds.tolist())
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
                probability=float(1.0 / (1.0 + math.exp(-score))) if score >= 0.0 else float(math.exp(score) / (1.0 + math.exp(score))),
            )
        )
    return predictions


def calibrate_predictions_to_half(
    split_predictions: dict[str, list[object]],
    validation_threshold: float,
    x1_module: ModuleType,
) -> dict[str, list[object]]:
    shift = x1_module.logit(validation_threshold)
    calibrated: dict[str, list[object]] = {}
    for split_name, predictions in split_predictions.items():
        adjusted_rows: list[object] = []
        for prediction in predictions:
            adjusted_score = float(prediction.score) - shift
            adjusted_rows.append(
                type(prediction)(
                    tx_id=prediction.tx_id,
                    timestamp=prediction.timestamp,
                    date=prediction.date,
                    label=int(prediction.label),
                    score=adjusted_score,
                    probability=x1_module.sigmoid(adjusted_score),
                )
            )
        calibrated[split_name] = adjusted_rows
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
        "# X3 History Encoder Probe",
        "",
        "This probe augments the X1-style final combiner inputs with a learned encoder over",
        "selected retrieval episodes from the same-pair / same-source / analog history pool.",
        "",
        "Exploratory-only status:",
        "",
        "- these results are for X3 learning only",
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
            "See `probe_summary.csv`, `history_cache_metadata.json`, and per-variant subdirectories for exact outputs.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    require_file(RATT_SCRIPT_PATH)
    require_file(X1_SCRIPT_PATH)
    require_file(args.base_model_dir / "final_validation_predictions.csv")
    require_file(args.base_model_dir / "validation_ratt_predictions.csv")
    require_file(args.base_model_dir / "final_test_predictions.csv")
    require_file(args.base_model_dir / "test_ratt_predictions.csv")
    require_file(args.official_model_dir / "final_validation_predictions.csv")
    require_file(args.official_model_dir / "final_test_predictions.csv")
    require_file(args.x1_reference_dir / "final_validation_predictions.csv")
    require_file(args.x1_reference_dir / "final_test_predictions.csv")
    require_file(args.retrieval_index_dir / "episodes.csv")

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_x3")
    x1_module = load_module(X1_SCRIPT_PATH, "x1_context_combiner_x3")
    torch = x3_require_torch(ratt_module)

    context_cache_path = args.context_cache_path or x1_module.default_context_cache_path(args.base_model_dir)
    require_file(context_cache_path)
    history_cache_path = args.history_cache_path or default_history_cache_path(args)

    print(f"Loading cached X1 context rows from {context_cache_path}...")
    rows_by_split = x1_module.load_context_cache(context_cache_path)
    validation_rows = rows_by_split["validation"]
    test_rows = rows_by_split["test"]
    if args.max_validation_rows is not None:
        validation_rows = validation_rows[: args.max_validation_rows]
    if args.max_test_rows is not None:
        test_rows = test_rows[: args.max_test_rows]
    rows_by_split = {
        "validation": validation_rows,
        "test": test_rows,
    }

    if history_cache_path.is_file() and not args.rebuild_history_cache:
        print(f"Loading cached X3 history tensors from {history_cache_path}...")
        history_cache = torch.load(history_cache_path, map_location="cpu")
    else:
        print("Building X3 history tensors from retrieval index...")
        history_cache = build_history_cache(
            retrieval_index_dir=args.retrieval_index_dir,
            rows_by_split=rows_by_split,
            args=args,
            ratt_module=ratt_module,
        )
        print(f"Writing X3 history tensors to {history_cache_path}...")
        torch.save(history_cache, history_cache_path)

    metadata_path = output_dir / "history_cache_metadata.json"
    metadata = dict(history_cache["metadata"])
    metadata["history_cache_path"] = str(history_cache_path)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    reference_predictions = {
        "official_canonical_w090": {
            "validation": x1_module.load_metric_predictions(args.official_model_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.official_model_dir, "test", ratt_module),
        },
        "x1_core_no_cold_start": {
            "validation": x1_module.load_metric_predictions(args.x1_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.x1_reference_dir, "test", ratt_module),
        },
        "parent_stacker_only": {
            "validation": x1_module.load_metric_predictions(args.base_model_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.base_model_dir, "test", ratt_module),
        },
    }

    summary_rows: list[dict[str, object]] = []
    for reference_name, split_predictions in reference_predictions.items():
        metrics = ratt_module.compute_metrics(
            split_predictions,
            output_dir,
            save_predictions=False,
            include_train=False,
        )
        summary_rows.append(summary_row(reference_name, "reference", metrics))

    selected_variants = args.variant or list(VARIANT_ORDER)
    for variant_name in selected_variants:
        print(f"Training X3 combo: {variant_name}")
        variant_dir = output_dir / variant_name
        variant_dir.mkdir(parents=True, exist_ok=True)

        feature_names = selected_history_feature_names(variant_name, x1_module)
        base_train_raw, train_labels = build_base_feature_matrix(validation_rows, feature_names, x1_module)
        base_test_raw, _test_labels = build_base_feature_matrix(test_rows, feature_names, x1_module)
        train_row_weights, train_weight_summary = build_training_row_weights(validation_rows, args)

        fit_summary, model, base_means, base_stds, history_mean, history_std = fit_history_encoder(
            variant_name=variant_name,
            base_train=base_train_raw,
            history_train=history_cache["validation_history_features"],
            history_mask_train=history_cache["validation_history_mask"],
            labels=train_labels,
            row_weights=train_row_weights,
            args=args,
            ratt_module=ratt_module,
        )

        validation_scores = score_split(
            model=model,
            base_matrix=base_train_raw,
            history_features=history_cache["validation_history_features"],
            history_mask=history_cache["validation_history_mask"],
            base_means=base_means,
            base_stds=base_stds,
            history_mean=history_mean,
            history_std=history_std,
            args=args,
            ratt_module=ratt_module,
        )
        test_scores = score_split(
            model=model,
            base_matrix=base_test_raw,
            history_features=history_cache["test_history_features"],
            history_mask=history_cache["test_history_mask"],
            base_means=base_means,
            base_stds=base_stds,
            history_mean=history_mean,
            history_std=history_std,
            args=args,
            ratt_module=ratt_module,
        )

        split_predictions = {
            "validation": predictions_from_scores(validation_rows, validation_scores, ratt_module),
            "test": predictions_from_scores(test_rows, test_scores, ratt_module),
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
            split_predictions = calibrate_predictions_to_half(split_predictions, threshold, x1_module)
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
            },
            variant_dir / "model.pt",
        )

        run_summary = {
            "script": SCRIPT_NAME,
            "variant_name": variant_name,
            "feature_names": feature_names,
            "feature_count": len(feature_names),
            "history_feature_names": list(HISTORY_FEATURE_NAMES),
            "history_feature_count": len(HISTORY_FEATURE_NAMES),
            "context_cache_path": str(context_cache_path),
            "history_cache_path": str(history_cache_path),
            "fit_split": "validation",
            "fit_summary": fit_summary,
            "training_row_weights": train_weight_summary,
            "calibration": calibration_summary,
            "validation_average_precision": metrics["validation"]["average_precision"],
            "test_average_precision": metrics["test"]["average_precision"],
            "validation_top_0.1pct_precision": metrics["validation"]["top_slices"]["top_0.1pct"]["precision"],
            "test_top_0.1pct_precision": metrics["test"]["top_slices"]["top_0.1pct"]["precision"],
            "validation_f1_at_0.5": f1_value(metrics, "validation", "probability_threshold_0_5"),
            "test_f1_at_0.5": f1_value(metrics, "test", "probability_threshold_0_5"),
        }
        (variant_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")

        summary_rows.append(summary_row(variant_name, "exploratory", metrics))

    write_summary_csv(summary_rows, output_dir / "probe_summary.csv")
    write_report(summary_rows, output_dir / "probe_report.md")
    print("X3 history encoder probe completed.")
    for row in sorted(summary_rows, key=lambda item: float(item["test_average_precision"]), reverse=True):
        print(
            f"{row['row_name']}: test AP={row['test_average_precision']}, "
            f"test top0.1={row['test_top_0.1pct_precision']}, test F1@0.5={row['test_f1_at_0.5']}"
        )


if __name__ == "__main__":
    main()
