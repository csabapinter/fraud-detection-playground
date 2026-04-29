from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from types import ModuleType, SimpleNamespace


"""
Train the first RATT + GBDT stacker under the tightened phase contract.

The script performs three stages on the sampled benchmark:

1. Build deterministic retrieval summaries for all sampled rows.
2. Generate chronologically safe out-of-fold RATT predictions for stacker train
   rows using expanding contiguous time blocks with an explicit warmup prefix.
3. Train a pure-Python GBDT stacker over engineered features + RATT outputs +
   retrieval summaries, then score validation and test.

The fold policy is intentionally strict rather than coverage-maximal. The first
warmup block is never scored out-of-fold because no earlier sampled rows exist
to train on. That warmup slice is excluded from stacker training and logged
explicitly in the written artifacts.
"""


DEFAULT_BENCHMARK_DIR = Path("data/8_graph_export/pair_conditioned_benchmark_v1_debug")
DEFAULT_RETRIEVAL_INDEX_DIR = Path("data/8_graph_export/ratt_retrieval_index_v1_sampled_debug")
DEFAULT_ENGINEERED_INPUT = Path("data/6_engineered_features/transaction_features_engineered.csv")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/ratt_gbdt_v1_sampled_debug")

RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
GBDT_SCRIPT_PATH = Path("scripts/8_train_gbdt_baseline.py")
SCRIPT_NAME = "scripts/24_train_ratt_gbdt_stacker_v1.py"

SPLIT_ORDER = ("train", "validation", "test")
TRANSACTION_CATEGORY_FEATURE_NAMES = (
    "payment_format",
    "payment_currency",
    "receiving_currency",
)
BASE_STACKER_CROSS_FEATURE_NAMES = (
    "ratt_probability_x_same_pair_hit",
    "ratt_probability_x_same_pair_support_quality",
    "ratt_probability_x_retrieval_same_pair_share",
    "ratt_gate_x_same_pair_hit",
    "ratt_gate_x_pair_advantage",
)
PAIR_ACTIVE_STACKER_CROSS_FEATURE_NAMES = (
    "ratt_probability_x_has_prior_pair",
    "ratt_logit_x_pair_log_prior_tx_count",
    "same_pair_hit_x_has_prior_pair",
    "same_pair_support_quality_x_pair_log_prior_tx_count",
    "same_pair_mean_recency_score_x_pair_log_prior_tx_count",
)
PAIR_ACTIVE_ENRICHMENT_FEATURE_NAMES = (
    "pair_bucket_is_1",
    "pair_bucket_is_2_5",
    "pair_bucket_is_6_20",
    "pair_bucket_is_gt20",
    "pair_log_active_day_count",
    "pair_log_days_since_first_seen",
    "pair_days_since_last_activity_capped_30",
    "pair_prior_amount_mismatch_fraction",
    "pair_prior_currency_mismatch_fraction",
    "same_pair_available_count",
    "same_pair_mean_pair_prior_tx_count",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the chronologically safe RATT + GBDT stacker on the sampled pair-conditioned benchmark."
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help="Prepared pair-conditioned benchmark directory.",
    )
    parser.add_argument(
        "--retrieval-index-dir",
        type=Path,
        default=DEFAULT_RETRIEVAL_INDEX_DIR,
        help="Retrieval index directory created by scripts/22_prepare_retrieval_index_v1.py.",
    )
    parser.add_argument(
        "--engineered-input",
        type=Path,
        default=DEFAULT_ENGINEERED_INPUT,
        help="Engineered transaction feature CSV used by the original tabular baseline.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for stacker artifacts.",
    )
    parser.add_argument(
        "--benchmark-scope",
        choices=("sampled_debug", "official_full"),
        default="sampled_debug",
        help="Benchmark scope label recorded in artifacts.",
    )
    parser.add_argument(
        "--num-oof-blocks",
        type=int,
        default=6,
        help="How many contiguous chronological blocks to split the sampled train range into.",
    )
    parser.add_argument(
        "--warmup-blocks",
        type=int,
        default=1,
        help="How many earliest chronological blocks are used only as warmup and excluded from OOF scoring.",
    )
    parser.add_argument(
        "--selection-fraction",
        type=float,
        default=0.10,
        help="Tail fraction of each scorer train slice reserved for pseudo-validation selection.",
    )
    parser.add_argument(
        "--selection-min-rows",
        type=int,
        default=5_000,
        help="Minimum scorer pseudo-validation rows when a fold train slice is large enough.",
    )
    parser.add_argument("--device", type=str, default="auto", help="RATT scorer device: auto, cpu, or cuda.")
    parser.add_argument("--random-seed", type=int, default=2026, help="Random seed used throughout the run.")
    parser.add_argument("--hidden-dim", type=int, default=64, help="RATT encoder hidden width.")
    parser.add_argument("--scorer-hidden-dim", type=int, default=64, help="RATT scorer hidden width.")
    parser.add_argument("--dropout", type=float, default=0.1, help="RATT scorer dropout.")
    parser.add_argument(
        "--retrieval-gate-cap",
        type=float,
        default=0.35,
        help="Upper bound on the learned retrieval gate.",
    )
    parser.add_argument(
        "--retrieval-delta-scale",
        type=float,
        default=2.0,
        help="Maximum scale of the bounded retrieval residual before gating.",
    )
    parser.add_argument("--ratt-epochs", type=int, default=6, help="Maximum epochs for each RATT scorer fit.")
    parser.add_argument("--ratt-learning-rate", type=float, default=0.001, help="Adam learning rate.")
    parser.add_argument("--ratt-weight-decay", type=float, default=1e-5, help="Adam weight decay.")
    parser.add_argument(
        "--ratt-positive-class-weight",
        type=float,
        default=None,
        help="Optional manual positive class weight for the RATT scorer.",
    )
    parser.add_argument("--ratt-batch-size", type=int, default=8192, help="RATT training batch size.")
    parser.add_argument("--ratt-eval-batch-size", type=int, default=32768, help="RATT eval batch size.")
    parser.add_argument(
        "--local-loss-weight",
        type=float,
        default=1.0,
        help="Auxiliary BCE weight applied to the scorer local head during training.",
    )
    parser.add_argument(
        "--local-warmup-epochs",
        type=int,
        default=2,
        help="Number of initial scorer epochs that train only the local path before enabling retrieval.",
    )
    parser.add_argument(
        "--retrieval-ramp-epochs",
        type=int,
        default=2,
        help="Number of scorer epochs used to ramp retrieval from 0 to full strength after warmup.",
    )
    parser.add_argument(
        "--ratt-patience",
        type=int,
        default=2,
        help="Early stopping patience for the RATT scorer on pseudo-validation AP.",
    )
    parser.add_argument(
        "--same-pair-k",
        type=int,
        default=16,
        help="Top-k cap for same-pair retrieval.",
    )
    parser.add_argument(
        "--same-source-k",
        type=int,
        default=6,
        help="Top-k cap for same-source retrieval.",
    )
    parser.add_argument(
        "--analog-k",
        type=int,
        default=0,
        help="Top-k cap for analog retrieval.",
    )
    parser.add_argument(
        "--same-pair-history-cap",
        type=int,
        default=64,
        help="Retained same-pair history per key during retrieval merge-scan.",
    )
    parser.add_argument(
        "--same-source-history-cap",
        type=int,
        default=96,
        help="Retained same-source history per key during retrieval merge-scan.",
    )
    parser.add_argument(
        "--analog-history-cap",
        type=int,
        default=96,
        help="Retained analog history per key during retrieval merge-scan.",
    )
    parser.add_argument(
        "--no-transaction-categories",
        action="store_true",
        help="Drop transaction categories from the local RATT path and retrieval similarity.",
    )
    parser.add_argument(
        "--strict-no-transaction-categories",
        action="store_true",
        help=(
            "Drop transaction categories end-to-end: local RATT path, retrieval similarity, "
            "and engineered stacker inputs."
        ),
    )
    parser.add_argument(
        "--retrieval-only-weak-control",
        action="store_true",
        help="Zero the local RATT path so the scorer depends only on retrieval summaries.",
    )
    parser.add_argument(
        "--no-engineered-features-in-stacker",
        action="store_true",
        help="Train the stacker without engineered tabular features.",
    )
    parser.add_argument(
        "--pair-active-interactions",
        action="store_true",
        help="Add explicit stacker interaction features targeted at pair-active rows.",
    )
    parser.add_argument(
        "--pair-active-routing",
        action="store_true",
        help="Train separate stackers for pair-new and pair-active rows with deterministic routing at inference time.",
    )
    parser.add_argument(
        "--pair-active-enrichment",
        action="store_true",
        help="Add a small pair-active-specific descriptor block to the incumbent stacker without routing.",
    )
    parser.add_argument(
        "--stacker-num-estimators",
        type=int,
        default=20,
        help="GBDT stacker boosting rounds.",
    )
    parser.add_argument(
        "--stacker-max-depth",
        type=int,
        default=2,
        help="Maximum tree depth for the stacker.",
    )
    parser.add_argument(
        "--stacker-learning-rate",
        type=float,
        default=0.2,
        help="GBDT stacker learning rate.",
    )
    parser.add_argument(
        "--stacker-l2-regularization",
        type=float,
        default=1.0,
        help="GBDT stacker L2 regularization.",
    )
    parser.add_argument(
        "--stacker-num-bins",
        type=int,
        default=32,
        help="Maximum numeric histogram bins for the stacker.",
    )
    parser.add_argument(
        "--stacker-bin-sample-rows",
        type=int,
        default=50_000,
        help="Training rows sampled when constructing numeric stacker bins.",
    )
    parser.add_argument(
        "--stacker-train-subsample-size",
        type=int,
        default=100_000,
        help="Training rows sampled per stacker boosting round.",
    )
    parser.add_argument(
        "--stacker-feature-subsample-size",
        type=int,
        default=None,
        help="Optional feature subsampling per stacker round.",
    )
    parser.add_argument(
        "--write-stacker-input",
        action="store_true",
        help="Persist the materialized stacker input CSV instead of leaving it in a temporary directory.",
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file is missing: {path}")


def load_module(path: Path, module_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def chronological_sort_key(tx_id: str, manifest_by_tx_id: dict[str, object]) -> tuple[str, int, str]:
    manifest = manifest_by_tx_id[tx_id]
    return (manifest.timestamp, manifest.row_number, tx_id)


def sort_samples_chronologically(samples: list[object], manifest_by_tx_id: dict[str, object]) -> list[object]:
    return sorted(samples, key=lambda sample: chronological_sort_key(sample.tx_id, manifest_by_tx_id))


def positive_count(samples: list[object]) -> int:
    return sum(sample.label for sample in samples)


def split_for_selection(
    train_samples: list[object],
    selection_fraction: float,
    selection_min_rows: int,
) -> tuple[list[object], list[object]]:
    total = len(train_samples)
    if total < 10:
        return list(train_samples), []

    desired = max(selection_min_rows, int(math.ceil(total * selection_fraction)))
    if desired >= total:
        return list(train_samples), []

    split_index = total - desired
    fit_samples = list(train_samples[:split_index])
    selection_samples = list(train_samples[split_index:])

    if not fit_samples or not selection_samples:
        return list(train_samples), []
    if positive_count(fit_samples) == 0 or positive_count(selection_samples) == 0:
        return list(train_samples), []
    return fit_samples, selection_samples


def chunked_blocks(items: list[object], block_count: int) -> list[list[object]]:
    if block_count <= 0:
        raise ValueError("--num-oof-blocks must be positive.")
    if not items:
        return []

    block_size = int(math.ceil(len(items) / block_count))
    return [items[index : index + block_size] for index in range(0, len(items), block_size)]


def build_oof_schedule(
    train_samples: list[object],
    manifest_by_tx_id: dict[str, object],
    num_blocks: int,
    warmup_blocks: int,
) -> tuple[list[dict[str, object]], list[object]]:
    ordered_train = sort_samples_chronologically(train_samples, manifest_by_tx_id)
    blocks = chunked_blocks(ordered_train, num_blocks)
    if warmup_blocks < 1:
        raise ValueError("--warmup-blocks must be at least 1.")
    if warmup_blocks >= len(blocks):
        raise ValueError("Warmup blocks consume the entire train range; no OOF folds remain.")

    warmup_samples = [sample for block in blocks[:warmup_blocks] for sample in block]
    folds: list[dict[str, object]] = []
    for holdout_index in range(warmup_blocks, len(blocks)):
        holdout_samples = list(blocks[holdout_index])
        fit_pool = [sample for block in blocks[:holdout_index] for sample in block]
        if not holdout_samples:
            continue
        if positive_count(fit_pool) == 0 or positive_count(fit_pool) == len(fit_pool):
            raise ValueError(
                f"OOF fold {holdout_index + 1} has a single-class training pool; "
                "increase the warmup prefix or reduce the block count."
            )
        folds.append(
            {
                "fold_index": len(folds) + 1,
                "holdout_block_index": holdout_index + 1,
                "train_samples": fit_pool,
                "holdout_samples": holdout_samples,
            }
        )
    return folds, warmup_samples


def train_ratt_model(
    ratt_module: ModuleType,
    args: argparse.Namespace,
    tx_categorical_fields: tuple[str, ...],
    fit_samples: list[object],
    selection_samples: list[object],
    predict_split_map: dict[str, list[object]],
    seed_offset: int,
) -> tuple[object, dict[str, list[object]], dict[str, list[float]], list[dict[str, object]]]:
    ratt_module.require_torch()
    if not fit_samples:
        raise ValueError("RATT scorer fit_samples are empty.")

    split_samples = {"train": list(fit_samples), "validation": list(selection_samples), "test": []}
    for split_name, samples in predict_split_map.items():
        split_samples[split_name] = list(samples)

    (
        prepared_splits,
        _node_means,
        _node_stds,
        _pair_means,
        _pair_stds,
        _tx_means,
        _tx_stds,
        _retrieval_means,
        _retrieval_stds,
        _entity_mapping,
        _tx_category_mappings,
    ) = ratt_module.build_prepared_splits(split_samples, tx_categorical_fields)

    train_labels = [sample.label for sample in fit_samples]
    train_positive_count = sum(train_labels)
    train_negative_count = len(train_labels) - train_positive_count
    if train_positive_count == 0 or train_negative_count == 0:
        raise ValueError("RATT scorer fit_samples contain only one class.")

    positive_class_weight = (
        args.ratt_positive_class_weight
        if args.ratt_positive_class_weight is not None
        else (train_negative_count / train_positive_count)
    )

    device = ratt_module.torch_device_from_arg(args.device)
    seed = args.random_seed + seed_offset
    ratt_module.set_random_seed(seed)

    train_split = prepared_splits["train"]
    model = ratt_module.RATTSummaryMLP(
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
    optimizer = ratt_module.torch.optim.Adam(
        model.parameters(),
        lr=args.ratt_learning_rate,
        weight_decay=args.ratt_weight_decay,
    )

    rng = __import__("random").Random(seed)
    best_state = ratt_module.copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_retrieval_mix_scale = 0.0
    best_selection_value = float("-inf")
    epochs_without_improvement = 0
    epoch_history: list[dict[str, object]] = []

    for epoch in range(1, args.ratt_epochs + 1):
        retrieval_mix_scale = ratt_module.retrieval_mix_scale_for_epoch(
            epoch=epoch,
            local_warmup_epochs=args.local_warmup_epochs,
            retrieval_ramp_epochs=args.retrieval_ramp_epochs,
        )
        train_loss = ratt_module.train_epoch(
            model=model,
            split=train_split,
            optimizer=optimizer,
            batch_size=args.ratt_batch_size,
            device=device,
            positive_class_weight=positive_class_weight,
            local_loss_weight=args.local_loss_weight,
            retrieval_mix_scale=retrieval_mix_scale,
            rng=rng,
        )
        if train_loss is None:
            raise ValueError("RATT train epoch returned no loss.")

        train_predictions, _train_gates = ratt_module.predict_split(
            model,
            train_split,
            args.ratt_eval_batch_size,
            device,
            retrieval_mix_scale=retrieval_mix_scale,
        )
        selection_ap = None
        if selection_samples:
            validation_predictions, _validation_gates = ratt_module.predict_split(
                model,
                prepared_splits["validation"],
                args.ratt_eval_batch_size,
                device,
                retrieval_mix_scale=retrieval_mix_scale,
            )
            selection_ap = ratt_module.average_precision_and_top_slices(validation_predictions)[0]
            selection_value = -1.0 if selection_ap is None else float(selection_ap)
        else:
            train_logloss = ratt_module.logloss(train_predictions)
            selection_value = float("-inf") if train_logloss is None else -float(train_logloss)

        epoch_history.append(
            {
                "epoch": epoch,
                "train_logloss": train_loss,
                "selection_average_precision": selection_ap,
                "selection_value": selection_value,
                "retrieval_mix_scale": retrieval_mix_scale,
            }
        )
        if selection_value > best_selection_value:
            best_selection_value = selection_value
            best_state = ratt_module.copy.deepcopy(model.state_dict())
            best_epoch = epoch
            best_retrieval_mix_scale = retrieval_mix_scale
            epochs_without_improvement = 0
        else:
            if retrieval_mix_scale > 0.0:
                epochs_without_improvement += 1
            if selection_samples and retrieval_mix_scale > 0.0 and epochs_without_improvement >= args.ratt_patience:
                break

    model.load_state_dict(best_state)

    predictions_by_split: dict[str, list[object]] = {}
    gates_by_split: dict[str, list[float]] = {}
    for split_name in predict_split_map:
        predictions, gates = ratt_module.predict_split(
            model,
            prepared_splits[split_name],
            args.ratt_eval_batch_size,
            device,
            retrieval_mix_scale=best_retrieval_mix_scale,
        )
        predictions_by_split[split_name] = predictions
        gates_by_split[split_name] = gates

    training_summary = [
        {
            "best_epoch": best_epoch,
            "best_retrieval_mix_scale": best_retrieval_mix_scale,
            "positive_class_weight": positive_class_weight,
            "selection_row_count": len(selection_samples),
            "epoch_history": epoch_history,
        }
    ]
    return model, predictions_by_split, gates_by_split, training_summary


def prediction_rows_with_gates(
    predictions: list[object],
    gates: list[float],
    split_name: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for prediction, gate in zip(predictions, gates):
        rows.append(
            {
                "tx_id": prediction.tx_id,
                "timestamp": prediction.timestamp,
                "date": prediction.date,
                "split_name": split_name,
                "label": prediction.label,
                "score": prediction.score,
                "probability": prediction.probability,
                "gate": gate,
            }
        )
    return rows


def write_prediction_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["tx_id", "timestamp", "date", "split_name", "label", "score", "probability", "gate"])
        for row in sorted(rows, key=lambda item: (-float(item["score"]), str(item["tx_id"]))):
            writer.writerow(
                [
                    row["tx_id"],
                    row["timestamp"],
                    row["date"],
                    row["split_name"],
                    row["label"],
                    row["score"],
                    row["probability"],
                    row["gate"],
                ]
            )


def transform_split_samples_for_retrieval_only(
    split_samples: dict[str, list[object]],
    ratt_module: ModuleType,
) -> dict[str, list[object]]:
    transformed: dict[str, list[object]] = {}
    for split_name, samples in split_samples.items():
        transformed_rows: list[object] = []
        for sample in samples:
            copied = ratt_module.copy.deepcopy(sample)
            copied.source_dynamic_values = [0.0] * len(copied.source_dynamic_values)
            copied.target_dynamic_values = [0.0] * len(copied.target_dynamic_values)
            copied.pair_numeric_values = [0.0] * len(copied.pair_numeric_values)
            copied.tx_numeric_values = [0.0] * len(copied.tx_numeric_values)
            copied.tx_categorical_values = []
            copied.source_entity_type = "__RETRIEVAL_ONLY__"
            copied.target_entity_type = "__RETRIEVAL_ONLY__"
            transformed_rows.append(copied)
        transformed[split_name] = transformed_rows
    return transformed


def load_engineered_feature_rows(
    engineered_input: Path,
    gbdt_module: ModuleType,
    target_tx_ids: set[str],
    drop_features: tuple[str, ...] = (),
) -> tuple[dict[str, dict[str, str]], list[str], set[str]]:
    require_file(engineered_input)
    fieldnames = gbdt_module.csv_fieldnames(engineered_input)
    feature_args = SimpleNamespace(drop_feature=list(drop_features), keep_sentinel_recency=False)
    gbdt_module.validate_requested_drops(fieldnames, feature_args)
    forbidden_features = gbdt_module.effective_forbidden_features(feature_args)
    feature_names, _numeric_features, _categorical_features = gbdt_module.feature_columns_from_header(
        fieldnames=fieldnames,
        forbidden_features=forbidden_features,
    )

    rows_by_tx_id: dict[str, dict[str, str]] = {}
    with engineered_input.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            tx_id = row["tx_id"]
            if tx_id not in target_tx_ids:
                continue
            rows_by_tx_id[tx_id] = {feature_name: row[feature_name] for feature_name in feature_names}

    missing = sorted(target_tx_ids - set(rows_by_tx_id))
    if missing:
        raise ValueError(f"Missing engineered feature rows for {len(missing)} sampled tx_ids.")
    return rows_by_tx_id, feature_names, forbidden_features


def write_stacker_input_csv(
    output_path: Path,
    train_oof_rows: list[dict[str, object]],
    validation_rows: list[dict[str, object]],
    test_rows: list[dict[str, object]],
    sample_by_tx_id: dict[str, object],
    manifest_by_tx_id: dict[str, object],
    engineered_rows_by_tx_id: dict[str, dict[str, str]],
    engineered_feature_names: list[str],
    retrieval_feature_names: tuple[str, ...],
    ratt_module: ModuleType,
    cross_feature_names: tuple[str, ...],
    enrichment_feature_names: tuple[str, ...],
) -> dict[str, int]:
    header = ["tx_id", "timestamp", "is_laundering"]
    header.extend(engineered_feature_names)
    header.extend(["ratt_logit", "ratt_probability", "ratt_gate"])
    header.extend(retrieval_feature_names)
    header.extend(cross_feature_names)
    header.extend(enrichment_feature_names)

    row_count_by_split = {"train": 0, "validation": 0, "test": 0}
    all_rows = list(train_oof_rows) + list(validation_rows) + list(test_rows)
    all_rows.sort(key=lambda item: chronological_sort_key(str(item["tx_id"]), manifest_by_tx_id))

    with output_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(header)
        for row in all_rows:
            tx_id = str(row["tx_id"])
            sample = sample_by_tx_id[tx_id]
            engineered = engineered_rows_by_tx_id[tx_id]
            output_row = [tx_id, row["timestamp"], int(row["label"])]
            output_row.extend(engineered[feature_name] for feature_name in engineered_feature_names)
            output_row.extend(
                [
                    float(row["score"]),
                    float(row["probability"]),
                    float(row["gate"]),
                ]
            )
            retrieval_feature_map = ratt_module.retrieval_feature_value_map(sample.retrieval_summary_values)
            output_row.extend(float(retrieval_feature_map[feature_name]) for feature_name in retrieval_feature_names)
            pair_feature_map = {
                feature_name: float(value)
                for feature_name, value in zip(ratt_module.PAIR_FEATURE_FIELDS, sample.pair_numeric_values)
            }
            pair_advantage = max(
                float(retrieval_feature_map["retrieval_pair_advantage_over_source"]),
                float(retrieval_feature_map["retrieval_pair_advantage_over_analog"]),
            )
            pair_log_prior_tx_count = math.log1p(max(0.0, pair_feature_map["pair__prior_tx_count"]))
            cross_feature_map = {
                "ratt_probability_x_same_pair_hit": float(row["probability"])
                * float(retrieval_feature_map["same_pair__hit_flag"]),
                "ratt_probability_x_same_pair_support_quality": float(row["probability"])
                * float(retrieval_feature_map["same_pair__support_quality"]),
                "ratt_probability_x_retrieval_same_pair_share": float(row["probability"])
                * float(retrieval_feature_map["retrieval_same_pair_share"]),
                "ratt_gate_x_same_pair_hit": float(row["gate"]) * float(retrieval_feature_map["same_pair__hit_flag"]),
                "ratt_gate_x_pair_advantage": float(row["gate"]) * pair_advantage,
                "ratt_probability_x_has_prior_pair": float(row["probability"])
                * pair_feature_map["has_prior_pair"],
                "ratt_logit_x_pair_log_prior_tx_count": float(row["score"]) * pair_log_prior_tx_count,
                "same_pair_hit_x_has_prior_pair": float(retrieval_feature_map["same_pair__hit_flag"])
                * pair_feature_map["has_prior_pair"],
                "same_pair_support_quality_x_pair_log_prior_tx_count": float(
                    retrieval_feature_map["same_pair__support_quality"]
                )
                * pair_log_prior_tx_count,
                "same_pair_mean_recency_score_x_pair_log_prior_tx_count": float(
                    retrieval_feature_map["same_pair__mean_recency_score"]
                )
                * pair_log_prior_tx_count,
            }
            output_row.extend(float(cross_feature_map[feature_name]) for feature_name in cross_feature_names)
            pair_prior_tx_count = float(pair_feature_map["pair__prior_tx_count"])
            enrichment_feature_map = {
                "pair_bucket_is_1": 1.0 if 0.5 <= pair_prior_tx_count < 1.5 else 0.0,
                "pair_bucket_is_2_5": 1.0 if 1.5 <= pair_prior_tx_count <= 5.5 else 0.0,
                "pair_bucket_is_6_20": 1.0 if 5.5 < pair_prior_tx_count <= 20.5 else 0.0,
                "pair_bucket_is_gt20": 1.0 if pair_prior_tx_count > 20.5 else 0.0,
                "pair_log_active_day_count": math.log1p(max(0.0, pair_feature_map["pair__pair_active_day_count"])),
                "pair_log_days_since_first_seen": math.log1p(max(0.0, pair_feature_map["pair__pair_days_since_first_seen"])),
                "pair_days_since_last_activity_capped_30": min(
                    30.0,
                    max(0.0, pair_feature_map["pair__pair_days_since_last_activity"]),
                ),
                "pair_prior_amount_mismatch_fraction": float(pair_feature_map["pair__prior_amount_mismatch_fraction"]),
                "pair_prior_currency_mismatch_fraction": float(pair_feature_map["pair__prior_currency_mismatch_fraction"]),
                "same_pair_available_count": float(retrieval_feature_map["same_pair__available_count"]),
                "same_pair_mean_pair_prior_tx_count": float(retrieval_feature_map["same_pair__mean_pair_prior_tx_count"]),
            }
            output_row.extend(float(enrichment_feature_map[feature_name]) for feature_name in enrichment_feature_names)
            writer.writerow(output_row)
            row_count_by_split[str(row["split_name"])] += 1

    return row_count_by_split


def accumulate_feature_gains(node: object, totals: dict[str, dict[str, float]]) -> None:
    if node.is_leaf:
        return
    split = node.split
    assert split is not None
    totals[split.feature_name]["total_gain"] += float(split.gain)
    totals[split.feature_name]["split_count"] += 1.0
    assert node.left is not None
    assert node.right is not None
    accumulate_feature_gains(node.left, totals)
    accumulate_feature_gains(node.right, totals)


def write_feature_importance_csv(
    trees: list[object],
    feature_specs: dict[str, object],
    output_path: Path,
) -> list[dict[str, object]]:
    totals: dict[str, dict[str, float]] = defaultdict(lambda: {"total_gain": 0.0, "split_count": 0.0})
    for tree in trees:
        accumulate_feature_gains(tree.root, totals)

    rows: list[dict[str, object]] = []
    for feature_name, summary in totals.items():
        split_count = int(summary["split_count"])
        total_gain = float(summary["total_gain"])
        rows.append(
            {
                "feature_name": feature_name,
                "feature_kind": feature_specs[feature_name].kind,
                "split_count": split_count,
                "total_gain": total_gain,
                "average_gain_per_split": (total_gain / split_count) if split_count else 0.0,
            }
        )
    rows.sort(key=lambda item: (-float(item["total_gain"]), item["feature_name"]))

    with output_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["feature_name", "feature_kind", "split_count", "total_gain", "average_gain_per_split"])
        for row in rows:
            writer.writerow(
                [
                    row["feature_name"],
                    row["feature_kind"],
                    row["split_count"],
                    row["total_gain"],
                    row["average_gain_per_split"],
                ]
            )
    return rows


def filter_stacker_input_csv(
    source_path: Path,
    output_path: Path,
    included_tx_ids: set[str],
    gbdt_module: ModuleType,
) -> dict[str, int]:
    counts = {name: 0 for name in gbdt_module.SPLIT_ORDER}
    with source_path.open("r", encoding="utf-8", newline="") as source, output_path.open(
        "w", encoding="utf-8", newline=""
    ) as target:
        reader = csv.DictReader(source)
        assert reader.fieldnames is not None
        writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            if row["tx_id"] not in included_tx_ids:
                continue
            writer.writerow(row)
            split_name = gbdt_module.split_name_from_timestamp(row["timestamp"])
            counts[split_name] += 1
    return counts


def load_exported_prediction_rows(path: Path, split_name: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            rows.append(
                {
                    "tx_id": row["tx_id"],
                    "timestamp": row["timestamp"],
                    "date": row["timestamp"][:10],
                    "split_name": split_name,
                    "label": int(row["label"]),
                    "score": float(row["score"]),
                    "probability": float(row["probability"]),
                }
            )
    return rows


def write_final_prediction_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["tx_id", "timestamp", "label", "score", "probability"])
        for row in sorted(rows, key=lambda item: (-float(item["score"]), str(item["tx_id"]))):
            writer.writerow([row["tx_id"], row["timestamp"], row["label"], row["score"], row["probability"]])


def train_single_stacker(
    *,
    gbdt_module: ModuleType,
    input_path: Path,
    output_dir: Path,
    args: argparse.Namespace,
    random_seed: int,
) -> dict[str, object]:
    fieldnames = gbdt_module.csv_fieldnames(input_path)
    gbdt_forbidden_features = gbdt_module.effective_forbidden_features(
        SimpleNamespace(drop_feature=[], keep_sentinel_recency=False)
    )
    feature_names, numeric_features, categorical_features = gbdt_module.feature_columns_from_header(
        fieldnames=fieldnames,
        forbidden_features=gbdt_forbidden_features,
    )

    split_limits = {name: None for name in gbdt_module.SPLIT_ORDER}
    (
        split_counts,
        split_positive_counts,
        numeric_samples,
        categorical_values,
        _fieldnames,
    ) = gbdt_module.initial_pass(
        input_path=input_path,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        split_limits=split_limits,
        bin_sample_rows=args.stacker_bin_sample_rows,
    )
    feature_specs = gbdt_module.build_feature_specs(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        numeric_samples=numeric_samples,
        categorical_values=categorical_values,
        num_bins=args.stacker_num_bins,
    )
    feature_arrays, labels = gbdt_module.prepare_training_arrays(
        input_path=input_path,
        feature_names=feature_names,
        feature_specs=feature_specs,
        train_limit=None,
    )
    base_score, trees, train_logloss = gbdt_module.train_model(
        labels=labels,
        feature_arrays=feature_arrays,
        feature_specs=feature_specs,
        feature_names=feature_names,
        num_estimators=args.stacker_num_estimators,
        max_depth=args.stacker_max_depth,
        learning_rate=args.stacker_learning_rate,
        l2_regularization=args.stacker_l2_regularization,
        train_subsample_size=args.stacker_train_subsample_size,
        feature_subsample_size=args.stacker_feature_subsample_size,
        random_seed=random_seed,
    )

    with tempfile.TemporaryDirectory(prefix="fd_ratt_gbdt_predictions_") as temp_dir:
        prediction_database_path = Path(temp_dir) / "predictions.sqlite"
        connection = gbdt_module.create_prediction_database(prediction_database_path)
        try:
            gbdt_module.populate_prediction_database(
                input_path=input_path,
                connection=connection,
                base_score=base_score,
                trees=trees,
                split_limits=split_limits,
            )
            stacker_metrics = gbdt_module.compute_metrics(
                connection=connection,
                save_predictions=False,
                output_dir=output_dir,
            )
            gbdt_module.export_prediction_csv(connection, "validation", output_dir / "final_validation_predictions.csv")
            gbdt_module.export_prediction_csv(connection, "test", output_dir / "final_test_predictions.csv")
        finally:
            connection.close()

    feature_importance_rows = write_feature_importance_csv(
        trees=trees,
        feature_specs=feature_specs,
        output_path=output_dir / "feature_importance_or_gain.csv",
    )
    model_args = SimpleNamespace(
        input=input_path,
        num_estimators=args.stacker_num_estimators,
        max_depth=args.stacker_max_depth,
        learning_rate=args.stacker_learning_rate,
        l2_regularization=args.stacker_l2_regularization,
        num_bins=args.stacker_num_bins,
        bin_sample_rows=args.stacker_bin_sample_rows,
        train_subsample_size=args.stacker_train_subsample_size,
        feature_subsample_size=args.stacker_feature_subsample_size,
        random_seed=random_seed,
        train_limit=None,
        validation_limit=None,
        test_limit=None,
        anomaly_holdout_limit=None,
        drop_feature=[],
        keep_sentinel_recency=False,
    )
    model_json = gbdt_module.model_json(
        base_score=base_score,
        trees=trees,
        feature_names=feature_names,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        feature_specs=feature_specs,
        args=model_args,
        forbidden_features=gbdt_forbidden_features,
    )
    return {
        "feature_names": feature_names,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "feature_specs": feature_specs,
        "split_counts": split_counts,
        "split_positive_counts": split_positive_counts,
        "train_logloss": train_logloss,
        "base_score": base_score,
        "trees": trees,
        "metrics": stacker_metrics,
        "model_json": model_json,
        "feature_importance_rows": feature_importance_rows,
    }


def main() -> None:
    args = parse_args()
    if args.strict_no_transaction_categories:
        args.no_transaction_categories = True

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    require_file(args.benchmark_dir / "shared_sample_manifest.csv")
    require_file(args.retrieval_index_dir / "episodes.csv")
    require_file(args.engineered_input)
    require_file(RATT_SCRIPT_PATH)
    require_file(GBDT_SCRIPT_PATH)

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_impl")
    gbdt_module = load_module(GBDT_SCRIPT_PATH, "gbdt_baseline_impl")
    ratt_module.require_torch()

    tx_numeric_fields, tx_categorical_fields = ratt_module.drop_tx_categories_if_requested(args)
    if args.retrieval_only_weak_control:
        tx_categorical_fields = ()
    _rows_by_split, manifest_by_tx_id = ratt_module.load_manifest(args.benchmark_dir)
    local_dynamic_rows = ratt_module.load_local_dynamic_rows(args.benchmark_dir, manifest_by_tx_id)

    print("Pass 1/3: loading sampled base query rows...")
    base_queries, relevant_pair_keys, relevant_source_keys, relevant_analog_buckets = ratt_module.build_base_query_rows(
        args.retrieval_index_dir,
        manifest_by_tx_id,
        local_dynamic_rows,
        tx_numeric_fields,
        tx_categorical_fields,
    )

    print("Pass 2/3: building deterministic retrieval summaries for sampled rows...")
    split_samples, retrieval_diagnostics = ratt_module.build_query_samples_and_diagnostics(
        retrieval_index_dir=args.retrieval_index_dir,
        base_queries=base_queries,
        relevant_pair_keys=relevant_pair_keys,
        relevant_source_keys=relevant_source_keys,
        relevant_analog_buckets=relevant_analog_buckets,
        tier_caps={
            "same_pair": args.same_pair_k,
            "same_source": args.same_source_k,
            "analog": args.analog_k,
        },
        history_caps={
            "same_pair": args.same_pair_history_cap,
            "same_source": args.same_source_history_cap,
            "analog": args.analog_history_cap,
        },
        use_tx_categories=not args.no_transaction_categories,
    )

    sample_by_tx_id = {
        sample.tx_id: sample
        for split_name in SPLIT_ORDER
        for sample in split_samples[split_name]
    }
    for split_name in SPLIT_ORDER:
        split_samples[split_name] = sort_samples_chronologically(split_samples[split_name], manifest_by_tx_id)
    scorer_split_samples = (
        transform_split_samples_for_retrieval_only(split_samples, ratt_module)
        if args.retrieval_only_weak_control
        else split_samples
    )
    cross_feature_names = BASE_STACKER_CROSS_FEATURE_NAMES + (
        PAIR_ACTIVE_STACKER_CROSS_FEATURE_NAMES if args.pair_active_interactions else ()
    )
    enrichment_feature_names = PAIR_ACTIVE_ENRICHMENT_FEATURE_NAMES if args.pair_active_enrichment else ()

    print("Pass 3/3: generating chronologically safe OOF RATT predictions...")
    folds, warmup_samples = build_oof_schedule(
        scorer_split_samples["train"],
        manifest_by_tx_id,
        num_blocks=args.num_oof_blocks,
        warmup_blocks=args.warmup_blocks,
    )
    warmup_tx_ids = {sample.tx_id for sample in warmup_samples}

    fold_schedule_payload: dict[str, object] = {
        "benchmark_scope": args.benchmark_scope,
        "num_oof_blocks": args.num_oof_blocks,
        "warmup_blocks": args.warmup_blocks,
        "warmup_row_count": len(warmup_samples),
        "warmup_positive_count": positive_count(warmup_samples),
        "folds": [],
    }

    oof_rows: list[dict[str, object]] = []
    fold_training_summaries: list[dict[str, object]] = []
    fold_dir = output_dir / "fold_predictions"
    fold_dir.mkdir(parents=True, exist_ok=True)

    for fold in folds:
        fold_fit_samples, fold_selection_samples = split_for_selection(
            fold["train_samples"],
            selection_fraction=args.selection_fraction,
            selection_min_rows=args.selection_min_rows,
        )
        _model, predictions_by_split, gates_by_split, training_summary = train_ratt_model(
            ratt_module=ratt_module,
            args=args,
            tx_categorical_fields=tx_categorical_fields,
            fit_samples=fold_fit_samples,
            selection_samples=fold_selection_samples,
            predict_split_map={"holdout": fold["holdout_samples"]},
            seed_offset=int(fold["fold_index"]),
        )
        holdout_rows = prediction_rows_with_gates(
            predictions_by_split["holdout"],
            gates_by_split["holdout"],
            split_name="train",
        )
        oof_rows.extend(holdout_rows)
        fold_training_summaries.extend(training_summary)
        write_prediction_csv(holdout_rows, fold_dir / f"fold_{int(fold['fold_index']):02d}_holdout_predictions.csv")

        fold_schedule_payload["folds"].append(
            {
                "fold_index": int(fold["fold_index"]),
                "holdout_block_index": int(fold["holdout_block_index"]),
                "train_row_count": len(fold["train_samples"]),
                "train_positive_count": positive_count(fold["train_samples"]),
                "selection_row_count": len(fold_selection_samples),
                "selection_positive_count": positive_count(fold_selection_samples),
                "holdout_row_count": len(fold["holdout_samples"]),
                "holdout_positive_count": positive_count(fold["holdout_samples"]),
                "holdout_date_min": fold["holdout_samples"][0].date,
                "holdout_date_max": fold["holdout_samples"][-1].date,
            }
        )

    if not oof_rows:
        raise ValueError("No OOF rows were produced.")
    oof_tx_ids = [str(row["tx_id"]) for row in oof_rows]
    if len(oof_tx_ids) != len(set(oof_tx_ids)):
        raise ValueError("A train tx_id received multiple OOF RATT predictions.")

    print("Training full-train RATT scorer for validation and test...")
    full_fit_samples, full_selection_samples = split_for_selection(
        scorer_split_samples["train"],
        selection_fraction=args.selection_fraction,
        selection_min_rows=args.selection_min_rows,
    )
    (
        _full_model,
        full_predictions_by_split,
        full_gates_by_split,
        full_training_summary,
    ) = train_ratt_model(
        ratt_module=ratt_module,
        args=args,
        tx_categorical_fields=tx_categorical_fields,
        fit_samples=full_fit_samples,
        selection_samples=full_selection_samples,
        predict_split_map={
            "validation": scorer_split_samples["validation"],
            "test": scorer_split_samples["test"],
        },
        seed_offset=1000,
    )

    validation_rows = prediction_rows_with_gates(
        full_predictions_by_split["validation"],
        full_gates_by_split["validation"],
        split_name="validation",
    )
    test_rows = prediction_rows_with_gates(
        full_predictions_by_split["test"],
        full_gates_by_split["test"],
        split_name="test",
    )

    write_prediction_csv(oof_rows, output_dir / "oof_ratt_train_predictions.csv")
    write_prediction_csv(validation_rows, output_dir / "validation_ratt_predictions.csv")
    write_prediction_csv(test_rows, output_dir / "test_ratt_predictions.csv")

    direct_ratt_metrics = {
        "train_oof": ratt_module.metrics_from_predictions(
            [
                ratt_module.MetricPrediction(
                    tx_id=row["tx_id"],
                    timestamp=row["timestamp"],
                    date=row["date"],
                    label=int(row["label"]),
                    score=float(row["score"]),
                    probability=float(row["probability"]),
                )
                for row in oof_rows
            ]
        ),
        "validation": ratt_module.metrics_from_predictions(full_predictions_by_split["validation"]),
        "test": ratt_module.metrics_from_predictions(full_predictions_by_split["test"]),
    }

    stacker_tx_ids = {str(row["tx_id"]) for row in oof_rows + validation_rows + test_rows}
    print("Loading engineered feature rows for stacker inputs...")
    stacker_dropped_features = (
        TRANSACTION_CATEGORY_FEATURE_NAMES if args.strict_no_transaction_categories else ()
    )
    if args.no_engineered_features_in_stacker:
        engineered_rows_by_tx_id = {tx_id: {} for tx_id in stacker_tx_ids}
        engineered_feature_names = []
        forbidden_features = set()
    else:
        engineered_rows_by_tx_id, engineered_feature_names, forbidden_features = load_engineered_feature_rows(
            args.engineered_input,
            gbdt_module,
            stacker_tx_ids,
            drop_features=stacker_dropped_features,
        )

    if args.write_stacker_input:
        stacker_input_path = output_dir / "stacker_input.csv"
        stacker_input_context = None
    else:
        stacker_input_context = tempfile.TemporaryDirectory(prefix="fd_ratt_gbdt_stacker_")
        stacker_input_path = Path(stacker_input_context.name) / "stacker_input.csv"

    stacker_input_counts = write_stacker_input_csv(
        output_path=stacker_input_path,
        train_oof_rows=oof_rows,
        validation_rows=validation_rows,
        test_rows=test_rows,
        sample_by_tx_id=sample_by_tx_id,
        manifest_by_tx_id=manifest_by_tx_id,
        engineered_rows_by_tx_id=engineered_rows_by_tx_id,
        engineered_feature_names=engineered_feature_names,
        retrieval_feature_names=ratt_module.STACKER_RETRIEVAL_FEATURE_FIELDS,
        ratt_module=ratt_module,
        cross_feature_names=cross_feature_names,
        enrichment_feature_names=enrichment_feature_names,
    )

    print("Training GBDT stacker...")
    routed_stacker_summaries: list[dict[str, object]] = []
    if args.pair_active_routing:
        has_prior_pair_idx = ratt_module.PAIR_FEATURE_FIELDS.index("has_prior_pair")
        pair_active_tx_ids = {
            tx_id
            for tx_id in stacker_tx_ids
            if float(sample_by_tx_id[tx_id].pair_numeric_values[has_prior_pair_idx]) >= 0.5
        }
        route_configs = (
            ("no_prior_pair", stacker_tx_ids - pair_active_tx_ids),
            ("has_prior_pair", pair_active_tx_ids),
        )
        route_parent_dir = output_dir / "route_models"
        route_parent_dir.mkdir(parents=True, exist_ok=True)
        if args.write_stacker_input:
            route_input_dir = output_dir / "route_inputs"
            route_input_dir.mkdir(parents=True, exist_ok=True)
        else:
            assert stacker_input_context is not None
            route_input_dir = Path(stacker_input_context.name)

        merged_predictions_by_split: dict[str, list[dict[str, object]]] = {"validation": [], "test": []}
        combined_feature_importance_rows: list[dict[str, object]] = []
        route_models: list[dict[str, object]] = []
        unique_feature_names: set[str] = set()
        split_counts = {name: 0 for name in gbdt_module.SPLIT_ORDER}
        split_positive_counts = {name: 0 for name in gbdt_module.SPLIT_ORDER}
        total_tree_count = 0
        total_split_count = 0
        total_leaf_count = 0
        train_logloss: dict[str, float | None] = {}

        for route_index, (route_name, route_tx_ids) in enumerate(route_configs):
            route_input_path = route_input_dir / f"stacker_input_{route_name}.csv"
            route_row_counts = filter_stacker_input_csv(
                source_path=stacker_input_path,
                output_path=route_input_path,
                included_tx_ids=route_tx_ids,
                gbdt_module=gbdt_module,
            )
            route_output_dir = route_parent_dir / route_name
            route_output_dir.mkdir(parents=True, exist_ok=True)
            route_result = train_single_stacker(
                gbdt_module=gbdt_module,
                input_path=route_input_path,
                output_dir=route_output_dir,
                args=args,
                random_seed=args.random_seed + (route_index * 10_000),
            )
            for split_name in gbdt_module.SPLIT_ORDER:
                split_counts[split_name] += int(route_result["split_counts"][split_name])
                split_positive_counts[split_name] += int(route_result["split_positive_counts"][split_name])
            total_tree_count += len(route_result["trees"])
            total_split_count += sum(tree.split_count for tree in route_result["trees"])
            total_leaf_count += sum(tree.leaf_count for tree in route_result["trees"])
            unique_feature_names.update(str(name) for name in route_result["feature_names"])
            train_logloss[route_name] = route_result["train_logloss"]

            for split_name in ("validation", "test"):
                merged_predictions_by_split[split_name].extend(
                    load_exported_prediction_rows(route_output_dir / f"final_{split_name}_predictions.csv", split_name)
                )
            for row in route_result["feature_importance_rows"]:
                combined_feature_importance_rows.append({"route_name": route_name, **row})
            route_model = dict(route_result["model_json"])
            route_model["route_name"] = route_name
            route_model["route_row_counts"] = route_row_counts
            route_models.append(route_model)
            routed_stacker_summaries.append(
                {
                    "route_name": route_name,
                    "route_row_counts": route_row_counts,
                    "split_counts_after_limits": route_result["split_counts"],
                    "split_positive_counts_after_limits": route_result["split_positive_counts"],
                    "train_logloss": route_result["train_logloss"],
                    "stacker_metrics": route_result["metrics"],
                    "feature_count": len(route_result["feature_names"]),
                    "top_feature_gains": route_result["feature_importance_rows"][:10],
                }
            )
            (route_output_dir / "stacker_metrics.json").write_text(
                json.dumps(route_result["metrics"], indent=2) + "\n",
                encoding="utf-8",
            )
            (route_output_dir / "model.json").write_text(
                json.dumps(route_model, indent=2) + "\n",
                encoding="utf-8",
            )

        for split_name, expected_rows in (
            ("validation", len(validation_rows)),
            ("test", len(test_rows)),
        ):
            split_tx_ids = [str(row["tx_id"]) for row in merged_predictions_by_split[split_name]]
            if len(split_tx_ids) != expected_rows:
                raise ValueError(
                    f"Routed stacker {split_name} predictions cover {len(split_tx_ids)} rows, expected {expected_rows}."
                )
            if len(split_tx_ids) != len(set(split_tx_ids)):
                raise ValueError(f"Routed stacker produced duplicate {split_name} tx_ids.")

        write_final_prediction_csv(merged_predictions_by_split["validation"], output_dir / "final_validation_predictions.csv")
        write_final_prediction_csv(merged_predictions_by_split["test"], output_dir / "final_test_predictions.csv")

        merged_metric_predictions = {
            split_name: [
                ratt_module.MetricPrediction(
                    tx_id=str(row["tx_id"]),
                    timestamp=str(row["timestamp"]),
                    date=str(row["date"]),
                    label=int(row["label"]),
                    score=float(row["score"]),
                    probability=float(row["probability"]),
                )
                for row in merged_predictions_by_split[split_name]
            ]
            for split_name in ("validation", "test")
        }
        stacker_metrics = ratt_module.compute_metrics(
            split_predictions=merged_metric_predictions,
            output_dir=output_dir,
            save_predictions=False,
            include_train=False,
        )

        with (output_dir / "feature_importance_or_gain.csv").open("w", encoding="utf-8", newline="") as target:
            writer = csv.writer(target)
            writer.writerow(
                ["route_name", "feature_name", "feature_kind", "split_count", "total_gain", "average_gain_per_split"]
            )
            for row in sorted(
                combined_feature_importance_rows,
                key=lambda item: (str(item["route_name"]), -float(item["total_gain"]), str(item["feature_name"])),
            ):
                writer.writerow(
                    [
                        row["route_name"],
                        row["feature_name"],
                        row["feature_kind"],
                        row["split_count"],
                        row["total_gain"],
                        row["average_gain_per_split"],
                    ]
                )

        feature_importance_rows = combined_feature_importance_rows
        feature_names = sorted(unique_feature_names)
        stacker_model = {
            "model_type": "ratt_gbdt_stacker_v1_routed",
            "pair_active_routing": True,
            "route_definitions": [
                {"route_name": "no_prior_pair", "predicate": "has_prior_pair < 0.5"},
                {"route_name": "has_prior_pair", "predicate": "has_prior_pair >= 0.5"},
            ],
            "route_models": route_models,
        }
        stacker_tree_count = total_tree_count
        stacker_total_split_count = total_split_count
        stacker_total_leaf_count = total_leaf_count
        stacker_feature_count = len(feature_names)
        top_feature_gains_summary = feature_importance_rows[:20]
    else:
        single_stacker_result = train_single_stacker(
            gbdt_module=gbdt_module,
            input_path=stacker_input_path,
            output_dir=output_dir,
            args=args,
            random_seed=args.random_seed,
        )
        feature_importance_rows = single_stacker_result["feature_importance_rows"]
        feature_names = list(single_stacker_result["feature_names"])
        split_counts = dict(single_stacker_result["split_counts"])
        split_positive_counts = dict(single_stacker_result["split_positive_counts"])
        train_logloss = single_stacker_result["train_logloss"]
        stacker_metrics = single_stacker_result["metrics"]
        stacker_model = dict(single_stacker_result["model_json"])
        stacker_tree_count = len(single_stacker_result["trees"])
        stacker_total_split_count = sum(tree.split_count for tree in single_stacker_result["trees"])
        stacker_total_leaf_count = sum(tree.leaf_count for tree in single_stacker_result["trees"])
        stacker_feature_count = len(feature_names)
        top_feature_gains_summary = feature_importance_rows[:20]
    stacker_model["model_type"] = (
        "ratt_gbdt_stacker_v1_routed" if args.pair_active_routing else "ratt_gbdt_stacker_v1"
    )
    stacker_model["script"] = SCRIPT_NAME
    stacker_model["benchmark_scope"] = args.benchmark_scope
    stacker_model["benchmark_dir"] = str(args.benchmark_dir)
    stacker_model["retrieval_index_dir"] = str(args.retrieval_index_dir)
    stacker_model["engineered_input"] = str(args.engineered_input)
    stacker_model["retrieval_only_weak_control"] = args.retrieval_only_weak_control
    stacker_model["no_engineered_features_in_stacker"] = args.no_engineered_features_in_stacker
    stacker_model["no_transaction_categories"] = args.no_transaction_categories
    stacker_model["strict_no_transaction_categories"] = args.strict_no_transaction_categories
    stacker_model["stacker_dropped_features"] = list(stacker_dropped_features)
    stacker_model["pair_active_interactions"] = args.pair_active_interactions
    stacker_model["pair_active_routing"] = args.pair_active_routing
    stacker_model["pair_active_enrichment"] = args.pair_active_enrichment
    stacker_model["tier_caps"] = {
        "same_pair": args.same_pair_k,
        "same_source": args.same_source_k,
        "analog": args.analog_k,
    }
    stacker_model["history_caps"] = {
        "same_pair": args.same_pair_history_cap,
        "same_source": args.same_source_history_cap,
        "analog": args.analog_history_cap,
    }
    stacker_model["stacker_retrieval_feature_names"] = list(ratt_module.STACKER_RETRIEVAL_FEATURE_FIELDS)
    stacker_model["stacker_cross_feature_names"] = list(cross_feature_names)
    stacker_model["stacker_pair_active_enrichment_feature_names"] = list(enrichment_feature_names)
    stacker_model["ratt_model_params"] = {
        "hidden_dim": args.hidden_dim,
        "scorer_hidden_dim": args.scorer_hidden_dim,
        "dropout": args.dropout,
        "retrieval_gate_cap": args.retrieval_gate_cap,
        "retrieval_delta_scale": args.retrieval_delta_scale,
        "local_loss_weight": args.local_loss_weight,
        "local_warmup_epochs": args.local_warmup_epochs,
        "retrieval_ramp_epochs": args.retrieval_ramp_epochs,
        "epochs": args.ratt_epochs,
        "learning_rate": args.ratt_learning_rate,
        "weight_decay": args.ratt_weight_decay,
        "batch_size": args.ratt_batch_size,
        "eval_batch_size": args.ratt_eval_batch_size,
        "patience": args.ratt_patience,
    }
    stacker_model["oof_policy"] = {
        "policy": "expanding_contiguous_blocks_with_warmup_prefix",
        "num_oof_blocks": args.num_oof_blocks,
        "warmup_blocks": args.warmup_blocks,
        "warmup_row_count": len(warmup_samples),
    }

    run_summary = {
        "benchmark_scope": args.benchmark_scope,
        "benchmark_dir": str(args.benchmark_dir),
        "retrieval_index_dir": str(args.retrieval_index_dir),
        "engineered_input": str(args.engineered_input),
        "warmup_row_count": len(warmup_samples),
        "warmup_positive_count": positive_count(warmup_samples),
        "oof_row_count": len(oof_rows),
        "oof_positive_count": sum(int(row["label"]) for row in oof_rows),
        "oof_missing_row_count": len(warmup_samples),
        "split_row_counts": stacker_input_counts,
        "stacker_split_counts_after_limits": split_counts,
        "stacker_positive_counts_after_limits": split_positive_counts,
        "stacker_train_logloss": train_logloss,
        "stacker_tree_count": stacker_tree_count,
        "stacker_total_split_count": stacker_total_split_count,
        "stacker_total_leaf_count": stacker_total_leaf_count,
        "fold_training_summaries": fold_training_summaries,
        "full_train_ratt_training_summary": full_training_summary,
        "stacker_feature_count": stacker_feature_count,
        "retrieval_only_weak_control": args.retrieval_only_weak_control,
        "no_engineered_features_in_stacker": args.no_engineered_features_in_stacker,
        "no_transaction_categories": args.no_transaction_categories,
        "strict_no_transaction_categories": args.strict_no_transaction_categories,
        "stacker_dropped_features": list(stacker_dropped_features),
        "stacker_engineered_feature_count": len(engineered_feature_names),
        "pair_active_interactions": args.pair_active_interactions,
        "pair_active_routing": args.pair_active_routing,
        "pair_active_enrichment": args.pair_active_enrichment,
        "routed_stacker_summaries": routed_stacker_summaries,
        "ratt_model_params": stacker_model["ratt_model_params"],
        "tier_caps": {
            "same_pair": args.same_pair_k,
            "same_source": args.same_source_k,
            "analog": args.analog_k,
        },
        "history_caps": {
            "same_pair": args.same_pair_history_cap,
            "same_source": args.same_source_history_cap,
            "analog": args.analog_history_cap,
        },
        "stacker_retrieval_feature_count": len(ratt_module.STACKER_RETRIEVAL_FEATURE_FIELDS),
        "stacker_retrieval_feature_names": list(ratt_module.STACKER_RETRIEVAL_FEATURE_FIELDS),
        "stacker_cross_feature_names": list(cross_feature_names),
        "stacker_pair_active_enrichment_feature_names": list(enrichment_feature_names),
        "top_feature_gains": top_feature_gains_summary,
        "warmup_tx_id_sample": sorted(warmup_tx_ids)[:25],
    }

    (output_dir / "oof_fold_schedule.json").write_text(
        json.dumps(fold_schedule_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "ratt_metrics.json").write_text(
        json.dumps(direct_ratt_metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "retrieval_diagnostics.json").write_text(
        json.dumps(retrieval_diagnostics, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "stacker_metrics.json").write_text(
        json.dumps(stacker_metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "model.json").write_text(
        json.dumps(stacker_model, indent=2) + "\n",
        encoding="utf-8",
    )

    if stacker_input_context is not None:
        stacker_input_context.cleanup()

    print("")
    print("RATT + GBDT stacker training completed.")
    print(f"Output dir: {output_dir}")
    print(f"OOF train rows: {len(oof_rows)}")
    print(f"Warmup rows excluded from stacker train: {len(warmup_samples)}")
    if "validation" in stacker_metrics and "test" in stacker_metrics:
        print(
            f"Stacker validation AP: {stacker_metrics['validation']['average_precision']} | "
            f"Stacker test AP: {stacker_metrics['test']['average_precision']}"
        )


if __name__ == "__main__":
    main()
