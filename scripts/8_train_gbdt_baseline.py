from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sqlite3
import tempfile
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


"""
Train the first transaction-level baseline under the locked training contract.

This script deliberately avoids third-party ML dependencies because the current
project environment only guarantees the Python standard library. The model is a
small pure-Python gradient-boosted decision-tree classifier:

- binary target: `is_laundering`
- fixed chronological train/validation/test/anomaly-holdout splits
- fixed feature allow/deny rules taken from the README contract
- stochastic boosting with row and feature subsampling
- dependency-free metrics and artifact export

The implementation is intentionally modest rather than maximal. The goal is a
reproducible baseline that respects the project's time-safety decisions and can
run locally without depending on scikit-learn, XGBoost, or LightGBM. The
learner fits small gradient-boosted binary trees rather than just depth-1
stumps so interaction structure can be represented more faithfully.
"""


INPUT_PATH = Path("data/6_engineered_features/transaction_features_engineered.csv")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/gbdt_baseline")

LABEL_COLUMN = "is_laundering"
CATEGORICAL_FEATURES = (
    "payment_format",
    "payment_currency",
    "receiving_currency",
)
BASE_FORBIDDEN_FEATURES = {
    LABEL_COLUMN,
    "tx_id",
    "dataset_split",
    "from_bank_id",
    "from_account_number",
    "to_bank_id",
    "to_account_number",
    "timestamp",
    "row_number",
    "day_index",
}
SENTINEL_RECENCY_FEATURES = {
    "source_prior_outbound_seconds_since_previous_tx",
    "target_prior_inbound_seconds_since_previous_tx",
    "bank_pair_prior_seconds_since_previous_tx",
}
SPLIT_ORDER = (
    "train",
    "validation",
    "test",
    "anomaly_holdout",
)
SPLIT_DATE_RANGES = {
    "train": ("2022-09-01", "2022-09-06"),
    "validation": ("2022-09-07", "2022-09-08"),
    "test": ("2022-09-09", "2022-09-10"),
    "anomaly_holdout": ("2022-09-11", "2022-09-18"),
}
ALERT_RATES = (0.001, 0.005, 0.01)


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: str
    thresholds: tuple[float, ...] = ()
    categories: tuple[str, ...] = ()

    @property
    def code_count(self) -> int:
        if self.kind == "numeric":
            return len(self.thresholds) + 1
        if self.kind == "categorical":
            return len(self.categories)
        raise ValueError(f"Unexpected feature kind: {self.kind!r}")


@dataclass(frozen=True)
class SplitRule:
    feature_name: str
    feature_kind: str
    split_code: int
    threshold_value: float | None
    category_value: str | None
    gain: float

    def goes_left_code(self, code: int) -> bool:
        if self.feature_kind == "numeric":
            return code <= self.split_code
        return code == self.split_code

    def goes_left_row(self, row: dict[str, str]) -> bool:
        raw_value = row[self.feature_name]
        if self.feature_kind == "numeric":
            assert self.threshold_value is not None
            return float(raw_value) <= self.threshold_value
        assert self.category_value is not None
        return raw_value == self.category_value


@dataclass(frozen=True)
class TreeNode:
    sample_count: int
    gradient_sum: float
    hessian_sum: float
    leaf_value: float | None = None
    split: SplitRule | None = None
    left: TreeNode | None = None
    right: TreeNode | None = None

    @property
    def is_leaf(self) -> bool:
        return self.split is None


@dataclass(frozen=True)
class BoostedTree:
    root: TreeNode
    max_depth: int
    total_gain: float
    split_count: int
    leaf_count: int

    def apply_row(self, row: dict[str, str]) -> float:
        node = self.root
        while not node.is_leaf:
            assert node.split is not None
            if node.split.goes_left_row(row):
                assert node.left is not None
                node = node.left
            else:
                assert node.right is not None
                node = node.right
        assert node.leaf_value is not None
        return node.leaf_value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the first transaction-level gradient-boosted baseline under the locked contract."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT_PATH,
        help="Path to the engineered transaction feature CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where model artifacts and metrics should be written.",
    )
    parser.add_argument(
        "--num-estimators",
        type=int,
        default=20,
        help="How many boosting rounds to run.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=2,
        help="Maximum split depth for each boosted tree. Use 1 to recover decision stumps.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.2,
        help="Shrinkage applied to each tree leaf value.",
    )
    parser.add_argument(
        "--l2-regularization",
        type=float,
        default=1.0,
        help="L2 term added to Newton-style leaf updates.",
    )
    parser.add_argument(
        "--num-bins",
        type=int,
        default=32,
        help="Maximum number of histogram bins used for numeric features.",
    )
    parser.add_argument(
        "--bin-sample-rows",
        type=int,
        default=50_000,
        help="How many early training rows to sample when building numeric thresholds.",
    )
    parser.add_argument(
        "--train-subsample-size",
        type=int,
        default=250_000,
        help="How many training rows to sample per boosting round when searching for the next tree.",
    )
    parser.add_argument(
        "--feature-subsample-size",
        type=int,
        default=None,
        help=(
            "How many candidate features to evaluate per boosting round. "
            "Defaults to all allowed features so wider tables are not penalized."
        ),
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=2026,
        help="Random seed used for deterministic subsampling.",
    )
    parser.add_argument(
        "--train-limit",
        type=int,
        default=None,
        help="Optional cap on training rows for a smoke run.",
    )
    parser.add_argument(
        "--validation-limit",
        type=int,
        default=None,
        help="Optional cap on validation rows for a smoke run.",
    )
    parser.add_argument(
        "--test-limit",
        type=int,
        default=None,
        help="Optional cap on test rows for a smoke run.",
    )
    parser.add_argument(
        "--anomaly-holdout-limit",
        type=int,
        default=None,
        help="Optional cap on anomaly-holdout rows for a smoke run.",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Export per-split prediction CSVs for validation, test, and anomaly holdout.",
    )
    parser.add_argument(
        "--drop-feature",
        action="append",
        default=[],
        help=(
            "Drop an additional feature column by name. "
            "Repeat this flag to define a reproducible ablation."
        ),
    )
    parser.add_argument(
        "--keep-sentinel-recency",
        action="store_true",
        help=(
            "Keep the original sentinel-style recency columns. "
            "This is useful for extracted-table comparisons where the cleaned engineered replacements do not exist."
        ),
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file is missing: {path}")


def csv_fieldnames(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"Input file has no header row: {path}")
        return list(reader.fieldnames)


def split_name_from_timestamp(raw_timestamp: str) -> str:
    date = raw_timestamp[:10]
    if date <= "2022-09-06":
        return "train"
    if date <= "2022-09-08":
        return "validation"
    if date <= "2022-09-10":
        return "test"
    return "anomaly_holdout"


def split_limits_from_args(args: argparse.Namespace) -> dict[str, int | None]:
    return {
        "train": args.train_limit,
        "validation": args.validation_limit,
        "test": args.test_limit,
        "anomaly_holdout": args.anomaly_holdout_limit,
    }


def effective_forbidden_features(args: argparse.Namespace) -> set[str]:
    forbidden = set(BASE_FORBIDDEN_FEATURES)
    if not args.keep_sentinel_recency:
        forbidden.update(SENTINEL_RECENCY_FEATURES)

    for feature_name in args.drop_feature:
        forbidden.add(feature_name)

    return forbidden


def validate_requested_drops(fieldnames: list[str], args: argparse.Namespace) -> None:
    available = set(fieldnames)
    missing = sorted(feature_name for feature_name in args.drop_feature if feature_name not in available)
    if missing:
        raise ValueError(
            "Requested dropped features were not found in the input header: " + ", ".join(missing)
        )


def feature_columns_from_header(
    fieldnames: list[str],
    forbidden_features: set[str],
) -> tuple[list[str], list[str], list[str]]:
    allowed = [name for name in fieldnames if name not in forbidden_features]
    categorical = [name for name in allowed if name in CATEGORICAL_FEATURES]
    numeric = [name for name in allowed if name not in CATEGORICAL_FEATURES]
    return allowed, numeric, categorical


def clamp_probability(value: float) -> float:
    return min(max(value, 1e-15), 1.0 - 1e-15)


def sigmoid(score: float) -> float:
    if score >= 0:
        exp_term = math.exp(-score)
        return 1.0 / (1.0 + exp_term)
    exp_term = math.exp(score)
    return exp_term / (1.0 + exp_term)


def logit(probability: float) -> float:
    probability = clamp_probability(probability)
    return math.log(probability / (1.0 - probability))


def logloss_from_scores(scores: array, labels: bytearray) -> float:
    total = 0.0
    for score, label in zip(scores, labels):
        probability = clamp_probability(sigmoid(score))
        if label:
            total -= math.log(probability)
        else:
            total -= math.log(1.0 - probability)
    return total / len(labels)


def gain_from_sums(
    total_gradient: float,
    total_hessian: float,
    left_gradient: float,
    left_hessian: float,
    right_gradient: float,
    right_hessian: float,
    l2_regularization: float,
) -> float:
    if left_hessian <= 0.0 or right_hessian <= 0.0:
        return float("-inf")
    parent = (total_gradient * total_gradient) / (total_hessian + l2_regularization)
    left = (left_gradient * left_gradient) / (left_hessian + l2_regularization)
    right = (right_gradient * right_gradient) / (right_hessian + l2_regularization)
    return left + right - parent


def midpoint(left: float, right: float) -> float:
    return left + ((right - left) / 2.0)


def numeric_thresholds_from_samples(samples: list[float], num_bins: int) -> tuple[float, ...]:
    unique_values = sorted(set(samples))
    if len(unique_values) <= 1:
        return ()

    if len(unique_values) <= num_bins:
        thresholds = [midpoint(unique_values[index], unique_values[index + 1]) for index in range(len(unique_values) - 1)]
        return tuple(thresholds)

    thresholds: list[float] = []
    previous: float | None = None
    for quantile_index in range(1, num_bins):
        sample_index = int((len(unique_values) - 1) * quantile_index / num_bins)
        threshold = unique_values[sample_index]
        if previous is None or threshold > previous:
            thresholds.append(threshold)
            previous = threshold
    return tuple(thresholds)


def numeric_code(raw_value: str, thresholds: tuple[float, ...]) -> int:
    value = float(raw_value)
    for index, threshold in enumerate(thresholds):
        if value <= threshold:
            return index
    return len(thresholds)


def categorical_code(raw_value: str, categories: tuple[str, ...]) -> int:
    for index, category in enumerate(categories):
        if raw_value == category:
            return index
    return len(categories)


def initial_pass(
    input_path: Path,
    numeric_features: list[str],
    categorical_features: list[str],
    split_limits: dict[str, int | None],
    bin_sample_rows: int,
) -> tuple[dict[str, int], dict[str, int], dict[str, list[float]], dict[str, set[str]], list[str]]:
    split_counts = {name: 0 for name in SPLIT_ORDER}
    split_positive_counts = {name: 0 for name in SPLIT_ORDER}
    numeric_samples = {name: [] for name in numeric_features}
    categorical_values = {name: set() for name in categorical_features}
    sampled_train_rows = 0

    with input_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"Input file has no header row: {input_path}")
        fieldnames = list(reader.fieldnames)

        for row in reader:
            split = split_name_from_timestamp(row["timestamp"])
            limit = split_limits[split]
            if limit is not None and split_counts[split] >= limit:
                continue

            split_counts[split] += 1
            split_positive_counts[split] += int(row[LABEL_COLUMN])

            if split == "train":
                for feature_name in categorical_features:
                    categorical_values[feature_name].add(row[feature_name])

                if sampled_train_rows < bin_sample_rows:
                    sampled_train_rows += 1
                    for feature_name in numeric_features:
                        numeric_samples[feature_name].append(float(row[feature_name]))

    return split_counts, split_positive_counts, numeric_samples, categorical_values, fieldnames


def build_feature_specs(
    numeric_features: list[str],
    categorical_features: list[str],
    numeric_samples: dict[str, list[float]],
    categorical_values: dict[str, set[str]],
    num_bins: int,
) -> dict[str, FeatureSpec]:
    specs: dict[str, FeatureSpec] = {}

    for feature_name in numeric_features:
        thresholds = numeric_thresholds_from_samples(numeric_samples[feature_name], num_bins)
        specs[feature_name] = FeatureSpec(
            name=feature_name,
            kind="numeric",
            thresholds=thresholds,
        )

    for feature_name in categorical_features:
        categories = tuple(sorted(categorical_values[feature_name]))
        specs[feature_name] = FeatureSpec(
            name=feature_name,
            kind="categorical",
            categories=categories,
        )

    return specs


def prepare_training_arrays(
    input_path: Path,
    feature_names: list[str],
    feature_specs: dict[str, FeatureSpec],
    train_limit: int | None,
) -> tuple[dict[str, bytearray], bytearray]:
    feature_arrays = {name: bytearray() for name in feature_names}
    labels = bytearray()
    train_rows = 0

    with input_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            if split_name_from_timestamp(row["timestamp"]) != "train":
                continue
            if train_limit is not None and train_rows >= train_limit:
                break

            train_rows += 1
            labels.append(int(row[LABEL_COLUMN]))

            for feature_name in feature_names:
                spec = feature_specs[feature_name]
                if spec.kind == "numeric":
                    code = numeric_code(row[feature_name], spec.thresholds)
                else:
                    code = categorical_code(row[feature_name], spec.categories)
                if code >= 256:
                    raise ValueError(f"Feature {feature_name!r} produced code {code}, which does not fit in one byte.")
                feature_arrays[feature_name].append(code)

    return feature_arrays, labels


def sampled_indices(train_count: int, subsample_size: int | None, rng: random.Random) -> range | list[int]:
    if subsample_size is None or subsample_size >= train_count:
        return range(train_count)
    return rng.sample(range(train_count), subsample_size)


def sampled_features(feature_names: list[str], subsample_size: int | None, rng: random.Random) -> list[str]:
    if subsample_size is None or subsample_size >= len(feature_names):
        return list(feature_names)
    return rng.sample(feature_names, subsample_size)


def split_description(split: SplitRule) -> str:
    if split.feature_kind == "numeric":
        return f"{split.feature_name} <= {split.threshold_value}"
    return f"{split.feature_name} == {split.category_value!r}"


def leaf_value_from_sums(
    gradient_sum: float,
    hessian_sum: float,
    l2_regularization: float,
    learning_rate: float,
) -> float:
    if hessian_sum <= 0.0:
        return 0.0
    return learning_rate * (gradient_sum / (hessian_sum + l2_regularization))


def tree_total_gain(node: TreeNode) -> float:
    if node.is_leaf:
        return 0.0
    assert node.split is not None
    assert node.left is not None
    assert node.right is not None
    return node.split.gain + tree_total_gain(node.left) + tree_total_gain(node.right)


def tree_split_count(node: TreeNode) -> int:
    if node.is_leaf:
        return 0
    assert node.left is not None
    assert node.right is not None
    return 1 + tree_split_count(node.left) + tree_split_count(node.right)


def tree_leaf_count(node: TreeNode) -> int:
    if node.is_leaf:
        return 1
    assert node.left is not None
    assert node.right is not None
    return tree_leaf_count(node.left) + tree_leaf_count(node.right)


def candidate_gradients_and_hessians(
    scores: array,
    labels: bytearray,
    candidate_rows: range | list[int],
) -> tuple[list[float], list[float]]:
    gradients: list[float] = []
    hessians: list[float] = []
    for row_index in candidate_rows:
        probability = sigmoid(scores[row_index])
        label = labels[row_index]
        gradient = label - probability
        hessian = probability * (1.0 - probability)
        gradients.append(gradient)
        hessians.append(hessian)
    return gradients, hessians


def node_gradient_hessian_sums(
    node_offsets: range | list[int],
    gradients: list[float],
    hessians: list[float],
) -> tuple[float, float]:
    total_gradient = 0.0
    total_hessian = 0.0
    for offset in node_offsets:
        total_gradient += gradients[offset]
        total_hessian += hessians[offset]
    return total_gradient, total_hessian


def best_split_for_node(
    candidate_rows: range | list[int],
    node_offsets: range | list[int],
    gradients: list[float],
    hessians: list[float],
    feature_arrays: dict[str, bytearray],
    feature_specs: dict[str, FeatureSpec],
    candidate_features: list[str],
    l2_regularization: float,
) -> tuple[SplitRule | None, float, float]:
    total_gradient, total_hessian = node_gradient_hessian_sums(node_offsets, gradients, hessians)
    if total_hessian <= 0.0:
        raise ValueError("Training hessian collapsed to zero; cannot fit another tree.")

    best_split: SplitRule | None = None

    for feature_name in candidate_features:
        spec = feature_specs[feature_name]
        feature_data = feature_arrays[feature_name]
        gradient_bins = [0.0] * spec.code_count
        hessian_bins = [0.0] * spec.code_count

        for offset in node_offsets:
            row_index = candidate_rows[offset]
            code = feature_data[row_index]
            gradient_bins[code] += gradients[offset]
            hessian_bins[code] += hessians[offset]

        if spec.kind == "numeric":
            left_gradient = 0.0
            left_hessian = 0.0
            for split_code in range(spec.code_count - 1):
                left_gradient += gradient_bins[split_code]
                left_hessian += hessian_bins[split_code]
                right_gradient = total_gradient - left_gradient
                right_hessian = total_hessian - left_hessian
                gain = gain_from_sums(
                    total_gradient,
                    total_hessian,
                    left_gradient,
                    left_hessian,
                    right_gradient,
                    right_hessian,
                    l2_regularization,
                )
                if best_split is None or gain > best_split.gain:
                    best_split = SplitRule(
                        feature_name=feature_name,
                        feature_kind="numeric",
                        split_code=split_code,
                        threshold_value=spec.thresholds[split_code],
                        category_value=None,
                        gain=gain,
                    )
        else:
            for split_code in range(spec.code_count):
                left_gradient = gradient_bins[split_code]
                left_hessian = hessian_bins[split_code]
                right_gradient = total_gradient - left_gradient
                right_hessian = total_hessian - left_hessian
                gain = gain_from_sums(
                    total_gradient,
                    total_hessian,
                    left_gradient,
                    left_hessian,
                    right_gradient,
                    right_hessian,
                    l2_regularization,
                )
                if best_split is None or gain > best_split.gain:
                    best_split = SplitRule(
                        feature_name=feature_name,
                        feature_kind="categorical",
                        split_code=split_code,
                        threshold_value=None,
                        category_value=spec.categories[split_code],
                        gain=gain,
                    )

    return best_split, total_gradient, total_hessian


def build_tree(
    candidate_rows: range | list[int],
    node_offsets: range | list[int],
    depth: int,
    max_depth: int,
    gradients: list[float],
    hessians: list[float],
    feature_arrays: dict[str, bytearray],
    feature_specs: dict[str, FeatureSpec],
    candidate_features: list[str],
    l2_regularization: float,
    learning_rate: float,
) -> TreeNode:
    best_split, total_gradient, total_hessian = best_split_for_node(
        candidate_rows=candidate_rows,
        node_offsets=node_offsets,
        gradients=gradients,
        hessians=hessians,
        feature_arrays=feature_arrays,
        feature_specs=feature_specs,
        candidate_features=candidate_features,
        l2_regularization=l2_regularization,
    )
    sample_count = len(node_offsets)
    leaf_value = leaf_value_from_sums(
        gradient_sum=total_gradient,
        hessian_sum=total_hessian,
        l2_regularization=l2_regularization,
        learning_rate=learning_rate,
    )
    if depth >= max_depth or sample_count <= 1 or best_split is None or best_split.gain <= 0.0:
        return TreeNode(
            sample_count=sample_count,
            gradient_sum=total_gradient,
            hessian_sum=total_hessian,
            leaf_value=leaf_value,
        )

    feature_data = feature_arrays[best_split.feature_name]
    left_offsets: list[int] = []
    right_offsets: list[int] = []
    for offset in node_offsets:
        row_index = candidate_rows[offset]
        code = feature_data[row_index]
        if best_split.goes_left_code(code):
            left_offsets.append(offset)
        else:
            right_offsets.append(offset)

    if not left_offsets or not right_offsets:
        return TreeNode(
            sample_count=sample_count,
            gradient_sum=total_gradient,
            hessian_sum=total_hessian,
            leaf_value=leaf_value,
        )

    left_child = build_tree(
        candidate_rows=candidate_rows,
        node_offsets=left_offsets,
        depth=depth + 1,
        max_depth=max_depth,
        gradients=gradients,
        hessians=hessians,
        feature_arrays=feature_arrays,
        feature_specs=feature_specs,
        candidate_features=candidate_features,
        l2_regularization=l2_regularization,
        learning_rate=learning_rate,
    )
    right_child = build_tree(
        candidate_rows=candidate_rows,
        node_offsets=right_offsets,
        depth=depth + 1,
        max_depth=max_depth,
        gradients=gradients,
        hessians=hessians,
        feature_arrays=feature_arrays,
        feature_specs=feature_specs,
        candidate_features=candidate_features,
        l2_regularization=l2_regularization,
        learning_rate=learning_rate,
    )
    return TreeNode(
        sample_count=sample_count,
        gradient_sum=total_gradient,
        hessian_sum=total_hessian,
        split=best_split,
        left=left_child,
        right=right_child,
    )


def fit_tree_for_iteration(
    scores: array,
    labels: bytearray,
    feature_arrays: dict[str, bytearray],
    feature_specs: dict[str, FeatureSpec],
    candidate_rows: range | list[int],
    candidate_features: list[str],
    l2_regularization: float,
    learning_rate: float,
    max_depth: int,
) -> BoostedTree:
    gradients, hessians = candidate_gradients_and_hessians(scores, labels, candidate_rows)
    root = build_tree(
        candidate_rows=candidate_rows,
        node_offsets=range(len(gradients)),
        depth=0,
        max_depth=max_depth,
        gradients=gradients,
        hessians=hessians,
        feature_arrays=feature_arrays,
        feature_specs=feature_specs,
        candidate_features=candidate_features,
        l2_regularization=l2_regularization,
        learning_rate=learning_rate,
    )
    return BoostedTree(
        root=root,
        max_depth=max_depth,
        total_gain=tree_total_gain(root),
        split_count=tree_split_count(root),
        leaf_count=tree_leaf_count(root),
    )


def apply_tree_to_index(tree: BoostedTree, feature_arrays: dict[str, bytearray], row_index: int) -> float:
    node = tree.root
    while not node.is_leaf:
        assert node.split is not None
        feature_data = feature_arrays[node.split.feature_name]
        code = feature_data[row_index]
        if node.split.goes_left_code(code):
            assert node.left is not None
            node = node.left
        else:
            assert node.right is not None
            node = node.right
    assert node.leaf_value is not None
    return node.leaf_value


def update_scores(scores: array, feature_arrays: dict[str, bytearray], tree: BoostedTree) -> None:
    for row_index in range(len(scores)):
        scores[row_index] += apply_tree_to_index(tree, feature_arrays, row_index)


def train_model(
    labels: bytearray,
    feature_arrays: dict[str, bytearray],
    feature_specs: dict[str, FeatureSpec],
    feature_names: list[str],
    num_estimators: int,
    max_depth: int,
    learning_rate: float,
    l2_regularization: float,
    train_subsample_size: int | None,
    feature_subsample_size: int | None,
    random_seed: int,
) -> tuple[float, list[BoostedTree], float]:
    positive_count = sum(labels)
    train_count = len(labels)
    if train_count == 0:
        raise ValueError("Training split is empty after applying limits.")
    if positive_count == 0 or positive_count == train_count:
        raise ValueError(
            "Training split after limits contains only one class. "
            "Increase or remove the training-row limit so the supervised baseline can fit."
        )

    base_probability = positive_count / train_count
    base_score = logit(base_probability)
    scores = array("d", [base_score]) * train_count
    trees: list[BoostedTree] = []
    rng = random.Random(random_seed)

    for estimator_index in range(num_estimators):
        candidate_rows = sampled_indices(train_count, train_subsample_size, rng)
        candidate_features = sampled_features(feature_names, feature_subsample_size, rng)
        tree = fit_tree_for_iteration(
            scores=scores,
            labels=labels,
            feature_arrays=feature_arrays,
            feature_specs=feature_specs,
            candidate_rows=candidate_rows,
            candidate_features=candidate_features,
            l2_regularization=l2_regularization,
            learning_rate=learning_rate,
            max_depth=max_depth,
        )
        if tree.total_gain <= 0.0 or tree.split_count == 0:
            print(
                f"Stopping after {estimator_index} completed rounds because the best available tree "
                f"had non-positive gain ({tree.total_gain:.6f})."
            )
            break
        trees.append(tree)
        update_scores(scores, feature_arrays, tree)

        assert tree.root.split is not None
        print(
            f"Round {estimator_index + 1}/{num_estimators}: root {split_description(tree.root.split)} "
            f"(splits={tree.split_count}, leaves={tree.leaf_count}, gain={tree.total_gain:.6f})"
        )

    train_logloss = logloss_from_scores(scores, labels)
    return base_score, trees, train_logloss


def create_prediction_database(database_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(database_path)
    cursor = connection.cursor()
    cursor.execute("PRAGMA journal_mode = OFF")
    cursor.execute("PRAGMA synchronous = OFF")
    cursor.execute("PRAGMA temp_store = MEMORY")
    cursor.execute(
        """
        CREATE TABLE predictions (
            split_name TEXT NOT NULL,
            tx_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            label INTEGER NOT NULL,
            score REAL NOT NULL,
            probability REAL NOT NULL
        )
        """
    )
    cursor.execute("CREATE INDEX idx_predictions_split_score ON predictions (split_name, score)")
    cursor.execute("CREATE INDEX idx_predictions_split_tx ON predictions (split_name, tx_id)")
    connection.commit()
    return connection


def score_row(row: dict[str, str], base_score: float, trees: Iterable[BoostedTree]) -> tuple[float, float]:
    score = base_score
    for tree in trees:
        score += tree.apply_row(row)
    probability = sigmoid(score)
    return score, probability


def populate_prediction_database(
    input_path: Path,
    connection: sqlite3.Connection,
    base_score: float,
    trees: list[BoostedTree],
    split_limits: dict[str, int | None],
) -> None:
    cursor = connection.cursor()
    split_counts = {name: 0 for name in SPLIT_ORDER}
    batch: list[tuple[object, ...]] = []

    with input_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            split = split_name_from_timestamp(row["timestamp"])
            limit = split_limits[split]
            if limit is not None and split_counts[split] >= limit:
                continue
            split_counts[split] += 1

            if split == "train":
                continue

            score, probability = score_row(row, base_score, trees)
            batch.append(
                (
                    split,
                    row["tx_id"],
                    row["timestamp"],
                    int(row[LABEL_COLUMN]),
                    score,
                    probability,
                )
            )
            if len(batch) >= 10_000:
                cursor.executemany(
                    "INSERT INTO predictions (split_name, tx_id, timestamp, label, score, probability) VALUES (?, ?, ?, ?, ?, ?)",
                    batch,
                )
                batch.clear()

    if batch:
        cursor.executemany(
            "INSERT INTO predictions (split_name, tx_id, timestamp, label, score, probability) VALUES (?, ?, ?, ?, ?, ?)",
            batch,
        )
    connection.commit()


def split_counts_from_database(connection: sqlite3.Connection, split_name: str) -> tuple[int, int]:
    cursor = connection.execute(
        "SELECT COUNT(*), COALESCE(SUM(label), 0) FROM predictions WHERE split_name = ?",
        (split_name,),
    )
    count, positive_count = cursor.fetchone()
    return int(count), int(positive_count)


def average_precision_and_top_slices(
    connection: sqlite3.Connection,
    split_name: str,
    total_count: int,
    positive_count: int,
) -> tuple[float | None, dict[str, dict[str, float | int]]]:
    if total_count == 0 or positive_count == 0:
        return None, {}

    top_counts = {rate: max(1, math.ceil(total_count * rate)) for rate in ALERT_RATES}
    top_metrics: dict[str, dict[str, float | int]] = {}
    positive_so_far = 0
    rank = 0
    average_precision_sum = 0.0

    for label, _score in connection.execute(
        "SELECT label, score FROM predictions WHERE split_name = ? ORDER BY score DESC, tx_id ASC",
        (split_name,),
    ):
        rank += 1
        if int(label) == 1:
            positive_so_far += 1
            average_precision_sum += positive_so_far / rank

        for rate, cutoff in top_counts.items():
            key = f"top_{rate * 100:.1f}pct"
            if rank == cutoff:
                precision = positive_so_far / cutoff
                recall = positive_so_far / positive_count
                top_metrics[key] = {
                    "k": cutoff,
                    "precision": precision,
                    "recall": recall,
                    "true_positives": positive_so_far,
                }

    for rate, cutoff in top_counts.items():
        key = f"top_{rate * 100:.1f}pct"
        if key not in top_metrics:
            precision = positive_so_far / total_count
            recall = positive_so_far / positive_count
            top_metrics[key] = {
                "k": total_count,
                "precision": precision,
                "recall": recall,
                "true_positives": positive_so_far,
            }

    return average_precision_sum / positive_count, top_metrics


def roc_auc(connection: sqlite3.Connection, split_name: str, total_count: int, positive_count: int) -> float | None:
    negative_count = total_count - positive_count
    if total_count == 0 or positive_count == 0 or negative_count == 0:
        return None

    negative_before_group = 0
    auc_pairs = 0.0
    current_score: float | None = None
    group_positive = 0
    group_negative = 0

    def flush_group() -> tuple[int, float]:
        nonlocal group_positive, group_negative, auc_pairs
        auc_pairs += (group_positive * negative_before_group) + (0.5 * group_positive * group_negative)
        return group_negative, auc_pairs

    for label, score in connection.execute(
        "SELECT label, score FROM predictions WHERE split_name = ? ORDER BY score ASC, tx_id ASC",
        (split_name,),
    ):
        score = float(score)
        label = int(label)
        if current_score is None:
            current_score = score
        elif score != current_score:
            negative_increment, _ = flush_group()
            negative_before_group += negative_increment
            group_positive = 0
            group_negative = 0
            current_score = score

        if label == 1:
            group_positive += 1
        else:
            group_negative += 1

    if current_score is not None:
        negative_increment, _ = flush_group()
        negative_before_group += negative_increment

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
    connection: sqlite3.Connection,
    split_name: str,
    total_count: int,
    positive_count: int,
    threshold: float,
) -> dict[str, float | int | None]:
    true_positive_count = 0
    false_positive_count = 0
    for label, probability in connection.execute(
        "SELECT label, probability FROM predictions WHERE split_name = ? ORDER BY tx_id ASC",
        (split_name,),
    ):
        if float(probability) >= threshold:
            if int(label) == 1:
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


def best_f1_probability_threshold(
    connection: sqlite3.Connection,
    split_name: str,
    total_count: int,
    positive_count: int,
) -> dict[str, float | int | None] | None:
    if total_count == 0 or positive_count == 0:
        return None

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

    for label, probability in connection.execute(
        "SELECT label, probability FROM predictions WHERE split_name = ? ORDER BY probability DESC, tx_id ASC",
        (split_name,),
    ):
        probability = float(probability)
        if current_probability is None:
            current_probability = probability
        elif probability != current_probability:
            evaluate_group(current_probability)
            group_count = 0
            group_true_positive_count = 0
            current_probability = probability

        group_count += 1
        if int(label) == 1:
            group_true_positive_count += 1

    if current_probability is not None:
        evaluate_group(current_probability)

    return best_metrics


def export_prediction_csv(connection: sqlite3.Connection, split_name: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["tx_id", "timestamp", "label", "score", "probability"])
        for tx_id, timestamp, label, score, probability in connection.execute(
            "SELECT tx_id, timestamp, label, score, probability "
            "FROM predictions WHERE split_name = ? ORDER BY score DESC, tx_id ASC",
            (split_name,),
        ):
            writer.writerow([tx_id, timestamp, label, score, probability])


def compute_metrics(
    connection: sqlite3.Connection,
    save_predictions: bool,
    output_dir: Path,
) -> dict[str, object]:
    metrics: dict[str, object] = {}
    validation_total_count, validation_positive_count = split_counts_from_database(connection, "validation")
    validation_best_f1_metrics = best_f1_probability_threshold(
        connection=connection,
        split_name="validation",
        total_count=validation_total_count,
        positive_count=validation_positive_count,
    )
    if validation_best_f1_metrics is not None:
        metrics["threshold_selection"] = {
            "validation_best_f1": {
                "selection_split": "validation",
                **validation_best_f1_metrics,
            }
        }

    for split_name in ("validation", "test", "anomaly_holdout"):
        total_count, positive_count = split_counts_from_database(connection, split_name)
        base_rate = (positive_count / total_count) if total_count else None
        average_precision, top_slices = average_precision_and_top_slices(
            connection=connection,
            split_name=split_name,
            total_count=total_count,
            positive_count=positive_count,
        )
        split_roc_auc = roc_auc(
            connection=connection,
            split_name=split_name,
            total_count=total_count,
            positive_count=positive_count,
        )

        split_metrics = {
            "row_count": total_count,
            "positive_count": positive_count,
            "positive_rate": base_rate,
            "average_precision": average_precision,
            "roc_auc": split_roc_auc,
            "top_slices": top_slices,
            "classification_metrics": {
                "probability_threshold_0_5": classification_metrics_at_probability_threshold(
                    connection=connection,
                    split_name=split_name,
                    total_count=total_count,
                    positive_count=positive_count,
                    threshold=0.5,
                ),
            },
        }
        if validation_best_f1_metrics is not None:
            split_metrics["classification_metrics"]["validation_best_f1_threshold"] = (
                classification_metrics_at_probability_threshold(
                    connection=connection,
                    split_name=split_name,
                    total_count=total_count,
                    positive_count=positive_count,
                    threshold=float(validation_best_f1_metrics["threshold"]),
                )
            )
        metrics[split_name] = split_metrics

        if save_predictions:
            export_prediction_csv(
                connection=connection,
                split_name=split_name,
                output_path=output_dir / f"{split_name}_predictions.csv",
            )

    return metrics


def tree_node_json(node: TreeNode) -> dict[str, object]:
    payload: dict[str, object] = {
        "sample_count": node.sample_count,
        "gradient_sum": node.gradient_sum,
        "hessian_sum": node.hessian_sum,
    }
    if node.is_leaf:
        payload["leaf_value"] = node.leaf_value
        return payload

    assert node.split is not None
    assert node.left is not None
    assert node.right is not None
    payload["split"] = {
        "feature_name": node.split.feature_name,
        "feature_kind": node.split.feature_kind,
        "split_code": node.split.split_code,
        "threshold_value": node.split.threshold_value,
        "category_value": node.split.category_value,
        "gain": node.split.gain,
    }
    payload["left"] = tree_node_json(node.left)
    payload["right"] = tree_node_json(node.right)
    return payload


def model_json(
    base_score: float,
    trees: list[BoostedTree],
    feature_names: list[str],
    numeric_features: list[str],
    categorical_features: list[str],
    feature_specs: dict[str, FeatureSpec],
    args: argparse.Namespace,
    forbidden_features: set[str],
) -> dict[str, object]:
    return {
        "model_type": "pure_python_stochastic_gradient_boosted_trees",
        "input_path": str(args.input),
        "base_score": base_score,
        "base_probability": sigmoid(base_score),
        "feature_names": feature_names,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "forbidden_features": sorted(forbidden_features),
        "split_date_ranges": SPLIT_DATE_RANGES,
        "params": {
            "num_estimators": args.num_estimators,
            "max_depth": args.max_depth,
            "learning_rate": args.learning_rate,
            "l2_regularization": args.l2_regularization,
            "num_bins": args.num_bins,
            "bin_sample_rows": args.bin_sample_rows,
            "train_subsample_size": args.train_subsample_size,
            "feature_subsample_size": args.feature_subsample_size,
            "random_seed": args.random_seed,
            "train_limit": args.train_limit,
            "validation_limit": args.validation_limit,
            "test_limit": args.test_limit,
            "anomaly_holdout_limit": args.anomaly_holdout_limit,
            "drop_feature": args.drop_feature,
            "keep_sentinel_recency": args.keep_sentinel_recency,
        },
        "feature_specs": {
            feature_name: {
                "kind": spec.kind,
                "thresholds": list(spec.thresholds),
                "categories": list(spec.categories),
            }
            for feature_name, spec in feature_specs.items()
        },
        "trees": [
            {
                "max_depth": tree.max_depth,
                "total_gain": tree.total_gain,
                "split_count": tree.split_count,
                "leaf_count": tree.leaf_count,
                "root": tree_node_json(tree.root),
            }
            for tree in trees
        ],
    }


def main() -> None:
    args = parse_args()
    input_path: Path = args.input
    output_dir: Path = args.output_dir
    split_limits = split_limits_from_args(args)

    if args.max_depth <= 0:
        raise ValueError("--max-depth must be positive.")
    if args.feature_subsample_size is not None and args.feature_subsample_size <= 0:
        raise ValueError("--feature-subsample-size must be positive when provided.")

    require_file(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Pass 1: determine the feature schema, split counts, class balance, and
    # deterministic numeric bin thresholds from the early training slice.
    fieldnames = csv_fieldnames(input_path)
    validate_requested_drops(fieldnames, args)
    forbidden_features = effective_forbidden_features(args)
    feature_names, numeric_features, categorical_features = feature_columns_from_header(
        fieldnames=fieldnames,
        forbidden_features=forbidden_features,
    )

    (
        split_counts,
        split_positive_counts,
        numeric_samples,
        categorical_values,
        _fieldnames,
    ) = initial_pass(
        input_path=input_path,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        split_limits=split_limits,
        bin_sample_rows=args.bin_sample_rows,
    )

    feature_specs = build_feature_specs(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        numeric_samples=numeric_samples,
        categorical_values=categorical_values,
        num_bins=args.num_bins,
    )

    print("Locked split sizes after limits:")
    for split_name in SPLIT_ORDER:
        count = split_counts[split_name]
        positive_count = split_positive_counts[split_name]
        positive_rate = (positive_count / count) if count else 0.0
        print(f"- {split_name}: rows={count}, positives={positive_count}, rate={positive_rate:.8f}")

    print("")
    print(f"Allowed feature count: {len(feature_names)}")
    print(f"Numeric feature count: {len(numeric_features)}")
    print(f"Categorical feature count: {len(categorical_features)}")
    if args.drop_feature:
        print("Additional dropped features: " + ", ".join(args.drop_feature))
    print(f"Keep sentinel recency: {args.keep_sentinel_recency}")
    print(f"Max tree depth: {args.max_depth}")
    if args.feature_subsample_size is None:
        print("Candidate features per round: all allowed features")
    else:
        print(f"Candidate features per round: {args.feature_subsample_size}")

    # Pass 2: materialize the training split into compact per-feature byte
    # arrays so boosting rounds can avoid reparsing the large CSV.
    print("")
    print("Preparing compact train arrays...")
    feature_arrays, labels = prepare_training_arrays(
        input_path=input_path,
        feature_names=feature_names,
        feature_specs=feature_specs,
        train_limit=args.train_limit,
    )
    print(f"Prepared {len(labels)} training rows.")

    print("")
    print("Training baseline model...")
    base_score, trees, train_logloss = train_model(
        labels=labels,
        feature_arrays=feature_arrays,
        feature_specs=feature_specs,
        feature_names=feature_names,
        num_estimators=args.num_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        l2_regularization=args.l2_regularization,
        train_subsample_size=args.train_subsample_size,
        feature_subsample_size=args.feature_subsample_size,
        random_seed=args.random_seed,
    )

    with tempfile.TemporaryDirectory(prefix="fd_gbdt_predictions_") as temp_dir:
        prediction_database_path = Path(temp_dir) / "predictions.sqlite"
        connection = create_prediction_database(prediction_database_path)
        try:
            print("")
            print("Scoring validation, test, and anomaly holdout...")
            populate_prediction_database(
                input_path=input_path,
                connection=connection,
                base_score=base_score,
                trees=trees,
                split_limits=split_limits,
            )

            metrics = compute_metrics(
                connection=connection,
                save_predictions=args.save_predictions,
                output_dir=output_dir,
            )
        finally:
            connection.close()

    run_summary = {
        "train_row_count": len(labels),
        "train_positive_count": int(sum(labels)),
        "train_positive_rate": (sum(labels) / len(labels)) if labels else None,
        "train_logloss": train_logloss,
        "trained_tree_count": len(trees),
        "trained_total_split_count": sum(tree.split_count for tree in trees),
        "trained_total_leaf_count": sum(tree.leaf_count for tree in trees),
        "split_counts_after_limits": split_counts,
        "split_positive_counts_after_limits": split_positive_counts,
    }

    (output_dir / "model.json").write_text(
        json.dumps(
            model_json(
                base_score=base_score,
                trees=trees,
                feature_names=feature_names,
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                feature_specs=feature_specs,
                args=args,
                forbidden_features=forbidden_features,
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
    print(f"Input file: {input_path}")
    print(f"Output directory: {output_dir}")
    print(f"Base probability: {sigmoid(base_score):.8f}")
    print(f"Trained trees: {len(trees)}")
    print(f"Train logloss: {train_logloss:.8f}")
    for split_name in ("validation", "test", "anomaly_holdout"):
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
