from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


"""
Diagnose a trained pure-Python GBDT model artifact.

This script is meant for quick, reproducible post-training inspection:

- aggregate feature usage across all tree splits
- identify the highest-valued leaf paths
- measure how often those paths appear in each locked split and how enriched
  they are for `is_laundering`

The output is intentionally simple JSON/CSV so the diagnosis can be inspected
without notebooks.
"""


DEFAULT_MODEL_PATH = Path("data/7_modeling/gbdt_transaction_category_ablation/01_engineered_full/model.json")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/gbdt_feature_diagnosis")
LABEL_COLUMN = "is_laundering"
SPLIT_ORDER = ("train", "validation", "test", "anomaly_holdout")


@dataclass(frozen=True)
class PathCondition:
    feature_name: str
    feature_kind: str
    threshold_value: float | None
    category_value: str | None
    goes_left: bool

    def matches(self, row: dict[str, str]) -> bool:
        raw_value = row[self.feature_name]
        if self.feature_kind == "numeric":
            assert self.threshold_value is not None
            outcome = float(raw_value) <= self.threshold_value
        else:
            assert self.category_value is not None
            outcome = raw_value == self.category_value
        return outcome == self.goes_left

    def description(self) -> str:
        if self.feature_kind == "numeric":
            assert self.threshold_value is not None
            base = f"{self.feature_name} <= {self.threshold_value}"
        else:
            assert self.category_value is not None
            base = f"{self.feature_name} == {self.category_value!r}"
        return base if self.goes_left else f"NOT({base})"


@dataclass(frozen=True)
class DiagnosedLeaf:
    tree_index: int
    leaf_index: int
    leaf_value: float
    sample_count: int
    path_conditions: tuple[PathCondition, ...]

    def path_description(self) -> str:
        if not self.path_conditions:
            return "<root>"
        return " AND ".join(condition.description() for condition in self.path_conditions)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose a trained pure-Python GBDT model artifact.")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to a model.json artifact produced by scripts/8_train_gbdt_baseline.py.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Override the transaction feature CSV to diagnose against. Defaults to the model's input_path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where diagnosis artifacts should be written.",
    )
    parser.add_argument(
        "--top-features",
        type=int,
        default=15,
        help="How many top features by total split gain to export.",
    )
    parser.add_argument(
        "--top-leaves",
        type=int,
        default=10,
        help="How many highest-valued leaves to evaluate against the dataset.",
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file is missing: {path}")


def split_name_from_timestamp(raw_timestamp: str) -> str:
    date = raw_timestamp[:10]
    if date <= "2022-09-06":
        return "train"
    if date <= "2022-09-08":
        return "validation"
    if date <= "2022-09-10":
        return "test"
    return "anomaly_holdout"


def accumulate_feature_usage(trees: list[dict[str, object]]) -> list[dict[str, object]]:
    usage: dict[str, dict[str, float | int]] = defaultdict(
        lambda: {"split_count": 0, "total_gain": 0.0, "root_count": 0, "root_gain": 0.0}
    )

    def walk(node: dict[str, object], is_root: bool) -> None:
        split = node.get("split")
        if split is None:
            return
        feature_name = str(split["feature_name"])
        usage[feature_name]["split_count"] += 1
        usage[feature_name]["total_gain"] += float(split["gain"])
        if is_root:
            usage[feature_name]["root_count"] += 1
            usage[feature_name]["root_gain"] += float(split["gain"])
        walk(node["left"], False)
        walk(node["right"], False)

    for tree in trees:
        walk(tree["root"], True)

    rows: list[dict[str, object]] = []
    for feature_name, info in usage.items():
        rows.append(
            {
                "feature_name": feature_name,
                "split_count": int(info["split_count"]),
                "total_gain": float(info["total_gain"]),
                "root_count": int(info["root_count"]),
                "root_gain": float(info["root_gain"]),
            }
        )
    rows.sort(key=lambda row: (row["total_gain"], row["split_count"]), reverse=True)
    return rows


def collect_leaves(trees: list[dict[str, object]]) -> list[DiagnosedLeaf]:
    leaves: list[DiagnosedLeaf] = []

    def walk(
        tree_index: int,
        node: dict[str, object],
        path_conditions: tuple[PathCondition, ...],
        leaf_counter: list[int],
    ) -> None:
        split = node.get("split")
        if split is None:
            leaves.append(
                DiagnosedLeaf(
                    tree_index=tree_index,
                    leaf_index=leaf_counter[0],
                    leaf_value=float(node["leaf_value"]),
                    sample_count=int(node["sample_count"]),
                    path_conditions=path_conditions,
                )
            )
            leaf_counter[0] += 1
            return

        condition = PathCondition(
            feature_name=str(split["feature_name"]),
            feature_kind=str(split["feature_kind"]),
            threshold_value=float(split["threshold_value"]) if split["threshold_value"] is not None else None,
            category_value=str(split["category_value"]) if split["category_value"] is not None else None,
            goes_left=True,
        )
        walk(tree_index, node["left"], path_conditions + (condition,), leaf_counter)
        walk(
            tree_index,
            node["right"],
            path_conditions
            + (
                PathCondition(
                    feature_name=condition.feature_name,
                    feature_kind=condition.feature_kind,
                    threshold_value=condition.threshold_value,
                    category_value=condition.category_value,
                    goes_left=False,
                ),
            ),
            leaf_counter,
        )

    for tree_index, tree in enumerate(trees, 1):
        walk(tree_index, tree["root"], (), [1])

    leaves.sort(key=lambda leaf: (leaf.leaf_value, leaf.sample_count), reverse=True)
    return leaves


def evaluate_top_leaves(input_path: Path, leaves: list[DiagnosedLeaf]) -> tuple[list[dict[str, object]], dict[str, dict[str, int]]]:
    per_leaf_split_counts: dict[tuple[int, int], dict[str, list[int]]] = {
        (leaf.tree_index, leaf.leaf_index): {split_name: [0, 0] for split_name in SPLIT_ORDER}
        for leaf in leaves
    }
    split_totals: dict[str, dict[str, int]] = {split_name: {"row_count": 0, "positive_count": 0} for split_name in SPLIT_ORDER}

    with input_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            split_name = split_name_from_timestamp(row["timestamp"])
            label = int(row[LABEL_COLUMN])
            split_totals[split_name]["row_count"] += 1
            split_totals[split_name]["positive_count"] += label

            for leaf in leaves:
                if all(condition.matches(row) for condition in leaf.path_conditions):
                    counts = per_leaf_split_counts[(leaf.tree_index, leaf.leaf_index)][split_name]
                    counts[0] += 1
                    counts[1] += label

    rows: list[dict[str, object]] = []
    for leaf in leaves:
        leaf_key = (leaf.tree_index, leaf.leaf_index)
        for split_name in SPLIT_ORDER:
            row_count, positive_count = per_leaf_split_counts[leaf_key][split_name]
            positive_rate = (positive_count / row_count) if row_count else None
            base_row_count = split_totals[split_name]["row_count"]
            base_positive_count = split_totals[split_name]["positive_count"]
            base_rate = (base_positive_count / base_row_count) if base_row_count else None
            rows.append(
                {
                    "tree_index": leaf.tree_index,
                    "leaf_index": leaf.leaf_index,
                    "leaf_value": leaf.leaf_value,
                    "training_sample_count": leaf.sample_count,
                    "path_description": leaf.path_description(),
                    "split_name": split_name,
                    "row_count": row_count,
                    "positive_count": positive_count,
                    "positive_rate": positive_rate,
                    "base_rate": base_rate,
                    "rate_vs_base": None if positive_rate is None or base_rate in (None, 0.0) else positive_rate / base_rate,
                }
            )

    return rows, split_totals


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    require_file(args.model)

    model = json.loads(args.model.read_text(encoding="utf-8"))
    input_path = args.input if args.input is not None else Path(model["input_path"])
    require_file(input_path)

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    trees = model.get("trees")
    if not isinstance(trees, list) or not trees:
        raise ValueError("Model artifact does not contain a non-empty 'trees' list.")

    feature_usage = accumulate_feature_usage(trees)
    top_feature_usage = feature_usage[: args.top_features]

    leaves = collect_leaves(trees)
    top_leaves = leaves[: args.top_leaves]
    top_leaf_rows, split_totals = evaluate_top_leaves(input_path, top_leaves)

    summary = {
        "model_path": str(args.model),
        "input_path": str(input_path),
        "model_type": model["model_type"],
        "params": model["params"],
        "split_totals": split_totals,
        "top_feature_usage": top_feature_usage,
        "top_leaves": [
            {
                "tree_index": leaf.tree_index,
                "leaf_index": leaf.leaf_index,
                "leaf_value": leaf.leaf_value,
                "training_sample_count": leaf.sample_count,
                "path_description": leaf.path_description(),
            }
            for leaf in top_leaves
        ],
    }

    (output_dir / "diagnosis_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_csv(
        output_dir / "feature_gain_summary.csv",
        feature_usage,
        ["feature_name", "split_count", "total_gain", "root_count", "root_gain"],
    )
    write_csv(
        output_dir / "top_leaf_paths.csv",
        top_leaf_rows,
        [
            "tree_index",
            "leaf_index",
            "leaf_value",
            "training_sample_count",
            "path_description",
            "split_name",
            "row_count",
            "positive_count",
            "positive_rate",
            "base_rate",
            "rate_vs_base",
        ],
    )

    print(f"Model: {args.model}")
    print(f"Input: {input_path}")
    print(f"Output directory: {output_dir}")
    print("")
    print("Top feature usage by total gain:")
    for row in top_feature_usage[:10]:
        print(
            f"- {row['feature_name']}: splits={row['split_count']} total_gain={row['total_gain']:.2f} "
            f"roots={row['root_count']} root_gain={row['root_gain']:.2f}"
        )
    print("")
    print("Top positive leaves:")
    for leaf in top_leaves[:5]:
        print(
            f"- tree {leaf.tree_index} leaf {leaf.leaf_index}: value={leaf.leaf_value:.4f} "
            f"train_sample_count={leaf.sample_count} path={leaf.path_description()}"
        )


if __name__ == "__main__":
    main()
