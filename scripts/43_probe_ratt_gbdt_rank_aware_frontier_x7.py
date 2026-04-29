from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType


DEFAULT_BASE_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10")
DEFAULT_OFFICIAL_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated")
DEFAULT_GATE_REFERENCE_DIR = Path("data/7_modeling/ratt_gbdt_exp_x3_anchor_gate_probe_iter1_biasm2/core_history_set_gate_x3_current")
DEFAULT_OUTPUT_DIR = Path("data/7_modeling/ratt_gbdt_exp_x7_rank_aware_frontier_probe_iter1")

RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
X1_SCRIPT_PATH = Path("scripts/30_probe_ratt_gbdt_context_combiner_x1.py")
X2_SCRIPT_PATH = Path("scripts/32_probe_ratt_gbdt_pairwise_ranker_x2.py")
X3_SCRIPT_PATH = Path("scripts/33_probe_ratt_gbdt_history_encoder_x3.py")
SCRIPT_NAME = "scripts/43_probe_ratt_gbdt_rank_aware_frontier_x7.py"

OBJECTIVE_VARIANTS = (
    "pairwise_uniform",
    "pairwise_hardneg",
    "pairwise_hybrid_uniform",
    "pairwise_hybrid_hardneg",
)


@dataclass(frozen=True)
class FrontierRow:
    tx_id: str
    timestamp: str
    date: str
    label: int
    gate_score: float
    gate_probability: float
    x1_score: float
    x1_probability: float
    x3_score: float
    x3_probability: float
    feature_values: dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Probe X7 ranking-aware training on the current frontier family by keeping the "
            "current X3 anchor-gate score as the base and learning a bounded pairwise residual head."
        )
    )
    parser.add_argument("--base-model-dir", type=Path, default=DEFAULT_BASE_MODEL_DIR)
    parser.add_argument("--official-model-dir", type=Path, default=DEFAULT_OFFICIAL_MODEL_DIR)
    parser.add_argument("--gate-reference-dir", type=Path, default=DEFAULT_GATE_REFERENCE_DIR)
    parser.add_argument("--x1-reference-dir", type=Path, default=None)
    parser.add_argument("--x3-reference-dir", type=Path, default=None)
    parser.add_argument("--context-cache-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--objective",
        action="append",
        choices=OBJECTIVE_VARIANTS,
        default=[],
        help="Ranking objective to evaluate. Defaults to all declared X7 objectives.",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--l2", type=float, default=0.01)
    parser.add_argument("--negative-samples-per-positive", type=int, default=128)
    parser.add_argument("--topslice-negative-quantile", type=float, default=0.90)
    parser.add_argument("--pointwise-weight", type=float, default=0.20)
    parser.add_argument("--random-seed", type=int, default=2026)
    parser.add_argument("--device", choices=("cpu", "auto"), default="cpu")
    parser.add_argument(
        "--calibrate-validation-best-f1-to-half",
        action="store_true",
        help=(
            "Apply the standard intercept-only threshold refresh so the validation-best "
            "F1 threshold becomes probability 0.5."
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


def load_csv_by_tx_id(path: Path) -> dict[str, dict[str, str]]:
    require_file(path)
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        return {str(row["tx_id"]): row for row in reader}


def attach_frontier_scores(
    context_rows: list[object],
    *,
    gate_predictions: dict[str, dict[str, str]],
    x1_predictions: dict[str, dict[str, str]],
    x3_predictions: dict[str, dict[str, str]],
) -> list[FrontierRow]:
    rows: list[FrontierRow] = []
    for row in context_rows:
        gate_row = gate_predictions.get(row.tx_id)
        x1_row = x1_predictions.get(row.tx_id)
        x3_row = x3_predictions.get(row.tx_id)
        if gate_row is None or x1_row is None or x3_row is None:
            raise ValueError(f"Missing joined gate/X1/X3 prediction rows for tx_id={row.tx_id}")
        if int(gate_row["label"]) != int(row.label) or int(x1_row["label"]) != int(row.label) or int(x3_row["label"]) != int(row.label):
            raise ValueError(f"Label mismatch while joining frontier predictions for tx_id={row.tx_id}")
        rows.append(
            FrontierRow(
                tx_id=row.tx_id,
                timestamp=row.timestamp,
                date=row.date,
                label=int(row.label),
                gate_score=float(gate_row["score"]),
                gate_probability=float(gate_row["probability"]),
                x1_score=float(x1_row["score"]),
                x1_probability=float(x1_row["probability"]),
                x3_score=float(x3_row["score"]),
                x3_probability=float(x3_row["probability"]),
                feature_values=dict(row.feature_values),
            )
        )
    return rows


def feature_names() -> list[str]:
    return [
        "gate_logit",
        "x1_logit",
        "x3_logit",
        "x3_minus_x1_logit",
        "gate_minus_x1_logit",
        "gate_minus_x3_logit",
        "abs_x3_minus_x1_logit",
        "abs_gate_minus_x1_logit",
        "abs_gate_minus_x3_logit",
        "has_prior_pair",
        "cold_start_flag",
        "pair_log_prior_tx_count",
        "pair_log_active_day_count",
        "gate_logit_x_has_prior_pair",
        "gate_logit_x_cold_start_flag",
        "gate_logit_x_pair_log_prior_tx_count",
        "gate_logit_x_pair_log_active_day_count",
        "x3_minus_x1_logit_x_has_prior_pair",
        "x3_minus_x1_logit_x_pair_log_prior_tx_count",
        "x3_minus_x1_logit_x_pair_log_active_day_count",
    ]


def feature_value(row: FrontierRow, feature_name: str) -> float:
    if feature_name == "gate_logit":
        return float(row.gate_score)
    if feature_name == "x1_logit":
        return float(row.x1_score)
    if feature_name == "x3_logit":
        return float(row.x3_score)
    if feature_name == "x3_minus_x1_logit":
        return float(row.x3_score - row.x1_score)
    if feature_name == "gate_minus_x1_logit":
        return float(row.gate_score - row.x1_score)
    if feature_name == "gate_minus_x3_logit":
        return float(row.gate_score - row.x3_score)
    if feature_name == "abs_x3_minus_x1_logit":
        return abs(float(row.x3_score - row.x1_score))
    if feature_name == "abs_gate_minus_x1_logit":
        return abs(float(row.gate_score - row.x1_score))
    if feature_name == "abs_gate_minus_x3_logit":
        return abs(float(row.gate_score - row.x3_score))
    if feature_name.startswith("gate_logit_x_"):
        context_name = feature_name[len("gate_logit_x_") :]
        return float(row.gate_score) * float(row.feature_values[context_name])
    if feature_name.startswith("x3_minus_x1_logit_x_"):
        context_name = feature_name[len("x3_minus_x1_logit_x_") :]
        return float(row.x3_score - row.x1_score) * float(row.feature_values[context_name])
    return float(row.feature_values[feature_name])


def build_design_matrix(rows: list[FrontierRow]) -> tuple[list[list[float]], list[int], list[float]]:
    names = feature_names()
    matrix: list[list[float]] = []
    labels: list[int] = []
    anchors: list[float] = []
    for row in rows:
        matrix.append([feature_value(row, feature_name) for feature_name in names])
        labels.append(int(row.label))
        anchors.append(float(row.gate_score))
    return matrix, labels, anchors


def fit_pairwise_frontier_residual(
    *,
    rows: list[FrontierRow],
    feature_matrix: list[list[float]],
    labels: list[int],
    anchor_scores: list[float],
    objective_name: str,
    args: argparse.Namespace,
    ratt_module: ModuleType,
    x1_module: ModuleType,
    x2_module: ModuleType,
) -> tuple[dict[str, object], list[float], list[float]]:
    ratt_module.require_torch()
    torch = ratt_module.torch
    assert torch is not None

    random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.random_seed)

    device = torch.device("cpu")
    if args.device == "auto" and torch.cuda.is_available():
        device = torch.device("cuda")

    means, stds = x1_module.fit_standardization(feature_matrix)
    standardized = x1_module.apply_standardization(feature_matrix, means, stds)
    feature_tensor = torch.tensor(standardized, dtype=torch.float32, device=device)
    anchor_tensor = torch.tensor(anchor_scores, dtype=torch.float32, device=device)
    label_tensor = torch.tensor(labels, dtype=torch.float32, device=device)
    positive_indices = [index for index, label in enumerate(labels) if label == 1]
    positive_count = len(positive_indices)
    negative_count = len(labels) - positive_count
    if positive_count == 0 or negative_count == 0:
        raise ValueError("Need both positive and negative rows for X7 ranking.")

    base_scores = [float(row.gate_score) for row in rows]
    objective = x2_module.objective_config(objective_name)
    negative_pools = x2_module.prepare_negative_pools(
        rows=rows,
        labels=labels,
        base_scores=base_scores,
        objective_name=objective_name,
        topslice_negative_quantile=args.topslice_negative_quantile,
    )

    weights = torch.zeros(feature_tensor.shape[1], dtype=torch.float32, device=device, requires_grad=True)
    bias = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([weights, bias], lr=args.learning_rate)
    pos_weight = torch.tensor([max(1, negative_count) / max(1, positive_count)], dtype=torch.float32, device=device)
    pointwise_criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_loss = float("inf")
    best_epoch = -1
    best_weights: list[float] | None = None
    best_bias = 0.0
    epochs_without_improvement = 0
    rng = random.Random(args.random_seed)
    pointwise_weight = args.pointwise_weight if objective["pointwise_weight"] == "arg" else float(objective["pointwise_weight"])

    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad()
        logits = anchor_tensor + feature_tensor.matmul(weights) + bias

        pos_index_tensor = torch.tensor(positive_indices, dtype=torch.long, device=device)
        sampled_negative_indices: list[int] = []
        for pos_index in positive_indices:
            sampled_negative_indices.extend(
                x2_module.sample_negative_indices(
                    positive_row=rows[pos_index],
                    negative_pools=negative_pools,
                    sampling=str(objective["sampling"]),
                    same_day_only=bool(objective["same_day_only"]),
                    sample_count=args.negative_samples_per_positive,
                    rng=rng,
                )
            )
        neg_index_tensor = torch.tensor(sampled_negative_indices, dtype=torch.long, device=device)
        repeated_pos_index_tensor = pos_index_tensor.repeat_interleave(args.negative_samples_per_positive)

        pairwise_margin = logits[repeated_pos_index_tensor] - logits[neg_index_tensor]
        pairwise_loss = torch.nn.functional.softplus(-pairwise_margin).mean()
        total_loss = pairwise_loss
        if pointwise_weight > 0.0:
            pointwise_loss = pointwise_criterion(logits, label_tensor)
            total_loss = total_loss + (pointwise_weight * pointwise_loss)
        if args.l2 > 0.0:
            total_loss = total_loss + (args.l2 * torch.sum(weights * weights))
        total_loss.backward()
        optimizer.step()

        loss_value = float(total_loss.detach().cpu().item())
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
        raise RuntimeError("Failed to fit X7 ranking-aware frontier residual.")

    return (
        {
            "weights": best_weights,
            "bias": best_bias,
            "best_epoch": best_epoch,
            "best_loss": best_loss,
            "fit_row_count": len(labels),
            "fit_positive_count": positive_count,
            "fit_negative_count": negative_count,
            "negative_samples_per_positive": args.negative_samples_per_positive,
            "device": str(device),
            "objective_name": objective_name,
            "objective_config": objective,
            "top_cut_score": negative_pools["top_cut_score"],
            "pointwise_weight": pointwise_weight,
        },
        means,
        stds,
    )


def scores_from_residual(
    matrix: list[list[float]],
    anchors: list[float],
    weights: list[float],
    bias: float,
    means: list[float],
    stds: list[float],
    x1_module: ModuleType,
) -> list[float]:
    standardized = x1_module.apply_standardization(matrix, means, stds)
    return [
        float(anchor + bias + sum(value * weight for value, weight in zip(row, weights)))
        for anchor, row in zip(anchors, standardized)
    ]


def predictions_from_scores(rows: list[FrontierRow], scores: list[float], ratt_module: ModuleType, x1_module: ModuleType) -> list[object]:
    predictions: list[object] = []
    for row, score in zip(rows, scores):
        predictions.append(
            ratt_module.MetricPrediction(
                tx_id=row.tx_id,
                timestamp=row.timestamp,
                date=row.date,
                label=row.label,
                score=float(score),
                probability=float(x1_module.sigmoid(score)),
            )
        )
    return predictions


def write_report(summary_rows: list[dict[str, object]], output_path: Path) -> None:
    exploratory_rows = [row for row in summary_rows if row["row_kind"] == "exploratory"]
    best_ap = max(exploratory_rows, key=lambda row: float(row["test_average_precision"])) if exploratory_rows else None
    best_top = max(exploratory_rows, key=lambda row: float(row["test_top_0.1pct_precision"])) if exploratory_rows else None
    lines = [
        "# X7 Ranking-Aware Frontier Probe",
        "",
        "This probe keeps the current X3 anchor-gate score as the base and learns",
        "a bounded pairwise residual head over frontier-family score/context features.",
        "",
        "Exploratory-only status:",
        "",
        "- these results are for X7 learning only",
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
            "See `probe_summary.csv` and per-objective subdirectories for exact outputs.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    require_file(RATT_SCRIPT_PATH)
    require_file(X1_SCRIPT_PATH)
    require_file(X2_SCRIPT_PATH)
    require_file(X3_SCRIPT_PATH)
    require_file(args.base_model_dir / "validation_ratt_predictions.csv")
    require_file(args.base_model_dir / "test_ratt_predictions.csv")
    require_file(args.official_model_dir / "final_validation_predictions.csv")
    require_file(args.official_model_dir / "final_test_predictions.csv")
    require_file(args.gate_reference_dir / "final_validation_predictions.csv")
    require_file(args.gate_reference_dir / "final_test_predictions.csv")
    require_file(args.gate_reference_dir / "run_summary.json")

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_x7_probe")
    x1_module = load_module(X1_SCRIPT_PATH, "x1_context_combiner_x7_probe")
    x2_module = load_module(X2_SCRIPT_PATH, "x2_pairwise_ranker_x7_probe")
    x3_module = load_module(X3_SCRIPT_PATH, "x3_history_encoder_x7_probe")

    gate_run_summary = json.loads((args.gate_reference_dir / "run_summary.json").read_text(encoding="utf-8"))
    x1_reference_dir = args.x1_reference_dir or Path(str(gate_run_summary["anchor_reference_dir"]))
    x3_reference_dir = args.x3_reference_dir or Path(str(gate_run_summary["x3_candidate_dir"]))
    context_cache_path = args.context_cache_path or Path(str(gate_run_summary["context_cache_path"]))
    require_file(context_cache_path)
    require_file(x1_reference_dir / "final_validation_predictions.csv")
    require_file(x1_reference_dir / "final_test_predictions.csv")
    require_file(x3_reference_dir / "final_validation_predictions.csv")
    require_file(x3_reference_dir / "final_test_predictions.csv")

    rows_by_split = x1_module.load_context_cache(context_cache_path)
    validation_rows = attach_frontier_scores(
        rows_by_split["validation"],
        gate_predictions=load_csv_by_tx_id(args.gate_reference_dir / "final_validation_predictions.csv"),
        x1_predictions=load_csv_by_tx_id(x1_reference_dir / "final_validation_predictions.csv"),
        x3_predictions=load_csv_by_tx_id(x3_reference_dir / "final_validation_predictions.csv"),
    )
    test_rows = attach_frontier_scores(
        rows_by_split["test"],
        gate_predictions=load_csv_by_tx_id(args.gate_reference_dir / "final_test_predictions.csv"),
        x1_predictions=load_csv_by_tx_id(x1_reference_dir / "final_test_predictions.csv"),
        x3_predictions=load_csv_by_tx_id(x3_reference_dir / "final_test_predictions.csv"),
    )

    validation_matrix, validation_labels, validation_anchors = build_design_matrix(validation_rows)
    test_matrix, _test_labels, test_anchors = build_design_matrix(test_rows)
    objectives = args.objective or list(OBJECTIVE_VARIANTS)

    summary_rows: list[dict[str, object]] = []
    reference_predictions = {
        "official_canonical_w090": {
            "validation": x1_module.load_metric_predictions(args.official_model_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.official_model_dir, "test", ratt_module),
        },
        "x1_core_no_cold_start": {
            "validation": x1_module.load_metric_predictions(x1_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(x1_reference_dir, "test", ratt_module),
        },
        "x3_core_history_set_current_best": {
            "validation": x1_module.load_metric_predictions(x3_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(x3_reference_dir, "test", ratt_module),
        },
        "x3_anchor_gate_current_leader": {
            "validation": x1_module.load_metric_predictions(args.gate_reference_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.gate_reference_dir, "test", ratt_module),
        },
        "parent_stacker_only": {
            "validation": x1_module.load_metric_predictions(args.base_model_dir, "validation", ratt_module),
            "test": x1_module.load_metric_predictions(args.base_model_dir, "test", ratt_module),
        },
    }
    for reference_name, split_predictions in reference_predictions.items():
        metrics = ratt_module.compute_metrics(split_predictions, output_dir, save_predictions=False, include_train=False)
        summary_rows.append(x3_module.summary_row(reference_name, "reference", metrics))

    for objective_name in objectives:
        combo_dir = output_dir / objective_name
        combo_dir.mkdir(parents=True, exist_ok=True)
        print(f"Training X7 objective: {objective_name}")

        fit_summary, means, stds = fit_pairwise_frontier_residual(
            rows=validation_rows,
            feature_matrix=validation_matrix,
            labels=validation_labels,
            anchor_scores=validation_anchors,
            objective_name=objective_name,
            args=args,
            ratt_module=ratt_module,
            x1_module=x1_module,
            x2_module=x2_module,
        )
        validation_scores = scores_from_residual(
            validation_matrix,
            validation_anchors,
            fit_summary["weights"],
            fit_summary["bias"],
            means,
            stds,
            x1_module,
        )
        test_scores = scores_from_residual(
            test_matrix,
            test_anchors,
            fit_summary["weights"],
            fit_summary["bias"],
            means,
            stds,
            x1_module,
        )

        split_predictions = {
            "validation": predictions_from_scores(validation_rows, validation_scores, ratt_module, x1_module),
            "test": predictions_from_scores(test_rows, test_scores, ratt_module, x1_module),
        }
        calibration: dict[str, object] = {"enabled": False}
        if args.calibrate_validation_best_f1_to_half:
            initial_metrics = ratt_module.compute_metrics(
                split_predictions=split_predictions,
                output_dir=combo_dir,
                save_predictions=False,
                include_train=False,
            )
            threshold = float(initial_metrics["threshold_selection"]["validation_best_f1"]["threshold"])
            split_predictions = x2_module.calibrate_predictions_to_half(
                split_predictions=split_predictions,
                validation_threshold=threshold,
                ratt_module=ratt_module,
            )
            calibration = {
                "enabled": True,
                "method": "intercept_shift_validation_best_f1_threshold_to_probability_0.5",
                "source_validation_threshold": threshold,
            }

        metrics = ratt_module.compute_metrics(split_predictions=split_predictions, output_dir=combo_dir, save_predictions=False, include_train=False)
        x1_module.write_prediction_csv(split_predictions["validation"], combo_dir / "final_validation_predictions.csv")
        x1_module.write_prediction_csv(split_predictions["test"], combo_dir / "final_test_predictions.csv")
        shutil.copy2(args.base_model_dir / "validation_ratt_predictions.csv", combo_dir / "validation_ratt_predictions.csv")
        shutil.copy2(args.base_model_dir / "test_ratt_predictions.csv", combo_dir / "test_ratt_predictions.csv")

        model_payload = {
            "model_type": "ratt_gbdt_x7_rank_aware_frontier_v1",
            "script": SCRIPT_NAME,
            "base_model_dir": str(args.base_model_dir),
            "official_model_dir": str(args.official_model_dir),
            "gate_reference_dir": str(args.gate_reference_dir),
            "x1_reference_dir": str(x1_reference_dir),
            "x3_reference_dir": str(x3_reference_dir),
            "context_cache_path": str(context_cache_path),
            "feature_names": feature_names(),
            "objective_name": objective_name,
            "calibration": calibration,
            "standardization": {
                feature_name: {"mean": means[index], "stddev": stds[index]}
                for index, feature_name in enumerate(feature_names())
            },
            "fit_summary": fit_summary,
        }
        run_summary = {
            "script": SCRIPT_NAME,
            "objective_name": objective_name,
            "feature_names": feature_names(),
            "feature_count": len(feature_names()),
            "gate_reference_dir": str(args.gate_reference_dir),
            "x1_reference_dir": str(x1_reference_dir),
            "x3_reference_dir": str(x3_reference_dir),
            "context_cache_path": str(context_cache_path),
            "fit_summary": fit_summary,
            "calibration": calibration,
            "validation_average_precision": metrics["validation"]["average_precision"],
            "test_average_precision": metrics["test"]["average_precision"],
            "validation_top_0.1pct_precision": metrics["validation"]["top_slices"]["top_0.1pct"]["precision"],
            "test_top_0.1pct_precision": metrics["test"]["top_slices"]["top_0.1pct"]["precision"],
            "validation_f1_at_0.5": x3_module.f1_value(metrics, "validation", "probability_threshold_0_5"),
            "test_f1_at_0.5": x3_module.f1_value(metrics, "test", "probability_threshold_0_5"),
        }
        (combo_dir / "model.json").write_text(json.dumps(model_payload, indent=2) + "\n", encoding="utf-8")
        (combo_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")
        (combo_dir / "stacker_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

        summary_rows.append(x3_module.summary_row(objective_name, "exploratory", metrics))

    summary_rows.sort(key=lambda row: (-float(row["test_average_precision"]), row["row_name"]))
    x3_module.write_summary_csv(summary_rows, output_dir / "probe_summary.csv")
    (output_dir / "probe_summary.json").write_text(
        json.dumps(
            {
                "script": SCRIPT_NAME,
                "gate_reference_dir": str(args.gate_reference_dir),
                "x1_reference_dir": str(x1_reference_dir),
                "x3_reference_dir": str(x3_reference_dir),
                "context_cache_path": str(context_cache_path),
                "objectives": objectives,
                "calibrate_validation_best_f1_to_half": args.calibrate_validation_best_f1_to_half,
                "summary_rows": summary_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_report(summary_rows, output_dir / "probe_report.md")

    print("X7 ranking-aware frontier probe completed.")
    for row in summary_rows:
        print(
            f"{row['row_name']}: test AP={row['test_average_precision']}, "
            f"test top0.1={row['test_top_0.1pct_precision']}, test F1@0.5={row['test_f1_at_0.5']}"
        )


if __name__ == "__main__":
    main()
