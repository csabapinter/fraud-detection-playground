from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace


DEFAULT_MODEL_DIR = Path(
    "data/7_modeling/ratt_gbdt_exp_x10_conditional_third_expert_probe_iter1/"
    "core_history_set_gate_x10_x2_support_gap_router"
)
RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
X1_SCRIPT_PATH = Path("scripts/30_probe_ratt_gbdt_context_combiner_x1.py")
X3_SCRIPT_PATH = Path("scripts/33_probe_ratt_gbdt_history_encoder_x3.py")
X3_GATE_SCRIPT_PATH = Path("scripts/36_probe_ratt_gbdt_x3_anchor_gate.py")
X10_SCRIPT_PATH = Path("scripts/48_probe_ratt_gbdt_conditional_third_expert_x10.py")
SCRIPT_NAME = "scripts/49_diagnose_ratt_gbdt_conditional_third_expert_x10.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose the leading X10 conditional third-expert branches against the "
            "current X3 anchor-gate leader and the underlying X1/X2/X3 experts."
        )
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--x1-reference-dir", type=Path, default=None)
    parser.add_argument("--x2-reference-dir", type=Path, default=None)
    parser.add_argument("--x3-reference-dir", type=Path, default=None)
    parser.add_argument("--gate-reference-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--base-hidden-dim", type=int, default=16)
    parser.add_argument("--event-hidden-dim", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.10)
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


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_prediction_csv(path: Path) -> dict[str, dict[str, object]]:
    require_file(path)
    rows_by_tx_id: dict[str, dict[str, object]] = {}
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            timestamp = str(row["timestamp"])
            rows_by_tx_id[str(row["tx_id"])] = {
                "tx_id": str(row["tx_id"]),
                "timestamp": timestamp,
                "date": timestamp[:10],
                "label": int(row["label"]),
                "score": float(row["score"]),
                "probability": float(row["probability"]),
            }
    return rows_by_tx_id


def metric_predictions_for_rows(ratt_module: ModuleType, rows: list[dict[str, object]], prefix: str) -> list[object]:
    return [
        ratt_module.MetricPrediction(
            tx_id=str(row["tx_id"]),
            timestamp=str(row["timestamp"]),
            date=str(row["date"]),
            label=int(row["label"]),
            score=float(row[f"{prefix}_score"]),
            probability=float(row[f"{prefix}_probability"]),
        )
        for row in rows
    ]


def metrics_for_rows(ratt_module: ModuleType, rows: list[dict[str, object]], prefix: str) -> dict[str, object]:
    return ratt_module.metrics_from_predictions(metric_predictions_for_rows(ratt_module, rows, prefix))


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[midpoint])
    return float((ordered[midpoint - 1] + ordered[midpoint]) / 2.0)


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if q <= 0.0:
        return float(ordered[0])
    if q >= 1.0:
        return float(ordered[-1])
    index = int(math.floor((len(ordered) - 1) * q))
    return float(ordered[index])


def pearson_correlation(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or not xs:
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    centered_x = [value - mean_x for value in xs]
    centered_y = [value - mean_y for value in ys]
    cov = sum(x * y for x, y in zip(centered_x, centered_y))
    var_x = sum(x * x for x in centered_x)
    var_y = sum(y * y for y in centered_y)
    if var_x <= 1e-18 or var_y <= 1e-18:
        return None
    return float(cov / math.sqrt(var_x * var_y))


def pair_history_bucket(log_prior_tx_count: float, has_prior_pair: float) -> str:
    if has_prior_pair < 0.5:
        return "0"
    approx_count = max(1, int(round(math.expm1(float(log_prior_tx_count)))))
    if approx_count == 1:
        return "1"
    if 2 <= approx_count <= 5:
        return "2_5"
    if 6 <= approx_count <= 20:
        return "6_20"
    return "gt_20"


def disagreement_bucket(value: float, q25: float, q50: float, q75: float) -> str:
    if value < q25:
        return "q1"
    if value < q50:
        return "q2"
    if value < q75:
        return "q3"
    return "q4"


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(header)
        writer.writerows(rows)


def build_runtime_args(
    *,
    batch_size: int,
    gate_init_bias: float,
    base_hidden_dim: int,
    event_hidden_dim: int,
    dropout: float,
) -> SimpleNamespace:
    return SimpleNamespace(
        base_hidden_dim=base_hidden_dim,
        event_hidden_dim=event_hidden_dim,
        dropout=dropout,
        gate_init_bias=gate_init_bias,
        batch_size=batch_size,
        device="cpu",
    )


def main() -> None:
    args = parse_args()
    model_dir = args.model_dir
    run_summary_path = model_dir / "run_summary.json"
    model_path = model_dir / "model.pt"
    final_validation_path = model_dir / "final_validation_predictions.csv"
    final_test_path = model_dir / "final_test_predictions.csv"
    require_file(run_summary_path)
    require_file(model_path)
    require_file(final_validation_path)
    require_file(final_test_path)
    require_file(RATT_SCRIPT_PATH)
    require_file(X1_SCRIPT_PATH)
    require_file(X3_SCRIPT_PATH)
    require_file(X3_GATE_SCRIPT_PATH)
    require_file(X10_SCRIPT_PATH)

    run_summary = load_json(run_summary_path)
    x1_reference_dir = args.x1_reference_dir or Path(str(run_summary["anchor_reference_dir"]))
    x2_reference_dir = args.x2_reference_dir or Path(str(run_summary["x2_reference_dir"]))
    x3_reference_dir = args.x3_reference_dir or Path(str(run_summary["x3_candidate_dir"]))
    gate_reference_dir = args.gate_reference_dir or Path(str(run_summary["x3_gate_reference_dir"]))
    output_dir = args.output_dir or (model_dir.parent / f"{model_dir.name}_diagnosis")
    output_dir.mkdir(parents=True, exist_ok=True)

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_x10_diag")
    x1_module = load_module(X1_SCRIPT_PATH, "x1_context_combiner_x10_diag")
    x3_module = load_module(X3_SCRIPT_PATH, "x3_history_encoder_x10_diag")
    x3_gate_module = load_module(X3_GATE_SCRIPT_PATH, "x3_anchor_gate_x10_diag")
    x10_module = load_module(X10_SCRIPT_PATH, "x10_conditional_third_expert_diag")
    torch = x3_module.x3_require_torch(ratt_module)

    context_cache_path = Path(str(run_summary["context_cache_path"]))
    history_cache_path = Path(str(run_summary["history_cache_path"]))
    require_file(context_cache_path)
    require_file(history_cache_path)
    require_file(x1_reference_dir / "final_validation_predictions.csv")
    require_file(x1_reference_dir / "final_test_predictions.csv")
    require_file(x2_reference_dir / "final_validation_predictions.csv")
    require_file(x2_reference_dir / "final_test_predictions.csv")
    require_file(x3_reference_dir / "final_validation_predictions.csv")
    require_file(x3_reference_dir / "final_test_predictions.csv")
    require_file(gate_reference_dir / "final_validation_predictions.csv")
    require_file(gate_reference_dir / "final_test_predictions.csv")

    gate_run_summary = load_json(gate_reference_dir / "run_summary.json")
    gate_model_path = gate_reference_dir / "model.pt"
    require_file(gate_model_path)
    gate_history_cache_path = Path(str(gate_run_summary["history_cache_path"]))
    require_file(gate_history_cache_path)

    rows_by_split = x1_module.load_context_cache(context_cache_path)
    validation_rows = rows_by_split["validation"]
    test_rows = rows_by_split["test"]

    x1_validation = parse_prediction_csv(x1_reference_dir / "final_validation_predictions.csv")
    x1_test = parse_prediction_csv(x1_reference_dir / "final_test_predictions.csv")
    x2_validation = parse_prediction_csv(x2_reference_dir / "final_validation_predictions.csv")
    x2_test = parse_prediction_csv(x2_reference_dir / "final_test_predictions.csv")
    x3_validation = parse_prediction_csv(x3_reference_dir / "final_validation_predictions.csv")
    x3_test = parse_prediction_csv(x3_reference_dir / "final_test_predictions.csv")
    x3_gate_validation = parse_prediction_csv(gate_reference_dir / "final_validation_predictions.csv")
    x3_gate_test = parse_prediction_csv(gate_reference_dir / "final_test_predictions.csv")
    x10_validation = parse_prediction_csv(final_validation_path)
    x10_test = parse_prediction_csv(final_test_path)

    x1_validation_scores = {tx_id: float(row["score"]) for tx_id, row in x1_validation.items()}
    x1_test_scores = {tx_id: float(row["score"]) for tx_id, row in x1_test.items()}
    x2_validation_scores = {tx_id: float(row["score"]) for tx_id, row in x2_validation.items()}
    x2_test_scores = {tx_id: float(row["score"]) for tx_id, row in x2_test.items()}
    x3_validation_scores = {tx_id: float(row["score"]) for tx_id, row in x3_validation.items()}
    x3_test_scores = {tx_id: float(row["score"]) for tx_id, row in x3_test.items()}

    variant_name = str(run_summary["variant_name"])
    x10_validation_base, _val_labels, x10_anchor_validation, x10_candidate_delta_validation, _ = x10_module.build_x10_base_matrix(
        validation_rows,
        x1_scores_by_tx_id=x1_validation_scores,
        x2_scores_by_tx_id=x2_validation_scores,
        x3_scores_by_tx_id=x3_validation_scores,
        variant_name=variant_name,
        x1_module=x1_module,
    )
    x10_test_base, _test_labels, x10_anchor_test, x10_candidate_delta_test, _ = x10_module.build_x10_base_matrix(
        test_rows,
        x1_scores_by_tx_id=x1_test_scores,
        x2_scores_by_tx_id=x2_test_scores,
        x3_scores_by_tx_id=x3_test_scores,
        variant_name=variant_name,
        x1_module=x1_module,
    )

    x10_history_cache = torch.load(history_cache_path, map_location="cpu")
    x10_model_bundle = torch.load(model_path, map_location="cpu")
    x10_runtime_args = build_runtime_args(
        batch_size=int(run_summary["fit_summary"]["batch_size"]),
        gate_init_bias=float(x10_model_bundle["gate_init_bias"]),
        base_hidden_dim=int(args.base_hidden_dim),
        event_hidden_dim=int(args.event_hidden_dim),
        dropout=float(args.dropout),
    )
    x10_model = x3_gate_module.gate_model_factory(
        base_input_dim=len(x10_validation_base[0]),
        event_input_dim=x10_history_cache["validation_history_features"].shape[2],
        args=x10_runtime_args,
        x3_module=x3_module,
        torch_module=torch,
    ).cpu()
    x10_model.load_state_dict(x10_model_bundle["model_state_dict"])
    _x10_validation_scores, x10_validation_gates = x3_gate_module.score_anchor_gate(
        model=x10_model,
        base_matrix=x10_validation_base,
        anchor_scores=x10_anchor_validation,
        candidate_deltas=x10_candidate_delta_validation,
        history_features=x10_history_cache["validation_history_features"],
        history_mask=x10_history_cache["validation_history_mask"],
        base_means=x10_model_bundle["base_means"],
        base_stds=x10_model_bundle["base_stds"],
        history_mean=x10_model_bundle["history_mean"],
        history_std=x10_model_bundle["history_std"],
        args=x10_runtime_args,
        ratt_module=ratt_module,
        x3_module=x3_module,
    )
    _x10_test_scores, x10_test_gates = x3_gate_module.score_anchor_gate(
        model=x10_model,
        base_matrix=x10_test_base,
        anchor_scores=x10_anchor_test,
        candidate_deltas=x10_candidate_delta_test,
        history_features=x10_history_cache["test_history_features"],
        history_mask=x10_history_cache["test_history_mask"],
        base_means=x10_model_bundle["base_means"],
        base_stds=x10_model_bundle["base_stds"],
        history_mean=x10_model_bundle["history_mean"],
        history_std=x10_model_bundle["history_std"],
        args=x10_runtime_args,
        ratt_module=ratt_module,
        x3_module=x3_module,
    )

    gate_history_cache = torch.load(gate_history_cache_path, map_location="cpu")
    gate_runtime_args = build_runtime_args(
        batch_size=int(gate_run_summary["fit_summary"]["batch_size"]),
        gate_init_bias=float(gate_run_summary["fit_summary"]["gate_init_bias"]),
        base_hidden_dim=int(args.base_hidden_dim),
        event_hidden_dim=int(args.event_hidden_dim),
        dropout=float(args.dropout),
    )
    gate_model_bundle = torch.load(gate_model_path, map_location="cpu")
    gate_validation_base, _gate_val_labels, gate_anchor_validation, gate_candidate_delta_validation, _ = x3_gate_module.build_anchor_gate_matrix(
        validation_rows,
        x1_validation_scores,
        x3_validation_scores,
        x1_module,
    )
    gate_test_base, _gate_test_labels, gate_anchor_test, gate_candidate_delta_test, _ = x3_gate_module.build_anchor_gate_matrix(
        test_rows,
        x1_test_scores,
        x3_test_scores,
        x1_module,
    )
    gate_model = x3_gate_module.gate_model_factory(
        base_input_dim=len(gate_validation_base[0]),
        event_input_dim=gate_history_cache["validation_history_features"].shape[2],
        args=gate_runtime_args,
        x3_module=x3_module,
        torch_module=torch,
    ).cpu()
    gate_model.load_state_dict(gate_model_bundle["model_state_dict"])
    _gate_validation_scores, gate_validation_gates = x3_gate_module.score_anchor_gate(
        model=gate_model,
        base_matrix=gate_validation_base,
        anchor_scores=gate_anchor_validation,
        candidate_deltas=gate_candidate_delta_validation,
        history_features=gate_history_cache["validation_history_features"],
        history_mask=gate_history_cache["validation_history_mask"],
        base_means=gate_model_bundle["base_means"],
        base_stds=gate_model_bundle["base_stds"],
        history_mean=gate_model_bundle["history_mean"],
        history_std=gate_model_bundle["history_std"],
        args=gate_runtime_args,
        ratt_module=ratt_module,
        x3_module=x3_module,
    )
    _gate_test_scores, gate_test_gates = x3_gate_module.score_anchor_gate(
        model=gate_model,
        base_matrix=gate_test_base,
        anchor_scores=gate_anchor_test,
        candidate_deltas=gate_candidate_delta_test,
        history_features=gate_history_cache["test_history_features"],
        history_mask=gate_history_cache["test_history_mask"],
        base_means=gate_model_bundle["base_means"],
        base_stds=gate_model_bundle["base_stds"],
        history_mean=gate_model_bundle["history_mean"],
        history_std=gate_model_bundle["history_std"],
        args=gate_runtime_args,
        ratt_module=ratt_module,
        x3_module=x3_module,
    )

    def build_rows(
        split_rows: list[object],
        x1_predictions: dict[str, dict[str, object]],
        x2_predictions: dict[str, dict[str, object]],
        x3_predictions: dict[str, dict[str, object]],
        x3_gate_predictions: dict[str, dict[str, object]],
        x10_predictions: dict[str, dict[str, object]],
        x10_gates: list[float],
        x3_gate_values: list[float],
    ) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for row, x10_gate, x3_gate_value in zip(split_rows, x10_gates, x3_gate_values):
            tx_id = row.tx_id
            x1_row = x1_predictions[tx_id]
            x2_row = x2_predictions[tx_id]
            x3_row = x3_predictions[tx_id]
            x3_gate_row = x3_gate_predictions[tx_id]
            x10_row = x10_predictions[tx_id]
            feature_values = row.feature_values
            has_prior_pair = float(feature_values["has_prior_pair"])
            cold_start_flag = float(feature_values["cold_start_flag"])
            pair_log_prior_tx_count = float(feature_values["pair_log_prior_tx_count"])
            pair_log_active_day_count = float(feature_values["pair_log_active_day_count"])
            x1_score = float(x1_row["score"])
            x2_score = float(x2_row["score"])
            x3_score = float(x3_row["score"])
            abs_x2_minus_x3 = abs(x2_score - x3_score)
            rows.append(
                {
                    "tx_id": tx_id,
                    "timestamp": str(x10_row["timestamp"]),
                    "date": str(x10_row["date"]),
                    "label": int(x10_row["label"]),
                    "x1_score": x1_score,
                    "x1_probability": float(x1_row["probability"]),
                    "x2_score": x2_score,
                    "x2_probability": float(x2_row["probability"]),
                    "x3_score": x3_score,
                    "x3_probability": float(x3_row["probability"]),
                    "x3_gate_score": float(x3_gate_row["score"]),
                    "x3_gate_probability": float(x3_gate_row["probability"]),
                    "x10_score": float(x10_row["score"]),
                    "x10_probability": float(x10_row["probability"]),
                    "x10_gate": float(x10_gate),
                    "x3_gate": float(x3_gate_value),
                    "gate_abs_diff": abs(float(x10_gate) - float(x3_gate_value)),
                    "candidate_delta": x3_score - x1_score,
                    "x2_minus_x1": x2_score - x1_score,
                    "x2_minus_x3": x2_score - x3_score,
                    "abs_x2_minus_x3": abs_x2_minus_x3,
                    "has_prior_pair": has_prior_pair,
                    "cold_start_flag": cold_start_flag,
                    "pair_log_prior_tx_count": pair_log_prior_tx_count,
                    "pair_log_active_day_count": pair_log_active_day_count,
                    "pair_history_bucket": pair_history_bucket(pair_log_prior_tx_count, has_prior_pair),
                }
            )
        return rows

    validation_combined = build_rows(
        validation_rows,
        x1_validation,
        x2_validation,
        x3_validation,
        x3_gate_validation,
        x10_validation,
        x10_validation_gates,
        gate_validation_gates,
    )
    test_combined = build_rows(
        test_rows,
        x1_test,
        x2_test,
        x3_test,
        x3_gate_test,
        x10_test,
        x10_test_gates,
        gate_test_gates,
    )

    pair_active_rows = [row for row in test_combined if row["has_prior_pair"] >= 0.5]
    cold_start_rows = [row for row in test_combined if row["cold_start_flag"] >= 0.5]
    hardest_day = sorted({str(row["date"]) for row in test_combined})[0]
    hardest_day_rows = [row for row in test_combined if str(row["date"]) == hardest_day]

    disagreement_values = [float(row["abs_x2_minus_x3"]) for row in test_combined]
    q25 = quantile(disagreement_values, 0.25) or 0.0
    q50 = quantile(disagreement_values, 0.50) or 0.0
    q75 = quantile(disagreement_values, 0.75) or 0.0
    for row in validation_combined:
        row["disagreement_bucket"] = disagreement_bucket(float(row["abs_x2_minus_x3"]), q25, q50, q75)
    for row in test_combined:
        row["disagreement_bucket"] = disagreement_bucket(float(row["abs_x2_minus_x3"]), q25, q50, q75)

    comparison_summary = {
        "script": SCRIPT_NAME,
        "model_dir": str(model_dir),
        "x1_reference_dir": str(x1_reference_dir),
        "x2_reference_dir": str(x2_reference_dir),
        "x3_reference_dir": str(x3_reference_dir),
        "gate_reference_dir": str(gate_reference_dir),
        "variant_name": variant_name,
        "all_test_ap": {
            "x3_anchor_gate": metrics_for_rows(ratt_module, test_combined, "x3_gate")["average_precision"],
            "x10_conditional_third_expert": metrics_for_rows(ratt_module, test_combined, "x10")["average_precision"],
        },
        "pair_active_ap": {
            "x1_anchor": metrics_for_rows(ratt_module, pair_active_rows, "x1")["average_precision"],
            "x2_specialist": metrics_for_rows(ratt_module, pair_active_rows, "x2")["average_precision"],
            "x3_raw": metrics_for_rows(ratt_module, pair_active_rows, "x3")["average_precision"],
            "x3_anchor_gate": metrics_for_rows(ratt_module, pair_active_rows, "x3_gate")["average_precision"],
            "x10_conditional_third_expert": metrics_for_rows(ratt_module, pair_active_rows, "x10")["average_precision"],
        },
        "cold_start_ap": {
            "x3_anchor_gate": metrics_for_rows(ratt_module, cold_start_rows, "x3_gate")["average_precision"],
            "x10_conditional_third_expert": metrics_for_rows(ratt_module, cold_start_rows, "x10")["average_precision"],
        },
        "hardest_day": hardest_day,
        "hardest_day_ap": {
            "x3_anchor_gate": metrics_for_rows(ratt_module, hardest_day_rows, "x3_gate")["average_precision"],
            "x10_conditional_third_expert": metrics_for_rows(ratt_module, hardest_day_rows, "x10")["average_precision"],
        },
        "gate_alignment": {
            "x10_gate_vs_x3_gate_correlation": pearson_correlation(
                [float(row["x10_gate"]) for row in test_combined],
                [float(row["x3_gate"]) for row in test_combined],
            ),
            "mean_x10_gate": mean([float(row["x10_gate"]) for row in test_combined]),
            "mean_x3_gate": mean([float(row["x3_gate"]) for row in test_combined]),
            "mean_gate_abs_diff": mean([float(row["gate_abs_diff"]) for row in test_combined]),
            "median_x10_gate": median([float(row["x10_gate"]) for row in test_combined]),
            "median_x3_gate": median([float(row["x3_gate"]) for row in test_combined]),
            "x10_gate_q10": quantile([float(row["x10_gate"]) for row in test_combined], 0.10),
            "x10_gate_q50": quantile([float(row["x10_gate"]) for row in test_combined], 0.50),
            "x10_gate_q90": quantile([float(row["x10_gate"]) for row in test_combined], 0.90),
        },
        "special_slice_gate_means": {
            "pair_active_positives": {
                "row_count": sum(1 for row in test_combined if row["has_prior_pair"] >= 0.5 and row["label"] == 1),
                "x10_gate_mean": mean([float(row["x10_gate"]) for row in test_combined if row["has_prior_pair"] >= 0.5 and row["label"] == 1]),
                "x3_gate_mean": mean([float(row["x3_gate"]) for row in test_combined if row["has_prior_pair"] >= 0.5 and row["label"] == 1]),
            },
            "pair_active_negatives": {
                "row_count": sum(1 for row in test_combined if row["has_prior_pair"] >= 0.5 and row["label"] == 0),
                "x10_gate_mean": mean([float(row["x10_gate"]) for row in test_combined if row["has_prior_pair"] >= 0.5 and row["label"] == 0]),
                "x3_gate_mean": mean([float(row["x3_gate"]) for row in test_combined if row["has_prior_pair"] >= 0.5 and row["label"] == 0]),
            },
            "cold_start_positives": {
                "row_count": sum(1 for row in test_combined if row["cold_start_flag"] >= 0.5 and row["label"] == 1),
                "x10_gate_mean": mean([float(row["x10_gate"]) for row in test_combined if row["cold_start_flag"] >= 0.5 and row["label"] == 1]),
                "x3_gate_mean": mean([float(row["x3_gate"]) for row in test_combined if row["cold_start_flag"] >= 0.5 and row["label"] == 1]),
            },
            "cold_start_negatives": {
                "row_count": sum(1 for row in test_combined if row["cold_start_flag"] >= 0.5 and row["label"] == 0),
                "x10_gate_mean": mean([float(row["x10_gate"]) for row in test_combined if row["cold_start_flag"] >= 0.5 and row["label"] == 0]),
                "x3_gate_mean": mean([float(row["x3_gate"]) for row in test_combined if row["cold_start_flag"] >= 0.5 and row["label"] == 0]),
            },
        },
        "disagreement_quantiles_abs_x2_minus_x3": {
            "q25": q25,
            "q50": q50,
            "q75": q75,
        },
    }

    pair_history_bucket_rows: list[list[object]] = []
    for bucket in ("0", "1", "2_5", "6_20", "gt_20"):
        selected = [row for row in test_combined if row["pair_history_bucket"] == bucket]
        pair_history_bucket_rows.append(
            [
                bucket,
                len(selected),
                mean([float(row["x10_gate"]) for row in selected]),
                mean([float(row["x3_gate"]) for row in selected]),
                mean([float(row["gate_abs_diff"]) for row in selected]),
                metrics_for_rows(ratt_module, selected, "x10")["average_precision"] if selected else None,
                metrics_for_rows(ratt_module, selected, "x3_gate")["average_precision"] if selected else None,
            ]
        )

    disagreement_bucket_rows: list[list[object]] = []
    for bucket in ("q1", "q2", "q3", "q4"):
        selected = [row for row in test_combined if row["disagreement_bucket"] == bucket]
        disagreement_bucket_rows.append(
            [
                bucket,
                len(selected),
                mean([float(row["abs_x2_minus_x3"]) for row in selected]),
                mean([float(row["x10_gate"]) for row in selected]),
                mean([float(row["x3_gate"]) for row in selected]),
                mean([float(row["gate_abs_diff"]) for row in selected]),
                metrics_for_rows(ratt_module, selected, "x10")["average_precision"] if selected else None,
                metrics_for_rows(ratt_module, selected, "x3_gate")["average_precision"] if selected else None,
            ]
        )

    (output_dir / "comparison_summary.json").write_text(json.dumps(comparison_summary, indent=2) + "\n", encoding="utf-8")
    write_csv(
        output_dir / "pair_history_bucket_summary.csv",
        [
            "pair_history_bucket",
            "row_count",
            "x10_gate_mean",
            "x3_gate_mean",
            "gate_abs_diff_mean",
            "x10_ap",
            "x3_gate_ap",
        ],
        pair_history_bucket_rows,
    )
    write_csv(
        output_dir / "disagreement_bucket_summary.csv",
        [
            "disagreement_bucket",
            "row_count",
            "abs_x2_minus_x3_mean",
            "x10_gate_mean",
            "x3_gate_mean",
            "gate_abs_diff_mean",
            "x10_ap",
            "x3_gate_ap",
        ],
        disagreement_bucket_rows,
    )

    report_lines = [
        "# X10 Conditional Third-Expert Diagnosis",
        "",
        f"- diagnosed model: `{model_dir}`",
        f"- variant: `{variant_name}`",
        "",
        "Key slice comparison:",
        "",
        f"- all-test AP: X3 gate `{comparison_summary['all_test_ap']['x3_anchor_gate']}` vs X10 `{comparison_summary['all_test_ap']['x10_conditional_third_expert']}`",
        f"- pair-active AP: X3 gate `{comparison_summary['pair_active_ap']['x3_anchor_gate']}` vs X10 `{comparison_summary['pair_active_ap']['x10_conditional_third_expert']}`",
        f"- cold-start AP: X3 gate `{comparison_summary['cold_start_ap']['x3_anchor_gate']}` vs X10 `{comparison_summary['cold_start_ap']['x10_conditional_third_expert']}`",
        f"- hardest-day AP: X3 gate `{comparison_summary['hardest_day_ap']['x3_anchor_gate']}` vs X10 `{comparison_summary['hardest_day_ap']['x10_conditional_third_expert']}`",
        "",
        "Artifacts:",
        "",
        "- `comparison_summary.json`",
        "- `pair_history_bucket_summary.csv`",
        "- `disagreement_bucket_summary.csv`",
    ]
    (output_dir / "diagnosis_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("X10 conditional third-expert diagnosis completed.")
    print(json.dumps(comparison_summary, indent=2))


if __name__ == "__main__":
    main()
