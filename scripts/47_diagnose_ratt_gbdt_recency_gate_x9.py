from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace


DEFAULT_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_exp_x9_recency_gate_probe_iter1/core_history_set_gate_x9_recency_stats")
RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
X1_SCRIPT_PATH = Path("scripts/30_probe_ratt_gbdt_context_combiner_x1.py")
X3_SCRIPT_PATH = Path("scripts/33_probe_ratt_gbdt_history_encoder_x3.py")
X3_GATE_SCRIPT_PATH = Path("scripts/36_probe_ratt_gbdt_x3_anchor_gate.py")
X9_SCRIPT_PATH = Path("scripts/46_probe_ratt_gbdt_recency_gate_x9.py")
SCRIPT_NAME = "scripts/47_diagnose_ratt_gbdt_recency_gate_x9.py"
RECENCY_SCORE_INDEX = 5
RECENT_THRESHOLD = 0.50
VERY_RECENT_THRESHOLD = 0.80


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose the strongest X9 recency-aware gate branch against the current "
            "X3 anchor-gate leader."
        )
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--x1-reference-dir", type=Path, default=None)
    parser.add_argument("--x3-reference-dir", type=Path, default=None)
    parser.add_argument("--gate-reference-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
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


def recent_share_bucket(recent_share: float) -> str:
    if recent_share < 0.25:
        return "lt_0_25"
    if recent_share < 0.50:
        return "0_25_to_0_50"
    if recent_share < 0.75:
        return "0_50_to_0_75"
    return "ge_0_75"


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(header)
        writer.writerows(rows)


def build_gate_runtime_args(run_summary: dict[str, object]) -> SimpleNamespace:
    fit_summary = dict(run_summary["fit_summary"])
    return SimpleNamespace(
        base_hidden_dim=16,
        event_hidden_dim=16,
        dropout=0.10,
        gate_init_bias=float(run_summary["gate_init_bias"]),
        batch_size=int(fit_summary["batch_size"]),
        device="cpu",
    )


def compute_recency_vectors(history_features: object, history_mask: object) -> tuple[list[float], list[float], list[float], list[float]]:
    recency_scores = history_features[:, :, RECENCY_SCORE_INDEX].to(dtype=history_features.dtype)
    mask_float = history_mask.to(dtype=history_features.dtype)
    count = mask_float.sum(dim=1).clamp_min(1.0)
    recency_mean = ((recency_scores * mask_float).sum(dim=1) / count).detach().cpu().tolist()
    masked_recency = recency_scores.masked_fill(~history_mask, -1e9)
    recency_max = masked_recency.max(dim=1).values
    empty_rows = ~history_mask.any(dim=1)
    if empty_rows.any():
        recency_max = recency_max.clone()
        recency_max[empty_rows] = 0.0
    recent_share = (((recency_scores >= RECENT_THRESHOLD).to(dtype=history_features.dtype) * mask_float).sum(dim=1) / count).detach().cpu().tolist()
    very_recent_share = (((recency_scores >= VERY_RECENT_THRESHOLD).to(dtype=history_features.dtype) * mask_float).sum(dim=1) / count).detach().cpu().tolist()
    return (
        [float(value) for value in recency_mean],
        [float(value) for value in recency_max.detach().cpu().tolist()],
        [float(value) for value in recent_share],
        [float(value) for value in very_recent_share],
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
    require_file(X9_SCRIPT_PATH)

    run_summary = load_json(run_summary_path)
    x1_reference_dir = args.x1_reference_dir or Path(str(run_summary["anchor_reference_dir"]))
    x3_reference_dir = args.x3_reference_dir or Path(str(run_summary["x3_candidate_dir"]))
    gate_reference_dir = args.gate_reference_dir or Path(str(run_summary["x3_gate_reference_dir"]))
    output_dir = args.output_dir or (model_dir.parent / f"{model_dir.name}_diagnosis")
    output_dir.mkdir(parents=True, exist_ok=True)

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_x9_diag")
    x1_module = load_module(X1_SCRIPT_PATH, "x1_context_combiner_x9_diag")
    x3_module = load_module(X3_SCRIPT_PATH, "x3_history_encoder_x9_diag")
    x3_gate_module = load_module(X3_GATE_SCRIPT_PATH, "x3_anchor_gate_x9_diag")
    x9_module = load_module(X9_SCRIPT_PATH, "x9_recency_gate_diag")
    torch = x3_module.x3_require_torch(ratt_module)

    context_cache_path = Path(str(run_summary["context_cache_path"]))
    history_cache_path = Path(str(run_summary["history_cache_path"]))
    require_file(context_cache_path)
    require_file(history_cache_path)
    require_file(x1_reference_dir / "final_validation_predictions.csv")
    require_file(x1_reference_dir / "final_test_predictions.csv")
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
    x3_validation = parse_prediction_csv(x3_reference_dir / "final_validation_predictions.csv")
    x3_test = parse_prediction_csv(x3_reference_dir / "final_test_predictions.csv")
    x3_gate_validation = parse_prediction_csv(gate_reference_dir / "final_validation_predictions.csv")
    x3_gate_test = parse_prediction_csv(gate_reference_dir / "final_test_predictions.csv")
    x9_validation = parse_prediction_csv(final_validation_path)
    x9_test = parse_prediction_csv(final_test_path)

    anchor_scores_validation = {tx_id: float(row["score"]) for tx_id, row in x1_validation.items()}
    anchor_scores_test = {tx_id: float(row["score"]) for tx_id, row in x1_test.items()}
    candidate_scores_validation = {tx_id: float(row["score"]) for tx_id, row in x3_validation.items()}
    candidate_scores_test = {tx_id: float(row["score"]) for tx_id, row in x3_test.items()}

    x9_validation_base, _val_labels, x9_anchor_validation, x9_candidate_delta_validation, _ = x3_gate_module.build_anchor_gate_matrix(
        validation_rows,
        anchor_scores_validation,
        candidate_scores_validation,
        x1_module,
    )
    x9_test_base, _test_labels, x9_anchor_test, x9_candidate_delta_test, _ = x3_gate_module.build_anchor_gate_matrix(
        test_rows,
        anchor_scores_test,
        candidate_scores_test,
        x1_module,
    )
    x9_history_cache = torch.load(history_cache_path, map_location="cpu")
    x9_model_bundle = torch.load(model_path, map_location="cpu")
    x9_args = SimpleNamespace(batch_size=int(run_summary["fit_summary"]["batch_size"]), device="cpu")
    x9_model = x9_module.x9_model_factory(
        variant_name=str(run_summary["variant_name"]),
        base_input_dim=len(x9_validation_base[0]),
        event_input_dim=x9_history_cache["validation_history_features"].shape[2],
        args=SimpleNamespace(
            base_hidden_dim=16,
            event_hidden_dim=16,
            dropout=0.10,
            gate_init_bias=float(x9_model_bundle["gate_init_bias"]),
        ),
        x3_module=x3_module,
        torch_module=torch,
    ).cpu()
    x9_model.load_state_dict(x9_model_bundle["model_state_dict"])
    _x9_validation_scores, x9_validation_gates = x9_module.score_x9_gate(
        variant_name=str(run_summary["variant_name"]),
        model=x9_model,
        base_matrix=x9_validation_base,
        anchor_scores=x9_anchor_validation,
        candidate_deltas=x9_candidate_delta_validation,
        history_features=x9_history_cache["validation_history_features"],
        history_mask=x9_history_cache["validation_history_mask"],
        base_means=x9_model_bundle["base_means"],
        base_stds=x9_model_bundle["base_stds"],
        history_mean=x9_model_bundle["history_mean"],
        history_std=x9_model_bundle["history_std"],
        args=x9_args,
        ratt_module=ratt_module,
        x3_module=x3_module,
    )
    _x9_test_scores, x9_test_gates = x9_module.score_x9_gate(
        variant_name=str(run_summary["variant_name"]),
        model=x9_model,
        base_matrix=x9_test_base,
        anchor_scores=x9_anchor_test,
        candidate_deltas=x9_candidate_delta_test,
        history_features=x9_history_cache["test_history_features"],
        history_mask=x9_history_cache["test_history_mask"],
        base_means=x9_model_bundle["base_means"],
        base_stds=x9_model_bundle["base_stds"],
        history_mean=x9_model_bundle["history_mean"],
        history_std=x9_model_bundle["history_std"],
        args=x9_args,
        ratt_module=ratt_module,
        x3_module=x3_module,
    )

    gate_history_cache = torch.load(gate_history_cache_path, map_location="cpu")
    gate_runtime_args = build_gate_runtime_args(gate_run_summary)
    gate_model_bundle = torch.load(gate_model_path, map_location="cpu")
    gate_validation_base, _ignored_labels, gate_anchor_validation, gate_candidate_delta_validation, _ = x3_gate_module.build_anchor_gate_matrix(
        validation_rows,
        anchor_scores_validation,
        candidate_scores_validation,
        x1_module,
    )
    gate_test_base, _ignored_test_labels, gate_anchor_test, gate_candidate_delta_test, _ = x3_gate_module.build_anchor_gate_matrix(
        test_rows,
        anchor_scores_test,
        candidate_scores_test,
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

    validation_recency_mean, validation_recency_max, validation_recent_share, validation_very_recent_share = compute_recency_vectors(
        x9_history_cache["validation_history_features"].to(dtype=torch.float32),
        x9_history_cache["validation_history_mask"],
    )
    test_recency_mean, test_recency_max, test_recent_share, test_very_recent_share = compute_recency_vectors(
        x9_history_cache["test_history_features"].to(dtype=torch.float32),
        x9_history_cache["test_history_mask"],
    )

    def build_rows(
        split_rows: list[object],
        x1_predictions: dict[str, dict[str, object]],
        x3_predictions: dict[str, dict[str, object]],
        x3_gate_predictions: dict[str, dict[str, object]],
        x9_predictions: dict[str, dict[str, object]],
        x9_gates: list[float],
        x3_gate_values: list[float],
        recency_mean: list[float],
        recency_max: list[float],
        recent_share: list[float],
        very_recent_share: list[float],
    ) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for row, x9_gate, x3_gate_value, rec_mean, rec_max, rec_share, very_rec_share in zip(
            split_rows,
            x9_gates,
            x3_gate_values,
            recency_mean,
            recency_max,
            recent_share,
            very_recent_share,
        ):
            tx_id = row.tx_id
            x1_row = x1_predictions[tx_id]
            x3_row = x3_predictions[tx_id]
            x3_gate_row = x3_gate_predictions[tx_id]
            x9_row = x9_predictions[tx_id]
            feature_values = row.feature_values
            has_prior_pair = float(feature_values["has_prior_pair"])
            cold_start_flag = float(feature_values["cold_start_flag"])
            pair_log_prior_tx_count = float(feature_values["pair_log_prior_tx_count"])
            pair_log_active_day_count = float(feature_values["pair_log_active_day_count"])
            rows.append(
                {
                    "tx_id": tx_id,
                    "timestamp": str(x9_row["timestamp"]),
                    "date": str(x9_row["date"]),
                    "label": int(x9_row["label"]),
                    "x1_score": float(x1_row["score"]),
                    "x1_probability": float(x1_row["probability"]),
                    "x3_score": float(x3_row["score"]),
                    "x3_probability": float(x3_row["probability"]),
                    "x3_gate_score": float(x3_gate_row["score"]),
                    "x3_gate_probability": float(x3_gate_row["probability"]),
                    "x9_score": float(x9_row["score"]),
                    "x9_probability": float(x9_row["probability"]),
                    "x9_gate": float(x9_gate),
                    "x3_gate": float(x3_gate_value),
                    "gate_abs_diff": abs(float(x9_gate) - float(x3_gate_value)),
                    "candidate_delta": float(x3_row["score"]) - float(x1_row["score"]),
                    "has_prior_pair": has_prior_pair,
                    "cold_start_flag": cold_start_flag,
                    "pair_log_prior_tx_count": pair_log_prior_tx_count,
                    "pair_log_active_day_count": pair_log_active_day_count,
                    "pair_history_bucket": pair_history_bucket(pair_log_prior_tx_count, has_prior_pair),
                    "recency_mean": float(rec_mean),
                    "recency_max": float(rec_max),
                    "recent_share": float(rec_share),
                    "very_recent_share": float(very_rec_share),
                    "recent_share_bucket": recent_share_bucket(float(rec_share)),
                }
            )
        return rows

    validation_combined = build_rows(
        validation_rows,
        x1_validation,
        x3_validation,
        x3_gate_validation,
        x9_validation,
        x9_validation_gates,
        gate_validation_gates,
        validation_recency_mean,
        validation_recency_max,
        validation_recent_share,
        validation_very_recent_share,
    )
    test_combined = build_rows(
        test_rows,
        x1_test,
        x3_test,
        x3_gate_test,
        x9_test,
        x9_test_gates,
        gate_test_gates,
        test_recency_mean,
        test_recency_max,
        test_recent_share,
        test_very_recent_share,
    )

    pair_active_rows = [row for row in test_combined if row["has_prior_pair"] >= 0.5]
    cold_start_rows = [row for row in test_combined if row["cold_start_flag"] >= 0.5]
    hardest_day = sorted({row["date"] for row in test_combined})[0]
    hardest_day_rows = [row for row in test_combined if row["date"] == hardest_day]

    comparison_summary = {
        "script": SCRIPT_NAME,
        "model_dir": str(model_dir),
        "x1_reference_dir": str(x1_reference_dir),
        "x3_reference_dir": str(x3_reference_dir),
        "gate_reference_dir": str(gate_reference_dir),
        "all_test_ap": {
            "x3_anchor_gate": metrics_for_rows(ratt_module, test_combined, "x3_gate")["average_precision"],
            "x9_recency_gate": metrics_for_rows(ratt_module, test_combined, "x9")["average_precision"],
        },
        "pair_active_ap": {
            "x1_anchor": metrics_for_rows(ratt_module, pair_active_rows, "x1")["average_precision"],
            "x3_raw": metrics_for_rows(ratt_module, pair_active_rows, "x3")["average_precision"],
            "x3_anchor_gate": metrics_for_rows(ratt_module, pair_active_rows, "x3_gate")["average_precision"],
            "x9_recency_gate": metrics_for_rows(ratt_module, pair_active_rows, "x9")["average_precision"],
        },
        "cold_start_ap": {
            "x3_anchor_gate": metrics_for_rows(ratt_module, cold_start_rows, "x3_gate")["average_precision"],
            "x9_recency_gate": metrics_for_rows(ratt_module, cold_start_rows, "x9")["average_precision"],
        },
        "hardest_day": hardest_day,
        "hardest_day_ap": {
            "x3_anchor_gate": metrics_for_rows(ratt_module, hardest_day_rows, "x3_gate")["average_precision"],
            "x9_recency_gate": metrics_for_rows(ratt_module, hardest_day_rows, "x9")["average_precision"],
        },
        "gate_alignment": {
            "x9_gate_vs_x3_gate_correlation": pearson_correlation(
                [float(row["x9_gate"]) for row in test_combined],
                [float(row["x3_gate"]) for row in test_combined],
            ),
            "mean_x9_gate": mean([float(row["x9_gate"]) for row in test_combined]),
            "mean_x3_gate": mean([float(row["x3_gate"]) for row in test_combined]),
            "mean_gate_abs_diff": mean([float(row["gate_abs_diff"]) for row in test_combined]),
            "median_x9_gate": median([float(row["x9_gate"]) for row in test_combined]),
            "median_x3_gate": median([float(row["x3_gate"]) for row in test_combined]),
            "x9_gate_q10": quantile([float(row["x9_gate"]) for row in test_combined], 0.10),
            "x9_gate_q50": quantile([float(row["x9_gate"]) for row in test_combined], 0.50),
            "x9_gate_q90": quantile([float(row["x9_gate"]) for row in test_combined], 0.90),
        },
        "special_slice_gate_means": {
            "pair_active_positives": {
                "row_count": sum(1 for row in test_combined if row["has_prior_pair"] >= 0.5 and row["label"] == 1),
                "x9_gate_mean": mean([float(row["x9_gate"]) for row in test_combined if row["has_prior_pair"] >= 0.5 and row["label"] == 1]),
                "x3_gate_mean": mean([float(row["x3_gate"]) for row in test_combined if row["has_prior_pair"] >= 0.5 and row["label"] == 1]),
            },
            "pair_active_negatives": {
                "row_count": sum(1 for row in test_combined if row["has_prior_pair"] >= 0.5 and row["label"] == 0),
                "x9_gate_mean": mean([float(row["x9_gate"]) for row in test_combined if row["has_prior_pair"] >= 0.5 and row["label"] == 0]),
                "x3_gate_mean": mean([float(row["x3_gate"]) for row in test_combined if row["has_prior_pair"] >= 0.5 and row["label"] == 0]),
            },
            "cold_start_positives": {
                "row_count": sum(1 for row in test_combined if row["cold_start_flag"] >= 0.5 and row["label"] == 1),
                "x9_gate_mean": mean([float(row["x9_gate"]) for row in test_combined if row["cold_start_flag"] >= 0.5 and row["label"] == 1]),
                "x3_gate_mean": mean([float(row["x3_gate"]) for row in test_combined if row["cold_start_flag"] >= 0.5 and row["label"] == 1]),
            },
            "cold_start_negatives": {
                "row_count": sum(1 for row in test_combined if row["cold_start_flag"] >= 0.5 and row["label"] == 0),
                "x9_gate_mean": mean([float(row["x9_gate"]) for row in test_combined if row["cold_start_flag"] >= 0.5 and row["label"] == 0]),
                "x3_gate_mean": mean([float(row["x3_gate"]) for row in test_combined if row["cold_start_flag"] >= 0.5 and row["label"] == 0]),
            },
        },
    }

    recency_bucket_rows: list[list[object]] = []
    for bucket in ("lt_0_25", "0_25_to_0_50", "0_50_to_0_75", "ge_0_75"):
        selected = [row for row in test_combined if row["recent_share_bucket"] == bucket]
        recency_bucket_rows.append(
            [
                bucket,
                len(selected),
                mean([float(row["x9_gate"]) for row in selected]),
                mean([float(row["x3_gate"]) for row in selected]),
                mean([float(row["gate_abs_diff"]) for row in selected]),
                mean([float(row["recency_mean"]) for row in selected]),
                mean([float(row["recency_max"]) for row in selected]),
            ]
        )

    pair_history_bucket_rows: list[list[object]] = []
    for bucket in ("0", "1", "2_5", "6_20", "gt_20"):
        selected = [row for row in test_combined if row["pair_history_bucket"] == bucket]
        pair_history_bucket_rows.append(
            [
                bucket,
                len(selected),
                mean([float(row["x9_gate"]) for row in selected]),
                mean([float(row["x3_gate"]) for row in selected]),
                mean([float(row["gate_abs_diff"]) for row in selected]),
                metrics_for_rows(ratt_module, selected, "x9")["average_precision"] if selected else None,
                metrics_for_rows(ratt_module, selected, "x3_gate")["average_precision"] if selected else None,
            ]
        )

    (output_dir / "comparison_summary.json").write_text(json.dumps(comparison_summary, indent=2) + "\n", encoding="utf-8")
    write_csv(
        output_dir / "recency_bucket_summary.csv",
        [
            "recent_share_bucket",
            "row_count",
            "x9_gate_mean",
            "x3_gate_mean",
            "gate_abs_diff_mean",
            "recency_mean_avg",
            "recency_max_avg",
        ],
        recency_bucket_rows,
    )
    write_csv(
        output_dir / "pair_history_bucket_summary.csv",
        [
            "pair_history_bucket",
            "row_count",
            "x9_gate_mean",
            "x3_gate_mean",
            "gate_abs_diff_mean",
            "x9_ap",
            "x3_gate_ap",
        ],
        pair_history_bucket_rows,
    )

    print("X9 recency-gate diagnosis completed.")
    print(json.dumps(comparison_summary, indent=2))


if __name__ == "__main__":
    main()
