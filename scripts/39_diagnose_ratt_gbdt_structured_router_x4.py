from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace


DEFAULT_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_exp_x4_structured_router_probe_iter1/bucket_signed_gap")
RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
X1_SCRIPT_PATH = Path("scripts/30_probe_ratt_gbdt_context_combiner_x1.py")
X3_SCRIPT_PATH = Path("scripts/33_probe_ratt_gbdt_history_encoder_x3.py")
X3_GATE_SCRIPT_PATH = Path("scripts/36_probe_ratt_gbdt_x3_anchor_gate.py")
X4_SCRIPT_PATH = Path("scripts/38_probe_ratt_gbdt_structured_router_x4.py")
SCRIPT_NAME = "scripts/39_diagnose_ratt_gbdt_structured_router_x4.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose whether the X4 structured router behaves like a simpler version of the "
            "current X3 anchor-gate leader or whether it wins on materially different slices."
        )
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--x1-reference-dir", type=Path, default=None)
    parser.add_argument("--x3-reference-dir", type=Path, default=None)
    parser.add_argument("--gate-reference-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=200)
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


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(header)
        writer.writerows(rows)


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


def gate_bucket_name(gate: float) -> str:
    if gate < 0.05:
        return "lt_0_05"
    if gate < 0.25:
        return "0_05_to_0_25"
    if gate < 0.50:
        return "0_25_to_0_50"
    if gate < 0.75:
        return "0_50_to_0_75"
    if gate < 0.90:
        return "0_75_to_0_90"
    return "ge_0_90"


def top_rows_by_key(rows: list[dict[str, object]], key: str, top_k: int, reverse: bool) -> list[dict[str, object]]:
    return sorted(rows, key=lambda row: (float(row[key]), str(row["tx_id"])), reverse=reverse)[:top_k]


def build_runtime_args(run_summary: dict[str, object]) -> SimpleNamespace:
    fit_summary = dict(run_summary["fit_summary"])
    return SimpleNamespace(
        base_hidden_dim=16,
        event_hidden_dim=16,
        dropout=0.10,
        gate_init_bias=float(run_summary["gate_init_bias"]),
        batch_size=int(fit_summary["batch_size"]),
        device="cpu",
    )


def row_export_values(row: dict[str, object]) -> list[object]:
    return [
        row["tx_id"],
        row["timestamp"],
        row["label"],
        row["x4_gate"],
        row["x3_gate"],
        row["gate_abs_diff"],
        row["x4_gate_bucket"],
        row["x1_score"],
        row["x3_score"],
        row["x3_gate_score"],
        row["x4_score"],
        row["candidate_delta"],
        row["x4_admitted_delta"],
        row["x3_gate_admitted_delta"],
        row["has_prior_pair"],
        row["cold_start_flag"],
        row["pair_history_bucket"],
        row["pair_log_prior_tx_count"],
        row["pair_log_active_day_count"],
    ]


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
    require_file(X4_SCRIPT_PATH)

    run_summary = load_json(run_summary_path)
    x1_reference_dir = args.x1_reference_dir or Path(str(run_summary["anchor_reference_dir"]))
    x3_reference_dir = args.x3_reference_dir or Path(str(run_summary["x3_candidate_dir"]))
    gate_reference_dir = args.gate_reference_dir or Path(str(run_summary["gate_reference_dir"]))
    output_dir = args.output_dir or (model_dir.parent / f"{model_dir.name}_diagnosis")
    output_dir.mkdir(parents=True, exist_ok=True)

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_x4_diag")
    x1_module = load_module(X1_SCRIPT_PATH, "x1_context_combiner_x4_diag")
    x3_module = load_module(X3_SCRIPT_PATH, "x3_history_encoder_x4_diag")
    x3_gate_module = load_module(X3_GATE_SCRIPT_PATH, "x3_anchor_gate_x4_diag")
    x4_module = load_module(X4_SCRIPT_PATH, "x4_structured_router_diag")

    context_cache_path = Path(str(run_summary["context_cache_path"]))
    require_file(context_cache_path)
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

    anchor_scores_validation = x4_module.load_score_map(x1_reference_dir, "validation", ratt_module, x1_module)
    anchor_scores_test = x4_module.load_score_map(x1_reference_dir, "test", ratt_module, x1_module)
    candidate_scores_validation = x4_module.load_score_map(x3_reference_dir, "validation", ratt_module, x1_module)
    candidate_scores_test = x4_module.load_score_map(x3_reference_dir, "test", ratt_module, x1_module)

    feature_matrix_validation, _validation_labels, anchor_validation, candidate_delta_validation, _feature_names = x4_module.build_router_matrix(
        rows=validation_rows,
        anchor_scores_by_tx_id=anchor_scores_validation,
        candidate_scores_by_tx_id=candidate_scores_validation,
        variant_name=str(run_summary["variant_name"]),
    )
    feature_matrix_test, _test_labels, anchor_test, candidate_delta_test, _ = x4_module.build_router_matrix(
        rows=test_rows,
        anchor_scores_by_tx_id=anchor_scores_test,
        candidate_scores_by_tx_id=candidate_scores_test,
        variant_name=str(run_summary["variant_name"]),
    )

    ratt_module.require_torch()
    assert ratt_module.torch is not None
    x4_model_bundle = ratt_module.torch.load(model_path, map_location="cpu")
    x4_validation_scores, x4_validation_gates = x4_module.score_structured_router(
        feature_matrix=feature_matrix_validation,
        anchor_scores=anchor_validation,
        candidate_deltas=candidate_delta_validation,
        model_bundle=x4_model_bundle,
        args=SimpleNamespace(batch_size=int(run_summary["fit_summary"]["batch_size"]), device="cpu"),
        ratt_module=ratt_module,
    )
    x4_test_scores, x4_test_gates = x4_module.score_structured_router(
        feature_matrix=feature_matrix_test,
        anchor_scores=anchor_test,
        candidate_deltas=candidate_delta_test,
        model_bundle=x4_model_bundle,
        args=SimpleNamespace(batch_size=int(run_summary["fit_summary"]["batch_size"]), device="cpu"),
        ratt_module=ratt_module,
    )

    torch = x3_module.x3_require_torch(ratt_module)
    history_cache = torch.load(gate_history_cache_path, map_location="cpu")
    gate_runtime_args = build_runtime_args(gate_run_summary)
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
        event_input_dim=history_cache["validation_history_features"].shape[2],
        args=gate_runtime_args,
        x3_module=x3_module,
        torch_module=torch,
    ).cpu()
    gate_model.load_state_dict(gate_model_bundle["model_state_dict"])
    _gate_validation_scores, x3_gate_validation_gates = x3_gate_module.score_anchor_gate(
        model=gate_model,
        base_matrix=gate_validation_base,
        anchor_scores=gate_anchor_validation,
        candidate_deltas=gate_candidate_delta_validation,
        history_features=history_cache["validation_history_features"],
        history_mask=history_cache["validation_history_mask"],
        base_means=gate_model_bundle["base_means"],
        base_stds=gate_model_bundle["base_stds"],
        history_mean=gate_model_bundle["history_mean"],
        history_std=gate_model_bundle["history_std"],
        args=gate_runtime_args,
        ratt_module=ratt_module,
        x3_module=x3_module,
    )
    _gate_test_scores, x3_gate_test_gates = x3_gate_module.score_anchor_gate(
        model=gate_model,
        base_matrix=gate_test_base,
        anchor_scores=gate_anchor_test,
        candidate_deltas=gate_candidate_delta_test,
        history_features=history_cache["test_history_features"],
        history_mask=history_cache["test_history_mask"],
        base_means=gate_model_bundle["base_means"],
        base_stds=gate_model_bundle["base_stds"],
        history_mean=gate_model_bundle["history_mean"],
        history_std=gate_model_bundle["history_std"],
        args=gate_runtime_args,
        ratt_module=ratt_module,
        x3_module=x3_module,
    )

    x4_validation_predictions = parse_prediction_csv(final_validation_path)
    x4_test_predictions = parse_prediction_csv(final_test_path)
    x1_validation_predictions = parse_prediction_csv(x1_reference_dir / "final_validation_predictions.csv")
    x1_test_predictions = parse_prediction_csv(x1_reference_dir / "final_test_predictions.csv")
    x3_validation_predictions = parse_prediction_csv(x3_reference_dir / "final_validation_predictions.csv")
    x3_test_predictions = parse_prediction_csv(x3_reference_dir / "final_test_predictions.csv")
    x3_gate_validation_predictions = parse_prediction_csv(gate_reference_dir / "final_validation_predictions.csv")
    x3_gate_test_predictions = parse_prediction_csv(gate_reference_dir / "final_test_predictions.csv")

    def build_enriched_rows(
        split_rows: list[object],
        x4_gates: list[float],
        x3_gate_gates: list[float],
        x4_predictions: dict[str, dict[str, object]],
        x1_predictions: dict[str, dict[str, object]],
        x3_predictions: dict[str, dict[str, object]],
        x3_gate_predictions: dict[str, dict[str, object]],
        anchor_scores: dict[str, float],
        candidate_scores: dict[str, float],
    ) -> list[dict[str, object]]:
        enriched: list[dict[str, object]] = []
        for row, x4_gate, x3_gate in zip(split_rows, x4_gates, x3_gate_gates):
            tx_id = row.tx_id
            x4_pred = x4_predictions[tx_id]
            x1_pred = x1_predictions[tx_id]
            x3_pred = x3_predictions[tx_id]
            x3_gate_pred = x3_gate_predictions[tx_id]
            anchor_score = anchor_scores[tx_id]
            candidate_score = candidate_scores[tx_id]
            candidate_delta = candidate_score - anchor_score
            feature_values = row.feature_values
            has_prior_pair = float(feature_values["has_prior_pair"])
            pair_log_prior = float(feature_values["pair_log_prior_tx_count"])
            pair_log_days = float(feature_values["pair_log_active_day_count"])
            cold_start_flag = float(feature_values["cold_start_flag"])
            enriched.append(
                {
                    "tx_id": tx_id,
                    "timestamp": x4_pred["timestamp"],
                    "date": x4_pred["date"],
                    "label": int(x4_pred["label"]),
                    "x4_gate": float(x4_gate),
                    "x3_gate": float(x3_gate),
                    "gate_abs_diff": abs(float(x4_gate) - float(x3_gate)),
                    "x4_gate_bucket": gate_bucket_name(float(x4_gate)),
                    "x3_gate_bucket": gate_bucket_name(float(x3_gate)),
                    "x1_score": float(x1_pred["score"]),
                    "x1_probability": float(x1_pred["probability"]),
                    "x3_score": float(x3_pred["score"]),
                    "x3_probability": float(x3_pred["probability"]),
                    "x3_gate_score": float(x3_gate_pred["score"]),
                    "x3_gate_probability": float(x3_gate_pred["probability"]),
                    "x4_score": float(x4_pred["score"]),
                    "x4_probability": float(x4_pred["probability"]),
                    "anchor_score": anchor_score,
                    "candidate_score": candidate_score,
                    "candidate_delta": candidate_delta,
                    "x4_admitted_delta": float(x4_gate) * candidate_delta,
                    "x3_gate_admitted_delta": float(x3_gate) * candidate_delta,
                    "has_prior_pair": has_prior_pair,
                    "cold_start_flag": cold_start_flag,
                    "pair_log_prior_tx_count": pair_log_prior,
                    "pair_log_active_day_count": pair_log_days,
                    "pair_history_bucket": pair_history_bucket(pair_log_prior, has_prior_pair),
                }
            )
        return enriched

    validation_enriched = build_enriched_rows(
        validation_rows,
        x4_validation_gates,
        x3_gate_validation_gates,
        x4_validation_predictions,
        x1_validation_predictions,
        x3_validation_predictions,
        x3_gate_validation_predictions,
        anchor_scores_validation,
        candidate_scores_validation,
    )
    test_enriched = build_enriched_rows(
        test_rows,
        x4_test_gates,
        x3_gate_test_gates,
        x4_test_predictions,
        x1_test_predictions,
        x3_test_predictions,
        x3_gate_test_predictions,
        anchor_scores_test,
        candidate_scores_test,
    )

    slice_specs = [
        ("all_test", lambda row: True),
        ("pair_active", lambda row: float(row["has_prior_pair"]) >= 0.5),
        ("cold_start", lambda row: float(row["cold_start_flag"]) >= 0.5),
        ("hardest_day_2022_09_09", lambda row: str(row["date"]) == "2022-09-09"),
        ("pair_active_positive", lambda row: float(row["has_prior_pair"]) >= 0.5 and int(row["label"]) == 1),
        ("pair_active_negative", lambda row: float(row["has_prior_pair"]) >= 0.5 and int(row["label"]) == 0),
        ("cold_start_positive", lambda row: float(row["cold_start_flag"]) >= 0.5 and int(row["label"]) == 1),
        ("cold_start_negative", lambda row: float(row["cold_start_flag"]) >= 0.5 and int(row["label"]) == 0),
    ]

    slice_rows: list[list[object]] = []
    slice_summary: dict[str, object] = {}
    for slice_name, selector in slice_specs:
        rows = [row for row in test_enriched if selector(row)]
        if not rows:
            continue
        x1_metrics = metrics_for_rows(ratt_module, rows, "x1")
        x3_metrics = metrics_for_rows(ratt_module, rows, "x3")
        x3_gate_metrics = metrics_for_rows(ratt_module, rows, "x3_gate")
        x4_metrics = metrics_for_rows(ratt_module, rows, "x4")
        x4_gate_values = [float(row["x4_gate"]) for row in rows]
        x3_gate_values = [float(row["x3_gate"]) for row in rows]
        gate_abs_diffs = [float(row["gate_abs_diff"]) for row in rows]
        summary = {
            "row_count": len(rows),
            "positive_count": sum(int(row["label"]) for row in rows),
            "x1_average_precision": x1_metrics["average_precision"],
            "x3_average_precision": x3_metrics["average_precision"],
            "x3_gate_average_precision": x3_gate_metrics["average_precision"],
            "x4_average_precision": x4_metrics["average_precision"],
            "x4_gate_mean": mean(x4_gate_values),
            "x4_gate_median": median(x4_gate_values),
            "x3_gate_mean": mean(x3_gate_values),
            "x3_gate_median": median(x3_gate_values),
            "gate_abs_diff_mean": mean(gate_abs_diffs),
            "gate_correlation": pearson_correlation(x4_gate_values, x3_gate_values),
        }
        slice_summary[slice_name] = summary
        slice_rows.append(
            [
                slice_name,
                summary["row_count"],
                summary["positive_count"],
                summary["x1_average_precision"],
                summary["x3_average_precision"],
                summary["x3_gate_average_precision"],
                summary["x4_average_precision"],
                summary["x3_gate_mean"],
                summary["x4_gate_mean"],
                summary["gate_abs_diff_mean"],
                summary["gate_correlation"],
            ]
        )

    write_csv(
        output_dir / "test_slice_model_metrics.csv",
        [
            "slice_name",
            "row_count",
            "positive_count",
            "x1_average_precision",
            "x3_average_precision",
            "x3_gate_average_precision",
            "x4_average_precision",
            "x3_gate_mean",
            "x4_gate_mean",
            "gate_abs_diff_mean",
            "gate_correlation",
        ],
        slice_rows,
    )

    x4_gate_bucket_rows: list[list[object]] = []
    for bucket_name in ("lt_0_05", "0_05_to_0_25", "0_25_to_0_50", "0_50_to_0_75", "0_75_to_0_90", "ge_0_90"):
        rows = [row for row in test_enriched if row["x4_gate_bucket"] == bucket_name]
        if not rows:
            continue
        x4_gate_values = [float(row["x4_gate"]) for row in rows]
        x3_gate_values = [float(row["x3_gate"]) for row in rows]
        x4_gate_bucket_rows.append(
            [
                bucket_name,
                len(rows),
                sum(int(row["label"]) for row in rows),
                sum(int(row["label"]) for row in rows) / len(rows),
                mean(x4_gate_values),
                mean(x3_gate_values),
                mean([float(row["gate_abs_diff"]) for row in rows]),
                sum(1 for row in rows if float(row["has_prior_pair"]) >= 0.5) / len(rows),
                sum(1 for row in rows if float(row["cold_start_flag"]) >= 0.5) / len(rows),
            ]
        )
    write_csv(
        output_dir / "test_x4_gate_bucket_summary.csv",
        [
            "x4_gate_bucket",
            "row_count",
            "positive_count",
            "positive_rate",
            "x4_gate_mean",
            "x3_gate_mean",
            "gate_abs_diff_mean",
            "pair_active_share",
            "cold_start_share",
        ],
        x4_gate_bucket_rows,
    )

    pair_bucket_rows: list[list[object]] = []
    for bucket_name in ("0", "1", "2_5", "6_20", "gt_20"):
        rows = [row for row in test_enriched if row["pair_history_bucket"] == bucket_name]
        if not rows:
            continue
        x4_gate_values = [float(row["x4_gate"]) for row in rows]
        x3_gate_values = [float(row["x3_gate"]) for row in rows]
        pair_bucket_rows.append(
            [
                bucket_name,
                len(rows),
                sum(int(row["label"]) for row in rows),
                mean(x3_gate_values),
                median(x3_gate_values),
                mean(x4_gate_values),
                median(x4_gate_values),
                mean([float(row["gate_abs_diff"]) for row in rows]),
                pearson_correlation(x4_gate_values, x3_gate_values),
            ]
        )
    write_csv(
        output_dir / "test_pair_history_bucket_gate_alignment.csv",
        [
            "pair_history_bucket",
            "row_count",
            "positive_count",
            "x3_gate_mean",
            "x3_gate_median",
            "x4_gate_mean",
            "x4_gate_median",
            "gate_abs_diff_mean",
            "gate_correlation",
        ],
        pair_bucket_rows,
    )

    alignment_rows: list[list[object]] = []
    for slice_name, selector in slice_specs:
        rows = [row for row in test_enriched if selector(row)]
        if not rows:
            continue
        x4_gate_values = [float(row["x4_gate"]) for row in rows]
        x3_gate_values = [float(row["x3_gate"]) for row in rows]
        alignment_rows.append(
            [
                slice_name,
                len(rows),
                sum(int(row["label"]) for row in rows),
                mean(x4_gate_values),
                quantile(x4_gate_values, 0.10),
                quantile(x4_gate_values, 0.50),
                quantile(x4_gate_values, 0.90),
                mean(x3_gate_values),
                quantile(x3_gate_values, 0.10),
                quantile(x3_gate_values, 0.50),
                quantile(x3_gate_values, 0.90),
                mean([float(row["gate_abs_diff"]) for row in rows]),
                pearson_correlation(x4_gate_values, x3_gate_values),
            ]
        )
    write_csv(
        output_dir / "test_gate_alignment_by_slice.csv",
        [
            "slice_name",
            "row_count",
            "positive_count",
            "x4_gate_mean",
            "x4_gate_q10",
            "x4_gate_q50",
            "x4_gate_q90",
            "x3_gate_mean",
            "x3_gate_q10",
            "x3_gate_q50",
            "x3_gate_q90",
            "gate_abs_diff_mean",
            "gate_correlation",
        ],
        alignment_rows,
    )

    export_header = [
        "tx_id",
        "timestamp",
        "label",
        "x4_gate",
        "x3_gate",
        "gate_abs_diff",
        "x4_gate_bucket",
        "x1_score",
        "x3_score",
        "x3_gate_score",
        "x4_score",
        "candidate_delta",
        "x4_admitted_delta",
        "x3_gate_admitted_delta",
        "has_prior_pair",
        "cold_start_flag",
        "pair_history_bucket",
        "pair_log_prior_tx_count",
        "pair_log_active_day_count",
    ]
    write_csv(
        output_dir / "test_highest_x4_gate_rows.csv",
        export_header,
        [row_export_values(row) for row in top_rows_by_key(test_enriched, "x4_gate", args.top_k, True)],
    )
    write_csv(
        output_dir / "test_lowest_x4_gate_rows.csv",
        export_header,
        [row_export_values(row) for row in top_rows_by_key(test_enriched, "x4_gate", args.top_k, False)],
    )
    write_csv(
        output_dir / "test_largest_gate_difference_rows.csv",
        export_header,
        [row_export_values(row) for row in top_rows_by_key(test_enriched, "gate_abs_diff", args.top_k, True)],
    )

    validation_x4_gate_values = [float(row["x4_gate"]) for row in validation_enriched]
    validation_x3_gate_values = [float(row["x3_gate"]) for row in validation_enriched]
    test_x4_gate_values = [float(row["x4_gate"]) for row in test_enriched]
    test_x3_gate_values = [float(row["x3_gate"]) for row in test_enriched]
    summary = {
        "script": SCRIPT_NAME,
        "model_dir": str(model_dir),
        "x1_reference_dir": str(x1_reference_dir),
        "x3_reference_dir": str(x3_reference_dir),
        "gate_reference_dir": str(gate_reference_dir),
        "variant_name": str(run_summary["variant_name"]),
        "validation_x4_gate_mean": mean(validation_x4_gate_values),
        "validation_x3_gate_mean": mean(validation_x3_gate_values),
        "validation_gate_abs_diff_mean": mean(
            [abs(x4_gate - x3_gate) for x4_gate, x3_gate in zip(validation_x4_gate_values, validation_x3_gate_values)]
        ),
        "validation_gate_correlation": pearson_correlation(validation_x4_gate_values, validation_x3_gate_values),
        "test_x4_gate_mean": mean(test_x4_gate_values),
        "test_x3_gate_mean": mean(test_x3_gate_values),
        "test_x4_gate_q10": quantile(test_x4_gate_values, 0.10),
        "test_x4_gate_q50": quantile(test_x4_gate_values, 0.50),
        "test_x4_gate_q90": quantile(test_x4_gate_values, 0.90),
        "test_x3_gate_q10": quantile(test_x3_gate_values, 0.10),
        "test_x3_gate_q50": quantile(test_x3_gate_values, 0.50),
        "test_x3_gate_q90": quantile(test_x3_gate_values, 0.90),
        "test_gate_abs_diff_mean": mean(
            [abs(x4_gate - x3_gate) for x4_gate, x3_gate in zip(test_x4_gate_values, test_x3_gate_values)]
        ),
        "test_gate_correlation": pearson_correlation(test_x4_gate_values, test_x3_gate_values),
        "test_slice_summary": slice_summary,
    }
    (output_dir / "x4_diagnosis_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    report_lines = [
        "# X4 Structured Router Diagnosis",
        "",
        "Focused questions:",
        "",
        "- does the explicit router behave like a simpler version of the current anchor-gate leader?",
        "- where does the structured router stay closer to the anchor or open more aggressively?",
        "- which slices explain the remaining gap between X4 and the current frontier?",
        "",
        f"- diagnosed model: `{model_dir}`",
        f"- reference gate leader: `{gate_reference_dir}`",
        "",
        "Top-line comparison on the test split:",
        "",
        f"- X1 AP: `{slice_summary['all_test']['x1_average_precision']}`",
        f"- ungated X3 AP: `{slice_summary['all_test']['x3_average_precision']}`",
        f"- X3 gate leader AP: `{slice_summary['all_test']['x3_gate_average_precision']}`",
        f"- X4 router AP: `{slice_summary['all_test']['x4_average_precision']}`",
        f"- mean X3 gate: `{summary['test_x3_gate_mean']}`",
        f"- mean X4 gate: `{summary['test_x4_gate_mean']}`",
        f"- mean absolute gate difference: `{summary['test_gate_abs_diff_mean']}`",
        f"- gate correlation: `{summary['test_gate_correlation']}`",
        "",
        "Key slice comparison:",
        "",
        f"- pair-active AP: X1 `{slice_summary['pair_active']['x1_average_precision']}` vs ungated X3 `{slice_summary['pair_active']['x3_average_precision']}` vs X3 gate `{slice_summary['pair_active']['x3_gate_average_precision']}` vs X4 `{slice_summary['pair_active']['x4_average_precision']}`",
        f"- cold-start AP: X1 `{slice_summary['cold_start']['x1_average_precision']}` vs ungated X3 `{slice_summary['cold_start']['x3_average_precision']}` vs X3 gate `{slice_summary['cold_start']['x3_gate_average_precision']}` vs X4 `{slice_summary['cold_start']['x4_average_precision']}`",
        f"- hardest-day AP: X1 `{slice_summary['hardest_day_2022_09_09']['x1_average_precision']}` vs ungated X3 `{slice_summary['hardest_day_2022_09_09']['x3_average_precision']}` vs X3 gate `{slice_summary['hardest_day_2022_09_09']['x3_gate_average_precision']}` vs X4 `{slice_summary['hardest_day_2022_09_09']['x4_average_precision']}`",
        "",
        "Artifacts:",
        "",
        "- `test_slice_model_metrics.csv`",
        "- `test_x4_gate_bucket_summary.csv`",
        "- `test_pair_history_bucket_gate_alignment.csv`",
        "- `test_gate_alignment_by_slice.csv`",
        "- `test_highest_x4_gate_rows.csv`",
        "- `test_lowest_x4_gate_rows.csv`",
        "- `test_largest_gate_difference_rows.csv`",
        "- `x4_diagnosis_summary.json`",
    ]
    (output_dir / "x4_diagnosis_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("X4 structured-router diagnosis completed.")
    print(f"Test gate correlation: {summary['test_gate_correlation']}")
    print(
        "Pair-active APs: "
        f"X1={slice_summary['pair_active']['x1_average_precision']} "
        f"X3={slice_summary['pair_active']['x3_average_precision']} "
        f"X3_GATE={slice_summary['pair_active']['x3_gate_average_precision']} "
        f"X4={slice_summary['pair_active']['x4_average_precision']}"
    )


if __name__ == "__main__":
    main()
