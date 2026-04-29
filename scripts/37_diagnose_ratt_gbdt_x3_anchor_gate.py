from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace


DEFAULT_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_exp_x3_anchor_gate_probe_iter1_biasm2/core_history_set_gate_x3_current")
RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
X1_SCRIPT_PATH = Path("scripts/30_probe_ratt_gbdt_context_combiner_x1.py")
X3_SCRIPT_PATH = Path("scripts/33_probe_ratt_gbdt_history_encoder_x3.py")
X3_GATE_SCRIPT_PATH = Path("scripts/36_probe_ratt_gbdt_x3_anchor_gate.py")
SCRIPT_NAME = "scripts/37_diagnose_ratt_gbdt_x3_anchor_gate.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose where the X3 anchor-gate leader opens, where it stays near the X1 anchor, "
            "and which slices benefit from the gate."
        )
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--x1-reference-dir", type=Path, default=None)
    parser.add_argument("--x3-reference-dir", type=Path, default=None)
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


def top_rows_by_key(
    rows: list[dict[str, object]],
    key: str,
    top_k: int,
    reverse: bool,
) -> list[dict[str, object]]:
    return sorted(rows, key=lambda row: (float(row[key]), str(row["tx_id"])), reverse=reverse)[:top_k]


def row_export_values(row: dict[str, object]) -> list[object]:
    return [
        row["tx_id"],
        row["timestamp"],
        row["label"],
        row["gate"],
        row["gate_bucket"],
        row["x1_score"],
        row["x3_score"],
        row["candidate_delta"],
        row["admitted_delta"],
        row["gate_final_score"],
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

    run_summary = load_json(run_summary_path)
    x1_reference_dir = args.x1_reference_dir or Path(str(run_summary["anchor_reference_dir"]))
    x3_reference_dir = args.x3_reference_dir or Path(str(run_summary["x3_candidate_dir"]))
    output_dir = args.output_dir or (model_dir.parent / f"{model_dir.name}_diagnosis")
    output_dir.mkdir(parents=True, exist_ok=True)

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_x3_anchor_gate_diag")
    x1_module = load_module(X1_SCRIPT_PATH, "x1_context_combiner_x3_anchor_gate_diag")
    x3_module = load_module(X3_SCRIPT_PATH, "x3_history_encoder_anchor_gate_diag")
    gate_module = load_module(X3_GATE_SCRIPT_PATH, "x3_anchor_gate_diag")
    torch = x3_module.x3_require_torch(ratt_module)

    context_cache_path = Path(str(run_summary["context_cache_path"]))
    history_cache_path = Path(str(run_summary["history_cache_path"]))
    require_file(context_cache_path)
    require_file(history_cache_path)
    require_file(x1_reference_dir / "final_validation_predictions.csv")
    require_file(x1_reference_dir / "final_test_predictions.csv")
    require_file(x3_reference_dir / "final_validation_predictions.csv")
    require_file(x3_reference_dir / "final_test_predictions.csv")

    rows_by_split = x1_module.load_context_cache(context_cache_path)
    validation_rows = rows_by_split["validation"]
    test_rows = rows_by_split["test"]
    history_cache = torch.load(history_cache_path, map_location="cpu")
    runtime_args = build_runtime_args(run_summary)

    anchor_scores_validation = gate_module.load_score_map(x1_reference_dir, "validation", ratt_module, x1_module)
    anchor_scores_test = gate_module.load_score_map(x1_reference_dir, "test", ratt_module, x1_module)
    candidate_scores_validation = gate_module.load_score_map(x3_reference_dir, "validation", ratt_module, x1_module)
    candidate_scores_test = gate_module.load_score_map(x3_reference_dir, "test", ratt_module, x1_module)

    base_validation, _validation_labels, anchor_validation, candidate_delta_validation, feature_names = gate_module.build_anchor_gate_matrix(
        validation_rows,
        anchor_scores_validation,
        candidate_scores_validation,
        x1_module,
    )
    base_test, _test_labels, anchor_test, candidate_delta_test, _ = gate_module.build_anchor_gate_matrix(
        test_rows,
        anchor_scores_test,
        candidate_scores_test,
        x1_module,
    )

    model_bundle = torch.load(model_path, map_location="cpu")
    model = gate_module.gate_model_factory(
        base_input_dim=len(base_validation[0]),
        event_input_dim=history_cache["validation_history_features"].shape[2],
        args=runtime_args,
        x3_module=x3_module,
        torch_module=torch,
    ).cpu()
    model.load_state_dict(model_bundle["model_state_dict"])

    _validation_scores, validation_gates = gate_module.score_anchor_gate(
        model=model,
        base_matrix=base_validation,
        anchor_scores=anchor_validation,
        candidate_deltas=candidate_delta_validation,
        history_features=history_cache["validation_history_features"],
        history_mask=history_cache["validation_history_mask"],
        base_means=model_bundle["base_means"],
        base_stds=model_bundle["base_stds"],
        history_mean=model_bundle["history_mean"],
        history_std=model_bundle["history_std"],
        args=runtime_args,
        ratt_module=ratt_module,
        x3_module=x3_module,
    )
    _test_scores, test_gates = gate_module.score_anchor_gate(
        model=model,
        base_matrix=base_test,
        anchor_scores=anchor_test,
        candidate_deltas=candidate_delta_test,
        history_features=history_cache["test_history_features"],
        history_mask=history_cache["test_history_mask"],
        base_means=model_bundle["base_means"],
        base_stds=model_bundle["base_stds"],
        history_mean=model_bundle["history_mean"],
        history_std=model_bundle["history_std"],
        args=runtime_args,
        ratt_module=ratt_module,
        x3_module=x3_module,
    )

    gate_validation_predictions = parse_prediction_csv(final_validation_path)
    gate_test_predictions = parse_prediction_csv(final_test_path)
    x1_validation_predictions = parse_prediction_csv(x1_reference_dir / "final_validation_predictions.csv")
    x1_test_predictions = parse_prediction_csv(x1_reference_dir / "final_test_predictions.csv")
    x3_validation_predictions = parse_prediction_csv(x3_reference_dir / "final_validation_predictions.csv")
    x3_test_predictions = parse_prediction_csv(x3_reference_dir / "final_test_predictions.csv")

    def build_enriched_rows(
        split_rows: list[object],
        gates: list[float],
        gate_predictions: dict[str, dict[str, object]],
        x1_predictions: dict[str, dict[str, object]],
        x3_predictions: dict[str, dict[str, object]],
        anchor_scores: dict[str, float],
        candidate_scores: dict[str, float],
    ) -> list[dict[str, object]]:
        enriched: list[dict[str, object]] = []
        for row, gate in zip(split_rows, gates):
            tx_id = row.tx_id
            gate_pred = gate_predictions[tx_id]
            x1_pred = x1_predictions[tx_id]
            x3_pred = x3_predictions[tx_id]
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
                    "timestamp": gate_pred["timestamp"],
                    "date": gate_pred["date"],
                    "label": int(gate_pred["label"]),
                    "gate": float(gate),
                    "gate_bucket": gate_bucket_name(float(gate)),
                    "x1_score": float(x1_pred["score"]),
                    "x1_probability": float(x1_pred["probability"]),
                    "x3_score": float(x3_pred["score"]),
                    "x3_probability": float(x3_pred["probability"]),
                    "gate_final_score": float(gate_pred["score"]),
                    "gate_final_probability": float(gate_pred["probability"]),
                    "anchor_score": anchor_score,
                    "candidate_score": candidate_score,
                    "candidate_delta": candidate_delta,
                    "admitted_delta": float(gate) * candidate_delta,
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
        validation_gates,
        gate_validation_predictions,
        x1_validation_predictions,
        x3_validation_predictions,
        anchor_scores_validation,
        candidate_scores_validation,
    )
    test_enriched = build_enriched_rows(
        test_rows,
        test_gates,
        gate_test_predictions,
        x1_test_predictions,
        x3_test_predictions,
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
        gate_metrics = metrics_for_rows(ratt_module, rows, "gate_final")
        gate_values = [float(row["gate"]) for row in rows]
        candidate_deltas = [float(row["candidate_delta"]) for row in rows]
        admitted_deltas = [float(row["admitted_delta"]) for row in rows]
        summary = {
            "row_count": len(rows),
            "positive_count": sum(int(row["label"]) for row in rows),
            "x1_average_precision": x1_metrics["average_precision"],
            "x3_average_precision": x3_metrics["average_precision"],
            "gate_average_precision": gate_metrics["average_precision"],
            "gate_mean": mean(gate_values),
            "gate_median": median(gate_values),
            "candidate_delta_mean": mean(candidate_deltas),
            "admitted_delta_mean": mean(admitted_deltas),
        }
        slice_summary[slice_name] = summary
        slice_rows.append(
            [
                slice_name,
                summary["row_count"],
                summary["positive_count"],
                summary["x1_average_precision"],
                summary["x3_average_precision"],
                summary["gate_average_precision"],
                summary["gate_mean"],
                summary["gate_median"],
                summary["candidate_delta_mean"],
                summary["admitted_delta_mean"],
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
            "gate_average_precision",
            "gate_mean",
            "gate_median",
            "candidate_delta_mean",
            "admitted_delta_mean",
        ],
        slice_rows,
    )

    gate_bucket_rows: list[list[object]] = []
    for bucket_name in ("lt_0_05", "0_05_to_0_25", "0_25_to_0_50", "0_50_to_0_75", "0_75_to_0_90", "ge_0_90"):
        rows = [row for row in test_enriched if row["gate_bucket"] == bucket_name]
        if not rows:
            continue
        gate_values = [float(row["gate"]) for row in rows]
        candidate_deltas = [float(row["candidate_delta"]) for row in rows]
        admitted_deltas = [float(row["admitted_delta"]) for row in rows]
        gate_bucket_rows.append(
            [
                bucket_name,
                len(rows),
                sum(int(row["label"]) for row in rows),
                sum(int(row["label"]) for row in rows) / len(rows),
                mean(gate_values),
                min(gate_values),
                max(gate_values),
                mean(candidate_deltas),
                median(candidate_deltas),
                mean(admitted_deltas),
                sum(1 for row in rows if float(row["has_prior_pair"]) >= 0.5) / len(rows),
                sum(1 for row in rows if float(row["cold_start_flag"]) >= 0.5) / len(rows),
            ]
        )
    write_csv(
        output_dir / "test_gate_bucket_summary.csv",
        [
            "gate_bucket",
            "row_count",
            "positive_count",
            "positive_rate",
            "gate_mean",
            "gate_min",
            "gate_max",
            "candidate_delta_mean",
            "candidate_delta_median",
            "admitted_delta_mean",
            "pair_active_share",
            "cold_start_share",
        ],
        gate_bucket_rows,
    )

    pair_bucket_rows: list[list[object]] = []
    for bucket_name in ("0", "1", "2_5", "6_20", "gt_20"):
        rows = [row for row in test_enriched if row["pair_history_bucket"] == bucket_name]
        if not rows:
            continue
        gate_values = [float(row["gate"]) for row in rows]
        candidate_deltas = [float(row["candidate_delta"]) for row in rows]
        admitted_deltas = [float(row["admitted_delta"]) for row in rows]
        pair_bucket_rows.append(
            [
                bucket_name,
                len(rows),
                sum(int(row["label"]) for row in rows),
                mean(gate_values),
                median(gate_values),
                mean(candidate_deltas),
                mean(admitted_deltas),
            ]
        )
    write_csv(
        output_dir / "test_pair_history_bucket_gate_summary.csv",
        [
            "pair_history_bucket",
            "row_count",
            "positive_count",
            "gate_mean",
            "gate_median",
            "candidate_delta_mean",
            "admitted_delta_mean",
        ],
        pair_bucket_rows,
    )

    export_header = [
        "tx_id",
        "timestamp",
        "label",
        "gate",
        "gate_bucket",
        "x1_score",
        "x3_score",
        "candidate_delta",
        "admitted_delta",
        "gate_final_score",
        "has_prior_pair",
        "cold_start_flag",
        "pair_history_bucket",
        "pair_log_prior_tx_count",
        "pair_log_active_day_count",
    ]
    write_csv(
        output_dir / "test_highest_gate_rows.csv",
        export_header,
        [row_export_values(row) for row in top_rows_by_key(test_enriched, "gate", args.top_k, True)],
    )
    write_csv(
        output_dir / "test_lowest_gate_rows.csv",
        export_header,
        [row_export_values(row) for row in top_rows_by_key(test_enriched, "gate", args.top_k, False)],
    )
    write_csv(
        output_dir / "test_largest_positive_admitted_delta_rows.csv",
        export_header,
        [row_export_values(row) for row in top_rows_by_key(test_enriched, "admitted_delta", args.top_k, True)],
    )
    write_csv(
        output_dir / "test_largest_negative_admitted_delta_rows.csv",
        export_header,
        [row_export_values(row) for row in top_rows_by_key(test_enriched, "admitted_delta", args.top_k, False)],
    )

    validation_gate_values = [float(row["gate"]) for row in validation_enriched]
    test_gate_values = [float(row["gate"]) for row in test_enriched]
    summary = {
        "script": SCRIPT_NAME,
        "model_dir": str(model_dir),
        "anchor_reference_dir": str(x1_reference_dir),
        "x3_reference_dir": str(x3_reference_dir),
        "gate_init_bias": float(run_summary["gate_init_bias"]),
        "validation_gate_mean": mean(validation_gate_values),
        "validation_gate_q10": quantile(validation_gate_values, 0.10),
        "validation_gate_q50": quantile(validation_gate_values, 0.50),
        "validation_gate_q90": quantile(validation_gate_values, 0.90),
        "test_gate_mean": mean(test_gate_values),
        "test_gate_q10": quantile(test_gate_values, 0.10),
        "test_gate_q50": quantile(test_gate_values, 0.50),
        "test_gate_q90": quantile(test_gate_values, 0.90),
        "test_slice_summary": slice_summary,
    }
    (output_dir / "gate_diagnosis_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    report_lines = [
        "# X3 Anchor-Gate Diagnosis",
        "",
        "Focused questions:",
        "",
        "- where does the gate open?",
        "- where does the model stay near the X1 anchor?",
        "- which slices benefit from the anchored gate leader?",
        "",
        f"- diagnosed model: `{model_dir}`",
        f"- gate init bias: `{run_summary['gate_init_bias']}`",
        "",
        "Top-line comparison on the test split:",
        "",
        f"- X1 AP: `{slice_summary['all_test']['x1_average_precision']}`",
        f"- ungated X3 AP: `{slice_summary['all_test']['x3_average_precision']}`",
        f"- gate final AP: `{slice_summary['all_test']['gate_average_precision']}`",
        f"- mean test gate: `{summary['test_gate_mean']}`",
        f"- test gate q10 / q50 / q90: `{summary['test_gate_q10']}` / `{summary['test_gate_q50']}` / `{summary['test_gate_q90']}`",
        "",
        "Key slice comparison:",
        "",
        f"- pair-active AP: X1 `{slice_summary['pair_active']['x1_average_precision']}` vs ungated X3 `{slice_summary['pair_active']['x3_average_precision']}` vs gate final `{slice_summary['pair_active']['gate_average_precision']}`",
        f"- cold-start AP (cached context): X1 `{slice_summary['cold_start']['x1_average_precision']}` vs ungated X3 `{slice_summary['cold_start']['x3_average_precision']}` vs gate final `{slice_summary['cold_start']['gate_average_precision']}`",
        f"- hardest-day AP: X1 `{slice_summary['hardest_day_2022_09_09']['x1_average_precision']}` vs ungated X3 `{slice_summary['hardest_day_2022_09_09']['x3_average_precision']}` vs gate final `{slice_summary['hardest_day_2022_09_09']['gate_average_precision']}`",
        "",
        "Artifacts:",
        "",
        "- `test_slice_model_metrics.csv`",
        "- `test_gate_bucket_summary.csv`",
        "- `test_pair_history_bucket_gate_summary.csv`",
        "- `test_highest_gate_rows.csv`",
        "- `test_lowest_gate_rows.csv`",
        "- `test_largest_positive_admitted_delta_rows.csv`",
        "- `test_largest_negative_admitted_delta_rows.csv`",
        "- `gate_diagnosis_summary.json`",
    ]
    (output_dir / "gate_diagnosis_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("X3 anchor-gate diagnosis completed.")
    print(f"Test gate mean: {summary['test_gate_mean']}")
    print(
        "Pair-active APs: "
        f"X1={slice_summary['pair_active']['x1_average_precision']} "
        f"X3={slice_summary['pair_active']['x3_average_precision']} "
        f"GATE={slice_summary['pair_active']['gate_average_precision']}"
    )


if __name__ == "__main__":
    main()
