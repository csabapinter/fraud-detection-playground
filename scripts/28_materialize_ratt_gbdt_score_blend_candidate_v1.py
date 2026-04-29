from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import ModuleType


DEFAULT_BASE_MODEL_DIR = Path("data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10")
RATT_SCRIPT_PATH = Path("scripts/23_train_ratt_scorer_v1.py")
BLEND_SCRIPT_PATH = Path("scripts/27_probe_ratt_gbdt_score_blends_v1.py")
SCRIPT_NAME = "scripts/28_materialize_ratt_gbdt_score_blend_candidate_v1.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize a selected RATT-GBDT/direct-RATT score blend as a model-like artifact directory."
    )
    parser.add_argument("--base-model-dir", type=Path, default=DEFAULT_BASE_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--blend-type",
        choices=("probability_blend", "rank_blend", "zscore_blend", "frozen_zscore_blend"),
        required=True,
    )
    parser.add_argument("--ratt-weight", type=float, required=True)
    parser.add_argument(
        "--calibrate-validation-best-f1-to-half",
        action="store_true",
        help=(
            "Apply an intercept-only probability calibration so the validation-best "
            "F1 threshold becomes probability 0.5. This does not change ranking metrics."
        ),
    )
    parser.add_argument(
        "--benchmark-scope",
        choices=("sampled_debug", "official_full"),
        default="official_full",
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


def write_prediction_csv(predictions: list[object], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["tx_id", "timestamp", "label", "score", "probability"])
        for prediction in sorted(predictions, key=lambda row: (-float(row.score), str(row.tx_id))):
            writer.writerow(
                [
                    prediction.tx_id,
                    prediction.timestamp,
                    int(prediction.label),
                    float(prediction.score),
                    float(prediction.probability),
                ]
            )


def calibrate_predictions_to_half(
    split_predictions: dict[str, list[object]],
    ratt_module: ModuleType,
    blend_module: ModuleType,
    validation_threshold: float,
) -> dict[str, list[object]]:
    shift = blend_module.logit(validation_threshold)
    calibrated: dict[str, list[object]] = {}
    for split_name, predictions in split_predictions.items():
        calibrated_rows: list[object] = []
        for prediction in predictions:
            calibrated_score = float(prediction.score) - shift
            calibrated_rows.append(
                ratt_module.MetricPrediction(
                    tx_id=prediction.tx_id,
                    timestamp=prediction.timestamp,
                    date=prediction.date,
                    label=int(prediction.label),
                    score=calibrated_score,
                    probability=blend_module.sigmoid(calibrated_score),
                )
            )
        calibrated[split_name] = calibrated_rows
    return calibrated


def main() -> None:
    args = parse_args()
    if args.ratt_weight < 0.0 or args.ratt_weight > 1.0:
        raise ValueError("--ratt-weight must be in [0, 1].")

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    require_file(args.base_model_dir / "model.json")
    require_file(args.base_model_dir / "validation_ratt_predictions.csv")
    require_file(args.base_model_dir / "test_ratt_predictions.csv")
    require_file(args.base_model_dir / "final_validation_predictions.csv")
    require_file(args.base_model_dir / "final_test_predictions.csv")

    ratt_module = load_module(RATT_SCRIPT_PATH, "ratt_scorer_v1_materialize_metrics_impl")
    blend_module = load_module(BLEND_SCRIPT_PATH, "ratt_gbdt_score_blend_probe_impl")

    validation_rows = blend_module.load_joined_split(args.base_model_dir, "validation")
    test_rows = blend_module.load_joined_split(args.base_model_dir, "test")
    frozen_zscore_stats = {
        "stacker_score": blend_module.z_score_stats(validation_rows, "stacker_score"),
        "ratt_score": blend_module.z_score_stats(validation_rows, "ratt_score"),
    }

    split_predictions = {
        "validation": blend_module.build_blended_predictions(
            validation_rows,
            ratt_module,
            args.blend_type,
            args.ratt_weight,
            frozen_zscore_stats=frozen_zscore_stats,
        ),
        "test": blend_module.build_blended_predictions(
            test_rows,
            ratt_module,
            args.blend_type,
            args.ratt_weight,
            frozen_zscore_stats=frozen_zscore_stats,
        ),
    }
    metrics = ratt_module.compute_metrics(
        split_predictions=split_predictions,
        output_dir=output_dir,
        save_predictions=False,
        include_train=False,
    )
    calibration: dict[str, object] = {"enabled": False}
    if args.calibrate_validation_best_f1_to_half:
        threshold = float(metrics["threshold_selection"]["validation_best_f1"]["threshold"])
        split_predictions = calibrate_predictions_to_half(
            split_predictions,
            ratt_module,
            blend_module,
            threshold,
        )
        metrics = ratt_module.compute_metrics(
            split_predictions=split_predictions,
            output_dir=output_dir,
            save_predictions=False,
            include_train=False,
        )
        calibration = {
            "enabled": True,
            "method": "intercept_shift_validation_best_f1_threshold_to_probability_0.5",
            "source_validation_threshold": threshold,
        }

    write_prediction_csv(split_predictions["validation"], output_dir / "final_validation_predictions.csv")
    write_prediction_csv(split_predictions["test"], output_dir / "final_test_predictions.csv")
    shutil.copy2(args.base_model_dir / "validation_ratt_predictions.csv", output_dir / "validation_ratt_predictions.csv")
    shutil.copy2(args.base_model_dir / "test_ratt_predictions.csv", output_dir / "test_ratt_predictions.csv")

    base_model = json.loads((args.base_model_dir / "model.json").read_text(encoding="utf-8"))
    model = dict(base_model)
    model.update(
        {
            "model_type": "ratt_gbdt_score_blend_v1",
            "script": SCRIPT_NAME,
            "base_model_dir": str(args.base_model_dir),
            "benchmark_scope": args.benchmark_scope,
            "blend_type": args.blend_type,
            "ratt_weight": args.ratt_weight,
            "stacker_weight": 1.0 - args.ratt_weight,
            "calibration": calibration,
            "frozen_zscore_stats": {
                key: {"mean": value[0], "stddev": value[1]}
                for key, value in frozen_zscore_stats.items()
            },
        }
    )
    run_summary = {
        "script": SCRIPT_NAME,
        "base_model_dir": str(args.base_model_dir),
        "benchmark_scope": args.benchmark_scope,
        "blend_type": args.blend_type,
        "ratt_weight": args.ratt_weight,
        "stacker_weight": 1.0 - args.ratt_weight,
        "calibration": calibration,
        "validation_average_precision": metrics["validation"]["average_precision"],
        "test_average_precision": metrics["test"]["average_precision"],
        "validation_top_0.1pct_precision": metrics["validation"]["top_slices"]["top_0.1pct"]["precision"],
        "test_top_0.1pct_precision": metrics["test"]["top_slices"]["top_0.1pct"]["precision"],
    }

    (output_dir / "stacker_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (output_dir / "model.json").write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    (output_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")

    print("RATT-GBDT score blend candidate materialized.")
    print(f"Output dir: {output_dir}")
    print(f"Validation AP: {metrics['validation']['average_precision']}")
    print(f"Test AP: {metrics['test']['average_precision']}")


if __name__ == "__main__":
    main()
