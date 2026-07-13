"""End-to-end training orchestration and reproducible artifact creation."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from .config import RunConfig, load_config, validate_config
from .data import InputPaths, load_and_align, load_predictor_inputs
from .evaluation import (
    apply_residual_calibration,
    build_metrics_table,
    calibrate_affine_correction,
    robust_scale,
)
from .features import (
    QUADRATIC_PHYSICS_FEATURES,
    add_empty_residual_lags,
    add_observed_residual_lags,
    build_static_features,
)
from .model import (
    ResidualTrainer,
    recursive_residual_prediction,
    set_reproducible_seed,
)
from .physics import (
    PartialPoolingBetaRegressor,
    expanding_window_oof_predictions,
)
from .split import chronological_split, split_validation_for_calibration


@dataclass
class TrainingResult:
    run_directory: Path
    metrics: pd.DataFrame
    beta_coefficients: pd.DataFrame
    correction_gate: float
    correction_intercept_ev: float
    correction_clip_abs: float


@dataclass
class PredictionResult:
    output_file: Path
    manifest_file: Path
    rows: int


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    raise TypeError(f"Cannot JSON-serialise {type(value).__name__}")


def _write_json(path: Path, value: Any) -> None:
    def sanitise(item: Any) -> Any:
        if isinstance(item, dict):
            return {str(key): sanitise(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)):
            return [sanitise(val) for val in item]
        if isinstance(item, (float, np.floating)) and not np.isfinite(float(item)):
            return None
        return item

    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            sanitise(value),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            default=_json_default,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in ("numpy", "pandas", "scipy", "torch", "matplotlib", "PyYAML"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _make_run_directory(root: str | Path) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_directory = Path(root).expanduser().resolve() / timestamp
    run_directory.mkdir(parents=True, exist_ok=False)
    return run_directory


def _attach_components(
    frame: pd.DataFrame, components: pd.DataFrame
) -> pd.DataFrame:
    if not frame.index.equals(components.index):
        components = components.reindex(frame.index)
    overlap = set(frame.columns) & set(components.columns)
    if overlap:
        frame = frame.drop(columns=sorted(overlap))
    return frame.join(components)


def _prediction_output(
    frame: pd.DataFrame,
    split_name: str,
    residual_hat_raw: np.ndarray | pd.Series,
    correction: np.ndarray | pd.Series,
    lag_mode: str,
    local_timezone: str,
) -> pd.DataFrame:
    output_columns = [
        "datetime",
        "site",
        "ape",
        "am",
        "omega",
        "aod",
        "ape_beta",
        "beta0",
        "beta_am",
        "beta_omega",
        "beta_aod",
        "beta_uses_global",
    ]
    output = frame[output_columns].copy()
    output["split"] = split_name
    output["lag_mode"] = lag_mode
    output["residual_true"] = output["ape"] - output["ape_beta"]
    output["residual_hat_raw"] = np.asarray(residual_hat_raw, dtype=float)
    output["residual_correction"] = np.asarray(correction, dtype=float)
    output["ape_corrected"] = output["ape_beta"] + output["residual_correction"]
    output["datetime_local"] = output["datetime"].dt.tz_convert(local_timezone)
    return output


def _build_residual_static_features(
    frame: pd.DataFrame, config: RunConfig
) -> pd.DataFrame:
    """Build inference-safe features and apply the configured residual schema."""

    features = build_static_features(frame, config.data.local_feature_timezone)
    if not config.mlp.use_quadratic_physics_features:
        features = features.drop(columns=QUADRATIC_PHYSICS_FEATURES)
    return features


def _residual_calibration_from_bundle(
    bundle_metadata: dict[str, Any],
) -> tuple[float, float]:
    """Read calibration parameters while preserving v1 inference compatibility."""

    version = bundle_metadata.get("format_version")
    if version == 1:
        intercept_ev = 0.0
        slope = bundle_metadata.get("correction_gate")
    elif version == 2:
        calibration = bundle_metadata.get("residual_calibration")
        if not isinstance(calibration, dict) or calibration.get("kind") != (
            "affine_shrinkage_v1"
        ):
            raise RuntimeError("Unsupported v2 residual calibration metadata.")
        intercept_ev = calibration.get("intercept_ev")
        slope = calibration.get("slope")
    else:
        raise RuntimeError(
            f"Unsupported model bundle format_version={version!r}; expected 1 or 2."
        )
    try:
        intercept = float(intercept_ev)
        shrinkage = float(slope)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Model bundle has invalid residual calibration values.") from exc
    if not np.isfinite(intercept) or not np.isfinite(shrinkage) or not (
        0.0 <= shrinkage <= 1.0
    ):
        raise RuntimeError("Model bundle has invalid residual calibration values.")
    return intercept, shrinkage


def train_pipeline(
    paths: InputPaths,
    config: RunConfig,
    output_root_override: str | Path | None = None,
    save_plots_override: bool | None = None,
) -> TrainingResult:
    """Train beta + residual MLP without using validation/test targets as features."""

    started_at = datetime.now(timezone.utc)
    validate_config(config)
    set_reproducible_seed(config.seed)
    print("[1/7] Loading and validating four input sources...", flush=True)
    data_bundle = load_and_align(paths, config.data)
    frame = data_bundle.frame
    for warning_message in data_bundle.report.get("warnings", []):
        print(f"WARNING: {warning_message}", flush=True)
    for source_name, source_report in data_bundle.report.get("sources", {}).items():
        for warning_message in source_report.get("warnings", []):
            print(f"WARNING [{source_name}]: {warning_message}", flush=True)
    print(
        f"      Aligned {len(frame):,} complete rows across "
        f"{frame['site'].nunique()} site(s).",
        flush=True,
    )

    print("[2/7] Creating purged chronological train/validation/test splits...", flush=True)
    splits = chronological_split(frame, config.split)
    validation_roles = split_validation_for_calibration(
        splits.validation, config.split
    )

    print("[3/7] Fitting sign-constrained, partially pooled beta coefficients...", flush=True)
    beta_model = PartialPoolingBetaRegressor(config.beta).fit(splits.train)
    beta_coefficients = beta_model.coefficients_frame()
    validation_all = _attach_components(
        splits.validation, beta_model.predict_components(splits.validation)
    )
    # The checkpoint is selected from the full validation interval, matching
    # the rollout model-selection signal available in the original workflow.
    # The later chronological block is additionally used to fit and report the
    # affine correction; it is labelled ``calibration`` rather than a holdout.
    model_selection_validation = validation_all
    validation = validation_all.loc[validation_roles.calibration.index].copy()
    test = _attach_components(splits.test, beta_model.predict_components(splits.test))

    print("[4/7] Generating expanding-window OOF beta predictions for MLP training...", flush=True)
    train_oof_components = expanding_window_oof_predictions(splits.train, config.beta)
    train_oof = _attach_components(splits.train, train_oof_components)
    train_oof = train_oof.dropna(subset=["ape_beta"]).copy()
    if len(train_oof) < config.split.min_rows_per_split:
        raise RuntimeError(
            f"Only {len(train_oof)} OOF training rows remain for the residual MLP."
        )

    train_residual = train_oof["ape"] - train_oof["ape_beta"]
    model_selection_residual = (
        model_selection_validation["ape"] - model_selection_validation["ape_beta"]
    )
    validation_residual = validation["ape"] - validation["ape_beta"]
    train_static = _build_residual_static_features(train_oof, config)
    model_selection_static = _build_residual_static_features(
        model_selection_validation, config
    )
    validation_static = _build_residual_static_features(validation, config)
    train_features = add_observed_residual_lags(
        train_static,
        train_oof,
        train_residual,
        config.mlp.residual_lags,
        config.mlp.residual_history_max_gap,
    )
    model_selection_no_truth_features = add_empty_residual_lags(
        model_selection_static, config.mlp.residual_lags
    )

    print("[5/7] Selecting residual MLP epoch with early stopping...", flush=True)
    selection_trainer = ResidualTrainer(config.mlp, config.seed).fit(
        train_features,
        train_residual,
        model_selection_no_truth_features,
        model_selection_residual,
    )
    selected_epoch = selection_trainer.best_epoch_
    if selected_epoch is None:
        raise RuntimeError("Residual MLP epoch selection produced no checkpoint.")
    residual_trainer = selection_trainer
    train_residual_hat = residual_trainer.predict(train_features)
    correction_clip_abs = (
        config.mlp.correction_clip_sigma
        * robust_scale(train_residual.to_numpy(dtype=float))
    )
    validation_raw_recursive, _ = recursive_residual_prediction(
        residual_trainer,
        validation_static,
        validation,
        config.mlp.residual_lags,
        1.0,
        correction_clip_abs,
        config.mlp.residual_history_max_gap,
    )
    correction_intercept_ev, correction_gate, gate_report = calibrate_affine_correction(
        validation_residual.to_numpy(dtype=float),
        validation_raw_recursive.to_numpy(dtype=float),
        correction_clip_abs,
    )
    gate_report["calibration_role"] = "validation_later_chronological_block"
    gate_report["raw_residual_history"] = (
        "recursive predicted residuals only; affine calibration is not fed back"
    )
    validation_correction_recursive = pd.Series(
        apply_residual_calibration(
            validation_raw_recursive.to_numpy(dtype=float),
            correction_intercept_ev,
            correction_gate,
            correction_clip_abs,
        ),
        index=validation.index,
    )
    print(
        f"      Calibration safeguard selected intercept={correction_intercept_ev:+.6f} eV, "
        f"slope={correction_gate:.3f}, "
        f"clip=±{correction_clip_abs:.6f} eV.",
        flush=True,
    )

    train_correction = apply_residual_calibration(
        train_residual_hat,
        correction_intercept_ev,
        correction_gate,
        correction_clip_abs,
    )
    test_static = _build_residual_static_features(test, config)
    test_raw_recursive, test_correction_recursive = recursive_residual_prediction(
        residual_trainer,
        test_static,
        test,
        config.mlp.residual_lags,
        correction_gate,
        correction_clip_abs,
        config.mlp.residual_history_max_gap,
        correction_intercept_ev=correction_intercept_ev,
    )

    train_predictions = _prediction_output(
        train_oof,
        "train_oof",
        train_residual_hat,
        train_correction,
        "observed_past_residual_teacher_forcing",
        config.data.local_feature_timezone,
    )
    train_predictions["calibration_role"] = pd.NA
    calibration_predictions = _prediction_output(
        validation,
        "calibration",
        validation_raw_recursive,
        validation_correction_recursive,
        "recursive_predicted_residual_only",
        config.data.local_feature_timezone,
    )
    calibration_predictions["calibration_role"] = "affine_fit"
    test_predictions = _prediction_output(
        test,
        "test",
        test_raw_recursive,
        test_correction_recursive,
        "recursive_predicted_residual_only",
        config.data.local_feature_timezone,
    )
    test_predictions["calibration_role"] = pd.NA
    predictions = pd.concat(
        [train_predictions, calibration_predictions, test_predictions],
        ignore_index=True,
    )
    metrics = build_metrics_table(predictions)

    print("[6/7] Saving reproducible artifacts and diagnostics...", flush=True)
    output_root = output_root_override or config.output.root_dir
    run_directory = _make_run_directory(output_root)
    resolved_config = config.to_dict()
    (run_directory / "resolved_config.yaml").write_text(
        yaml.safe_dump(resolved_config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    _write_json(run_directory / "data_manifest.json", data_bundle.report)
    split_report = dict(splits.report)
    split_report["validation_roles"] = validation_roles.report
    split_report["reported_prediction_split"] = "calibration"
    split_report["model_selection_validation_interval"] = "entire_validation"
    _write_json(run_directory / "split_manifest.json", split_report)
    _write_json(run_directory / "beta_model.json", beta_model.state_dict())
    _write_json(run_directory / "correction_safeguard.json", gate_report)
    residual_trainer.save(run_directory / "residual_mlp.pt")
    pd.DataFrame(selection_trainer.history_).to_csv(
        run_directory / "model_selection_history.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(residual_trainer.history_).to_csv(
        run_directory / "training_history.csv", index=False, encoding="utf-8-sig"
    )
    beta_coefficients.to_csv(
        run_directory / "beta_coefficients.csv", index=False, encoding="utf-8-sig"
    )
    metrics.to_csv(run_directory / "metrics.csv", index=False, encoding="utf-8-sig")
    metrics_records = json.loads(metrics.to_json(orient="records"))
    _write_json(run_directory / "metrics.json", metrics_records)
    prediction_quality: dict[str, Any] = {}
    for split_name, split_predictions in predictions.groupby("split", sort=False):
        correction_values = split_predictions["residual_correction"].to_numpy(dtype=float)
        beta_values = split_predictions["ape_beta"].to_numpy(dtype=float)
        corrected_values = split_predictions["ape_corrected"].to_numpy(dtype=float)
        prediction_quality[str(split_name)] = {
            "rows": int(len(split_predictions)),
            "beta_outside_1_to_3_5_ev_fraction": float(
                ((beta_values < 1.0) | (beta_values > 3.5)).mean()
            ),
            "corrected_outside_1_to_3_5_ev_fraction": float(
                ((corrected_values < 1.0) | (corrected_values > 3.5)).mean()
            ),
            "correction_absolute_mean_ev": float(np.mean(np.abs(correction_values))),
            "correction_absolute_p95_ev": float(
                np.quantile(np.abs(correction_values), 0.95)
            ),
            "correction_clip_hit_fraction": float(
                np.isclose(np.abs(correction_values), correction_clip_abs).mean()
            ),
            "global_beta_fallback_fraction": float(
                split_predictions["beta_uses_global"].astype(float).mean()
            ),
        }
    _write_json(run_directory / "prediction_quality.json", prediction_quality)
    prediction_csv = predictions.drop(columns=["datetime_local"]).copy()
    prediction_csv["datetime"] = prediction_csv["datetime"].map(
        lambda value: value.isoformat()
    )
    prediction_csv.to_csv(
        run_directory / "predictions.csv", index=False, encoding="utf-8-sig"
    )
    bundle_metadata = {
        "format_version": 2,
        "feature_names": residual_trainer.feature_names_,
        "residual_calibration": {
            "kind": "affine_shrinkage_v1",
            "intercept_ev": correction_intercept_ev,
            "slope": correction_gate,
            "fit_role": "validation_later_chronological_block",
        },
        "correction_clip_abs_ev": correction_clip_abs,
        "beta_model_file": "beta_model.json",
        "residual_model_file": "residual_mlp.pt",
        "local_feature_timezone": config.data.local_feature_timezone,
        "residual_lags": config.mlp.residual_lags,
        "residual_history_max_gap": config.mlp.residual_history_max_gap,
        "residual_history_state": "raw_predicted_residual_clipped_to_training_residual_scale",
        "residual_training_protocol": {
            "epoch_selection": "entire_validation_interval_early_stopping",
            "selected_epoch": selected_epoch,
            "final_refit": "not_applied",
        },
        "test_inference_mode": "recursive_predicted_residual_only",
    }
    _write_json(run_directory / "model_bundle.json", bundle_metadata)

    save_plots = (
        config.output.save_plots
        if save_plots_override is None
        else save_plots_override
    )
    if save_plots:
        from .visualize import save_diagnostic_plots

        save_diagnostic_plots(
            predictions,
            beta_coefficients,
            pd.DataFrame(residual_trainer.history_),
            run_directory,
            config.output.plot_dpi,
        )

    completed_at = datetime.now(timezone.utc)
    run_manifest = {
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": completed_at.isoformat(),
        "elapsed_seconds": (completed_at - started_at).total_seconds(),
        "seed": config.seed,
        "python": sys.version,
        "platform": platform.platform(),
        "package_versions": _package_versions(),
        "torch_device": residual_trainer.device_,
        "best_epoch": residual_trainer.best_epoch_,
        "model_selection_best_epoch": selected_epoch,
        "test_target_used_as_feature": False,
        "validation_target_used_for": [
            "early stopping on the entire validation interval",
            "affine residual calibration on the later validation block",
        ],
        "limitations": [
            "Early stopping uses zero residual-history inputs; it and the affine calibration both use the validation interval, while only the later calibration block is reported. Test predictions use recursive rollout.",
            "A site absent from beta training uses the global beta fallback.",
            "Site generalisation cannot be claimed from a single-site dataset.",
        ],
    }
    _write_json(run_directory / "run_manifest.json", run_manifest)

    print("[7/7] Completed.", flush=True)
    overall_test = metrics.loc[
        (metrics["split"] == "test") & (metrics["group_type"] == "overall")
    ]
    if not overall_test.empty:
        print(overall_test[["model", "mae", "rmse", "r2"]].to_string(index=False))
    print(f"Artifacts: {run_directory}", flush=True)
    return TrainingResult(
        run_directory=run_directory,
        metrics=metrics,
        beta_coefficients=beta_coefficients,
        correction_gate=correction_gate,
        correction_intercept_ev=correction_intercept_ev,
        correction_clip_abs=correction_clip_abs,
    )


def predict_pipeline(
    model_directory: str | Path,
    am_file: str | Path,
    aod_file: str | Path,
    omega_file: str | Path,
    output_file: str | Path | None = None,
) -> PredictionResult:
    """Predict APE from AM/AOD/omega without requiring APE_true."""

    model_dir = Path(model_directory).expanduser().resolve()
    required_files = {
        "resolved_config.yaml",
        "beta_model.json",
        "residual_mlp.pt",
        "model_bundle.json",
    }
    missing = [name for name in required_files if not (model_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Model directory is incomplete; missing: {', '.join(sorted(missing))}"
        )
    config = load_config(model_dir / "resolved_config.yaml")
    validate_config(config)
    bundle_metadata = json.loads(
        (model_dir / "model_bundle.json").read_text(encoding="utf-8")
    )
    correction_intercept_ev, correction_slope = _residual_calibration_from_bundle(
        bundle_metadata
    )
    beta_state = json.loads((model_dir / "beta_model.json").read_text(encoding="utf-8"))
    beta_model = PartialPoolingBetaRegressor.from_state_dict(beta_state, config.beta)
    residual_trainer = ResidualTrainer.load(
        model_dir / bundle_metadata["residual_model_file"], config.mlp, map_location="cpu"
    )

    data_bundle = load_predictor_inputs(
        am_file, aod_file, omega_file, config.data
    )
    frame = _attach_components(
        data_bundle.frame, beta_model.predict_components(data_bundle.frame)
    )
    static_features = build_static_features(
        frame, bundle_metadata["local_feature_timezone"]
    )
    raw_residual, correction = recursive_residual_prediction(
        residual_trainer,
        static_features,
        frame,
        list(bundle_metadata["residual_lags"]),
        correction_slope,
        float(bundle_metadata["correction_clip_abs_ev"]),
        config.mlp.residual_history_max_gap,
        correction_intercept_ev=correction_intercept_ev,
    )
    output = frame[
        [
            "datetime",
            "site",
            "am",
            "omega",
            "aod",
            "ape_beta",
            "beta0",
            "beta_am",
            "beta_omega",
            "beta_aod",
            "beta_uses_global",
        ]
    ].copy()
    output["residual_hat_raw"] = raw_residual
    output["residual_correction"] = correction
    output["ape_corrected"] = output["ape_beta"] + output["residual_correction"]
    output["datetime"] = output["datetime"].map(lambda value: value.isoformat())

    if output_file is None:
        inference_dir = model_dir / "inference"
        inference_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        destination = inference_dir / f"ape_predictions_{timestamp}.csv"
    else:
        destination = Path(output_file).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False, encoding="utf-8-sig")
    manifest_path = destination.with_suffix(".manifest.json")
    corrected = output["ape_corrected"].to_numpy(dtype=float)
    _write_json(
        manifest_path,
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "model_directory": str(model_dir),
            "prediction_file": str(destination),
            "rows": int(len(output)),
            "sites": sorted(output["site"].astype(str).unique().tolist()),
            "ape_true_used": False,
            "residual_history_mode": "recursive_predicted_residual_only",
            "residual_calibration": {
                "intercept_ev": correction_intercept_ev,
                "slope": correction_slope,
            },
            "correction_clip_abs_ev": float(
                bundle_metadata["correction_clip_abs_ev"]
            ),
            "corrected_outside_1_to_3_5_ev_fraction": float(
                ((corrected < 1.0) | (corrected > 3.5)).mean()
            ),
            "data_manifest": data_bundle.report,
        },
    )
    return PredictionResult(destination, manifest_path, len(output))
