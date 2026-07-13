"""Metrics, correction safeguards, and grouped model comparison."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .features import season_from_month


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    truth = np.asarray(y_true, dtype=np.float64)
    predicted = np.asarray(y_pred, dtype=np.float64)
    if truth.shape != predicted.shape:
        raise ValueError("Metric arrays must have identical shapes.")
    mask = np.isfinite(truth) & np.isfinite(predicted)
    truth = truth[mask]
    predicted = predicted[mask]
    if not len(truth):
        return {
            "n": 0,
            "mae": None,
            "rmse": None,
            "r2": None,
            "mbe": None,
            "median_absolute_error": None,
        }
    residual = truth - predicted
    sum_squared_error = float(np.sum(residual**2))
    total_sum_squares = float(np.sum((truth - truth.mean()) ** 2))
    r2 = (
        1.0 - sum_squared_error / total_sum_squares
        if total_sum_squares > np.finfo(float).eps
        else None
    )
    return {
        "n": int(len(truth)),
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "r2": float(r2) if r2 is not None else None,
        "mbe": float(np.mean(predicted - truth)),
        "median_absolute_error": float(np.median(np.abs(residual))),
    }


def residual_diagnostics(
    frame: pd.DataFrame, prediction_column: str
) -> dict[str, Any]:
    numerator = 0.0
    denominator = 0.0
    lag_pairs_x: list[np.ndarray] = []
    lag_pairs_y: list[np.ndarray] = []
    for _, group in frame.sort_values(["site", "datetime"]).groupby(
        "site", sort=False
    ):
        residual = (
            group["ape"].to_numpy(dtype=float)
            - group[prediction_column].to_numpy(dtype=float)
        )
        if len(residual) > 1:
            numerator += float(np.sum(np.diff(residual) ** 2))
            lag_pairs_x.append(residual[:-1])
            lag_pairs_y.append(residual[1:])
        denominator += float(np.sum(residual**2))
    durbin_watson = numerator / denominator if denominator > 0 else None
    if lag_pairs_x and sum(len(x) for x in lag_pairs_x) > 1:
        x = np.concatenate(lag_pairs_x)
        y = np.concatenate(lag_pairs_y)
        if x.std() > 0 and y.std() > 0:
            lag1 = float(np.corrcoef(x, y)[0, 1])
        else:
            lag1 = None
    else:
        lag1 = None
    return {
        "durbin_watson": float(durbin_watson)
        if durbin_watson is not None
        else None,
        "residual_autocorrelation_lag1": lag1,
    }


def robust_scale(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64)
    median = np.median(array)
    mad_scale = 1.4826 * np.median(np.abs(array - median))
    if mad_scale > 1.0e-12:
        return float(mad_scale)
    std = float(array.std(ddof=0))
    return std if std > 1.0e-12 else 1.0e-6


def calibrate_correction_gate(
    residual_true: np.ndarray,
    residual_prediction: np.ndarray,
    correction_clip_abs: float,
) -> tuple[float, dict[str, Any]]:
    """Select a [0, 1] residual gate; zero guarantees validation fallback to beta."""

    truth = np.asarray(residual_true, dtype=np.float64)
    predicted = np.asarray(residual_prediction, dtype=np.float64)
    if truth.shape != predicted.shape or not np.isfinite(truth).all() or not np.isfinite(
        predicted
    ).all():
        raise ValueError("Gate calibration received invalid arrays.")
    gates = np.linspace(0.0, 1.0, 1001)
    best_gate = 0.0
    baseline_mse = float(np.mean(truth**2))
    best_mse = baseline_mse
    for gate in gates[1:]:
        correction = np.clip(
            gate * predicted, -correction_clip_abs, correction_clip_abs
        )
        mse = float(np.mean((truth - correction) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_gate = float(gate)
    return best_gate, {
        "gate": best_gate,
        "validation_beta_residual_rmse": float(np.sqrt(baseline_mse)),
        "validation_corrected_residual_rmse": float(np.sqrt(best_mse)),
        "validation_rmse_improvement_fraction": (
            1.0 - np.sqrt(best_mse) / np.sqrt(baseline_mse)
            if baseline_mse > 0
            else 0.0
        ),
        "correction_clip_abs_ev": float(correction_clip_abs),
        "selection": "grid search on the supplied validation residual predictions",
    }


def apply_residual_calibration(
    residual_prediction: np.ndarray,
    intercept_ev: float,
    slope: float,
    correction_clip_abs: float,
) -> np.ndarray:
    """Apply a bounded affine residual correction.

    The raw residual forecast remains separate from the correction so recursive
    residual history is never affected by a calibration intercept or shrinkage.
    """

    prediction = np.asarray(residual_prediction, dtype=np.float64)
    if not np.isfinite(prediction).all():
        raise ValueError("Residual calibration received non-finite predictions.")
    if not np.isfinite(intercept_ev) or not np.isfinite(slope):
        raise ValueError("Residual calibration parameters must be finite.")
    if not np.isfinite(correction_clip_abs) or correction_clip_abs <= 0:
        raise ValueError("correction_clip_abs must be finite and positive.")
    return np.clip(
        float(intercept_ev) + float(slope) * prediction,
        -float(correction_clip_abs),
        float(correction_clip_abs),
    )


def calibrate_affine_correction(
    residual_true: np.ndarray,
    residual_prediction: np.ndarray,
    correction_clip_abs: float,
) -> tuple[float, float, dict[str, Any]]:
    """Fit a safe intercept + [0, 1] residual shrinkage on calibration data.

    The candidate ``(intercept, slope) = (0, 0)`` is retained as the initial
    solution, so the fitted correction cannot have greater squared error than
    the beta-only fallback on the supplied calibration interval.
    """

    truth = np.asarray(residual_true, dtype=np.float64)
    predicted = np.asarray(residual_prediction, dtype=np.float64)
    if truth.shape != predicted.shape or not np.isfinite(truth).all() or not np.isfinite(
        predicted
    ).all():
        raise ValueError("Affine calibration received invalid arrays.")
    if not np.isfinite(correction_clip_abs) or correction_clip_abs <= 0:
        raise ValueError("correction_clip_abs must be finite and positive.")

    baseline_mse = float(np.mean(truth**2))
    best_intercept = 0.0
    best_slope = 0.0
    best_mse = baseline_mse
    for slope in np.linspace(0.0, 1.0, 1001):
        intercept = float(
            np.clip(
                np.mean(truth - slope * predicted),
                -correction_clip_abs,
                correction_clip_abs,
            )
        )
        correction = apply_residual_calibration(
            predicted, intercept, float(slope), correction_clip_abs
        )
        mse = float(np.mean((truth - correction) ** 2))
        if mse < best_mse:
            best_intercept = intercept
            best_slope = float(slope)
            best_mse = mse
    return best_intercept, best_slope, {
        "intercept_ev": best_intercept,
        "slope": best_slope,
        "calibration_beta_residual_rmse": float(np.sqrt(baseline_mse)),
        "calibration_corrected_residual_rmse": float(np.sqrt(best_mse)),
        "calibration_rmse_improvement_fraction": (
            1.0 - np.sqrt(best_mse) / np.sqrt(baseline_mse)
            if baseline_mse > 0
            else 0.0
        ),
        "correction_clip_abs_ev": float(correction_clip_abs),
        "selection": (
            "1001-point slope grid in [0, 1] with a clipped residual-mean "
            "intercept; beta-only (intercept=0, slope=0) is retained as a fallback"
        ),
    }


def build_metrics_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compare beta-only and corrected predictions overall, by site, and season."""

    required = {"split", "site", "datetime", "ape", "ape_beta", "ape_corrected"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Predictions are missing metric columns: {sorted(missing)}")
    local_time = predictions["datetime_local"] if "datetime_local" in predictions else predictions["datetime"]
    predictions = predictions.copy()
    predictions["season"] = season_from_month(local_time.dt.month)
    rows: list[dict[str, Any]] = []

    def append_metrics(
        subset: pd.DataFrame,
        split_name: str,
        group_type: str,
        group_value: str,
    ) -> None:
        for model_name, column in (
            ("beta_only", "ape_beta"),
            ("beta_plus_residual_mlp", "ape_corrected"),
        ):
            values = regression_metrics(
                subset["ape"].to_numpy(), subset[column].to_numpy()
            )
            diagnostics = residual_diagnostics(subset, column)
            rows.append(
                {
                    "split": split_name,
                    "group_type": group_type,
                    "group_value": group_value,
                    "model": model_name,
                    **values,
                    **diagnostics,
                }
            )

    for split_name, split_frame in predictions.groupby("split", sort=False):
        append_metrics(split_frame, str(split_name), "overall", "all")
        for site, group in split_frame.groupby("site", sort=True):
            append_metrics(group, str(split_name), "site", str(site))
        for season, group in split_frame.groupby("season", sort=True):
            append_metrics(group, str(split_name), "season", str(season))
        if split_name == "calibration" and "calibration_role" in split_frame:
            for role, group in split_frame.groupby("calibration_role", dropna=True):
                append_metrics(
                    group,
                    str(split_name),
                    "calibration_role",
                    str(role),
                )
    return pd.DataFrame(rows)
