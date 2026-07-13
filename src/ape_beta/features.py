"""Causal time, season, physics, beta, and residual-lag features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .physics import BETA_COLUMNS


QUADRATIC_PHYSICS_FEATURES = ["am_squared", "omega_squared", "aod_squared"]


def season_from_month(month: pd.Series) -> pd.Series:
    values = np.select(
        [
            month.isin([12, 1, 2]),
            month.isin([3, 4, 5]),
            month.isin([6, 7, 8]),
            month.isin([9, 10, 11]),
        ],
        ["winter", "spring", "summer", "autumn"],
        default="unknown",
    )
    return pd.Series(values, index=month.index, dtype="string")


def build_static_features(
    frame: pd.DataFrame, local_timezone: str
) -> pd.DataFrame:
    """Build features that are available without observing APE_true at inference."""

    required = {
        "datetime",
        "site",
        "am",
        "omega",
        "aod",
        "ape_beta",
        "beta_uses_global",
        *BETA_COLUMNS,
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Static feature input is missing: {sorted(missing)}")
    local_time = frame["datetime"].dt.tz_convert(local_timezone)
    hour = local_time.dt.hour + local_time.dt.minute / 60.0
    day_of_year = local_time.dt.dayofyear.astype(float)
    month = local_time.dt.month
    season = season_from_month(month)

    features = pd.DataFrame(index=frame.index)
    features["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    features["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    features["day_of_year_sin"] = np.sin(2.0 * np.pi * day_of_year / 365.2425)
    features["day_of_year_cos"] = np.cos(2.0 * np.pi * day_of_year / 365.2425)
    for name in ("winter", "spring", "summer", "autumn"):
        features[f"season_{name}"] = (season == name).astype(float)

    for name in ["am", "omega", "aod", "ape_beta", *BETA_COLUMNS]:
        features[name] = frame[name].astype(float)
    features["beta_uses_global"] = frame["beta_uses_global"].astype(float)

    # A constrained linear beta branch captures the dominant physical response.
    # These optional low-order curvature terms are available for controlled
    # residual-model ablations without relying on target-derived history or an
    # extrapolation-prone calendar trend.
    features["am_squared"] = features["am"] ** 2
    features["omega_squared"] = features["omega"] ** 2
    features["aod_squared"] = features["aod"] ** 2

    # Beer-Lambert-inspired path terms expose useful monotonic structure while
    # retaining the interpretable linear APE_beta branch.
    features["am_x_aod"] = frame["am"] * frame["aod"]
    features["am_x_omega"] = frame["am"] * frame["omega"]
    features["aod_x_omega"] = frame["aod"] * frame["omega"]
    features["transmittance_aod_proxy"] = np.exp(
        -np.clip(features["am_x_aod"].to_numpy(dtype=float), 0.0, 50.0)
    )
    return features


def add_observed_residual_lags(
    static_features: pd.DataFrame,
    frame: pd.DataFrame,
    residual: pd.Series,
    lags: list[int],
    max_gap: str = "30min",
) -> pd.DataFrame:
    """Add strictly earlier, within-site observed residuals for training.

    This teacher-forced path is used only inside the training interval. Validation,
    test, and deployment use missing/recursive residual history and never APE_true
    from the prediction interval.
    """

    if not static_features.index.equals(frame.index):
        raise ValueError("Feature and frame indices must match.")
    if not residual.index.equals(frame.index):
        residual = residual.reindex(frame.index)
    work = frame[["site", "datetime"]].copy()
    work["residual"] = residual.astype(float)
    order = work.sort_values(["site", "datetime"], kind="mergesort").index
    sorted_work = work.loc[order]
    gap = sorted_work.groupby("site", sort=False)["datetime"].diff()
    sorted_work["_segment"] = (
        gap.gt(pd.Timedelta(max_gap))
        .groupby(sorted_work["site"], sort=False)
        .cumsum()
    )
    output = static_features.copy()
    for lag in lags:
        shifted = sorted_work.groupby(
            ["site", "_segment"], sort=False
        )["residual"].shift(lag)
        shifted = shifted.reindex(frame.index)
        output[f"residual_lag_{lag}"] = shifted.fillna(0.0)
        output[f"residual_lag_{lag}_available"] = shifted.notna().astype(float)
    return output


def add_empty_residual_lags(
    static_features: pd.DataFrame, lags: list[int]
) -> pd.DataFrame:
    output = static_features.copy()
    for lag in lags:
        output[f"residual_lag_{lag}"] = 0.0
        output[f"residual_lag_{lag}_available"] = 0.0
    return output


def assert_finite_features(features: pd.DataFrame) -> None:
    values = features.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        bad_columns = features.columns[~np.isfinite(values).all(axis=0)].tolist()
        raise ValueError(f"Non-finite model features: {bad_columns}")
