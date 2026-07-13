from __future__ import annotations

import numpy as np
import pandas as pd

from ape_beta.config import SplitConfig
from ape_beta.features import add_observed_residual_lags
from ape_beta.split import chronological_split, split_validation_for_calibration


def test_residual_lags_do_not_cross_sites_or_look_forward() -> None:
    frame = pd.DataFrame(
        {
            "site": ["A", "B", "A", "B", "A", "B"],
            "datetime": pd.to_datetime(
                [
                    "2024-01-01T00:00Z",
                    "2024-01-01T00:00Z",
                    "2024-01-01T00:10Z",
                    "2024-01-01T00:10Z",
                    "2024-01-01T00:20Z",
                    "2024-01-01T00:20Z",
                ]
            ),
        }
    )
    static = pd.DataFrame({"x": np.arange(6.0)}, index=frame.index)
    residual = pd.Series([1.0, 100.0, 2.0, 200.0, 3.0, 300.0])
    features = add_observed_residual_lags(static, frame, residual, [1, 2])
    assert features["residual_lag_1"].tolist() == [0.0, 0.0, 1.0, 100.0, 2.0, 200.0]
    assert features["residual_lag_2"].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 100.0]


def test_split_keeps_simultaneous_sites_together() -> None:
    times = pd.date_range("2024-01-01", periods=100, freq="10min", tz="UTC")
    frame = pd.DataFrame(
        [(timestamp, site) for timestamp in times for site in ("A", "B")],
        columns=["datetime", "site"],
    )
    frame["ape"] = 1.8
    result = chronological_split(
        frame,
        SplitConfig(
            train_fraction=0.6,
            validation_fraction=0.2,
            min_rows_per_split=10,
            purge_steps=2,
        ),
    )
    train_times = set(result.train["datetime"])
    validation_times = set(result.validation["datetime"])
    test_times = set(result.test["datetime"])
    assert train_times.isdisjoint(validation_times)
    assert validation_times.isdisjoint(test_times)
    assert train_times.isdisjoint(test_times)
    for part in (result.train, result.validation, result.test):
        assert part.groupby("datetime")["site"].nunique().eq(2).all()


def test_residual_history_resets_after_long_gap() -> None:
    frame = pd.DataFrame(
        {
            "site": ["A", "A", "A"],
            "datetime": pd.to_datetime(
                ["2024-01-01T00:00Z", "2024-01-01T00:10Z", "2024-01-02T00:00Z"]
            ),
        }
    )
    static = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=frame.index)
    residual = pd.Series([10.0, 20.0, 30.0], index=frame.index)
    features = add_observed_residual_lags(
        static, frame, residual, [1], max_gap="30min"
    )
    assert features["residual_lag_1"].tolist() == [0.0, 10.0, 0.0]
    assert features["residual_lag_1_available"].tolist() == [0.0, 1.0, 0.0]


def test_validation_roles_are_timestamp_disjoint_and_purged() -> None:
    times = pd.date_range("2024-01-01", periods=100, freq="10min", tz="UTC")
    frame = pd.DataFrame(
        [(timestamp, site) for timestamp in times for site in ("A", "B")],
        columns=["datetime", "site"],
    )
    frame["ape"] = 1.8
    config = SplitConfig(
        train_fraction=0.6,
        validation_fraction=0.2,
        calibration_fraction_of_validation=0.5,
        min_rows_per_split=10,
        purge_steps=2,
    )
    outer = chronological_split(frame, config)
    roles = split_validation_for_calibration(outer.validation, config)

    early_times = set(roles.early_stopping["datetime"])
    calibration_times = set(roles.calibration["datetime"])
    assert early_times.isdisjoint(calibration_times)
    assert max(early_times) < min(calibration_times)
    assert min(calibration_times) - max(early_times) == pd.Timedelta("30min")
    for part in (roles.early_stopping, roles.calibration):
        assert part.groupby("datetime")["site"].nunique().eq(2).all()
