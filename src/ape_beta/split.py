"""Chronological splitting with timestamp-level boundaries and purge gaps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .config import SplitConfig
from .exceptions import InsufficientDataError


@dataclass
class DataSplits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    report: dict[str, Any]


def chronological_split(frame: pd.DataFrame, config: SplitConfig) -> DataSplits:
    """Split on unique timestamps so simultaneous sites never cross boundaries."""

    ordered = frame.sort_values(["datetime", "site"], kind="mergesort").copy()
    unique_times = pd.Index(ordered["datetime"].drop_duplicates())
    n_times = len(unique_times)
    train_end = int(n_times * config.train_fraction)
    validation_end = int(
        n_times * (config.train_fraction + config.validation_fraction)
    )
    purge = int(config.purge_steps)
    validation_start = train_end + purge
    test_start = validation_end + purge
    if train_end <= 0 or validation_start >= validation_end or test_start >= n_times:
        raise InsufficientDataError(
            "Not enough unique timestamps for the requested fractions and purge gap: "
            f"n_times={n_times}, train_end={train_end}, validation_start={validation_start}, "
            f"validation_end={validation_end}, test_start={test_start}."
        )

    train_times = unique_times[:train_end]
    validation_times = unique_times[validation_start:validation_end]
    test_times = unique_times[test_start:]
    train = ordered.loc[ordered["datetime"].isin(train_times)].copy()
    validation = ordered.loc[ordered["datetime"].isin(validation_times)].copy()
    test = ordered.loc[ordered["datetime"].isin(test_times)].copy()
    for name, part in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        if len(part) < config.min_rows_per_split:
            raise InsufficientDataError(
                f"{name} has only {len(part)} rows; min_rows_per_split is "
                f"{config.min_rows_per_split}."
            )
    if not train["datetime"].max() < validation["datetime"].min():
        raise AssertionError("Training timestamps overlap validation timestamps.")
    if not validation["datetime"].max() < test["datetime"].min():
        raise AssertionError("Validation timestamps overlap test timestamps.")

    def summary(part: pd.DataFrame) -> dict[str, Any]:
        return {
            "rows": int(len(part)),
            "unique_timestamps": int(part["datetime"].nunique()),
            "sites": sorted(part["site"].astype(str).unique().tolist()),
            "start": part["datetime"].min().isoformat(),
            "end": part["datetime"].max().isoformat(),
        }

    report = {
        "method": "global_chronological_unique_timestamp",
        "purge_steps_between_splits": purge,
        "purged_timestamp_count": int(2 * purge),
        "train": summary(train),
        "validation": summary(validation),
        "test": summary(test),
        "test_unseen_sites": sorted(
            set(test["site"].astype(str)) - set(train["site"].astype(str))
        ),
    }
    return DataSplits(train, validation, test, report)
