from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ape_beta.config import DataConfig, SourceConfig
from ape_beta.data import InputPaths, load_and_align
from ape_beta.exceptions import AmbiguousColumnError, DataContractError


def _config() -> DataConfig:
    return DataConfig(
        ape=SourceConfig(
            datetime_column="Datetime",
            value_column="APE",
            station_column="Station",
            unit="eV",
            trusted_pickle=True,
        ),
        am=SourceConfig(
            datetime_column="Datetime",
            value_column="AM",
            station_column="Station",
            unit="dimensionless",
        ),
        aod=SourceConfig(
            datetime_column="Datetime",
            value_column="AOD",
            station_column="Station",
            unit="dimensionless",
        ),
        omega=SourceConfig(
            datetime_column="Datetime",
            value_column="Omega",
            station_column="Station",
            unit="kg/m2",
        ),
        merge_direction="backward",
        am_merge_tolerance="70min",
        aod_merge_tolerance="70min",
        omega_merge_tolerance="70min",
        max_unmatched_fraction=0.5,
    )


def _write_four_files(tmp_path: Path) -> InputPaths:
    ape_times = pd.to_datetime(
        ["2024-01-01T00:10:00Z", "2024-01-01T01:10:00Z"]
    )
    source_times = pd.to_datetime(
        ["2024-01-01T00:00:00Z", "2024-01-01T01:00:00Z"]
    )
    ape = pd.DataFrame(
        {
            "Datetime": ape_times,
            "Station": ["Tsukuba", "Tsukuba"],
            "APE": [1.88, 1.87],
        }
    )
    am = pd.DataFrame(
        {
            "Datetime": source_times,
            "Station": ["Tsukuba", "Tsukuba"],
            "AM": [1.2, 1.3],
        }
    )
    aod = pd.DataFrame(
        {
            "Datetime": source_times,
            "Station": ["Tsukuba", "Tsukuba"],
            "AOD": [0.1, 0.2],
        }
    )
    omega = pd.DataFrame(
        {
            "Datetime": source_times,
            "Station": ["Tsukuba", "Tsukuba"],
            "Omega": [15.0, 16.0],
        }
    )
    paths = InputPaths(
        tmp_path / "ape.pkl",
        tmp_path / "am.csv",
        tmp_path / "aod.csv",
        tmp_path / "omega.csv",
    )
    ape.to_pickle(paths.ape)
    am.to_csv(paths.am, index=False)
    aod.to_csv(paths.aod, index=False)
    omega.to_csv(paths.omega, index=False)
    return paths


def test_backward_alignment_retains_source_times(tmp_path: Path) -> None:
    bundle = load_and_align(_write_four_files(tmp_path), _config())
    assert len(bundle.frame) == 2
    assert bundle.frame["am"].tolist() == [1.2, 1.3]
    assert bundle.frame["am_time_delta_seconds"].tolist() == [600.0, 600.0]
    assert bundle.report["alignment"]["am"]["future_reference_rows"] == 0
    assert bundle.report["anchor_rows"] == bundle.report["complete_rows"]


def test_naive_datetime_requires_explicit_timezone(tmp_path: Path) -> None:
    paths = _write_four_files(tmp_path)
    ape = pd.read_pickle(paths.ape)
    ape["Datetime"] = ape["Datetime"].dt.tz_localize(None)
    ape.to_pickle(paths.ape)
    with pytest.raises(DataContractError, match="timezone-naive"):
        load_and_align(paths, _config())


def test_ambiguous_datetime_alias_is_rejected(tmp_path: Path) -> None:
    paths = _write_four_files(tmp_path)
    config = _config()
    config.am.datetime_column = None
    am = pd.read_csv(paths.am)
    am["timestamp"] = am["Datetime"]
    am.to_csv(paths.am, index=False)
    with pytest.raises(AmbiguousColumnError):
        load_and_align(paths, config)


def test_untrusted_pickle_is_rejected_before_read(tmp_path: Path) -> None:
    paths = _write_four_files(tmp_path)
    config = _config()
    config.ape.trusted_pickle = False
    with pytest.raises(DataContractError, match="pickle loading is disabled"):
        load_and_align(paths, config)


def test_cross_site_fallback_is_forbidden(tmp_path: Path) -> None:
    paths = _write_four_files(tmp_path)
    am = pd.read_csv(paths.am)
    am["Station"] = "OtherSite"
    am.to_csv(paths.am, index=False)
    with pytest.raises(DataContractError, match="site 'Tsukuba' is absent"):
        load_and_align(paths, _config())


def test_unnamed_datetime_index_pickle_is_supported(tmp_path: Path) -> None:
    paths = _write_four_files(tmp_path)
    ape = pd.read_pickle(paths.ape).set_index("Datetime")
    ape.index.name = None
    ape.to_pickle(paths.ape)
    config = _config()
    config.ape.datetime_column = None
    bundle = load_and_align(paths, config)
    assert len(bundle.frame) == 2
