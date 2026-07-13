from __future__ import annotations

from pathlib import Path

import joblib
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


def _write_am_collection_file(path: Path, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "legacy header kept in place\n"
    content += "SiteNum,SiteName,Date,Time,Remark,AM\n"
    content += "\n".join(rows) + "\n"
    path.write_text(content, encoding="cp932")


def test_nested_am_csv_collection_and_24_hour_rollover(tmp_path: Path) -> None:
    paths = _write_four_files(tmp_path)
    am_root = tmp_path / "am_collection"
    _write_am_collection_file(
        am_root / "202401" / "10MET2401a_301.csv",
        [
            "301,tsukuba,2024/1/1,09:00,0,1.2",
            "301,tsukuba,2024/1/1,24:00,0,",
        ],
    )
    _write_am_collection_file(
        am_root / "202401" / "10MET2401b_301.csv",
        ["301,tsukuba,2024/1/1,10:00,0,1.3"],
    )
    paths = InputPaths(paths.ape, am_root, paths.aod, paths.omega)
    config = _config()
    config.am = SourceConfig(
        date_column="Date",
        time_column="Time",
        value_column="AM",
        station_column="SiteName",
        timezone="Asia/Tokyo",
        datetime_format="%Y/%m/%d %H:%M",
        unit="dimensionless",
        encoding="cp932",
        file_glob="**/*MET*.csv",
        csv_skiprows=1,
        allow_24_hour_time=True,
        site_aliases={"tsukuba": "Tsukuba"},
    )

    bundle = load_and_align(paths, config)

    assert bundle.frame["am"].tolist() == [1.2, 1.3]
    report = bundle.report["sources"]["am"]
    assert report["kind"] == "directory"
    assert report["matched_file_count"] == 2
    assert report["end_of_day_24h_rows_rolled"] == 1
    assert report["missing_value_rows"] == 1
    assert [member["relative_path"] for member in report["files"]] == [
        "202401/10MET2401a_301.csv",
        "202401/10MET2401b_301.csv",
    ]


def test_am_collection_rejects_schema_drift(tmp_path: Path) -> None:
    paths = _write_four_files(tmp_path)
    am_root = tmp_path / "am_collection"
    _write_am_collection_file(
        am_root / "10MET2401_301.csv",
        ["301,tsukuba,2024/1/1,09:00,0,1.2"],
    )
    bad = am_root / "10MET2402_301.csv"
    bad.write_text(
        "legacy\nSiteNum,SiteName,Date,Time,Remark,AM,unexpected\n"
        "301,tsukuba,2024/1/1,10:00,0,1.3,x\n",
        encoding="cp932",
    )
    paths = InputPaths(paths.ape, am_root, paths.aod, paths.omega)
    config = _config()
    config.am = SourceConfig(
        date_column="Date",
        time_column="Time",
        value_column="AM",
        station_column="SiteName",
        timezone="Asia/Tokyo",
        datetime_format="%Y/%m/%d %H:%M",
        unit="dimensionless",
        encoding="cp932",
        file_glob="**/*MET*.csv",
        csv_skiprows=1,
    )

    with pytest.raises(DataContractError, match="schema mismatch"):
        load_and_align(paths, config)


def test_joblib_mapping_requires_explicit_key_and_loads_safely(
    tmp_path: Path,
) -> None:
    paths = _write_four_files(tmp_path)
    ape = pd.read_pickle(paths.ape)
    joblib.dump(
        {"target_dataframe": ape, "processor_config": {"source": "test"}},
        paths.ape,
        compress=3,
    )
    config = _config()
    config.ape.pickle_loader = "joblib"
    with pytest.raises(DataContractError, match="pickle_object_key"):
        load_and_align(paths, config)

    config.ape.pickle_object_key = "target_dataframe"
    bundle = load_and_align(paths, config)
    assert len(bundle.frame) == 2
    report = bundle.report["sources"]["ape"]
    assert report["pickle_loader"] == "joblib"
    assert report["pickle_object_key"] == "target_dataframe"


def test_inconsistent_atmosphere_rows_can_be_explicitly_dropped(
    tmp_path: Path,
) -> None:
    paths = _write_four_files(tmp_path)
    omega = pd.read_csv(paths.omega).iloc[[0]].copy()
    omega.to_csv(paths.omega, index=False)

    with pytest.raises(DataContractError, match="same atmospheric state"):
        load_and_align(paths, _config())

    config = _config()
    config.atmosphere_inconsistency_policy = "drop"
    config.max_total_incomplete_fraction = 0.75
    bundle = load_and_align(paths, config)
    assert len(bundle.frame) == 1
    assert bundle.report["dropped_inconsistent_atmosphere_rows"] == 1
