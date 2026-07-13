"""Strict loading, validation, and causal alignment of the four input sources."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import joblib

from .config import DataConfig, SourceConfig
from .exceptions import AmbiguousColumnError, DataContractError


CANONICAL_COLUMNS = ["datetime", "site", "ape", "am", "omega", "aod"]

ALIASES: dict[str, list[str]] = {
    "datetime": [
        "datetime",
        "timestamp",
        "date_time",
        "observation_datetime",
        "日時",
        "観測日時",
        "年月日時",
    ],
    "site": [
        "site_id",
        "station_id",
        "site",
        "station",
        "地点名",
        "観測地点",
    ],
    "ape": [
        "ape",
        "ape_ev",
        "ape[eV]",
        "average_photon_energy",
        "平均光子エネルギー",
    ],
    "am": ["am", "air_mass", "airmass", "大気質量"],
    "aod": ["aod", "aerosol_optical_depth", "エアロゾル光学厚"],
    "omega": [
        "omega",
        "ω",
        "precipitable_water",
        "total_precipitable_water",
        "pwv",
        "可降水量",
    ],
}

PLAUSIBLE_RANGES = {
    "ape": (1.0, 3.5),
    "am": (0.8, 40.0),
    "aod": (0.0, 5.0),
    "omega": (0.0, 100.0),
}


@dataclass(frozen=True)
class InputPaths:
    ape: Path
    am: Path
    aod: Path
    omega: Path

    @classmethod
    def from_strings(
        cls, ape: str | Path, am: str | Path, aod: str | Path, omega: str | Path
    ) -> "InputPaths":
        return cls(*(Path(x).expanduser() for x in (ape, am, aod, omega)))


@dataclass
class DataBundle:
    frame: pd.DataFrame
    report: dict[str, Any]


def _normalise_name(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value)).strip().casefold()
    text = text.replace("ω", "omega")
    return re.sub(r"[^0-9a-z\u3040-\u30ff\u3400-\u9fff]+", "", text)


def _resolve_column(
    columns: pd.Index,
    explicit: str | None,
    role: str,
    source_name: str,
    required: bool = True,
) -> str | None:
    names = [str(x) for x in columns]
    if explicit is not None:
        if explicit not in names:
            raise DataContractError(
                f"{source_name}: configured {role} column '{explicit}' was not found. "
                f"Available columns: {names}"
            )
        return explicit

    alias_set = {_normalise_name(x) for x in ALIASES[role]}
    matches = [name for name in names if _normalise_name(name) in alias_set]
    if len(matches) > 1:
        raise AmbiguousColumnError(
            f"{source_name}: multiple exact aliases match {role}: {matches}. "
            "Set the column explicitly in config/default_config.yaml."
        )
    if len(matches) == 1:
        return matches[0]
    if required:
        raise DataContractError(
            f"{source_name}: could not resolve the {role} column safely. "
            f"Available columns: {names}. Configure it explicitly."
        )
    return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _schema_sha256(columns: pd.Index) -> str:
    payload = json.dumps(
        [str(column) for column in columns],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_csv_file(
    path: Path, config: SourceConfig, source_name: str, display_path: str
) -> pd.DataFrame:
    if (
        isinstance(config.csv_skiprows, bool)
        or not isinstance(config.csv_skiprows, int)
        or config.csv_skiprows < 0
    ):
        raise DataContractError(
            f"{source_name}: csv_skiprows must be a non-negative integer."
        )
    try:
        return pd.read_csv(
            path,
            encoding=config.encoding,
            sep=config.delimiter,
            skiprows=config.csv_skiprows,
            na_values=config.missing_values or None,
            keep_default_na=True,
        )
    except UnicodeDecodeError as exc:
        raise DataContractError(
            f"{source_name}: CSV encoding '{config.encoding}' failed for "
            f"'{display_path}'. Set the correct encoding explicitly (for example cp932)."
        ) from exc
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise DataContractError(
            f"{source_name}: failed to read CSV '{display_path}': {exc}"
        ) from exc


def _validate_directory_glob(config: SourceConfig, source_name: str) -> str:
    pattern = config.file_glob
    if not isinstance(pattern, str) or not pattern.strip():
        raise DataContractError(
            f"{source_name}: file_glob must be a non-empty relative glob."
        )
    glob_path = Path(pattern)
    if glob_path.is_absolute() or glob_path.drive or ".." in glob_path.parts:
        raise DataContractError(
            f"{source_name}: file_glob '{pattern}' may not leave the input directory."
        )
    return pattern


def _relative_member_path(root: Path, member: Path) -> str:
    return unicodedata.normalize("NFC", member.relative_to(root).as_posix())


def _discover_csv_files(
    root: Path, config: SourceConfig, source_name: str
) -> list[tuple[str, Path]]:
    pattern = _validate_directory_glob(config, source_name)
    if root.is_symlink():
        raise DataContractError(
            f"{source_name}: the input collection directory may not be a symbolic link: "
            f"'{root}'."
        )
    root_resolved = root.resolve()
    try:
        candidates = [
            candidate for candidate in root.glob(pattern) if candidate.is_file()
        ]
    except (OSError, ValueError) as exc:
        raise DataContractError(
            f"{source_name}: invalid or unreadable file_glob '{pattern}' under '{root}'."
        ) from exc
    if not candidates:
        raise DataContractError(
            f"{source_name}: directory '{root}' contains no files matching "
            f"file_glob '{pattern}'."
        )

    discovered: list[tuple[str, Path]] = []
    for candidate in candidates:
        relative = _relative_member_path(root, candidate)
        current = candidate
        while current != root:
            if current.is_symlink():
                raise DataContractError(
                    f"{source_name}: symbolic links are not accepted in input collections: "
                    f"'{relative}'."
                )
            current = current.parent
        try:
            candidate.resolve().relative_to(root_resolved)
        except ValueError as exc:
            raise DataContractError(
                f"{source_name}: collection member resolves outside the input directory: "
                f"'{relative}'."
            ) from exc
        if candidate.suffix.casefold() != ".csv":
            raise DataContractError(
                f"{source_name}: directory collections may contain only CSV matches; "
                f"file_glob '{pattern}' selected '{relative}'."
            )
        discovered.append((relative, candidate))

    discovered.sort(key=lambda item: (item[0].casefold(), item[0]))
    normalised_names = [relative.casefold() for relative, _ in discovered]
    if len(normalised_names) != len(set(normalised_names)):
        raise DataContractError(
            f"{source_name}: file_glob '{pattern}' produced ambiguous member paths "
            "after Unicode/case normalisation."
        )
    return discovered


def _read_csv_collection(
    path: Path, config: SourceConfig, source_name: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    discovered = _discover_csv_files(path, config, source_name)
    frames: list[pd.DataFrame] = []
    member_reports: list[dict[str, Any]] = []
    expected_columns: list[str] | None = None
    expected_path: str | None = None

    for relative, member in discovered:
        try:
            stat_before = member.stat()
        except OSError as exc:
            raise DataContractError(
                f"{source_name}: cannot inspect collection member '{relative}': {exc}"
            ) from exc
        frame = _read_csv_file(member, config, source_name, relative)
        if frame.empty:
            raise DataContractError(
                f"{source_name}: collection member is empty after csv_skiprows="
                f"{config.csv_skiprows}: '{relative}'."
            )
        columns = [str(column) for column in frame.columns]
        if expected_columns is None:
            expected_columns = columns
            expected_path = relative
        elif columns != expected_columns:
            missing = [column for column in expected_columns if column not in columns]
            extra = [column for column in columns if column not in expected_columns]
            order_only = not missing and not extra
            raise DataContractError(
                f"{source_name}: CSV schema mismatch in '{relative}' compared with "
                f"'{expected_path}'. Missing={missing}, extra={extra}, "
                f"column_order_mismatch={order_only}."
            )
        try:
            member_hash = _sha256(member)
            stat_after = member.stat()
        except OSError as exc:
            raise DataContractError(
                f"{source_name}: cannot hash collection member '{relative}': {exc}"
            ) from exc
        if (
            stat_before.st_size != stat_after.st_size
            or stat_before.st_mtime_ns != stat_after.st_mtime_ns
        ):
            raise DataContractError(
                f"{source_name}: collection member changed while it was being read: "
                f"'{relative}'."
            )
        frames.append(frame)
        member_reports.append(
            {
                "relative_path": relative,
                "size_bytes": int(stat_after.st_size),
                "sha256": member_hash,
                "raw_rows": int(len(frame)),
                "schema_sha256": _schema_sha256(frame.columns),
            }
        )

    collection_digest = hashlib.sha256()
    for member in member_reports:
        collection_digest.update(member["relative_path"].encode("utf-8"))
        collection_digest.update(b"\0")
        collection_digest.update(member["sha256"].encode("ascii"))
        collection_digest.update(b"\0")
    return pd.concat(frames, ignore_index=True, sort=False), {
        "path": str(path.resolve()),
        "kind": "directory",
        "file_glob": config.file_glob,
        "csv_skiprows": config.csv_skiprows,
        "matched_file_count": len(member_reports),
        "sha256": collection_digest.hexdigest(),
        "files": member_reports,
    }


def _read_raw(
    path: Path, config: SourceConfig, source_name: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not path.exists():
        raise DataContractError(f"{source_name}: input path not found: {path}")
    if path.is_dir():
        return _read_csv_collection(path, config, source_name)

    suffix = path.suffix.casefold()
    if suffix in {".pkl", ".pickle"}:
        if not config.trusted_pickle:
            raise DataContractError(
                f"{source_name}: pickle loading is disabled. Pickles can execute code; "
                "set trusted_pickle: true only for a trusted local file."
            )
        warnings.warn(
            f"Loading trusted pickle '{path}'. Never load an untrusted pickle.",
            RuntimeWarning,
            stacklevel=2,
        )
        if config.pickle_loader == "pandas":
            obj = pd.read_pickle(path)
        elif config.pickle_loader == "joblib":
            obj = joblib.load(path, mmap_mode=None)
        else:
            raise DataContractError(
                f"{source_name}: unsupported pickle_loader '{config.pickle_loader}'. "
                "Use pandas or joblib."
            )
        if config.pickle_object_key is not None:
            if not isinstance(obj, Mapping):
                raise DataContractError(
                    f"{source_name}: pickle_object_key is configured, but the loaded "
                    f"object is {type(obj).__name__}, not a mapping."
                )
            if config.pickle_object_key not in obj:
                available = sorted(str(key) for key in obj)[:20]
                raise DataContractError(
                    f"{source_name}: pickle key '{config.pickle_object_key}' was not "
                    f"found. Available top-level keys: {available}."
                )
            obj = obj[config.pickle_object_key]
        elif isinstance(obj, Mapping):
            available = sorted(str(key) for key in obj)[:20]
            raise DataContractError(
                f"{source_name}: pickle contains a mapping. Set pickle_object_key "
                f"explicitly; available top-level keys: {available}."
            )
        if isinstance(obj, pd.Series):
            value_name = obj.name or source_name
            frame = obj.rename(value_name).to_frame()
            if isinstance(frame.index, pd.DatetimeIndex) and frame.index.name is None:
                frame.index.name = "datetime"
            frame = frame.reset_index()
        elif isinstance(obj, pd.DataFrame):
            frame = obj.copy()
            if not isinstance(frame.index, pd.RangeIndex):
                if isinstance(frame.index, pd.DatetimeIndex) and frame.index.name is None:
                    frame.index.name = "datetime"
                index_names = [x for x in frame.index.names if x is not None]
                if isinstance(frame.index, pd.DatetimeIndex) or (
                    index_names and not any(x in frame.columns for x in index_names)
                ):
                    frame = frame.reset_index()
        else:
            raise DataContractError(
                f"{source_name}: pickle must contain a pandas DataFrame or Series, "
                f"not {type(obj).__name__}."
            )
        return frame, {
            "path": str(path.resolve()),
            "kind": "file",
            "sha256": _sha256(path),
            "pickle_loader": config.pickle_loader,
            "pickle_object_key": config.pickle_object_key,
        }
    if suffix == ".csv":
        frame = _read_csv_file(path, config, source_name, str(path))
        return frame, {
            "path": str(path.resolve()),
            "kind": "file",
            "sha256": _sha256(path),
        }
    raise DataContractError(
        f"{source_name}: unsupported extension '{path.suffix}'. Use CSV, PKL, or PICKLE."
    )


def _has_explicit_offset(values: pd.Series) -> bool:
    non_null = values.dropna().astype(str).str.strip()
    if non_null.empty:
        return False
    offset_pattern = r"(?:Z|[+-]\d{2}:?\d{2})$"
    return bool(non_null.str.contains(offset_pattern, case=False, regex=True).all())


def _offset_state(values: pd.Series) -> str:
    non_null = values.dropna().astype(str).str.strip()
    if non_null.empty:
        return "empty"
    flags = non_null.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", case=False, regex=True)
    if flags.all():
        return "aware"
    if (~flags).all():
        return "naive"
    return "mixed"


def _parse_datetime(
    values: pd.Series,
    config: SourceConfig,
    source_name: str,
    target_timezone: str,
    rollover_mask: pd.Series | None = None,
) -> pd.Series:
    if pd.api.types.is_numeric_dtype(values):
        raise DataContractError(
            f"{source_name}: numeric epoch timestamps are ambiguous and are not inferred. "
            "Convert them to ISO 8601 strings with an explicit timezone first."
        )
    date_format = config.datetime_format or "ISO8601"
    try:
        offset_state = _offset_state(values)
        if offset_state == "mixed":
            raise DataContractError(
                f"{source_name}: timezone-aware and timezone-naive timestamps are mixed."
            )
        if offset_state == "aware":
            parsed = pd.to_datetime(
                values, format=date_format, errors="coerce", utc=True
            )
            if rollover_mask is not None and rollover_mask.any():
                parsed.loc[rollover_mask] = (
                    parsed.loc[rollover_mask] + pd.Timedelta(days=1)
                )
        else:
            parsed = pd.to_datetime(values, format=date_format, errors="coerce")
            if rollover_mask is not None and rollover_mask.any():
                parsed.loc[rollover_mask] = (
                    parsed.loc[rollover_mask] + pd.Timedelta(days=1)
                )
            if config.timezone is None:
                raise DataContractError(
                    f"{source_name}: timestamps are timezone-naive. Set data.{source_name}.timezone "
                    "explicitly (for example Asia/Tokyo or UTC)."
                )
            parsed = parsed.dt.tz_localize(
                config.timezone, ambiguous="raise", nonexistent="raise"
            )
    except DataContractError:
        raise
    except (AttributeError, TypeError, ValueError) as exc:
        raise DataContractError(
            f"{source_name}: failed to parse/localize timestamps using format "
            f"'{date_format}' and timezone '{config.timezone}'."
        ) from exc
    invalid = parsed.isna() & values.notna()
    if invalid.any():
        examples = values.loc[invalid].astype(str).head(5).tolist()
        raise DataContractError(
            f"{source_name}: {int(invalid.sum())} timestamp(s) are invalid; "
            f"examples: {examples}. Set datetime_format explicitly if needed."
        )
    # pandas 3 can preserve different input precisions (for example PKL=ns,
    # CSV=us); merge_asof requires the join dtypes to match exactly.
    return parsed.dt.tz_convert(target_timezone).dt.as_unit("ns")


def _validate_unit(source_name: str, config: SourceConfig) -> None:
    unit = _normalise_name(config.unit or "")
    allowed = {
        "ape": {"ev", "electronvolt", "electronvolts"},
        "am": {"dimensionless", "unitless", "1"},
        "aod": {"dimensionless", "unitless", "1"},
        "omega": {"kgm2", "kgm²", "mm"},
    }[source_name]
    if unit not in {_normalise_name(x) for x in allowed}:
        raise DataContractError(
            f"{source_name}: unit '{config.unit}' is unsupported. Allowed: {sorted(allowed)}"
        )


def _validate_values(
    values: pd.Series,
    source_name: str,
    max_outside_plausible_fraction: float,
) -> dict[str, Any]:
    numeric = pd.to_numeric(values, errors="coerce")
    unexpected = numeric.isna() & values.notna()
    if unexpected.any():
        examples = values.loc[unexpected].astype(str).head(5).tolist()
        raise DataContractError(
            f"{source_name}: {int(unexpected.sum())} non-numeric value(s); examples: {examples}. "
            "Declare sentinel missing codes in missing_values."
        )
    finite_mask = numeric.notna() & np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))
    if int(finite_mask.sum()) != int(numeric.notna().sum()):
        raise DataContractError(f"{source_name}: infinite values are not allowed.")

    hard_invalid = {
        "ape": numeric <= 0,
        "am": numeric <= 0,
        "aod": numeric < 0,
        "omega": numeric < 0,
    }[source_name] & numeric.notna()
    if hard_invalid.any():
        examples = numeric.loc[hard_invalid].head(5).tolist()
        raise DataContractError(
            f"{source_name}: {int(hard_invalid.sum())} physically invalid value(s); "
            f"examples: {examples}. Values are never silently clipped."
        )
    low, high = PLAUSIBLE_RANGES[source_name]
    outside = numeric.notna() & ((numeric < low) | (numeric > high))
    outside_fraction = float(outside.mean())
    if outside_fraction > max_outside_plausible_fraction:
        examples = numeric.loc[outside].head(5).tolist()
        raise DataContractError(
            f"{source_name}: {outside_fraction:.1%} of values lie outside the declared "
            f"plausible range [{low}, {high}], exceeding "
            f"max_outside_plausible_fraction={max_outside_plausible_fraction:.1%}; "
            f"examples: {examples}. Check units and undeclared fill values."
        )
    return {
        "missing_values": int(numeric.isna().sum()),
        "outside_plausible_range": int(outside.sum()),
        "outside_plausible_fraction": outside_fraction,
        "plausible_range": [low, high],
        "minimum": float(numeric.min()) if numeric.notna().any() else None,
        "maximum": float(numeric.max()) if numeric.notna().any() else None,
        "values": numeric,
    }


def _apply_quality_filter(
    frame: pd.DataFrame, config: SourceConfig, source_name: str
) -> tuple[pd.DataFrame, int]:
    if config.quality_column is None:
        return frame, 0
    if config.quality_column not in frame.columns:
        raise DataContractError(
            f"{source_name}: quality column '{config.quality_column}' was not found."
        )
    if not config.allowed_quality_values:
        raise DataContractError(
            f"{source_name}: allowed_quality_values must be set when quality_column is used."
        )
    keep = frame[config.quality_column].isin(config.allowed_quality_values)
    return frame.loc[keep].copy(), int((~keep).sum())


def _normalise_source(
    path: Path,
    config: SourceConfig,
    source_name: str,
    data_config: DataConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    _validate_unit(source_name, config)
    raw, input_report = _read_raw(path, config, source_name)
    if raw.empty:
        raise DataContractError(f"{source_name}: input is empty: {path}")
    raw, quality_rejected = _apply_quality_filter(raw, config, source_name)
    if (config.date_column is None) != (config.time_column is None):
        raise DataContractError(
            f"{source_name}: date_column and time_column must be configured together."
        )
    if config.datetime_column is not None and config.date_column is not None:
        raise DataContractError(
            f"{source_name}: datetime_column cannot be combined with "
            "date_column/time_column."
        )
    rollover_mask: pd.Series | None = None
    rollover_count = 0
    if config.date_column is not None and config.time_column is not None:
        date_column = _resolve_column(
            raw.columns, config.date_column, "datetime", source_name
        )
        time_column = _resolve_column(
            raw.columns, config.time_column, "datetime", source_name
        )
        date_values = raw[date_column].astype("string").str.strip()
        time_values = raw[time_column].astype("string").str.strip()
        valid_24 = time_values.str.fullmatch(
            r"24:00(?::00(?:\.0+)?)?", na=False
        )
        invalid_24 = time_values.str.match(r"24:", na=False) & ~valid_24
        if invalid_24.any():
            examples = time_values.loc[invalid_24].head(5).tolist()
            raise DataContractError(
                f"{source_name}: only 24:00 (optionally with zero seconds) is a valid "
                f"end-of-day time; examples: {examples}."
            )
        if valid_24.any() and not config.allow_24_hour_time:
            raise DataContractError(
                f"{source_name}: found {int(valid_24.sum())} end-of-day 24:00 value(s). "
                "Set allow_24_hour_time: true to interpret them as 00:00 on the next day."
            )
        rollover_mask = valid_24
        rollover_count = int(valid_24.sum())
        normalised_time = time_values.str.replace(r"^24(?=:)", "00", regex=True)
        datetime_input = date_values + " " + normalised_time
        datetime_columns: str | list[str] = [date_column, time_column]
    else:
        datetime_column = _resolve_column(
            raw.columns, config.datetime_column, "datetime", source_name
        )
        datetime_input = raw[datetime_column]
        datetime_columns = datetime_column
    value_column = _resolve_column(
        raw.columns, config.value_column, source_name, source_name
    )
    station_column = _resolve_column(
        raw.columns,
        config.station_column,
        "site",
        source_name,
        required=False,
    )
    if station_column is None and not config.constant_site_id:
        raise DataContractError(
            f"{source_name}: no station column was found. Set station_column or "
            "constant_site_id explicitly; a site name is never inferred from the filename."
        )

    datetime_values = _parse_datetime(
        datetime_input,
        config,
        source_name,
        data_config.target_timezone,
        rollover_mask=rollover_mask,
    )
    validation = _validate_values(
        raw[value_column], source_name, data_config.max_outside_plausible_fraction
    )
    value_values = validation.pop("values")
    if station_column is None:
        site_values = pd.Series(
            str(config.constant_site_id), index=raw.index, dtype="string"
        )
    else:
        site_values = raw[station_column].astype("string").str.strip()
        if site_values.isna().any() or (site_values == "").any():
            raise DataContractError(f"{source_name}: station IDs must be non-empty.")
    if config.site_aliases:
        site_values = site_values.replace(config.site_aliases)

    normalised = pd.DataFrame(
        {
            "datetime": datetime_values,
            "site": site_values,
            source_name: value_values,
        }
    )
    missing_value_rows = int(normalised[source_name].isna().sum())
    normalised = normalised.dropna(subset=["datetime", source_name]).copy()
    if normalised.empty:
        raise DataContractError(f"{source_name}: no valid rows remain after validation.")

    duplicate_mask = normalised.duplicated(["site", "datetime"], keep=False)
    duplicate_rows = int(duplicate_mask.sum())
    if duplicate_rows:
        if data_config.duplicate_policy == "error":
            examples = (
                normalised.loc[duplicate_mask, ["site", "datetime"]]
                .head(5)
                .astype(str)
                .to_dict("records")
            )
            raise DataContractError(
                f"{source_name}: {duplicate_rows} rows have duplicate (site, datetime) keys; "
                f"examples: {examples}. Resolve the sensor/series identity or explicitly use "
                "duplicate_policy: mean."
            )
        normalised = (
            normalised.groupby(["site", "datetime"], as_index=False, sort=True)[source_name]
            .mean()
            .reset_index(drop=True)
        )
    normalised = normalised.sort_values(["site", "datetime"], kind="mergesort")

    report = {
        **input_report,
        "raw_rows": int(len(raw) + quality_rejected),
        "quality_rejected_rows": quality_rejected,
        "missing_value_rows": missing_value_rows,
        "duplicate_rows": duplicate_rows,
        "valid_rows": int(len(normalised)),
        "columns": {
            "datetime": datetime_columns,
            "site": station_column or f"constant:{config.constant_site_id}",
            "value": value_column,
        },
        "timezone": config.timezone or "embedded offset",
        "target_timezone": data_config.target_timezone,
        "unit": config.unit,
        "end_of_day_24h_rows_rolled": rollover_count,
        **validation,
    }
    quality_like = {
        "remark",
        "quality",
        "qualityflag",
        "qc",
        "qcflag",
        "品質フラグ",
    }
    if source_name == "ape" and config.quality_column is None and any(
        _normalise_name(column) in quality_like for column in raw.columns
    ):
        report["warnings"] = [
            "A quality-like column exists but no quality_column filter is configured."
        ]
    return normalised, report


def _merge_one(
    base: pd.DataFrame,
    source: pd.DataFrame,
    value_name: str,
    data_config: DataConfig,
) -> pd.DataFrame:
    output_parts: list[pd.DataFrame] = []
    source_sites = set(source["site"].astype(str).unique())
    for site, left in base.groupby("site", sort=False):
        if str(site) in source_sites:
            right = source.loc[source["site"].astype(str) == str(site)].copy()
        else:
            raise DataContractError(
                f"{value_name}: site '{site}' is absent from the source. Available sites: "
                f"{sorted(source_sites)}. Configure data.{value_name}.site_aliases if IDs differ."
            )
        left = left.sort_values("datetime", kind="mergesort").copy()
        source_time = f"{value_name}_source_time"
        right = right.sort_values("datetime", kind="mergesort").rename(
            columns={"datetime": source_time}
        )
        tolerance = {
            "am": data_config.am_merge_tolerance,
            "aod": data_config.aod_merge_tolerance,
            "omega": data_config.omega_merge_tolerance,
        }[value_name]
        merged = pd.merge_asof(
            left,
            right[[source_time, value_name]],
            left_on="datetime",
            right_on=source_time,
            direction=data_config.merge_direction,
            tolerance=pd.Timedelta(tolerance),
            allow_exact_matches=True,
        )
        output_parts.append(merged)
    result = pd.concat(output_parts, ignore_index=True)
    result[f"{value_name}_time_delta_seconds"] = (
        result["datetime"] - result[f"{value_name}_source_time"]
    ).dt.total_seconds()
    return result


def load_and_align(paths: InputPaths, config: DataConfig) -> DataBundle:
    """Load the four sources, validate their contracts, and align to APE causally."""

    source_configs = {
        "ape": config.ape,
        "am": config.am,
        "aod": config.aod,
        "omega": config.omega,
    }
    frames: dict[str, pd.DataFrame] = {}
    source_reports: dict[str, Any] = {}
    for name in ("ape", "am", "aod", "omega"):
        frame, report = _normalise_source(
            getattr(paths, name), source_configs[name], name, config
        )
        frames[name] = frame
        source_reports[name] = report

    base = frames["ape"].copy()
    anchor_rows = len(base)
    merge_reports: dict[str, Any] = {}
    for name in ("am", "aod", "omega"):
        base = _merge_one(base, frames[name], name, config)
        if len(base) != anchor_rows:
            raise AssertionError("APE anchor row count changed during merge_asof.")
        matched = base[name].notna()
        unmatched_fraction = float((~matched).mean())
        deltas = base.loc[matched, f"{name}_time_delta_seconds"].abs()
        future_refs = int(
            (base.loc[matched, f"{name}_time_delta_seconds"] < 0).sum()
        )
        merge_reports[name] = {
            "matched_rows": int(matched.sum()),
            "unmatched_rows": int((~matched).sum()),
            "unmatched_fraction": unmatched_fraction,
            "absolute_time_delta_seconds_median": (
                float(deltas.median()) if not deltas.empty else None
            ),
            "absolute_time_delta_seconds_p95": (
                float(deltas.quantile(0.95)) if not deltas.empty else None
            ),
            "absolute_time_delta_seconds_max": (
                float(deltas.max()) if not deltas.empty else None
            ),
            "future_reference_rows": future_refs,
            "tolerance": {
                "am": config.am_merge_tolerance,
                "aod": config.aod_merge_tolerance,
                "omega": config.omega_merge_tolerance,
            }[name],
        }
        if config.merge_direction == "backward" and future_refs:
            raise AssertionError(f"Backward merge for {name} referenced future rows.")
        if unmatched_fraction > config.max_unmatched_fraction:
            raise DataContractError(
                f"{name}: {unmatched_fraction:.1%} of APE rows are unmatched, exceeding "
                f"max_unmatched_fraction={config.max_unmatched_fraction:.1%}. Check "
                "timezone, site IDs, direction, and tolerance."
            )
        for site, site_frame in base.groupby("site", sort=True):
            site_unmatched = float(site_frame[name].isna().mean())
            if site_unmatched > config.max_unmatched_fraction:
                raise DataContractError(
                    f"{name}: site '{site}' has {site_unmatched:.1%} unmatched rows, "
                    f"exceeding {config.max_unmatched_fraction:.1%}."
                )

    both_atmosphere = base["aod_source_time"].notna() & base[
        "omega_source_time"
    ].notna()
    atmospheric_delta = (
        base.loc[both_atmosphere, "aod_source_time"]
        - base.loc[both_atmosphere, "omega_source_time"]
    ).abs()
    allowed_delta = pd.Timedelta(config.max_atmosphere_time_difference)
    inconsistent = atmospheric_delta > allowed_delta
    inconsistent_rows = int(inconsistent.sum())
    if inconsistent_rows and config.atmosphere_inconsistency_policy == "error":
        raise DataContractError(
            f"AOD and omega source times differ by more than {allowed_delta} for "
            f"{inconsistent_rows} aligned row(s). They would not represent the same "
            "atmospheric state."
        )
    if inconsistent_rows:
        base = base.drop(index=atmospheric_delta.index[inconsistent]).copy()

    complete = base.dropna(subset=["ape", "am", "aod", "omega"]).copy()
    complete = complete.sort_values(["datetime", "site"], kind="mergesort")
    complete = complete.reset_index(drop=True)
    if complete.empty:
        raise DataContractError("No complete aligned rows remain after merge validation.")
    total_incomplete_fraction = 1.0 - len(complete) / anchor_rows
    if total_incomplete_fraction > config.max_total_incomplete_fraction:
        raise DataContractError(
            f"Combined AM/AOD/omega alignment removes {total_incomplete_fraction:.1%} of "
            f"APE rows, exceeding max_total_incomplete_fraction="
            f"{config.max_total_incomplete_fraction:.1%}."
        )

    report = {
        "canonical_columns": CANONICAL_COLUMNS,
        "anchor_rows": int(anchor_rows),
        "complete_rows": int(len(complete)),
        "dropped_unmatched_rows": int(anchor_rows - len(complete)),
        "dropped_inconsistent_atmosphere_rows": inconsistent_rows,
        "total_incomplete_fraction": total_incomplete_fraction,
        "site_count": int(complete["site"].nunique()),
        "sites": sorted(complete["site"].astype(str).unique().tolist()),
        "time_start": complete["datetime"].min().isoformat(),
        "time_end": complete["datetime"].max().isoformat(),
        "aod_wavelength_nm": config.aod_wavelength_nm,
        "sources": source_reports,
        "alignment": merge_reports,
        "atmosphere_source_time_difference_seconds_max": (
            float(atmospheric_delta.max().total_seconds())
            if not atmospheric_delta.empty
            else None
        ),
    }
    if config.aod_wavelength_nm is None:
        report["warnings"] = [
            "AOD wavelength is not declared; beta_AOD is not directly comparable across products."
        ]
    return DataBundle(frame=complete, report=report)


def load_predictor_inputs(
    am_path: str | Path,
    aod_path: str | Path,
    omega_path: str | Path,
    config: DataConfig,
) -> DataBundle:
    """Load inference inputs using AM timestamps as the prediction anchor."""

    frames: dict[str, pd.DataFrame] = {}
    reports: dict[str, Any] = {}
    for name, path in (
        ("am", Path(am_path)),
        ("aod", Path(aod_path)),
        ("omega", Path(omega_path)),
    ):
        frames[name], reports[name] = _normalise_source(
            path, getattr(config, name), name, config
        )
    base = frames["am"].copy()
    base["am_source_time"] = base["datetime"]
    base["am_time_delta_seconds"] = 0.0
    anchor_rows = len(base)
    alignment: dict[str, Any] = {}
    for name in ("aod", "omega"):
        base = _merge_one(base, frames[name], name, config)
        matched = base[name].notna()
        unmatched_fraction = float((~matched).mean())
        if unmatched_fraction > config.max_unmatched_fraction:
            raise DataContractError(
                f"Inference {name}: {unmatched_fraction:.1%} rows are unmatched."
            )
        for site, site_frame in base.groupby("site", sort=True):
            site_unmatched = float(site_frame[name].isna().mean())
            if site_unmatched > config.max_unmatched_fraction:
                raise DataContractError(
                    f"Inference {name}: site '{site}' has {site_unmatched:.1%} unmatched rows."
                )
        deltas = base.loc[matched, f"{name}_time_delta_seconds"]
        alignment[name] = {
            "matched_rows": int(matched.sum()),
            "unmatched_rows": int((~matched).sum()),
            "unmatched_fraction": unmatched_fraction,
            "future_reference_rows": int((deltas < 0).sum()),
        }
    atmosphere_mask = base["aod_source_time"].notna() & base[
        "omega_source_time"
    ].notna()
    atmospheric_delta = (
        base.loc[atmosphere_mask, "aod_source_time"]
        - base.loc[atmosphere_mask, "omega_source_time"]
    ).abs()
    inconsistent = atmospheric_delta > pd.Timedelta(
        config.max_atmosphere_time_difference
    )
    inconsistent_rows = int(inconsistent.sum())
    if inconsistent_rows and config.atmosphere_inconsistency_policy == "error":
        raise DataContractError(
            f"Inference AOD/omega source times are inconsistent for "
            f"{inconsistent_rows} row(s)."
        )
    if inconsistent_rows:
        base = base.drop(index=atmospheric_delta.index[inconsistent]).copy()
    complete = base.dropna(subset=["am", "aod", "omega"]).copy()
    incomplete_fraction = 1.0 - len(complete) / anchor_rows
    if incomplete_fraction > config.max_total_incomplete_fraction:
        raise DataContractError(
            f"Inference alignment removes {incomplete_fraction:.1%} of AM anchor rows."
        )
    complete = complete.sort_values(["datetime", "site"], kind="mergesort").reset_index(
        drop=True
    )
    return DataBundle(
        frame=complete,
        report={
            "mode": "inference_without_ape_true",
            "anchor": "am",
            "anchor_rows": anchor_rows,
            "complete_rows": len(complete),
            "dropped_inconsistent_atmosphere_rows": inconsistent_rows,
            "total_incomplete_fraction": incomplete_fraction,
            "sources": reports,
            "alignment": alignment,
            "time_start": complete["datetime"].min().isoformat(),
            "time_end": complete["datetime"].max().isoformat(),
            "sites": sorted(complete["site"].astype(str).unique().tolist()),
        },
    )
