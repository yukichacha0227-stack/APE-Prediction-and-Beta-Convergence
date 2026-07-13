"""Validated configuration for the APE/beta training pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
import yaml

from .exceptions import ConfigurationError


@dataclass
class SourceConfig:
    """Schema and physical metadata for one source file."""

    datetime_column: str | None = None
    date_column: str | None = None
    time_column: str | None = None
    value_column: str | None = None
    station_column: str | None = None
    quality_column: str | None = None
    allowed_quality_values: list[Any] = field(default_factory=list)
    site_aliases: dict[str, str] = field(default_factory=dict)
    constant_site_id: str | None = None
    timezone: str | None = None
    datetime_format: str | None = None
    unit: str | None = None
    encoding: str = "utf-8-sig"
    delimiter: str = ","
    file_glob: str = "**/*.csv"
    csv_skiprows: int = 0
    allow_24_hour_time: bool = False
    missing_values: list[Any] = field(default_factory=list)
    trusted_pickle: bool = False
    pickle_loader: str = "pandas"
    pickle_object_key: str | None = None


@dataclass
class DataConfig:
    ape: SourceConfig = field(
        default_factory=lambda: SourceConfig(unit="eV", trusted_pickle=False)
    )
    am: SourceConfig = field(
        default_factory=lambda: SourceConfig(unit="dimensionless")
    )
    aod: SourceConfig = field(
        default_factory=lambda: SourceConfig(unit="dimensionless")
    )
    omega: SourceConfig = field(
        default_factory=lambda: SourceConfig(unit="kg/m2")
    )
    target_timezone: str = "UTC"
    local_feature_timezone: str = "Asia/Tokyo"
    merge_direction: str = "backward"
    allow_noncausal_alignment: bool = False
    am_merge_tolerance: str = "15min"
    aod_merge_tolerance: str = "70min"
    omega_merge_tolerance: str = "70min"
    max_unmatched_fraction: float = 0.20
    max_total_incomplete_fraction: float = 0.20
    max_outside_plausible_fraction: float = 0.01
    max_atmosphere_time_difference: str = "5min"
    atmosphere_inconsistency_policy: str = "error"
    duplicate_policy: str = "error"
    aod_wavelength_nm: float | None = None


@dataclass
class SplitConfig:
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    # The later chronological block of validation is reserved for fitting the
    # residual calibration.  Checkpoint selection still uses the complete
    # validation interval, so calibration metrics are labelled in-sample rather
    # than presented as a validation holdout.
    calibration_fraction_of_validation: float = 0.50
    min_rows_per_split: int = 30
    purge_steps: int = 6


@dataclass
class BetaConfig:
    enforce_physical_signs: bool = True
    global_l2: float = 1.0e-4
    local_shrinkage: float = 20.0
    intercept_shrinkage_ratio: float = 0.10
    min_samples_per_site: int = 50
    oof_splits: int = 5
    solver_tolerance: float = 1.0e-10


@dataclass
class MLPConfig:
    hidden_dims: list[int] = field(default_factory=lambda: [64, 32])
    dropout: float = 0.15
    residual_lags: list[int] = field(default_factory=lambda: [1, 2, 3, 6])
    residual_history_max_gap: str = "30min"
    lag_dropout: float = 0.15
    lag_dropout_mode: str = "independent"
    use_quadratic_physics_features: bool = False
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-4
    batch_size: int = 256
    max_epochs: int = 300
    patience: int = 100
    min_delta: float = 1.0e-7
    # Huber is the robust default for the observed APE target.  MSE remains
    # available for data sets where a rolling-origin comparison confirms that
    # direct squared-error optimisation generalises better.
    loss: str = "huber"
    huber_delta: float = 1.0
    lr_scheduler_factor: float = 0.5
    lr_scheduler_patience: int = 15
    min_learning_rate: float = 1.0e-6
    gradient_clip_norm: float = 5.0
    device: str = "auto"
    num_workers: int = 0
    correction_clip_sigma: float = 4.0


@dataclass
class OutputConfig:
    root_dir: str = "outputs"
    save_plots: bool = True
    plot_dpi: int = 160


@dataclass
class RunConfig:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    beta: BetaConfig = field(default_factory=BetaConfig)
    mlp: MLPConfig = field(default_factory=MLPConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _only_known(cls: type, values: Mapping[str, Any], section: str) -> dict[str, Any]:
    known = set(cls.__dataclass_fields__)
    unknown = sorted(set(values) - known)
    if unknown:
        raise ConfigurationError(
            f"Unknown key(s) in '{section}': {', '.join(unknown)}"
        )
    return dict(values)


def _source_config(
    value: Any, section: str, defaults: SourceConfig
) -> SourceConfig:
    if value is None:
        return SourceConfig(**asdict(defaults))
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"'{section}' must be a mapping.")
    merged = asdict(defaults)
    merged.update(_only_known(SourceConfig, value, section))
    return SourceConfig(**merged)


def _positive_duration(value: str, name: str) -> None:
    if not isinstance(value, str) or not any(character.isalpha() for character in value):
        raise ConfigurationError(f"{name} must be a duration such as '30min'.")
    try:
        duration = pd.Timedelta(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{name} must be a duration such as '30min'.") from exc
    if duration <= pd.Timedelta(0):
        raise ConfigurationError(f"{name} must be positive.")


def validate_config(config: RunConfig) -> None:
    if not 0.0 < config.split.train_fraction < 1.0:
        raise ConfigurationError("split.train_fraction must be between 0 and 1.")
    if not 0.0 < config.split.validation_fraction < 1.0:
        raise ConfigurationError(
            "split.validation_fraction must be between 0 and 1."
        )
    if config.split.train_fraction + config.split.validation_fraction >= 1.0:
        raise ConfigurationError(
            "train_fraction + validation_fraction must be less than 1."
        )
    if not 0.0 < config.split.calibration_fraction_of_validation < 1.0:
        raise ConfigurationError(
            "split.calibration_fraction_of_validation must be between 0 and 1."
        )
    if config.data.merge_direction not in {"backward", "nearest", "forward"}:
        raise ConfigurationError(
            "data.merge_direction must be backward, nearest, or forward."
        )
    if (
        config.data.merge_direction != "backward"
        and not config.data.allow_noncausal_alignment
    ):
        raise ConfigurationError(
            "nearest/forward alignment can reference future data. Set "
            "data.allow_noncausal_alignment: true only for an explicitly retrospective analysis."
        )
    if config.data.duplicate_policy not in {"error", "mean"}:
        raise ConfigurationError("data.duplicate_policy must be error or mean.")
    if config.data.atmosphere_inconsistency_policy not in {"error", "drop"}:
        raise ConfigurationError(
            "data.atmosphere_inconsistency_policy must be error or drop."
        )
    if not 0.0 <= config.data.max_unmatched_fraction < 1.0:
        raise ConfigurationError(
            "data.max_unmatched_fraction must be in [0, 1)."
        )
    if not 0.0 <= config.data.max_total_incomplete_fraction < 1.0:
        raise ConfigurationError(
            "data.max_total_incomplete_fraction must be in [0, 1)."
        )
    if not 0.0 <= config.data.max_outside_plausible_fraction < 1.0:
        raise ConfigurationError(
            "data.max_outside_plausible_fraction must be in [0, 1)."
        )
    for name, value in (
        ("data.am_merge_tolerance", config.data.am_merge_tolerance),
        ("data.aod_merge_tolerance", config.data.aod_merge_tolerance),
        ("data.omega_merge_tolerance", config.data.omega_merge_tolerance),
        (
            "data.max_atmosphere_time_difference",
            config.data.max_atmosphere_time_difference,
        ),
        ("mlp.residual_history_max_gap", config.mlp.residual_history_max_gap),
    ):
        _positive_duration(value, name)
    for name, value in (
        ("data.target_timezone", config.data.target_timezone),
        ("data.local_feature_timezone", config.data.local_feature_timezone),
    ):
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ConfigurationError(f"{name} is not a valid IANA timezone: {value}") from exc
    for source_name in ("ape", "am", "aod", "omega"):
        source = getattr(config.data, source_name)
        source_timezone = source.timezone
        if source_timezone:
            try:
                ZoneInfo(source_timezone)
            except ZoneInfoNotFoundError as exc:
                raise ConfigurationError(
                    f"data.{source_name}.timezone is invalid: {source_timezone}"
                ) from exc
        if (source.date_column is None) != (source.time_column is None):
            raise ConfigurationError(
                f"data.{source_name}.date_column and time_column must be set together."
            )
        if source.datetime_column is not None and source.date_column is not None:
            raise ConfigurationError(
                f"data.{source_name}.datetime_column cannot be combined with "
                "date_column/time_column."
            )
        if source.allow_24_hour_time and source.date_column is None:
            raise ConfigurationError(
                f"data.{source_name}.allow_24_hour_time requires date_column/time_column."
            )
        if (
            isinstance(source.csv_skiprows, bool)
            or not isinstance(source.csv_skiprows, int)
            or source.csv_skiprows < 0
        ):
            raise ConfigurationError(
                f"data.{source_name}.csv_skiprows must be a non-negative integer."
            )
        if not isinstance(source.file_glob, str) or not source.file_glob.strip():
            raise ConfigurationError(
                f"data.{source_name}.file_glob must be a non-empty relative glob."
            )
        glob_path = Path(source.file_glob)
        if glob_path.is_absolute() or glob_path.drive or ".." in glob_path.parts:
            raise ConfigurationError(
                f"data.{source_name}.file_glob must stay within the input directory."
            )
        if source.pickle_loader not in {"pandas", "joblib"}:
            raise ConfigurationError(
                f"data.{source_name}.pickle_loader must be pandas or joblib."
            )
        if source.pickle_object_key is not None and (
            not isinstance(source.pickle_object_key, str)
            or not source.pickle_object_key.strip()
        ):
            raise ConfigurationError(
                f"data.{source_name}.pickle_object_key must be a non-empty string."
            )
    if config.beta.min_samples_per_site < 4:
        raise ConfigurationError("beta.min_samples_per_site must be at least 4.")
    if config.beta.oof_splits < 2:
        raise ConfigurationError("beta.oof_splits must be at least 2.")
    if config.beta.global_l2 < 0 or config.beta.local_shrinkage < 0:
        raise ConfigurationError("Beta regularisation values must be non-negative.")
    if not 0.0 <= config.beta.intercept_shrinkage_ratio <= 1.0:
        raise ConfigurationError("beta.intercept_shrinkage_ratio must be in [0, 1].")
    if config.split.min_rows_per_split < 1 or config.split.purge_steps < 0:
        raise ConfigurationError("Split row minimum must be positive and purge non-negative.")
    if not config.mlp.hidden_dims or any(x <= 0 for x in config.mlp.hidden_dims):
        raise ConfigurationError("mlp.hidden_dims must contain positive integers.")
    if any(x <= 0 for x in config.mlp.residual_lags):
        raise ConfigurationError("mlp.residual_lags must contain positive steps.")
    if len(set(config.mlp.residual_lags)) != len(config.mlp.residual_lags):
        raise ConfigurationError("mlp.residual_lags must not contain duplicates.")
    if config.mlp.max_epochs < 1 or config.mlp.patience < 1:
        raise ConfigurationError("MLP epochs and patience must be positive.")
    if config.mlp.loss not in {"mse", "huber"}:
        raise ConfigurationError("mlp.loss must be mse or huber.")
    if not 0.0 <= config.mlp.dropout < 1.0:
        raise ConfigurationError("mlp.dropout must be in [0, 1).")
    if not 0.0 <= config.mlp.lag_dropout < 1.0:
        raise ConfigurationError("mlp.lag_dropout must be in [0, 1).")
    if config.mlp.lag_dropout_mode not in {"independent", "all_lags"}:
        raise ConfigurationError(
            "mlp.lag_dropout_mode must be independent or all_lags."
        )
    if config.mlp.batch_size < 1 or config.mlp.num_workers < 0:
        raise ConfigurationError("MLP batch_size must be positive and num_workers non-negative.")
    if config.mlp.lr_scheduler_patience < 0:
        raise ConfigurationError("mlp.lr_scheduler_patience must be non-negative.")
    if not 0.0 < config.mlp.lr_scheduler_factor < 1.0:
        raise ConfigurationError("mlp.lr_scheduler_factor must be in (0, 1).")
    for name, value in (
        ("learning_rate", config.mlp.learning_rate),
        ("huber_delta", config.mlp.huber_delta),
        ("min_learning_rate", config.mlp.min_learning_rate),
        ("gradient_clip_norm", config.mlp.gradient_clip_norm),
        ("correction_clip_sigma", config.mlp.correction_clip_sigma),
    ):
        if value <= 0:
            raise ConfigurationError(f"mlp.{name} must be positive.")
    if config.mlp.weight_decay < 0:
        raise ConfigurationError("mlp.weight_decay must be non-negative.")
    if config.mlp.min_learning_rate > config.mlp.learning_rate:
        raise ConfigurationError(
            "mlp.min_learning_rate must not exceed mlp.learning_rate."
        )
    if config.data.aod_wavelength_nm is not None and not (
        100.0 <= config.data.aod_wavelength_nm <= 5000.0
    ):
        raise ConfigurationError("data.aod_wavelength_nm must be between 100 and 5000 nm.")


def load_config(path: str | Path) -> RunConfig:
    """Load a YAML file and reject misspelled/unknown configuration keys."""

    config_path = Path(path)
    if not config_path.exists():
        raise ConfigurationError(f"Configuration file not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, Mapping):
        raise ConfigurationError("The YAML root must be a mapping.")
    _only_known(RunConfig, raw, "root")

    data_raw = raw.get("data", {}) or {}
    if not isinstance(data_raw, Mapping):
        raise ConfigurationError("'data' must be a mapping.")
    _only_known(DataConfig, data_raw, "data")
    default_data = DataConfig()
    sources = {
        name: _source_config(
            data_raw.get(name), f"data.{name}", getattr(default_data, name)
        )
        for name in ("ape", "am", "aod", "omega")
    }
    data_values = {
        key: value
        for key, value in data_raw.items()
        if key not in {"ape", "am", "aod", "omega"}
    }
    data = DataConfig(**sources, **data_values)

    def section(name: str, cls: type):
        values = raw.get(name, {}) or {}
        if not isinstance(values, Mapping):
            raise ConfigurationError(f"'{name}' must be a mapping.")
        return cls(**_only_known(cls, values, name))

    config = RunConfig(
        seed=int(raw.get("seed", 42)),
        data=data,
        split=section("split", SplitConfig),
        beta=section("beta", BetaConfig),
        mlp=section("mlp", MLPConfig),
        output=section("output", OutputConfig),
    )
    config.mlp.residual_lags = sorted(config.mlp.residual_lags)
    validate_config(config)
    return config
