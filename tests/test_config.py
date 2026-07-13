from pathlib import Path

import pytest

from ape_beta.config import load_config
from ape_beta.exceptions import ConfigurationError


def test_partial_source_yaml_preserves_role_defaults(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("data:\n  ape:\n    timezone: Asia/Tokyo\n", encoding="utf-8")
    config = load_config(path)
    assert config.data.ape.unit == "eV"
    assert config.data.ape.trusted_pickle is False
    assert config.data.am.unit == "dimensionless"


def test_noncausal_alignment_requires_explicit_opt_in(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("data:\n  merge_direction: nearest\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="allow_noncausal_alignment"):
        load_config(path)

def test_duration_requires_units(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("data:\n  am_merge_tolerance: 70\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="duration"):
        load_config(path)


def test_split_date_and_time_columns_must_be_configured_together(
    tmp_path: Path,
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("data:\n  am:\n    date_column: Date\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="must be set together"):
        load_config(path)


def test_pickle_loader_and_object_key_are_strictly_validated(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "data:\n  ape:\n    pickle_loader: automatic\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="must be pandas or joblib"):
        load_config(path)

    path.write_text(
        "data:\n  ape:\n    pickle_object_key: ''\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="non-empty string"):
        load_config(path)


def test_atmosphere_inconsistency_policy_is_strict(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "data:\n  atmosphere_inconsistency_policy: interpolate\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="must be error or drop"):
        load_config(path)
