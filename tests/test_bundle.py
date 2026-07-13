from __future__ import annotations

import pytest

from ape_beta.pipeline import _residual_calibration_from_bundle


def test_v1_bundle_uses_gate_as_zero_intercept_shrinkage() -> None:
    assert _residual_calibration_from_bundle(
        {"format_version": 1, "correction_gate": 0.7}
    ) == (0.0, 0.7)


def test_v2_bundle_reads_affine_residual_calibration() -> None:
    assert _residual_calibration_from_bundle(
        {
            "format_version": 2,
            "residual_calibration": {
                "kind": "affine_shrinkage_v1",
                "intercept_ev": 0.01,
                "slope": 0.6,
            },
        }
    ) == (0.01, 0.6)


def test_unknown_bundle_version_is_rejected() -> None:
    with pytest.raises(RuntimeError, match="Unsupported model bundle"):
        _residual_calibration_from_bundle({"format_version": 999})
