import numpy as np

from ape_beta.evaluation import (
    apply_residual_calibration,
    calibrate_affine_correction,
    calibrate_correction_gate,
)


def test_gate_can_disable_harmful_residual_model() -> None:
    truth = np.array([0.1, -0.1, 0.05, -0.05])
    harmful = -10.0 * truth
    gate, report = calibrate_correction_gate(truth, harmful, 1.0)
    assert gate == 0.0
    assert report["validation_corrected_residual_rmse"] <= report[
        "validation_beta_residual_rmse"
    ]


def test_gate_uses_helpful_residual_model() -> None:
    truth = np.array([0.1, -0.1, 0.05, -0.05])
    gate, _ = calibrate_correction_gate(truth, truth, 1.0)
    assert gate == 1.0


def test_affine_calibration_recovers_bias_and_shrinkage() -> None:
    raw_prediction = np.array([-0.20, -0.05, 0.10, 0.30])
    truth = 0.025 + 0.4 * raw_prediction

    intercept, slope, report = calibrate_affine_correction(
        truth, raw_prediction, correction_clip_abs=1.0
    )

    assert np.isclose(intercept, 0.025)
    assert np.isclose(slope, 0.4)
    corrected = apply_residual_calibration(raw_prediction, intercept, slope, 1.0)
    np.testing.assert_allclose(corrected, truth)
    assert np.isclose(report["calibration_corrected_residual_rmse"], 0.0)


def test_affine_calibration_keeps_beta_fallback_for_harmful_model() -> None:
    truth = np.array([0.10, -0.10, 0.05, -0.05])
    harmful_prediction = -10.0 * truth

    intercept, slope, report = calibrate_affine_correction(
        truth, harmful_prediction, correction_clip_abs=1.0
    )

    assert intercept == 0.0
    assert slope == 0.0
    assert report["calibration_corrected_residual_rmse"] <= report[
        "calibration_beta_residual_rmse"
    ]
