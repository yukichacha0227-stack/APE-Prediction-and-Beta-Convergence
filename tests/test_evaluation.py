import numpy as np

from ape_beta.evaluation import calibrate_correction_gate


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
