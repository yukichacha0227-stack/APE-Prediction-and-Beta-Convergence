from __future__ import annotations

import numpy as np
import pandas as pd

from ape_beta.model import recursive_residual_prediction


class _StaticPredictionStub:
    feature_names_ = ["x"]

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return features["x"].to_numpy(dtype=float)


def test_recursive_prediction_uses_static_fast_path_without_lags() -> None:
    frame = pd.DataFrame(
        {
            "site": ["A", "A"],
            "datetime": pd.to_datetime(
                ["2024-01-01T00:00:00Z", "2024-01-01T00:10:00Z"]
            ),
        }
    )
    static_features = pd.DataFrame({"x": [-0.4, 0.8]}, index=frame.index)

    raw, correction = recursive_residual_prediction(
        _StaticPredictionStub(),  # type: ignore[arg-type]
        static_features,
        frame,
        lags=[],
        correction_gate=0.5,
        correction_clip_abs=0.3,
        correction_intercept_ev=0.1,
    )

    np.testing.assert_allclose(raw.to_numpy(), [-0.4, 0.8])
    np.testing.assert_allclose(correction.to_numpy(), [-0.1, 0.3])
