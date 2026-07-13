from __future__ import annotations

import numpy as np
import pandas as pd

from ape_beta.features import build_static_features


def test_static_features_include_causal_physics_curvature_terms() -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-01T00:00:00Z"]),
            "site": ["A"],
            "am": [1.5],
            "omega": [20.0],
            "aod": [0.2],
            "ape_beta": [1.8],
            "beta_uses_global": [0.0],
            "beta0": [1.0],
            "beta_am": [-0.1],
            "beta_omega": [0.02],
            "beta_aod": [-0.2],
        }
    )

    features = build_static_features(frame, "Asia/Tokyo")

    assert features.loc[0, "am_squared"] == 2.25
    assert features.loc[0, "omega_squared"] == 400.0
    assert np.isclose(features.loc[0, "aod_squared"], 0.04)
    assert np.isfinite(features.to_numpy(dtype=float)).all()
