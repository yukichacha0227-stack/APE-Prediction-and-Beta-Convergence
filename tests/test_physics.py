from __future__ import annotations

import numpy as np
import pandas as pd

from ape_beta.config import BetaConfig
from ape_beta.physics import PartialPoolingBetaRegressor, expanding_window_oof_predictions


def _synthetic_frame(seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    beta = {
        "A": np.array([1.92, -0.022, 0.0008, -0.015]),
        "B": np.array([1.91, -0.020, 0.0010, -0.017]),
    }
    times = pd.date_range("2022-01-01", periods=180, freq="h", tz="UTC")
    for site in beta:
        am = rng.uniform(1.0, 6.0, len(times))
        omega = rng.uniform(5.0, 35.0, len(times))
        aod = rng.uniform(0.02, 0.5, len(times))
        design = np.column_stack([np.ones(len(times)), am, omega, aod])
        ape = design @ beta[site] + rng.normal(0, 0.0002, len(times))
        rows.append(
            pd.DataFrame(
                {
                    "datetime": times,
                    "site": site,
                    "am": am,
                    "omega": omega,
                    "aod": aod,
                    "ape": ape,
                }
            )
        )
    return pd.concat(rows, ignore_index=True).sort_values(["datetime", "site"])


def test_beta_fit_has_physical_signs_and_formula_consistency() -> None:
    frame = _synthetic_frame()
    model = PartialPoolingBetaRegressor(
        BetaConfig(min_samples_per_site=30, local_shrinkage=0.1)
    ).fit(frame)
    coefficients = model.coefficients_frame()
    assert (coefficients["beta_am"] <= 1e-12).all()
    assert (coefficients["beta_omega"] >= -1e-12).all()
    assert (coefficients["beta_aod"] <= 1e-12).all()
    components = model.predict_components(frame.iloc[:20])
    manual = (
        components["beta0"]
        + components["beta_am"] * frame.iloc[:20]["am"].to_numpy()
        + components["beta_omega"] * frame.iloc[:20]["omega"].to_numpy()
        + components["beta_aod"] * frame.iloc[:20]["aod"].to_numpy()
    )
    np.testing.assert_allclose(components["ape_beta"], manual, atol=1e-10)


def test_unseen_site_uses_global_beta() -> None:
    frame = _synthetic_frame()
    model = PartialPoolingBetaRegressor(BetaConfig(min_samples_per_site=30)).fit(
        frame
    )
    unseen = frame.iloc[:4].copy()
    unseen["site"] = "UNSEEN"
    predicted = model.predict_components(unseen)
    assert predicted["beta_uses_global"].all()
    assert np.isfinite(predicted["ape_beta"]).all()


def test_beta_state_round_trip() -> None:
    frame = _synthetic_frame()
    config = BetaConfig(min_samples_per_site=30)
    original = PartialPoolingBetaRegressor(config).fit(frame)
    restored = PartialPoolingBetaRegressor.from_state_dict(
        original.state_dict(), config
    )
    np.testing.assert_allclose(
        original.predict_components(frame)["ape_beta"],
        restored.predict_components(frame)["ape_beta"],
    )


def test_oof_predictions_do_not_change_when_future_targets_change() -> None:
    frame = _synthetic_frame().reset_index(drop=True)
    config = BetaConfig(min_samples_per_site=30, oof_splits=3)
    original = expanding_window_oof_predictions(frame, config)
    modified = frame.copy()
    cutoff = modified["datetime"].quantile(0.8)
    modified.loc[modified["datetime"] >= cutoff, "ape"] += 1.0
    changed = expanding_window_oof_predictions(modified, config)
    compare = (frame["datetime"] < cutoff) & original["ape_beta"].notna()
    np.testing.assert_allclose(
        original.loc[compare, "ape_beta"], changed.loc[compare, "ape_beta"]
    )
