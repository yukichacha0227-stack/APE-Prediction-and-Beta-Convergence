"""Interpretable, sign-constrained, partially pooled beta estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from .config import BetaConfig
from .exceptions import InsufficientDataError


PHYSICAL_FEATURES = ["am", "omega", "aod"]
BETA_COLUMNS = ["beta0", "beta_am", "beta_omega", "beta_aod"]


@dataclass
class BetaFit:
    theta_standardised: np.ndarray
    beta_physical: np.ndarray
    diagnostics: dict[str, Any]


class PartialPoolingBetaRegressor:
    """Fit global beta and shrink data-rich site betas toward that global value.

    The model solves a bounded least-squares problem. In the default physical mode,
    beta_AM <= 0, beta_omega >= 0, and beta_AOD <= 0. Site estimates are regularised
    toward the global beta, so sparse sites remain stable and unseen sites have a
    deterministic global fallback.
    """

    def __init__(self, config: BetaConfig):
        self.config = config
        self.feature_mean_: np.ndarray | None = None
        self.feature_scale_: np.ndarray | None = None
        self.global_fit_: BetaFit | None = None
        self.site_fits_: dict[str, BetaFit] = {}
        self.training_sites_: list[str] = []

    def _check_fitted(self) -> None:
        if self.global_fit_ is None:
            raise RuntimeError("PartialPoolingBetaRegressor is not fitted.")

    def _standardise(self, frame: pd.DataFrame) -> np.ndarray:
        if self.feature_mean_ is None or self.feature_scale_ is None:
            raise RuntimeError("Feature standardisation has not been fitted.")
        values = frame[PHYSICAL_FEATURES].to_numpy(dtype=np.float64)
        return (values - self.feature_mean_) / self.feature_scale_

    def _bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lower = np.full(4, -np.inf, dtype=np.float64)
        upper = np.full(4, np.inf, dtype=np.float64)
        if self.config.enforce_physical_signs:
            upper[1] = 0.0  # AM
            lower[2] = 0.0  # omega
            upper[3] = 0.0  # AOD
        return lower, upper

    def _to_physical_beta(self, theta: np.ndarray) -> np.ndarray:
        if self.feature_mean_ is None or self.feature_scale_ is None:
            raise RuntimeError("Feature standardisation has not been fitted.")
        slopes = theta[1:] / self.feature_scale_
        intercept = theta[0] - float(np.dot(slopes, self.feature_mean_))
        return np.concatenate([[intercept], slopes])

    def _solve(
        self,
        z: np.ndarray,
        y: np.ndarray,
        label: str,
        l2: float,
        prior: np.ndarray | None,
    ) -> BetaFit:
        design = np.column_stack([np.ones(len(z), dtype=np.float64), z])
        augmented_design = design
        augmented_target = y
        if l2 > 0:
            if prior is None:
                prior = np.zeros(4, dtype=np.float64)
                penalty = np.array([0.0, 1.0, 1.0, 1.0], dtype=np.float64)
            else:
                penalty = np.array(
                    [self.config.intercept_shrinkage_ratio, 1.0, 1.0, 1.0],
                    dtype=np.float64,
                )
            regulariser = np.diag(np.sqrt(l2) * penalty)
            nonzero = penalty > 0
            augmented_design = np.vstack([design, regulariser[nonzero]])
            augmented_target = np.concatenate(
                [y, (regulariser @ prior)[nonzero]]
            )

        lower, upper = self._bounds()
        result = lsq_linear(
            augmented_design,
            augmented_target,
            bounds=(lower, upper),
            method="trf",
            tol=self.config.solver_tolerance,
            lsmr_tol="auto",
            max_iter=10_000,
            verbose=0,
        )
        if not result.success:
            raise RuntimeError(
                f"Beta solver failed for {label}: status={result.status}, "
                f"message={result.message}"
            )
        singular_values = np.linalg.svd(design, compute_uv=False)
        condition_number = (
            float(singular_values[0] / singular_values[-1])
            if singular_values[-1] > np.finfo(float).eps
            else float("inf")
        )
        beta = self._to_physical_beta(result.x)
        fitted = design @ result.x
        diagnostics = {
            "label": label,
            "n_samples": int(len(y)),
            "converged": bool(result.success),
            "solver_status": int(result.status),
            "solver_message": str(result.message),
            "solver_iterations": int(result.nit),
            "cost": float(result.cost),
            "optimality": float(result.optimality),
            "condition_number": condition_number,
            "ill_conditioned": bool(condition_number > 1.0e8),
            "training_rmse": float(np.sqrt(np.mean((y - fitted) ** 2))),
            "l2_or_shrinkage": float(l2),
            "uses_global_prior": prior is not None,
            "active_bound_count": int(np.count_nonzero(result.active_mask)),
        }
        return BetaFit(result.x.copy(), beta, diagnostics)

    def fit(self, frame: pd.DataFrame) -> "PartialPoolingBetaRegressor":
        if len(frame) < 5:
            raise InsufficientDataError("At least five rows are required to fit beta.")
        required = set(PHYSICAL_FEATURES + ["ape", "site"])
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Beta fit is missing columns: {sorted(missing)}")
        values = frame[PHYSICAL_FEATURES].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or not np.isfinite(
            frame["ape"].to_numpy(dtype=np.float64)
        ).all():
            raise ValueError("Beta fit received non-finite data.")
        self.feature_mean_ = values.mean(axis=0)
        scale = values.std(axis=0, ddof=0)
        self.feature_scale_ = np.where(scale > 1.0e-12, scale, 1.0)
        z_all = self._standardise(frame)
        y_all = frame["ape"].to_numpy(dtype=np.float64)
        self.global_fit_ = self._solve(
            z_all, y_all, "__global__", self.config.global_l2, prior=None
        )

        self.site_fits_ = {}
        self.training_sites_ = sorted(frame["site"].astype(str).unique().tolist())
        for site, group in frame.groupby("site", sort=True):
            if len(group) < self.config.min_samples_per_site:
                continue
            z_site = self._standardise(group)
            y_site = group["ape"].to_numpy(dtype=np.float64)
            self.site_fits_[str(site)] = self._solve(
                z_site,
                y_site,
                str(site),
                self.config.local_shrinkage,
                prior=self.global_fit_.theta_standardised,
            )
        return self

    def _fit_for_site(self, site: Any) -> tuple[BetaFit, bool]:
        self._check_fitted()
        key = str(site)
        if key in self.site_fits_:
            return self.site_fits_[key], False
        assert self.global_fit_ is not None
        return self.global_fit_, True

    def predict_components(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return APE_beta, four beta coefficients, and fallback indicators."""

        self._check_fitted()
        z = self._standardise(frame)
        output = pd.DataFrame(index=frame.index)
        output["ape_beta"] = np.nan
        for column in BETA_COLUMNS:
            output[column] = np.nan
        output["beta_uses_global"] = False
        for site, indices in frame.groupby("site", sort=False).groups.items():
            fit, uses_global = self._fit_for_site(site)
            positions = frame.index.get_indexer(indices)
            if (positions < 0).any():
                raise AssertionError("Could not map site group indices.")
            design = np.column_stack(
                [np.ones(len(positions), dtype=np.float64), z[positions]]
            )
            output.loc[indices, "ape_beta"] = design @ fit.theta_standardised
            for column, value in zip(BETA_COLUMNS, fit.beta_physical, strict=True):
                output.loc[indices, column] = float(value)
            output.loc[indices, "beta_uses_global"] = uses_global
        return output

    def coefficients_frame(self) -> pd.DataFrame:
        self._check_fitted()
        assert self.global_fit_ is not None
        rows: list[dict[str, Any]] = []
        fits = {"__global__": self.global_fit_, **self.site_fits_}
        for site, fit in fits.items():
            row: dict[str, Any] = {
                "site": site,
                "is_global": site == "__global__",
            }
            row.update(
                {
                    column: float(value)
                    for column, value in zip(
                        BETA_COLUMNS, fit.beta_physical, strict=True
                    )
                }
            )
            row.update(fit.diagnostics)
            rows.append(row)
        for site in self.training_sites_:
            if site not in self.site_fits_:
                rows.append(
                    {
                        "site": site,
                        "is_global": False,
                        **{
                            column: float(value)
                            for column, value in zip(
                                BETA_COLUMNS,
                                self.global_fit_.beta_physical,
                                strict=True,
                            )
                        },
                        "label": site,
                        "n_samples": None,
                        "converged": True,
                        "solver_status": None,
                        "solver_message": "Uses global fallback: insufficient site samples",
                        "solver_iterations": None,
                        "cost": None,
                        "optimality": None,
                        "condition_number": None,
                        "ill_conditioned": None,
                        "training_rmse": None,
                        "l2_or_shrinkage": None,
                        "uses_global_prior": True,
                        "active_bound_count": None,
                    }
                )
        return pd.DataFrame(rows)

    def state_dict(self) -> dict[str, Any]:
        self._check_fitted()
        assert self.global_fit_ is not None
        return {
            "feature_mean": self.feature_mean_.tolist(),
            "feature_scale": self.feature_scale_.tolist(),
            "global_theta": self.global_fit_.theta_standardised.tolist(),
            "global_beta": self.global_fit_.beta_physical.tolist(),
            "global_diagnostics": self.global_fit_.diagnostics,
            "site_fits": {
                site: {
                    "theta": fit.theta_standardised.tolist(),
                    "beta": fit.beta_physical.tolist(),
                    "diagnostics": fit.diagnostics,
                }
                for site, fit in self.site_fits_.items()
            },
            "training_sites": self.training_sites_,
        }

    @classmethod
    def from_state_dict(
        cls, state: dict[str, Any], config: BetaConfig
    ) -> "PartialPoolingBetaRegressor":
        model = cls(config)
        model.feature_mean_ = np.asarray(state["feature_mean"], dtype=np.float64)
        model.feature_scale_ = np.asarray(state["feature_scale"], dtype=np.float64)
        model.global_fit_ = BetaFit(
            np.asarray(state["global_theta"], dtype=np.float64),
            np.asarray(state["global_beta"], dtype=np.float64),
            dict(state["global_diagnostics"]),
        )
        model.site_fits_ = {
            site: BetaFit(
                np.asarray(values["theta"], dtype=np.float64),
                np.asarray(values["beta"], dtype=np.float64),
                dict(values["diagnostics"]),
            )
            for site, values in state["site_fits"].items()
        }
        model.training_sites_ = list(state.get("training_sites", []))
        return model


def expanding_window_oof_predictions(
    frame: pd.DataFrame, config: BetaConfig
) -> pd.DataFrame:
    """Create leakage-safe physical predictions using only earlier timestamps."""

    unique_times = pd.Index(frame["datetime"].drop_duplicates().sort_values())
    n_times = len(unique_times)
    if n_times < (config.oof_splits + 1) * 3:
        raise InsufficientDataError(
            f"Only {n_times} unique timestamps are available; at least "
            f"{(config.oof_splits + 1) * 3} are needed for {config.oof_splits} OOF folds."
        )
    initial_size = max(5, n_times // (config.oof_splits + 1))
    remaining = n_times - initial_size
    fold_sizes = np.full(config.oof_splits, remaining // config.oof_splits, dtype=int)
    fold_sizes[: remaining % config.oof_splits] += 1

    output = pd.DataFrame(index=frame.index)
    for column in ["ape_beta", *BETA_COLUMNS]:
        output[column] = np.nan
    output["beta_uses_global"] = pd.Series(pd.NA, index=frame.index, dtype="boolean")
    output["beta_oof_fold"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")

    start = initial_size
    for fold_number, fold_size in enumerate(fold_sizes, start=1):
        stop = start + int(fold_size)
        validation_times = unique_times[start:stop]
        if validation_times.empty:
            continue
        cutoff = validation_times[0]
        train_mask = frame["datetime"] < cutoff
        validation_mask = frame["datetime"].isin(validation_times)
        train_part = frame.loc[train_mask]
        if len(train_part) < 5:
            raise InsufficientDataError(
                f"OOF fold {fold_number} has only {len(train_part)} training rows."
            )
        fold_model = PartialPoolingBetaRegressor(config).fit(train_part)
        fold_components = fold_model.predict_components(frame.loc[validation_mask])
        output.loc[validation_mask, fold_components.columns] = fold_components
        output.loc[validation_mask, "beta_oof_fold"] = fold_number
        start = stop
    return output
