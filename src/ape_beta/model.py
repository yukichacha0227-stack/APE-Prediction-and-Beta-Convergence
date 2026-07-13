"""Residual MLP training, persistence, and leakage-safe recursive inference."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import MLPConfig
from .features import add_empty_residual_lags, assert_finite_features


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


@dataclass
class ArrayScaler:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "ArrayScaler":
        array = np.asarray(values, dtype=np.float64)
        mean = array.mean(axis=0)
        std = array.std(axis=0, ddof=0)
        scale = np.where(std > 1.0e-12, std, 1.0)
        return cls(mean=mean, scale=scale)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float64) - self.mean) / self.scale

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float64) * self.scale + self.mean

    def to_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ArrayScaler":
        return cls(
            mean=np.asarray(value["mean"], dtype=np.float64),
            scale=np.asarray(value["scale"], dtype=np.float64),
        )


class ResidualMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_dim
        for width in hidden_dims:
            layers.extend(
                [
                    nn.Linear(previous, width),
                    nn.LayerNorm(width),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                ]
            )
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values).squeeze(-1)


class ResidualTrainer:
    """Own the fitted feature/target scalers and best residual MLP checkpoint."""

    def __init__(self, config: MLPConfig, seed: int):
        self.config = config
        self.seed = int(seed)
        self.feature_names_: list[str] = []
        self.x_scaler_: ArrayScaler | None = None
        self.y_scaler_: ArrayScaler | None = None
        self.model_: ResidualMLP | None = None
        self.device_: str = "cpu"
        self.history_: list[dict[str, Any]] = []
        self.best_epoch_: int | None = None

    def _device(self) -> torch.device:
        requested = self.config.device.casefold()
        if requested == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return device

    def _check_fitted(self) -> None:
        if self.model_ is None or self.x_scaler_ is None or self.y_scaler_ is None:
            raise RuntimeError("ResidualTrainer is not fitted.")

    def fit(
        self,
        train_features: pd.DataFrame,
        train_target: pd.Series,
        validation_features: pd.DataFrame,
        validation_target: pd.Series,
        max_epochs: int | None = None,
        early_stopping: bool = True,
    ) -> "ResidualTrainer":
        if not train_features.index.equals(train_target.index):
            raise ValueError("Training feature and target indices are not identical.")
        if not validation_features.index.equals(validation_target.index):
            raise ValueError("Validation feature and target indices are not identical.")
        assert_finite_features(train_features)
        assert_finite_features(validation_features)
        if list(train_features.columns) != list(validation_features.columns):
            raise ValueError("Training and validation feature columns differ.")
        if not np.isfinite(train_target.to_numpy(dtype=float)).all():
            raise ValueError("Training residual target contains non-finite values.")
        if not np.isfinite(validation_target.to_numpy(dtype=float)).all():
            raise ValueError("Validation residual target contains non-finite values.")
        training_epochs = (
            self.config.max_epochs if max_epochs is None else int(max_epochs)
        )
        if training_epochs < 1:
            raise ValueError("max_epochs must be positive when supplied.")

        set_reproducible_seed(self.seed)
        self.feature_names_ = train_features.columns.tolist()
        train_x_raw = train_features.to_numpy(dtype=np.float64)
        validation_x_raw = validation_features.to_numpy(dtype=np.float64)
        train_y_raw = train_target.to_numpy(dtype=np.float64).reshape(-1, 1)
        validation_y_raw = validation_target.to_numpy(dtype=np.float64).reshape(-1, 1)
        self.x_scaler_ = ArrayScaler.fit(train_x_raw)
        self.y_scaler_ = ArrayScaler.fit(train_y_raw)
        train_x = self.x_scaler_.transform(train_x_raw).astype(np.float32)
        validation_x = self.x_scaler_.transform(validation_x_raw).astype(np.float32)
        train_y = self.y_scaler_.transform(train_y_raw).reshape(-1).astype(np.float32)
        validation_y = (
            self.y_scaler_.transform(validation_y_raw).reshape(-1).astype(np.float32)
        )

        generator = torch.Generator()
        generator.manual_seed(self.seed)
        dataset = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y))
        loader = DataLoader(
            dataset,
            batch_size=min(self.config.batch_size, len(dataset)),
            shuffle=True,
            generator=generator,
            num_workers=self.config.num_workers,
            drop_last=False,
        )
        device = self._device()
        self.device_ = str(device)
        model = ResidualMLP(
            input_dim=train_x.shape[1],
            hidden_dims=self.config.hidden_dims,
            dropout=self.config.dropout,
        ).to(device)
        optimiser = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        loss_function: nn.Module
        if self.config.loss == "mse":
            loss_function = nn.MSELoss()
        else:
            loss_function = nn.SmoothL1Loss(beta=self.config.huber_delta)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimiser,
            mode="min",
            factor=self.config.lr_scheduler_factor,
            patience=self.config.lr_scheduler_patience,
            threshold=self.config.min_delta,
            threshold_mode="abs",
            min_lr=self.config.min_learning_rate,
        )
        validation_x_tensor = torch.from_numpy(validation_x).to(device)
        validation_y_tensor = torch.from_numpy(validation_y).to(device)

        lag_pairs: list[tuple[int, int]] = []
        for lag in self.config.residual_lags:
            value_name = f"residual_lag_{lag}"
            available_name = f"residual_lag_{lag}_available"
            if value_name in self.feature_names_ and available_name in self.feature_names_:
                lag_pairs.append(
                    (
                        self.feature_names_.index(value_name),
                        self.feature_names_.index(available_name),
                    )
                )
        raw_zero_scaled = self.x_scaler_.transform(
            np.zeros((1, len(self.feature_names_)), dtype=np.float64)
        ).reshape(-1)

        best_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0
        self.history_ = []
        for epoch in range(1, training_epochs + 1):
            model.train()
            train_loss_sum = 0.0
            train_count = 0
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                if lag_pairs and self.config.lag_dropout > 0:
                    batch_x = batch_x.clone()
                    if self.config.lag_dropout_mode == "all_lags":
                        drop = (
                            torch.rand(len(batch_x), device=device)
                            < self.config.lag_dropout
                        )
                        if drop.any():
                            for value_index, available_index in lag_pairs:
                                batch_x[drop, value_index] = float(
                                    raw_zero_scaled[value_index]
                                )
                                batch_x[drop, available_index] = float(
                                    raw_zero_scaled[available_index]
                                )
                    else:
                        for value_index, available_index in lag_pairs:
                            drop = (
                                torch.rand(len(batch_x), device=device)
                                < self.config.lag_dropout
                            )
                            if drop.any():
                                batch_x[drop, value_index] = float(
                                    raw_zero_scaled[value_index]
                                )
                                batch_x[drop, available_index] = float(
                                    raw_zero_scaled[available_index]
                                )
                optimiser.zero_grad(set_to_none=True)
                predicted = model(batch_x)
                loss = loss_function(predicted, batch_y)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), self.config.gradient_clip_norm
                )
                optimiser.step()
                train_loss_sum += float(loss.detach().cpu()) * len(batch_x)
                train_count += len(batch_x)

            model.eval()
            with torch.no_grad():
                validation_loss = float(
                    loss_function(model(validation_x_tensor), validation_y_tensor)
                    .detach()
                    .cpu()
                )
            train_loss = train_loss_sum / max(train_count, 1)
            if early_stopping:
                improved = validation_loss < best_loss - self.config.min_delta
                if improved:
                    best_loss = validation_loss
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                    self.best_epoch_ = epoch
                    stale_epochs = 0
                else:
                    stale_epochs += 1
            else:
                # In a post-selection refit, the caller has already selected
                # the epoch count. Keep the final epoch rather than selecting
                # again on the refit's validation targets.
                improved = True
                best_loss = validation_loss
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                self.best_epoch_ = epoch
            learning_rate = float(optimiser.param_groups[0]["lr"])
            scheduler.step(validation_loss)
            progress = 100.0 * epoch / training_epochs
            log_message = (
                f"Epoch [{epoch:03d}/{training_epochs:03d}] | "
                f"Progress: {progress:.2f}% | "
                f"Train Loss: {train_loss:.8f} | "
                f"Val Loss: {validation_loss:.8f} | LR: {learning_rate:.2e}"
            )
            if improved:
                log_message += " | ★ Best Val Loss Updated!"
            print(log_message, flush=True)
            self.history_.append(
                {
                    "epoch": epoch,
                    "progress_percent": progress,
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                    "best_validation_loss": best_loss,
                    "best_updated": improved,
                    "learning_rate": learning_rate,
                    "loss_name": self.config.loss,
                    "selection_mode": (
                        "early_stopping" if early_stopping else "fixed_epochs_refit"
                    ),
                }
            )
            if early_stopping and stale_epochs >= self.config.patience:
                print(
                    f"Early stopping at epoch {epoch}; best epoch was {self.best_epoch_}.",
                    flush=True,
                )
                break

        if best_state is None:
            raise RuntimeError("No finite residual MLP checkpoint was produced.")
        model.load_state_dict(best_state)
        model.eval()
        self.model_ = model
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        if list(features.columns) != self.feature_names_:
            raise ValueError("Prediction features do not match the trained feature order.")
        assert_finite_features(features)
        if self.x_scaler_ is None or self.y_scaler_ is None or self.model_ is None:
            raise RuntimeError("ResidualTrainer is not fitted.")
        values = self.x_scaler_.transform(
            features.to_numpy(dtype=np.float64)
        ).astype(np.float32)
        device = next(self.model_.parameters()).device
        with torch.no_grad():
            output = self.model_(torch.from_numpy(values).to(device)).cpu().numpy()
        return self.y_scaler_.inverse_transform(output.reshape(-1, 1)).reshape(-1)

    def save(self, path: str | Path) -> None:
        self._check_fitted()
        assert self.model_ is not None
        assert self.x_scaler_ is not None
        assert self.y_scaler_ is not None
        artifact = {
            "format_version": 1,
            "seed": self.seed,
            "feature_names": self.feature_names_,
            "x_scaler": self.x_scaler_.to_dict(),
            "y_scaler": self.y_scaler_.to_dict(),
            "hidden_dims": self.config.hidden_dims,
            "dropout": self.config.dropout,
            "model_state_dict": {
                key: value.detach().cpu() for key, value in self.model_.state_dict().items()
            },
            "best_epoch": self.best_epoch_,
        }
        torch.save(artifact, Path(path))

    @classmethod
    def load(
        cls, path: str | Path, config: MLPConfig, map_location: str = "cpu"
    ) -> "ResidualTrainer":
        try:
            artifact = torch.load(
                Path(path), map_location=map_location, weights_only=True
            )
        except TypeError:  # PyTorch < 2.0 compatibility
            artifact = torch.load(Path(path), map_location=map_location)
        if artifact.get("format_version") != 1:
            raise RuntimeError("Unsupported residual model artifact format.")
        trainer = cls(config=config, seed=int(artifact["seed"]))
        trainer.feature_names_ = list(artifact["feature_names"])
        trainer.x_scaler_ = ArrayScaler.from_dict(artifact["x_scaler"])
        trainer.y_scaler_ = ArrayScaler.from_dict(artifact["y_scaler"])
        model = ResidualMLP(
            input_dim=len(trainer.feature_names_),
            hidden_dims=list(artifact["hidden_dims"]),
            dropout=float(artifact["dropout"]),
        )
        model.load_state_dict(artifact["model_state_dict"])
        model.to(torch.device(map_location))
        model.eval()
        trainer.model_ = model
        trainer.device_ = map_location
        trainer.best_epoch_ = artifact.get("best_epoch")
        return trainer


def recursive_residual_prediction(
    trainer: ResidualTrainer,
    static_features: pd.DataFrame,
    frame: pd.DataFrame,
    lags: list[int],
    correction_gate: float,
    correction_clip_abs: float,
    history_max_gap: str = "30min",
    correction_intercept_ev: float = 0.0,
) -> tuple[pd.Series, pd.Series]:
    """Predict a period without reading APE_true from that period.

    Previous raw residual estimates (robustly clipped) are fed back as lag values,
    matching the residual target used during training. All sites maintain
    separate histories, and simultaneous timestamps are predicted as one batch before
    any history is updated.
    """

    if not static_features.index.equals(frame.index):
        raise ValueError("Static features and frame indices must match.")
    working = add_empty_residual_lags(static_features, lags)
    working = working[trainer.feature_names_]
    if not lags:
        predicted = trainer.predict(working)
        correction = np.clip(
            correction_intercept_ev + correction_gate * predicted,
            -correction_clip_abs,
            correction_clip_abs,
        )
        return (
            pd.Series(predicted, index=frame.index, dtype=float),
            pd.Series(correction, index=frame.index, dtype=float),
        )
    raw_prediction = pd.Series(np.nan, index=frame.index, dtype=float)
    correction = pd.Series(np.nan, index=frame.index, dtype=float)
    histories: dict[str, list[float]] = {}
    last_timestamps: dict[str, pd.Timestamp] = {}
    maximum_history = max(lags, default=0)
    allowed_gap = pd.Timedelta(history_max_gap)
    ordered = frame.sort_values(["datetime", "site"], kind="mergesort")
    for _, time_group in ordered.groupby("datetime", sort=True):
        indices = time_group.index
        batch = working.loc[indices].copy()
        for index in indices:
            site = str(frame.at[index, "site"])
            history = histories.setdefault(site, [])
            current_time = frame.at[index, "datetime"]
            if site in last_timestamps and current_time - last_timestamps[site] > allowed_gap:
                history.clear()
            for lag in lags:
                if len(history) >= lag:
                    batch.at[index, f"residual_lag_{lag}"] = history[-lag]
                    batch.at[index, f"residual_lag_{lag}_available"] = 1.0
        predicted = trainer.predict(batch)
        gated = np.clip(
            correction_intercept_ev + correction_gate * predicted,
            -correction_clip_abs,
            correction_clip_abs,
        )
        raw_prediction.loc[indices] = predicted
        correction.loc[indices] = gated
        history_values = np.clip(
            predicted, -correction_clip_abs, correction_clip_abs
        )
        for index, value in zip(indices, history_values, strict=True):
            site = str(frame.at[index, "site"])
            histories[site].append(float(value))
            if maximum_history and len(histories[site]) > maximum_history:
                del histories[site][:-maximum_history]
            last_timestamps[site] = frame.at[index, "datetime"]
    if raw_prediction.isna().any() or correction.isna().any():
        raise AssertionError("Recursive inference left missing predictions.")
    return raw_prediction, correction
