"""Compact, research-oriented diagnostic figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save(fig: plt.Figure, path: Path, dpi: int) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_diagnostic_plots(
    predictions: pd.DataFrame,
    beta_coefficients: pd.DataFrame,
    history: pd.DataFrame,
    output_dir: Path,
    dpi: int,
) -> None:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    test = predictions.loc[predictions["split"] == "test"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for axis, column, title in (
        (axes[0], "ape_beta", "Beta-only"),
        (axes[1], "ape_corrected", "Beta + residual MLP"),
    ):
        axis.scatter(test["ape"], test[column], s=9, alpha=0.45)
        low = float(min(test["ape"].min(), test[column].min()))
        high = float(max(test["ape"].max(), test[column].max()))
        axis.plot([low, high], [low, high], color="black", linestyle="--", linewidth=1)
        axis.set_xlabel("Observed APE [eV]")
        axis.set_ylabel("Predicted APE [eV]")
        axis.set_title(title)
    _save(fig, figure_dir / "test_observed_vs_predicted.png", dpi)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ordered = test.sort_values("datetime")
    axes[0].plot(ordered["datetime"], ordered["ape"], label="Observed", linewidth=1)
    axes[0].plot(
        ordered["datetime"], ordered["ape_beta"], label="Beta-only", linewidth=0.9
    )
    axes[0].plot(
        ordered["datetime"],
        ordered["ape_corrected"],
        label="Corrected",
        linewidth=0.9,
    )
    axes[0].set_ylabel("APE [eV]")
    axes[0].legend(ncol=3)
    axes[1].plot(
        ordered["datetime"],
        ordered["ape"] - ordered["ape_beta"],
        label="Beta residual",
        linewidth=0.8,
    )
    axes[1].plot(
        ordered["datetime"],
        ordered["ape"] - ordered["ape_corrected"],
        label="Corrected residual",
        linewidth=0.8,
    )
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Residual [eV]")
    axes[1].legend(ncol=2)
    _save(fig, figure_dir / "test_time_series_and_residuals.png", dpi)

    if not history.empty:
        fig, axis = plt.subplots(figsize=(7, 4))
        axis.plot(history["epoch"], history["train_loss"], label="Train")
        axis.plot(history["epoch"], history["validation_loss"], label="Validation")
        axis.set_xlabel("Epoch")
        loss_name = (
            str(history["loss_name"].dropna().iloc[0]).upper()
            if "loss_name" in history and history["loss_name"].notna().any()
            else "training"
        )
        axis.set_ylabel(f"Standardised {loss_name} loss")
        axis.set_yscale("log")
        axis.legend()
        _save(fig, figure_dir / "training_history.png", dpi)

    if not beta_coefficients.empty:
        plot_frame = beta_coefficients.set_index("site")[
            ["beta_am", "beta_omega", "beta_aod"]
        ]
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for axis, column in zip(axes, plot_frame.columns, strict=True):
            plot_frame[column].plot(kind="bar", ax=axis)
            axis.axhline(0.0, color="black", linewidth=0.8)
            axis.set_title(column)
            axis.tick_params(axis="x", rotation=45)
        _save(fig, figure_dir / "beta_coefficients.png", dpi)
