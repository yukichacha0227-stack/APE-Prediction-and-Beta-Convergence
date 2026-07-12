"""Synthetic four-file data for public, leakage-aware smoke testing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import InputPaths


def generate_demo_data(
    output_directory: str | Path,
    seed: int = 42,
    days: int = 45,
) -> InputPaths:
    """Generate physically plausible shapes, not a substitute for research data."""

    output = Path(output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    sites = ["Tsukuba", "Gifu", "Tosu"]
    site_beta = {
        "Tsukuba": np.array([1.920, -0.0220, 0.00080, -0.0150]),
        "Gifu": np.array([1.916, -0.0205, 0.00092, -0.0170]),
        "Tosu": np.array([1.925, -0.0230, 0.00075, -0.0135]),
    }
    all_times = pd.date_range(
        "2021-04-01 00:00:00+00:00",
        periods=days * 24 * 6,
        freq="10min",
    )
    local = all_times.tz_convert("Asia/Tokyo")
    daylight = (local.hour >= 6) & (local.hour <= 18)
    times = all_times[daylight]
    hourly_times = pd.date_range(
        all_times.min().floor("h"), all_times.max().ceil("h"), freq="1h"
    )

    ape_rows: list[dict[str, object]] = []
    am_rows: list[dict[str, object]] = []
    aod_rows: list[dict[str, object]] = []
    omega_rows: list[dict[str, object]] = []
    for site_index, site in enumerate(sites):
        hourly_phase = np.arange(len(hourly_times), dtype=float)
        aod_hourly = np.clip(
            0.12
            + 0.045 * np.sin(2 * np.pi * hourly_phase / (24 * 9) + site_index)
            + rng.normal(0.0, 0.012, len(hourly_times)),
            0.015,
            None,
        )
        omega_hourly = np.clip(
            18.0
            + 5.0 * np.sin(2 * np.pi * hourly_phase / (24 * 13) + 0.7 * site_index)
            + rng.normal(0.0, 0.8, len(hourly_times)),
            2.0,
            None,
        )
        for timestamp, value in zip(hourly_times, aod_hourly, strict=True):
            aod_rows.append({"Datetime": timestamp, "Station": site, "AOD": value})
        for timestamp, value in zip(hourly_times, omega_hourly, strict=True):
            omega_rows.append(
                {"Datetime": timestamp, "Station": site, "Omega": value}
            )

        local_site_time = times.tz_convert("Asia/Tokyo")
        solar_shape = np.sin(
            np.pi * (local_site_time.hour + local_site_time.minute / 60.0 - 6.0) / 12.0
        )
        am = np.clip(1.0 / np.maximum(solar_shape, 0.08), 1.0, 12.0)
        am *= 1.0 + 0.015 * site_index
        hourly_index = hourly_times.get_indexer(times.floor("h"))
        aod = aod_hourly[hourly_index]
        omega = omega_hourly[hourly_index]
        beta = site_beta[site]
        ape_beta = beta[0] + beta[1] * am + beta[2] * omega + beta[3] * aod
        hour = local_site_time.hour + local_site_time.minute / 60.0
        nonlinear = (
            0.007 * np.tanh((am - 2.1) * 1.3)
            + 0.006 * np.sin(2 * np.pi * hour / 24.0)
            - 0.010 * am * aod
            + 0.00010 * am * omega
        )
        ar_noise = np.zeros(len(times), dtype=float)
        innovations = rng.normal(0.0, 0.0018, len(times))
        for index in range(1, len(times)):
            if times[index].date() == times[index - 1].date():
                ar_noise[index] = 0.65 * ar_noise[index - 1] + innovations[index]
            else:
                ar_noise[index] = innovations[index]
        ape = ape_beta + nonlinear + ar_noise
        for timestamp, am_value, ape_value in zip(times, am, ape, strict=True):
            am_rows.append(
                {"Datetime": timestamp, "Station": site, "AM": am_value}
            )
            ape_rows.append(
                {
                    "Datetime": timestamp,
                    "Station": site,
                    "APE": ape_value,
                    "Remark": 1,
                }
            )

    ape_path = output / "ape_demo.pkl"
    am_path = output / "am_demo.csv"
    aod_path = output / "aod_demo.csv"
    omega_path = output / "omega_demo.csv"
    pd.DataFrame(ape_rows).to_pickle(ape_path)
    pd.DataFrame(am_rows).to_csv(am_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(aod_rows).to_csv(aod_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(omega_rows).to_csv(omega_path, index=False, encoding="utf-8-sig")
    return InputPaths(ape_path, am_path, aod_path, omega_path)
