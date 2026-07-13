from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ape_beta.config import RunConfig
from ape_beta.demo import generate_demo_data
from ape_beta.pipeline import predict_pipeline, train_pipeline


@pytest.mark.slow
def test_demo_train_to_artifacts(tmp_path: Path) -> None:
    paths = generate_demo_data(tmp_path / "demo", seed=7, days=12)
    config = RunConfig(seed=7)
    config.data.ape.trusted_pickle = True
    config.split.min_rows_per_split = 20
    config.split.purge_steps = 2
    config.beta.oof_splits = 3
    config.beta.min_samples_per_site = 20
    config.mlp.max_epochs = 3
    config.mlp.patience = 2
    config.mlp.hidden_dims = [16, 8]
    config.output.save_plots = False
    result = train_pipeline(paths, config, output_root_override=tmp_path / "outputs")
    expected = {
        "resolved_config.yaml",
        "data_manifest.json",
        "split_manifest.json",
        "beta_model.json",
        "residual_mlp.pt",
        "correction_safeguard.json",
        "model_bundle.json",
        "model_selection_history.csv",
        "training_history.csv",
        "beta_coefficients.csv",
        "metrics.csv",
        "metrics.json",
        "prediction_quality.json",
        "predictions.csv",
        "run_manifest.json",
    }
    assert expected <= {path.name for path in result.run_directory.iterdir()}
    predictions = pd.read_csv(result.run_directory / "predictions.csv")
    assert predictions["ape_corrected"].notna().all()
    assert set(predictions["split"]) == {"train_oof", "calibration", "test"}
    assert set(
        predictions.loc[predictions["split"] == "calibration", "calibration_role"]
    ) == {"affine_fit"}
    assert (
        predictions.loc[predictions["split"] == "test", "lag_mode"]
        == "recursive_predicted_residual_only"
    ).all()
    overall_calibration = result.metrics.loc[
        (result.metrics["split"] == "calibration")
        & (result.metrics["group_type"] == "overall")
    ].set_index("model")
    assert (
        overall_calibration.loc["beta_plus_residual_mlp", "rmse"]
        <= overall_calibration.loc["beta_only", "rmse"] + 1e-12
    )
    bundle = json.loads((result.run_directory / "model_bundle.json").read_text())
    assert bundle["format_version"] == 2
    assert bundle["residual_calibration"]["kind"] == "affine_shrinkage_v1"
    inference = predict_pipeline(
        result.run_directory,
        paths.am,
        paths.aod,
        paths.omega,
        tmp_path / "inference.csv",
    )
    inference_frame = pd.read_csv(inference.output_file)
    assert "ape" not in inference_frame.columns
    assert inference_frame["ape_corrected"].notna().all()
    assert inference.manifest_file.exists()
