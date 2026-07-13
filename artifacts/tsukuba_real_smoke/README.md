# Tsukuba real-data smoke artifacts

This directory records a reproducible end-to-end smoke run on the local Tsukuba inputs. Raw CSV/PKL files and row-level joined values are intentionally excluded; the committed join result is a daily aggregate plus a validation manifest.

## Join result

- APE anchor rows after explicit duplicate averaging: 82,747
- Complete aligned rows: 82,470
- Period: 2011-06-01 00:30 UTC to 2015-12-31 06:50 UTC
- Site: `tsukuba`
- AM collection: 60 monthly MET CSV files, 131,958 valid AM rows
- NEDO `24:00` rows normalized to the next day `00:00`: 1,826
- Rows dropped because AOD and omega referred to different atmospheric times: 6
- Total rows removed by missing/inconsistent alignment: 277 (0.3348%)

`joined_data_daily_summary.csv` contains 1,645 local-date aggregates. `join_validation.json` contains schema decisions, source/content hashes, row counts, alignment tolerances, and numerical ranges without machine-specific absolute paths.

## Training smoke run

The saved run used seed 42, CPU, two expanding-window OOF beta folds, a `[16, 8]` residual MLP, batch size 2,048, maximum 5 epochs, and patience 3. It stopped after epoch 4; the best validation loss occurred at epoch 1.

The validation safeguard selected correction gate `0.0`, so the residual MLP was not applied. Test performance therefore equals the beta-only model: MAE 0.0165107 eV, RMSE 0.0249056 eV, R² 0.633402 (12,365 rows). This is an execution/contract smoke result, not a production-quality scientific fit.

## Files

- `joined_data_daily_summary.csv`: derived daily join aggregates
- `join_validation.json`: sanitized join and input-integrity report
- `training_history.csv`: epoch-level losses
- `test_metrics.csv`: overall held-out metrics
- `beta_coefficients.csv`: fitted beta coefficients
- `resolved_config.yaml`: exact smoke-run configuration
- `split_manifest.json`: chronological split boundaries
- `run_manifest.json`: runtime versions, seed, and limitations
- `artifact_manifest.json`: SHA-256 and size of each generated artifact
