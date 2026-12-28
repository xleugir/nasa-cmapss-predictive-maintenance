# Predictive maintenance of simulated aircraft engines

Estimate remaining useful life (RUL) in cycles and flag failures within the next 30 cycles on [NASA C-MAPSS FD001](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). Research exercise using simulated measurements. Not validated for operational use.

## Quick start

From the repository root with Git, uv and Python 3.12:

```powershell
uv python install 3.12
uv sync --locked
uv pip check
uv run --locked ruff format --check .
uv run --locked ruff check .
uv run --locked python -m pytest -q
```

The tests use synthetic inputs and run offline after setup. Linux CI runs the same checks
on pushes and pull requests. For optional notebook support, use `uv sync --locked --group notebooks`.

## Data import and training audit

To download the dataset separately, run:

```powershell
uv run --locked python scripts/fetch_fd001.py
```

Offline alternative for the data step after dependency installation:

```powershell
uv run --locked python scripts/fetch_fd001.py --zip "$HOME\Downloads\CMAPSSData.zip"
```

The importer writes only train_FD001.txt, test_FD001.txt and RUL_FD001.txt under `data/raw/`. It prints SHA-256 digests and refuses to replace different content. Keep raw data and fitted models local.

Run the audit from the repository root after import:

```powershell
uv run --locked python scripts/audit_fd001.py
```

The audit checks all three binary fingerprints against the [acquisition manifest](docs/fd001_manifest.json).
Only the training file is parsed. Its rows must contain 26 finite values separated by whitespace
and appear in engine and cycle order, starting at cycle 1 without gaps or duplicates.
The [aggregate report](reports/training_audit.json) counts cycles, not independent engines.
Trajectory lengths include the failure cycle. The positive fraction excludes it.
The file structure alone cannot prove that each final observation represents failure.

## Evaluation contract

Reproduce the [validation protocol](docs/protocol.md) using only the training file:

```powershell
uv run --locked python scripts/explore_fd001.py
```

The [fold plan](reports/folds.csv) fixes one observation cutoff per engine.
The [split summary](reports/validation.json) counts positive endpoints before modeling.
The script rejects a modified plan and never opens official test files.

![Lifetimes, sensor dispersion and sample histories for fold 1 fitting engines](reports/figures/fold1.png)

- Learn from complete training trajectories. For each engine, RUL equals the last training cycle minus the current cycle. Exclude the breakdown row from supervised samples. A positive event means 1 to 30 remaining cycles, inclusive.
- Split by engine before learning any preprocessing. Use only current and past observations within each engine. Features include trailing means, population standard deviations and slopes over up to 5, 10 and 20 cycles. The slope is the change between window endpoints divided by elapsed cycles.
- Keep the official test labels sealed until the model, feature set and alert threshold are fixed. Score exactly one endpoint per test engine using the corresponding official RUL.
- Planned measures include MAE and RMSE in cycles, average precision, recall, precision and the confusion matrix at the chosen threshold.

## Past-only predictors and drift

Run `uv run --locked python scripts/track_drift.py` after the training audit.
The [fold report](reports/drift.json) records the sensor lists, predictor counts,
early-life thresholds and age-only validation error. Use `predictor_sets` to select
ordered model inputs from `feature_table`. Engine IDs are for grouping only.

![Trailing sensor drift and persistent threshold crossings](reports/figures/drift.png)

The orange points mark persistent departures from the early-life reference.
They do not identify a known degradation onset or predict failure within 30 cycles.
This analysis uses training engines only.

## Remaining-life validation

Run `uv run --locked python scripts/benchmark_rul.py` with the training data and
the saved fold plan. Each candidate produces one prediction per held-out engine.
The [ranked comparison](reports/rul_comparison_v2.csv) reports errors in cycles.
The [run log](reports/rul_run_v2.json) records settings and elapsed fit/predict time.
Per-engine predictions and fold timings stay under `reports/private/`.

XGBoost using cycle and current readings ranked first by validation MAE.
Adding rolling statistics increased MAE for both ensembles in these fixed runs.
The winning estimate has positive signed bias, so it overestimates remaining
life on average. These are selection results on training engines only.

## Alerts within 30 cycles

After the regression benchmark, run `uv run --locked python scripts/benchmark_alerts.py`.
The fixed RUL rule uses the previous run's cross-validated estimates. The
[alert report](reports/alerts.json) includes the fitted decision threshold,
confusion counts, AP and Brier loss. Per-engine scores stay in
`reports/private/alerts_oof.csv`. Use the full JSON threshold with an inclusive
comparison. Rounding can change the decision at the boundary.

![Pooled precision and recall on held-out training engines](reports/figures/precision_recall.png)

The history-based XGBoost classifier had the highest average precision (0.9833).
It detected 14 of 15 positives with no false alarms among 85 negatives at the
selected threshold. The same endpoints were used to select the model
and tune F2. These scores do not establish calibration or performance on new engines.

## Model choices and explanations

The [validation table](reports/validation_models.csv) compares the candidates.
The [frozen configuration](docs/model_config.json) specifies the ordered inputs,
transformations, versions, seeds and inclusive threshold. After both benchmarks,
run these commands at the repository root with the development dependencies:

```powershell
uv run --locked python -m scripts.explain_models
uv run --locked python scripts/freeze_models.py
```

The figures use the 20 held-out engines in fold 2. See the [SHAP checks](reports/shap_summary.json)
and [selection protocol](docs/protocol.md). The left panels show average impact
magnitude. Local bars explain individual model outputs relative to the base value.

![Remaining life contributions in cycles](reports/figures/shap_rul.png)

![Positive class contributions in log-odds](reports/figures/shap_risk.png)

Engine 24 was missed at both 0.5 and the selected threshold. Engine 78
was detected exactly at the inclusive threshold in fold 3.
The refitted models live under `artifacts/fd001-v2/` and stay outside Git.
Load only trusted local bundles. A different existing bundle is never overwritten.

## Local inference

Version 2 computes each window independently. Re-run both benchmarks and
the refit above before serving. Version 1 models are incompatible.
From the repository root, start the API locally with
`uv run --locked uvicorn cmapss.api:app --host 127.0.0.1 --port 8000`
or use Docker Desktop in Linux container mode from PowerShell:

```powershell
docker build -t cmapss-fd001:lot7 .
$models = (Resolve-Path .\artifacts\fd001-v2).Path
$id = docker run --rm -d -p 127.0.0.1:8000:8000 --mount "type=bind,source=$models,target=/app/artifacts/fd001-v2,readonly" cmapss-fd001:lot7
docker logs $id
```

Once startup completes, open [Swagger UI](http://127.0.0.1:8000/docs)
to inspect the schemas and send requests. Run the synthetic example and
the training-only parity check in PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\demo_api.ps1
uv run --locked python scripts/check_api.py
docker stop $id  # Docker only
```

Each worker loads the models once at startup. No fitting occurs in the
container. GET `/health` and valid POST `/predict` calls return 503 when
models cannot be loaded. Restart after replacing the read-only bundle.

POST `/predict` accepts a positive integer `engine_id` and an ordered
`history` for one engine. At cycle t send exactly min(t, 20) consecutive
observations ending at t. Each contains a positive integer `cycle`, three
`settings` and 21 `sensors` in NASA order. Use finite JSON numbers.
Invalid requests return 422. The demo omits cycle 1 at cycle 2 to show this.

The response echoes the engine and final cycle and returns `model_version`,
nonnegative `rul_cycles`, `risk_score_30`, `threshold` and `alert_30`.
The alert uses score >= threshold. Treat the score as a ranking signal,
not a calibrated probability. The experimental persistence indicator needs
additional history and is excluded. Keep this unauthenticated demo local.

## Official FD001 test

The [frozen test report](reports/test_metrics.json) covers 100 held-out
engines, one prediction per final observed cycle. Both models and the
inclusive threshold were fixed in commit `76c7b17` before opening labels.

| Metric | Selection on training folds | Official test |
|---|---:|---:|
| MAE (cycles) | 23.47 | 18.40 |
| RMSE (cycles) | 32.00 | 25.38 |
| Signed bias (cycles) | +3.83 | +9.90 |
| Average precision | 0.9833 | 0.9766 |
| Recall | 14/15 | 19/25 |
| Precision | 14/14 | 19/20 |

![Official test agreement, signed errors and alert counts](reports/figures/test_results.png)

The model overestimated remaining life on average. Six imminent failures
were missed and one false alarm was raised. Strong ranking did not guarantee
high recall at the fixed threshold. The 95% engine bootstrap interval for
recall spans 58.3% to 92.0%. Different cutoff distributions and class
frequencies limit direct comparisons with validation.

The original scoring command was `uv run --locked python scripts/evaluate_final.py --final`.
It refuses to overwrite results. Use the saved report for review.
Individual predictions remain local under `reports/private/`.

## Reference

A. Saxena, K. Goebel, D. Simon and N. Eklund (2008). *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*. PHM08. NASA C-MAPSS, subset FD001, one operating condition and high-pressure compressor degradation.
