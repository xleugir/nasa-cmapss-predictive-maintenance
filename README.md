# Predictive maintenance on NASA C-MAPSS FD001

**How much useful life remains, and should an engine be flagged for the next 30 cycles?**
Two CPU-based XGBoost models answer these questions at the end of each observed cycle.
A FastAPI service uses the same feature code as the offline benchmark.

On the [official test split](reports/test_metrics.json), the remaining useful life (RUL)
estimate had a **mean absolute error of 18.40 cycles**. The alert model detected
**19 of 25** imminent failures, with **one false alarm** across 100 engines.
Six failures went undetected. These simulated results do not establish operational safety.

[Run the benchmark](#quick-start) · [Try the API](#local-api) · [Read the protocol](docs/protocol.md)

## What the models got right and wrong

![Observed versus predicted life, signed errors and confusion counts on the official test](reports/figures/test_results.png)

Each engine contributes one prediction at its final visible cycle. A positive signed
error means that the estimate leaves more time than the engine actually has.
The positive bias matters because an optimistic estimate could delay inspection.

| Metric | Training folds, used for selection | Official test | Test 95% bootstrap interval |
|---|---:|---:|---:|
| MAE, cycles | 23.47 | 18.40 | 14.90–21.87 |
| RMSE, cycles | 32.00 | 25.38 | 21.27–29.22 |
| Mean signed error, cycles | +3.83 | +9.90 | +5.25–14.27 |
| Average precision | 0.9833 | 0.9766 | 0.9284–1.0000 |
| Recall | 14/15 | 19/25 (76%) | 58.3–92.0% |
| Precision | 14/14 | 19/20 (95%) | 82.6–100% |
| F2 | 0.9459 | 0.7917 | 0.6296–0.9274 |

Sources include the [validation leaderboard](reports/validation_models.csv),
[threshold selection](reports/alerts.json) and [test metrics](reports/test_metrics.json).
Average precision summarizes ranking across thresholds. At the single threshold
chosen on training folds, 19 true alerts and one false alert left 74 true negatives
and six misses. The test Brier score was 0.0383. Treat the output as a risk score
until calibration is assessed more broadly.

## Architecture

```mermaid
flowchart TD
    A["NASA training trajectories"] --> B["Audit and five engine-disjoint folds"]
    B --> C["Causal features and model comparison"]
    C --> D["Select by MAE and average precision, tune F2"]
    D --> E["Refit winners and freeze fd001-v2"]
    E --> F["Shared feature_table and predict_pair"]
    G["Official test histories"] --> F
    H["FastAPI request in Docker"] --> F
    F --> I["Last prediction per test engine"]
    J["Official remaining cycles"] --> K["One-time evaluation"]
    I --> K
    F --> L["RUL, score and alert response"]
```

[NASA C-MAPSS](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)
FD001 simulates **one operating condition** and high-pressure compressor degradation.
The [training audit](reports/training_audit.json) covers 100 engines and 20,631 rows.
Removing each failure cycle leaves 20,531 supervised examples. The official test
contains 13,096 observations from 100 different engines. IDs can repeat across splits.

## Quick start

Use a fresh clone for reproduction because training scripts regenerate reports.
Run PowerShell from the repository root with Git and uv installed.

```powershell
uv python install 3.12
uv sync --locked
uv pip check
uv run --locked ruff format --check .
uv run --locked ruff check .
uv run --locked python -m pytest -q
```

The [CI workflow](.github/workflows/ci.yml) defines these checks for Ubuntu.
Tests use synthetic data and run offline after setup. They cover causal features,
engine separation, model serialization, API parity and scoring safeguards.

### Rebuild the models

Use the NASA archive locally as shown below. To fetch it directly, omit
`--zip` and its path. The importer refuses to overwrite different files.
The audit checks all three [file fingerprints](docs/fd001_manifest.json).

```powershell
uv run --locked python scripts/fetch_fd001.py --zip "$HOME\Downloads\CMAPSSData.zip"
uv run --locked python scripts/audit_fd001.py
uv run --locked python scripts/explore_fd001.py
uv run --locked python scripts/track_drift.py
uv run --locked python scripts/benchmark_rul.py
uv run --locked python scripts/benchmark_alerts.py
uv run --locked python scripts/freeze_models.py
uv run --locked python -m scripts.explain_models
```

Compare the two local model files against `model_sha256` in the test report.

```powershell
Get-FileHash .\artifacts\fd001-v2\*.ubj -Algorithm SHA256
```

Raw data, trusted model files and individual predictions stay outside Git.
The [v2 regression results](reports/rul_comparison_v2.csv) and [run log](reports/rul_run_v2.json)
supersede the unversioned regression files. Timings vary with hardware and load.

## Evaluation design

1. **Define the target.** On training trajectories RUL equals the failure cycle
   minus the observed cycle. A positive event means 1 to 30 remaining cycles.
   Exclude engine IDs, true RUL and future measurements from predictors.
2. **Hold out entire engines.** Five GroupKFold splits share a deterministic
   [cutoff plan](reports/folds.csv). Each validation engine contributes one
   visible prefix. Sensor selection uses the fitting engines in each fold.
3. **Compare candidates.** The median and age-only baselines reached MAEs of
   50.22 and 29.22 cycles. Current-reading Random Forest reached 24.25.
   XGBoost using age and current readings won at 23.47. For alerts, history-based
   XGBoost ranked first by pooled average precision, ahead of history-based
   Random Forest (0.9833 versus 0.9765). Only the winners reached the official test.
4. **Freeze the decision.** Maximize F2 to emphasize recall, then break ties
   by precision and the higher threshold. Refit on eligible training cycles.
   The [configuration](docs/model_config.json) in commit `76c7b17` fixes the
   inclusive threshold at `0.5767055749893188` and records predictor order.
5. **Score once.** Compute features over each test history before selecting
   its endpoint. Read uncapped official RUL only after prediction. Match all
   100 engine and cycle pairs one-to-one. The original command
   `uv run --locked python scripts/evaluate_final.py --final` refuses to
   overwrite results. Review the saved report instead of rerunning it.

The [exploration](reports/figures/fold1.png) uses fitting engines in fold 1.
The [drift indicator](reports/figures/drift.png) tracks persistent deviations
from early readings. It is exploratory and excluded from the API.
The [precision-recall plot](reports/figures/precision_recall.png) shows selection results.

## What drives the predictions?

[Tree SHAP](reports/shap_summary.json) explains 20 held-out engines in fold 2.
Cycle count has the largest mean absolute contribution to RUL. For risk, the
10-cycle mean of sensor 3 ranks first. Contributions add to the model's base
value in cycles for regression and log-odds for classification.

![RUL contributions and individual errors in fold 2](reports/figures/shap_rul.png)

![Risk contributions for a detected and a missed case in fold 2](reports/figures/shap_risk.png)

Engine 24 had exactly 30 remaining cycles and was missed at the selected threshold.
The fold was chosen to examine that error. Correlated sensors and overlapping
windows can share attribution. SHAP describes model behavior without establishing
a physical cause.

## Local API

After rebuilding the models, run the service on the host with
`uv run --locked uvicorn cmapss.api:app --host 127.0.0.1 --port 8000`.
Alternatively, use Docker Desktop in Linux container mode:

```powershell
docker build -t cmapss-fd001:v2 .
$models = (Resolve-Path .\artifacts\fd001-v2).Path
$id = docker run --rm -d -p 127.0.0.1:8000:8000 --mount "type=bind,source=$models,target=/app/artifacts/fd001-v2,readonly" cmapss-fd001:v2
docker logs $id
```

The container runs as an unprivileged user. Each worker loads its models once.
In another PowerShell terminal, run the [synthetic example](scripts/demo_api.ps1)
and the [105-request training parity check](scripts/check_api.py).

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\demo_api.ps1
Invoke-RestMethod http://127.0.0.1:8000/health
uv run --locked python scripts/check_api.py
```

Open [Swagger UI](http://127.0.0.1:8000/docs) to send a request.
For Docker, stop this container with `docker stop $id` in the first terminal.
For local Uvicorn, press Ctrl+C.

| Endpoint | Contract |
|---|---|
| GET `/health` | Readiness and model version. Returns 503 if unavailable. |
| POST `/predict` | One positive integer `engine_id` and a `history` ending at cycle t. Supply exactly min(t, 20) ordered consecutive cycles. Each has a positive integer `cycle`, three `settings` and 21 `sensors` in NASA order. Use finite numbers. |
| Response | `engine_id`, `cycle`, `rul_cycles`, `risk_score_30`, `threshold`, `alert_30` and `model_version`. Invalid inputs return 422. Valid requests return 503 if loading failed. |

The history model uses trailing means, population standard deviations and slopes
over 5, 10 and 20 cycles. Version 2 computes each window independently to avoid
rounding effects from expired observations. The same code serves short prefixes
and complete histories. Keep this unauthenticated demonstration local.

## Limits

Validation cutoffs and official test endpoints have different class frequencies.
Selection reuses validation predictions, so comparing the two splits directly
can mislead. The 2,000 paired engine bootstrap draws with seed 42 quantify
sampling uncertainty conditional on the fitted models. They exclude retraining
variability and shifts to other operating conditions. Cycles have no assumed
conversion to hours. Deployment decisions require field data, maintenance costs
and safety review.

## Reference

A. Saxena, K. Goebel, D. Simon and N. Eklund (2008). *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*. PHM08. NASA C-MAPSS, subset FD001.
