# FD001 validation protocol

Fixed before model comparison. Use only the verified training file, with one complete
trajectory per engine. The official test remains sealed until final scoring. Its IDs
are local to that split. Never join them to training IDs.

## Five independent engine partitions

Use scikit-learn GroupKFold with five folds, no shuffle and engine_id as the group
on all original training rows. This balances row counts approximately. The locked
environment and [saved assignments](../reports/folds.csv) define the reference split.
Each engine belongs to exactly one validation fold. Fit on the complement, excluding
breakdown rows from supervised samples. A random row split could place adjacent
measurements from the same engine on both sides, rewarding memorization.

## One simulated interruption per engine

For each engine i with final cycle T, draw one integer uniformly from 20 through T−1
using NumPy default_rng([42, i]).integers(20, T). Reject T <= 20. Freeze this cutoff
for every candidate. Each admissible cycle has probability 1/(T−20) within that engine.
Use the complete validation trajectory only to establish the cutoff and ground truth.
At cutoff t, uncapped RUL = T−t and the alert target is 1 when 1 <= RUL <= 30.

Discard all observations after t before computing validation features. A centered
three-cycle mean at t would use t+1, an unavailable measurement. Use trailing windows
within engines. Keep IDs for alignment only. Exclude targets, cutoffs as metadata,
full lengths and lifetime fractions from predictors. Fit sensor selection, imputation
and scaling only on the fitting engines of each fold.

## Reporting and limits

Pool exactly 100 out-of-fold predictions, one per engine, giving each engine equal
weight. Report positive counts by fold and overall. Leave undefined metrics unavailable
for single-class folds. Never redraw cutoffs to improve class balance.
Rank regression candidates by pooled MAE then RMSE, classifiers by pooled average
precision. Choose the alert threshold by pooled F2, breaking ties by precision then
higher threshold. Selection scores are optimistic. A single random interruption
per engine introduces sampling variation and may differ from official truncation.

For illustration only, use fold 1 fitting engines: full lifetimes, histories of sensors
2 and 11 for the three lowest IDs, and population standard deviation for each sensor
across pooled cycles. Longer trajectories contribute more cycles to dispersion.
Different sensor scales preclude ranking usefulness by raw spread. These plots do
not determine feature selection.
