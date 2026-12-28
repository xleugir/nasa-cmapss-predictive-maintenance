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

## Predictor sets and drift

Within each fold, discard sensors with one distinct value across eligible fitting
cycles. Exclude all three operating settings by design for this single-condition
benchmark. This choice may lose information and does not generalize to multiple
operating regimes. Freeze the same ordered columns for all candidates within a set:

- Age only: cycle. For a reference estimate, take the median uncapped RUL among
  fitting engines still running at that cycle. Above the largest eligible age,
  use the last available median. Report pooled absolute error at the fixed cutoffs.
- Current: age and retained raw sensors in NASA order.
- History: current plus trailing means, population standard deviations and endpoint
  slopes for 5, 10 and 20 cycles, in window then statistic then sensor order.
  Include the present and use available history. Divide change by elapsed cycles.
  At the first cycle, both spread and slope are zero. No tree input scaling is used.

For exploratory monitoring, pool cycles 1 through 20 of fitting engines. Exclude
early constants, then estimate raw means and population standard deviations.
For each retained channel, standardize its trailing 10-cycle mean using these
parameters. Average absolute deviations across channels. The threshold is the
linearly interpolated 95th percentile of early fitting scores including warm-up.
Flag the third and each subsequent consecutive score strictly above threshold.
Reset on equality, a lower score or an engine change. Show the longest visible
fold-one validation prefix, breaking ties by lowest ID.

This indicator is separate from all predictor sets and the supervised alert task.
Early cycles are a reference convention. The data provide no degradation onset
labels. Correlated signals and sensor offsets can produce persistent excursions.

## Fixed regression benchmark

Before fitting, fix six candidates: the median of all eligible training rows,
the age-specific median above, and each of the following with both current and
history predictors. No hyperparameter search or early stopping.

- Random forest: 100 trees, square-root feature sampling, minimum leaf size 4,
  maximum depth 16.
- XGBoost: squared error, 150 histogram trees, depth 4, learning rate 0.05,
  row and column sampling fractions 0.8.

Use CPU, four workers per ensemble and seed 42. Keep all eligible training cycles
with equal row weights, so longer histories contribute more rows. Compute features
before selecting validation endpoints. Keep continuous outputs and apply the same
zero floor via `bounded_rul` for validation and subsequent inference. Positive bias
means overestimating remaining life, which could delay intervention. Rank pooled
errors without rounding. Timings cover fitting and prediction, excluding shared
feature preparation. Only aggregate results and settings belong in Git.

## Fixed 30-cycle alert benchmark

Use the same folds, eligible cycles and feature sets as regression. Preserve natural
frequencies without resampling or weighting. Use the same forest and XGBoost
settings with classification objectives (Gini splits and binary logistic loss).
Include a fold-specific prior classifier. The fixed operational comparator alerts
when the winning regressor's out-of-fold estimate is at most 30 cycles. Its binary
decision is a single precision-recall point, not a probability or a tunable classifier.
True RUL defines labels only.

Select the classifier by pooled average precision (AP), with candidate name in
ascending order as a deterministic tie-break. AP sums precision weighted by recall
increments, unlike trapezoidal interpolation. Report Brier loss as the mean squared
score error. This alone cannot establish calibration.

Alert at score >= threshold. Evaluate 0.5 for every classifier. For the AP winner
search unique observed scores for maximum pooled F2, then precision, then higher
threshold. F2 weights missed positives more heavily under the working assumption
that a missed failure is more concerning than an extra inspection. This is not a
measured cost ratio. No positives means undefined recall and no threshold selection.
No alerts means undefined precision. Report undefined values as null and omit AP
for single-class samples. Model and threshold selection reuse the same 100 endpoints.

## Tree explanations and final refit

Use all 20 validation endpoints in fold 2 for both tasks, with the corresponding
80-engine fitting complement and the original parameters. This fold was chosen
because it includes the only positive missed at the default 0.5 threshold.
The example is intentionally diagnostic. Importance in this fold may differ
from the other folds and the final models. Verify both sets of predictions
against the stored out-of-fold values before explaining them.

TreeExplainer uses tree-path-dependent weights and raw outputs. Check that the
base value plus all signed contributions reconstructs each native margin.
For regression the units are cycles before the zero floor. For classification
the margin is the log-odds of class 1. Its logistic transform must agree with
the positive score. Use the original score and the full inclusive threshold
for decisions, never rounded labels from the figure.

Global bars average absolute contributions. Local bars show the seven largest
absolute terms with signs and sum the remainder. Select the smallest and largest
absolute RUL errors, then the highest-scoring true positive and lowest-scoring
miss at 0.5. Engine 24 remains a false negative at the v2 threshold.
Correlated channels and overlapping windows can share or exchange attribution.
These explanations describe model behavior and cannot identify physical causes.

Refit each winner separately on all eligible cycles of the 100 training engines.
Save native XGBoost files, ordered transformations and checksums locally. Compare
both prediction vectors and inclusive alert decisions exactly after reloading.
This is a serialization check, not an independent performance estimate.

## Serving parity and feature revision

On the training trajectories, serving only the latest 20 observations with
v1 changed 9 of 105 risk scores by more than 1e-6. Stateful rolling variance
retained numerical residuals from expired cycles. Small changes near zero
can send an observation down a different tree branch.

For v2, reduce each trailing window independently. Subtract the last value
before taking the population standard deviation. Translation preserves the
variance and gives exact zeros on constant windows. Keep the same folds,
cutoffs, candidates, parameters and selection rules. Repeat validation,
threshold selection, explanations and refitting using training data alone.
The original unversioned RUL comparison and run log describe v1.
Compare full-history offline predictions with HTTP responses at all 100
training cutoffs and cycles 1, 5, 19, 20 and 21 of engine 1. This checks
implementation consistency only. The refitted models saw these engines.

## Official test evaluation

Check the frozen commit, local parity, model metadata and input fingerprints.
Compute both outputs on the ordered test histories before filtering to the
last observation per engine. Only then read official RUL row i as the uncapped
remaining cycles for engine i (one-based). Require a complete one-to-one
match on engine and cycle across all 100 engines. Never subtract the last
cycle from an official RUL. Keep the validation threshold unchanged.

Estimate uncertainty by drawing 100 paired endpoints with replacement 2,000
times with NumPy seed 42. Report the 2.5th and 97.5th percentiles for each
metric, omitting and counting undefined values separately. These intervals
condition on the fitted models and observed population. They exclude training
variability and cannot establish transfer to other operating conditions.
