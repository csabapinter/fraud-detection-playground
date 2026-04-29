# Training Methodology

This document records the training contract and implementation decisions behind
the first non-GNN baseline. It is meant to answer a future reader's practical
questions without forcing them to reconstruct the baseline from shell history or
from the training script alone.

## Scope

The baseline phase answers one concrete question:

- can the repository produce a reproducible, time-safe, transaction-level
  laundering classifier before any GNN work begins?

The baseline phase does **not** attempt to prove production realism. It exists
to establish:

- a locked prediction contract
- a reproducible local training/evaluation path
- a defensible benchmark to compare later graph-centric models against

## Locked Training Contract

Prediction unit:

- one row per transaction

Supervised label:

- `is_laundering`

Primary input table:

- `data/6_engineered_features/transaction_features_engineered.csv`

Supporting comparison input:

- `data/5_features/transaction_features.csv`

Temporal split:

- train: `2022-09-01` through `2022-09-06`
- validation: `2022-09-07` through `2022-09-08`
- test: `2022-09-09` through `2022-09-10`
- anomaly holdout: `2022-09-11` through `2022-09-18`

The anomaly holdout is diagnostic only. It is intentionally reported
separately and should not be used as the main model-selection target because it
has a radically different class balance.

Primary evaluation metric:

- average precision / PR-AUC

Secondary evaluation metric:

- ROC-AUC

Operating-point metrics:

- precision and recall at the top `0.1%`, `0.5%`, and `1%` scored transactions
- thresholded minority-class precision / recall / F1 at probability threshold
  `0.5`
- thresholded minority-class precision / recall / F1 at the
  validation-selected best-F1 threshold when a validation split is available

Headline metrics are reported only on validation and test. Train metrics are
kept for sanity checks, not for benchmark claims.

## Feature Eligibility Rules

Always forbidden:

- label and bookkeeping columns:
  `is_laundering`, `tx_id`, `dataset_split`, `timestamp`, `row_number`
- raw entity identifiers:
  `from_bank_id`, `from_account_number`, `to_bank_id`, `to_account_number`
- `day_index`
- account snapshot tables
- attempt/pattern annotations

Default categorical inputs:

- `payment_format`
- `payment_currency`
- `receiving_currency`

Default recency handling:

- the engineered table drops the original sentinel-style recency fields from
  training and uses the cleaned recency columns plus explicit availability
  flags
- the extracted-table comparison keeps the raw sentinel recency fields because
  those cleaned engineered replacements do not exist there

Why `day_index` is forbidden:

- it is dataset-anchored rather than operationally meaningful
- it would let the model exploit temporal drift too directly

Why raw account/bank IDs are forbidden:

- they are effectively memorization keys, not generalizable behavior features

## Model Family Actually Used

The canonical learner is the pure-Python model implemented in
`scripts/8_train_gbdt_baseline.py`.

Model type recorded in `model.json`:

- `pure_python_stochastic_gradient_boosted_trees`

This is a small logistic gradient-boosted tree learner implemented with only
the Python standard library. It uses:

- binary logistic objective
- Newton-style leaf-value updates
- histogram-style numeric thresholding
- exact equality splits for categorical features
- row subsampling per boosting round
- optional feature subsampling per boosting round

It is not `xgboost`, `lightgbm`, or `sklearn`. That was a deliberate choice for
the first baseline.

## Why This Learner Was Chosen

The initial goal was not to win a leaderboard. The initial goal was to get a
baseline that was:

- reproducible on a local machine without extra ML dependencies
- honest about the locked temporal split and feature contract
- inspectable enough that later graph models can be compared against it

This is why the project did **not** start with external libraries:

- the repository environment only guaranteed the standard library plus the RDF
  dependency
- a dependency-free script makes the benchmark runnable on a fresh checkout
- the project needed a transparent baseline first, not maximum model power

## Why The Learner Ended Up At Depth 2

The training work evolved in three steps:

1. A smoke-testable dependency-free boosted-stump baseline was implemented.
2. Feature-subsampling fairness was fixed so wider tables were not penalized by
   a hardcoded small feature budget.
3. The learner was upgraded from depth-1 stumps to depth-2 trees because the
   engineered table contains interaction-heavy features that stumps understate.

That last step matters. Under the stump baseline, the extracted table looked
better than the engineered table. Once the learner could model shallow feature
interactions, the engineered table became the stronger baseline. The project
therefore canonized the depth-2 model rather than the earlier stump result.

## Canonical Hyperparameters

The official baseline and ablation benchmarks use:

| Parameter | Value | Why it was chosen |
| --- | --- | --- |
| `num_estimators` | `20` | Enough rounds to learn a meaningful ranking signal without turning the pure-Python trainer into a long-running hyperparameter exercise. |
| `max_depth` | `2` | Shallow but interaction-capable. This was the smallest step beyond stumps that materially improved the engineered representation. |
| `learning_rate` | `0.2` | Conservative enough to avoid overly large leaf updates while still making 20 rounds useful. |
| `l2_regularization` | `1.0` | Standard stabilizer for Newton-style updates; chosen for numerical conservatism, not for aggressive tuning. |
| `num_bins` | `32` | Keeps numeric threshold search tractable while allowing more than very coarse quantization. |
| `bin_sample_rows` | `50,000` | Large enough to derive stable numeric thresholds from early training data without scanning every train row during threshold construction. |
| `train_subsample_size` | `250,000` | Keeps each boosting round computationally manageable while still exposing each round to a large positive/negative mix. |
| `feature_subsample_size` | `all allowed features` | Chosen after discovering that a fixed small feature budget unfairly penalized the wider engineered table. |
| `random_seed` | `2026` | Locks the subsampling path so runs are reproducible. |

What these choices are **not**:

- they are not the result of an exhaustive hyperparameter search
- they are not claimed to be globally optimal for AMLworld `HI-Small`

What they **are**:

- a stability-first, inspectable configuration for the first project baseline

## Training Procedure

The canonical training script works in two broad passes.

Pass 1: schema, split, and threshold discovery

- read the CSV header
- enforce the locked forbidden-feature rules
- count rows and positives by split
- collect early-training samples to derive numeric split thresholds
- collect categorical vocabularies for the allowed categorical features

Pass 2: train-array materialization and boosting

- materialize the training split into compact per-feature byte arrays
- initialize scores from the base positive rate
- for each boosting round:
  - sample candidate training rows
  - evaluate candidate features
  - fit the best small tree for the current residual structure
  - update in-memory scores

Evaluation and artifact writing

- score validation, test, and anomaly-holdout rows
- write predictions into a temporary SQLite database
- compute ranking metrics from the sorted predictions
- write `model.json`, `metrics.json`, and `run_summary.json`

Important implementation detail:

- the canonical runs use no split-size limits; smoke tests may use
  `--train-limit`, `--validation-limit`, `--test-limit`, and
  `--anomaly-holdout-limit`, but those are not canonical benchmark settings

## Benchmark Construction Decisions

Three benchmark constructions are canonical for the baseline phase.

### `engineered_full`

Purpose:

- define the official non-GNN headline baseline

Why it was needed:

- the project needed one clear benchmark to beat before moving to graph models
- the engineered transaction table is the main feature representation the
  repository has invested in

Features impacted:

- none beyond the standard locked forbidden-feature rules

Artifact dir:

- `data/7_modeling/gbdt_transaction_category_ablation/01_engineered_full`

### `engineered_no_transaction_categories`

Purpose:

- measure how much performance survives once the most obvious transaction-rail
  and currency shortcut features are removed

Why it was needed:

- the full model could otherwise look strong while depending too heavily on a
  few synthetic categorical shortcuts
- this benchmark is the main protection against over-interpreting the full
  model's headline score

Features impacted:

- `payment_format`
- `payment_currency`
- `receiving_currency`

Artifact dir:

- `data/7_modeling/gbdt_transaction_category_ablation/02_engineered_no_transaction_categories`

### `extracted_table_comparison`

Purpose:

- test whether the engineered representation genuinely improves the baseline
  relative to the simpler extracted table

Why it was needed:

- a wider or more semantically polished table is not automatically a better ML
  representation
- this comparison was needed to justify keeping engineered features as the main
  baseline input

Features impacted:

- uses `data/5_features/transaction_features.csv`
- keeps the extracted table's raw sentinel recency fields
- does not have access to the engineered cleaned-recency replacements or later
  engineered interaction-style columns

Artifact dir:

- `data/7_modeling/gbdt_ablation_suite_depth2/03_extracted_table_comparison`

## Canonical Baseline Decision

The project's official non-GNN baseline is:

- `engineered_full` with depth-2 boosted trees

The project's official stricter companion benchmark is:

- `engineered_no_transaction_categories`

The extracted-table run remains important, but it is a supporting comparison
rather than the headline benchmark.

## Interpretation Guardrails

These benchmarks support the following statement:

- the repository has a strong, reproducible non-GNN baseline on this synthetic
  temporal benchmark

They do **not** support the following stronger statement:

- the repository has demonstrated production-realistic AML detection behavior

Reasons for caution:

- the dataset is synthetic
- the anomaly holdout has a very different positive rate from validation/test
- some signal is still partly tied to generator-specific rail/currency patterns
- no exhaustive hyperparameter tuning has been performed yet
