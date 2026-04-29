# Baseline GBDT Documentation

Detailed baseline-training contract and command-level reference.

## Step 8: Baseline Training

Run the first full baseline:

```zsh
source .venv/bin/activate
python scripts/8_train_gbdt_baseline.py
```

Run a bounded smoke test first:

```zsh
source .venv/bin/activate
python scripts/8_train_gbdt_baseline.py \
  --output-dir data/7_modeling/gbdt_baseline_smoke \
  --num-estimators 5 \
  --train-limit 50000 \
  --validation-limit 20000 \
  --test-limit 20000 \
  --anomaly-holdout-limit 1000
```

Run the first reproducible ablation suite:

```zsh
source .venv/bin/activate
python scripts/9_run_gbdt_ablation_suite.py
```

Run the Transaction-Category Ablation benchmark:

```zsh
source .venv/bin/activate
python scripts/11_run_transaction_category_ablation.py
```

Diagnose a trained model artifact:

```zsh
source .venv/bin/activate
python scripts/10_diagnose_gbdt_model.py \
  --model data/7_modeling/gbdt_transaction_category_ablation/01_engineered_full/model.json \
  --output-dir data/7_modeling/gbdt_feature_diagnosis/engineered_depth2_full
```

By default, the trainer now evaluates all allowed features each boosting round.
That keeps extracted-versus-engineered comparisons fair when the tables have
different widths. Use `--feature-subsample-size N` only for an explicit
subsampling experiment.

Default output written to `data/7_modeling/gbdt_baseline/`:

- `model.json`
- `metrics.json`
- `run_summary.json`

What happens in this step:

- the script reads `transaction_features_engineered.csv`
- it applies the locked training contract from this README: fixed split dates,
  fixed label, fixed feature allow/deny rules, and fixed evaluation metrics
- it trains a dependency-free stochastic gradient-boosted small-tree model
  with default `--max-depth 2`, so the first baseline can run locally without
  third-party ML packages while still modeling basic feature interactions
- by default it evaluates all allowed features each round rather than a fixed
  feature budget, so wider tables are not penalized mechanically
- it evaluates validation, test, and anomaly-holdout splits separately
- it writes model metadata and metric outputs into `data/7_modeling/`
- these metric outputs now include `classification_metrics` and, when
  available, validation-derived `threshold_selection` metadata in addition to
  the ranking metrics
- the ablation-suite helper reruns the full engineered model, the
  no-transaction-categories variant, and the extracted-table comparison under a
  shared manifest and writes a flat comparison summary
- the Transaction-Category Ablation helper compares the full engineered model
  against a stricter no-transaction-categories engineered benchmark and writes
  a short headline report
- the diagnosis helper can summarize split-gain usage and top enriched leaf
  paths for any trained model artifact

Canonical baseline writeups live in:

- `results/README.md`
- `results/training_methodology.md`
- `results/non_gnn_baseline.md`
- `results/ratt_gbdt_official_full.md`
- `results/feature_diagnosis.md`
- `results/benchmark_table.csv`


## Keep In Mind Before Training

- the default RDF subset bundle in `data/3_rdf_subset/` is intentionally
  asymmetric: it keeps the full `accounts.ttl` catalog while truncating
  `transactions.nt.gz` and filtering `patterns.ttl` to the surviving
  transactions, so subset-level query results are not uniformly "small-world"
  results
- `account_features.csv` and `account_features_engineered.csv` are descriptive
  full-history account snapshots; they are useful for inspection and future
  static account-graph work, but they are not transaction-time-safe inputs for
  a transaction classifier
- `HI-Small_Patterns.txt`, `attempts.csv`, `attempt_transactions.csv`, and the
  RDF laundering-attempt annotations are diagnostic context only for the first
  baseline; they cover only part of the positive class and must not be treated
  as the primary supervised label source
- for the first ML phase, the RDF/SPARQL layer is a support layer rather than
  the primary training table; it remains useful for auditing, sanity checks,
  and future feature ideation
- the observed transaction time range is `2022-09-01T00:00:00` through
  `2022-09-18T16:18:00`; the late tail from `2022-09-11` through `2022-09-18`
  contains only `1108` transactions but `655` positives, so a naive "last few
  days as test" split would produce a misleading benchmark

## Locked Training Decisions

First baseline task:

- transaction-level binary classification
- prediction unit: one row from the transaction feature table
- label: `is_laundering`

Primary modeling artifacts:

- main table: `data/6_engineered_features/transaction_features_engineered.csv`
- comparison table after the main baseline is working:
  `data/5_features/transaction_features.csv`

Allowed input scope for the first clean baseline:

- time-safe numeric transaction and prior-history features from
  `transaction_features_engineered.csv`
- `payment_format`, `payment_currency`, and `receiving_currency` are allowed
  model inputs; if the chosen GBDT supports native categoricals, keep them as
  categoricals, otherwise encode them in the model-preparation layer
- `hour_of_day` is allowed

Forbidden inputs for the first clean baseline:

- target and bookkeeping columns: `is_laundering`, `tx_id`, `dataset_split`
- raw identifiers: `from_bank_id`, `from_account_number`, `to_bank_id`,
  `to_account_number`
- direct time anchors: `timestamp`, `row_number`, `day_index`
- the old sentinel-style engineered recency columns:
  `source_prior_outbound_seconds_since_previous_tx`,
  `target_prior_inbound_seconds_since_previous_tx`,
  `bank_pair_prior_seconds_since_previous_tx`; use the cleaned recency columns
  plus availability flags instead
- all account snapshot tables and all attempt/pattern annotations

Locked temporal evaluation split:

- train: `2022-09-01` through `2022-09-06`
- validation: `2022-09-07` through `2022-09-08`
- test: `2022-09-09` through `2022-09-10`
- separate diagnostic anomaly holdout: `2022-09-11` through `2022-09-18`
- the anomaly holdout should be reported separately and should not be used for
  model selection or as the headline benchmark

Locked evaluation metrics:

- primary ranking metric: average precision / PR-AUC
- secondary ranking metric: ROC-AUC
- operating-point metrics: precision and recall at top `0.1%`, `0.5%`, and
  `1%` scored-transaction slices
- thresholded classification metrics: minority-class precision, recall, and
  F1 at probability threshold `0.5`, plus validation-selected best-F1
  threshold metrics for validation/test reporting
- accuracy should not be used as the headline metric

Implementation note for the upcoming training script:

- the split boundaries and the allow/deny feature lists above should be encoded
  explicitly in code or config rather than being left implicit in notebooks or
  ad hoc shell commands
