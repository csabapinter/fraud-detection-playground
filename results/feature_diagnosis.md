# Feature Diagnosis

This document summarizes the post-training diagnosis of the winning engineered
depth-2 baseline.

Diagnosed artifact:

- `data/7_modeling/gbdt_transaction_category_ablation/01_engineered_full/model.json`

Diagnosis output dir:

- `data/7_modeling/gbdt_feature_diagnosis/engineered_depth2_full`

Why this diagnosis was needed:

- a strong benchmark score alone does not tell us whether the model is learning
  plausible behavioral structure or just exploiting a few synthetic shortcuts
- feature diagnosis is the checkpoint between “the model performs well” and
  “the model seems to be learning something interpretable enough to trust as a
  project baseline”

## Model Settings Diagnosed

- model type: `pure_python_stochastic_gradient_boosted_trees`
- `num_estimators = 20`
- `max_depth = 2`
- `learning_rate = 0.2`
- `l2_regularization = 1.0`
- `num_bins = 32`
- `bin_sample_rows = 50,000`
- `train_subsample_size = 250,000`
- `feature_subsample_size = all allowed features`
- `random_seed = 2026`

## Highest-Gain Features

Top split-gain contributors:

| Feature | Total Split Gain | Split Count | Interpretation |
| --- | ---: | ---: | --- |
| `target_prior_counterparty_reuse_fraction` | `1488.10` | `1` | Strong behavioral signal tied to repeat-counterparty structure on the receiving side. |
| `payment_format` | `1322.67` | `9` | Important but also a likely shortcut-heavy feature on this synthetic dataset. |
| `source_prior_same_currency_fraction` | `806.70` | `1` | Behavioral consistency signal rather than a raw identity shortcut. |
| `source_prior_outbound_total_amount` | `199.15` | `7` | Activity-intensity / scale signal. |
| `source_prior_same_format_fraction` | `170.78` | `4` | Rail-consistency behavior, not just raw rail identity. |
| `source_prior_outbound_1h_tx_count` | `117.21` | `6` | Local burstiness signal. |
| `amount_vs_target_prior_avg_ratio` | `91.15` | `3` | Relative amount anomaly against recent receiver history. |
| `source_prior_counterparty_reuse_fraction` | `82.65` | `2` | Sender-side repeat-counterparty behavior. |

The presence of `payment_format` this high is exactly why the
Transaction-Category Ablation is part of the canonical benchmark set.

## High-Value Leaf Paths

Strong learned paths include:

1. `payment_format == 'ACH' AND target_prior_counterparty_reuse_fraction <= 0.1666665`
   Why it matters:
   This is the single clearest example of a mixed shortcut-plus-behavior path.
   It combines a likely synthetic rail shortcut with a real counterparty-reuse
   pattern. It is very enriched relative to the main test base rate.

2. `NOT(source_prior_outbound_total_amount <= 11664.38) AND source_prior_same_currency_fraction <= 0.2916665`
   Why it matters:
   This is a stronger behavioral/intensity path and one of the best arguments
   that the engineered model is not purely living on categorical shortcuts.

3. `target_prior_inbound_seconds_since_previous_tx_clean <= 210.0 AND NOT(amount_vs_account_pair_prior_avg_ratio <= 5.583024)`
   Why it matters:
   This path uses cleaned recency plus relative amount surprise. It is exactly
   the kind of interaction the depth-2 learner was meant to unlock.

## What Looks Synthetic Or Shortcut-Like

The main caution flags are:

- `payment_format`, especially `ACH`, remains highly influential
- `payment_currency == 'Saudi Riyal'` appears as an enriched condition in one
  of the stronger leaves

These are not automatically bugs, but they are strong hints that some of the
model's signal is tied to synthetic-generator structure rather than only to
generic laundering behavior.

## What Looks Meaningful Beyond Shortcuts

Signals that look more like legitimate transaction-behavior structure:

- counterparty reuse fractions
- same-format and same-currency fractions
- local burst counts such as prior `1h` activity
- cleaned recency features
- relative amount anomaly features
- total historical outbound amount and account-pair context

This matters because the model still performs materially above baseline after
dropping the transaction-category shortcut features.

## Diagnosis-Based Decisions

The diagnosis supports three decisions:

1. Keep `engineered_full` as the official headline baseline.
2. Keep `engineered_no_transaction_categories` beside it as a mandatory
   companion benchmark.
3. Treat feature diagnosis as a standing guardrail before making stronger
   realism claims.

## Files To Inspect

- `data/7_modeling/gbdt_feature_diagnosis/engineered_depth2_full/diagnosis_summary.json`
- `data/7_modeling/gbdt_feature_diagnosis/engineered_depth2_full/feature_gain_summary.csv`
- `data/7_modeling/gbdt_feature_diagnosis/engineered_depth2_full/top_leaf_paths.csv`
