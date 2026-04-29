# Non-GNN Baseline

This file records the canonical benchmark results for the baseline-training
phase.

## Official Position

The repository now has a credible non-GNN baseline. The main benchmark is the
engineered transaction table with the depth-2 dependency-free boosted-tree
trainer. Two supporting benchmarks are kept beside it:

- the `Transaction-Category Ablation`, which removes the three most obvious
  transaction-category shortcut features
- the extracted-table comparison, which checks whether the engineered
  representation is actually earning its keep

## Why Each Benchmark Exists

### `engineered_full`

Why it exists:

- provide one official benchmark for future graph and non-graph models
- represent the strongest current tabular baseline under the locked contract

What it changes:

- nothing beyond the locked baseline contract

Why it matters:

- this is the benchmark a future GNN should be compared against first

Canonical artifact dir:

- `data/7_modeling/gbdt_transaction_category_ablation/01_engineered_full`

### `engineered_no_transaction_categories`

Why it exists:

- stress-test whether the headline result depends too heavily on
  `payment_format`, `payment_currency`, and `receiving_currency`

What it changes:

- drops exactly those three columns and keeps everything else fixed

Why it matters:

- this is the shortest path to checking whether the model still has meaningful
  behavioral and relational signal after obvious shortcut features are removed

Canonical artifact dir:

- `data/7_modeling/gbdt_transaction_category_ablation/02_engineered_no_transaction_categories`

### `extracted_table_comparison`

Why it exists:

- validate the decision to keep the engineered table as the main baseline input

What it changes:

- swaps the input table to `transaction_features.csv`
- keeps the extracted table's native sentinel recency fields
- removes the engineered cleaned-recency representation and later engineered
  interaction-style columns

Why it matters:

- it checks whether feature engineering really improved the first baseline or
  whether the simpler extracted representation was already better

Canonical artifact dir:

- `data/7_modeling/gbdt_ablation_suite_depth2/03_extracted_table_comparison`

## Headline Results

The official metrics are:

| Run | Split | AP / PR-AUC | ROC-AUC | Top `0.1%` Precision | Top `0.1%` Recall | Top `1%` Precision | Top `1%` Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `engineered_full` | validation | `0.4739` | `0.9750` | `0.4824` | `0.4498` | `0.0802` | `0.7471` |
| `engineered_full` | test | `0.4379` | `0.9725` | `0.4623` | `0.4174` | `0.0735` | `0.6632` |
| `engineered_no_transaction_categories` | validation | `0.2284` | `0.9630` | `0.2588` | `0.2413` | `0.0582` | `0.5425` |
| `engineered_no_transaction_categories` | test | `0.2391` | `0.9516` | `0.2827` | `0.2552` | `0.0535` | `0.4833` |
| `extracted_table_comparison` | validation | `0.3789` | `0.9602` | `0.4120` | `0.3842` | `0.0647` | `0.6033` |
| `extracted_table_comparison` | test | `0.3647` | `0.9575` | `0.4160` | `0.3755` | `0.0636` | `0.5743` |

Split sizes remain fixed across these runs:

| Split | Rows | Positives | Positive Rate |
| --- | ---: | ---: | ---: |
| train | `3,248,921` | `2,530` | `0.0007787` |
| validation | `965,524` | `1,036` | `0.0010730` |
| test | `862,792` | `956` | `0.0011080` |
| anomaly holdout | `1,108` | `655` | `0.5911552` |

## Key Decisions Taken From These Results

### Decision 1: the official headline baseline is `engineered_full`

Why:

- it is the strongest current model under the locked contract
- it is stable between validation and test
- it clearly beats the extracted-table comparison under the depth-2 learner

### Decision 2: the ablated benchmark must be reported beside the full model

Why:

- the full model still benefits from transaction-category shortcuts
- the ablation shows the result does not collapse when those features are
  removed, but it does drop materially

Operationally, that means the safest project reporting pattern is:

- state the `engineered_full` metric first
- immediately report the `engineered_no_transaction_categories` companion line

Useful retention numbers on the test split:

- AP retention: `0.5461`
- top `0.1%` precision retention: `0.6115`

### Decision 3: the anomaly holdout is diagnostic, not headline

Why:

- its class balance is drastically different from validation/test
- it is useful for stress-checking regime behavior, but not for primary model
  selection

## What These Results Mean

Strong signs:

- validation and test remain reasonably aligned
- the headline model is strong by PR-AUC and top-slice precision
- substantial signal survives the Transaction-Category Ablation

Important caution:

- some signal is still synthetic-generator-specific
- the full model's score should not be described as if it were a realistic
  production AML benchmark

## Canonical Supporting Files

- `results/training_methodology.md`
- `results/feature_diagnosis.md`
- `results/benchmark_table.csv`
- `data/7_modeling/gbdt_transaction_category_ablation/transaction_category_ablation_report.md`
