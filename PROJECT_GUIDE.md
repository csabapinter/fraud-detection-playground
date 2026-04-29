# Financial Fraud Playground


- This repository uses IBM's synthetic AMLworld `HI-Small` dataset to learn and experiment with fraud detection models. 
- Initial phase is about modeling the data with RDF, OWL, and SPARQL, but this is only for conceptual familiarity, later implementations don't rely on it. 
- The current pipeline takes the raw Kaggle files, preprocesses them into clean tabular inputs, converts those tables into an RDF bundle that can be queried locally, and materializes separate extracted and engineered feature tables for later modeling work.


## Project Framing

- Keep transaction-level detection as the main benchmark.
- Keep GBDT as the primary strong baseline and the current main modeling
  family.
- Treat `ratt_gbdt` as the current active research center of gravity:
  retrieval-augmented, pair-conditioned, and benchmarked against the locked
  tabular baseline.
- Treat the current GNN results as meaningful negative evidence about
  GraphSAGE fit.
- Only continue GNN work if we try a better-matched graph formulation:
  - edge-aware / relation-aware
  - pair-conditioned
  - temporal
  - hybrid graph-embeddings-plus-GBDT

## Dataset

Source dataset:

- Kaggle: [IBM Transactions for Anti Money Laundering (AML)](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
- IBM repository index: [IBM/AML-Data](https://github.com/IBM/AML-Data)

Download these three `HI-Small` files and place them in
`data/1_kaggle_download/`:

- `HI-Small_accounts.csv`
- `HI-Small_Trans.csv`
- `HI-Small_Patterns.txt`

Expected local input layout:

```text
data/
  1_kaggle_download/
    HI-Small_accounts.csv
    HI-Small_Trans.csv
    HI-Small_Patterns.txt
```

## Dependency

Current Python dependencies by phase:

- `rdflib` for preprocessing, RDF conversion, and the existing local query flow
- `torch` for the pair-conditioned control scripts and the current active
  `ratt_gbdt` modeling path
- `torch_geometric` for the graph message-passing GNN scripts

The scripts were developed and run locally with Python `3.9.6`.

## Environment Setup

Create a project-local virtual environment and install the minimal RDF/query
dependency:

```zsh
python3 -m venv .venv && source .venv/bin/activate && python -m pip install --upgrade pip && python -m pip install rdflib
```

In later shells, reactivate the environment with:

```zsh
source .venv/bin/activate
```

For the current active modeling path beyond the dependency-free baseline,
install a local PyTorch stack that matches your machine and Python version
before running the pair-conditioned or `ratt_gbdt` scripts.

For the GNN phase specifically, also install `torch_geometric` on top of that
PyTorch environment.

## Repository Layout

```text
data/
  1_kaggle_download/   raw Kaggle files
  2_preprocessed/      cleaned tabular outputs from step 1
  3_rdf/               generated RDF bundle from step 2
  3_rdf_subset/        optional smaller RDF export used for faster validation
  4_query_results/     optional CSV outputs from SPARQL queries
  5_features/          generated transaction and account feature tables
  6_engineered_features/ engineered transaction and account feature tables
  7_modeling/          baseline model artifacts and evaluation outputs
  8_graph_export/      generated GNN graph exports and debug graph artifacts
docs/                  extracted stable references for feature and baseline docs
results/               curated benchmark records and methodology notes
plan/                  planning docs, design contracts, and reference material
README.md              summary, navigation hub
PROJECT_GUIDE.md       long-form project reference and reproduction guide

scripts/
  1-11    preprocessing, RDF, feature export/engineering, tabular baseline
  12-21   graph export, graph controls, GNN, pair-conditioned graph side work
  22-29   retrieval index, `ratt_gbdt_v1`, official-full optimization
  30-52   exploratory `ratt_gbdt` tracks X1-X12 and follow-up diagnosis

queries/
  *.rq                 inspection and smoke-test queries
  motifs/              motif-oriented SPARQL queries
  connectivity/        graph connectivity and concentration queries
  context/             parameterized account/transaction context queries

rdf/
  ontology.ttl         frozen ontology source
  README.md            frozen RDF modeling and URI decisions

plan/
  *.pdf                longer-form planning/reference material
  gnn/README.md        locked GNN phase contract and sub-roadmap
  ratt_gbdt/README.md  original `ratt_gbdt_v1` contract
  ratt_gbdt/optimization_phase.md
  ratt_gbdt/exploratory_phase.md
```

Current documentation ownership:

- `docs/feature_export_engineering.md` owns the extracted feature-pipeline
  reference
- `docs/baseline_gbdt.md` owns the locked baseline-training reference
- `results/README.md` owns the official benchmark and reporting hub
- `plan/gnn/README.md` is the historical graph-planning contract
- `plan/ratt_gbdt/README.md` is the original `ratt_gbdt_v1` contract
- `plan/ratt_gbdt/optimization_phase.md` owns the bounded post-`v1`
  optimization record
- `plan/ratt_gbdt/exploratory_phase.md` owns the post-optimization exploration
  record through `X12`

## Workflow Overview

1. Preprocessing
   Converts the raw Kaggle files into structurally consistent tables. This
   fixes source-file quirks, creates stable transaction identifiers, and turns
   `Patterns.txt` into explicit tabular attempt data.

2. RDF conversion
   Reads the preprocessed tables and emits RDF files using the frozen ontology
   and URI rules. The large transaction table is written as gzipped N-Triples
   to keep the export scalable.

3. SPARQL querying
   Loads an RDF bundle into `rdflib`, runs a query from a `.rq` file, prints a
   small terminal preview, can optionally write the full result set as CSV, and
   supports simple bound parameters for context queries.

4. Transaction feature extraction
   Builds a time-safe transaction feature table directly from the preprocessed
   CSVs. Historical features are computed only from prior transactions after
   sorting the data by `(timestamp, row_number)`.

5. Account feature extraction
   Builds a descriptive full-history account summary table from the
   preprocessed accounts and transactions tables. The output is useful for
   inspection and later static node-feature experiments, but it is not
   transaction-time-safe by default.

6. Transaction feature engineering
   Refines the extracted transaction features into a separate engineered table.
   This stage adds derived transaction representations, cleans sentinel-style
   missingness handling, and classifies columns by role without replacing the
   earlier extracted artifacts.

7. Account feature engineering
   Refines the extracted account snapshot into a separate static,
   label-agnostic node-feature table for later account-graph work. This stage
   adds richer concentration, reciprocity, temporal-shape, and amount-shape
   summaries without assuming a final node-label definition.

8. Baseline training
   Trains the first transaction-level binary classifier under the locked
   training contract. The current implementation is a dependency-free
   gradient-boosted small-tree baseline over the engineered transaction table.

9. Graph export and GNN side track
   Materializes the first leak-safe account-graph export on a debug subset.
   The graph branch then runs graph-off controls, a GraphSAGE baseline, and a
   pair-conditioned edge-aware follow-up. These scripts now serve mainly as
   documented side evidence rather than the main project direction.

10. Pair-conditioned benchmark preparation
   Builds the benchmark-native pair-conditioned tables used by the later
   retrieval-augmented hybrid work and by the graph-side pair-conditioned
   experiments.

11. `ratt_gbdt_v1` core pipeline
   Builds a strictly historical retrieval index, trains a direct
   pair-conditioned retrieval-augmented scorer, then trains a GBDT stacker over
   engineered tabular features plus scorer outputs and retrieval summaries.

12. Official-full optimization
   Runs the bounded optimization and diagnosis cycle over the validated
   `ratt_gbdt_v1` family, including score-blend materialization, cold-start
   diagnosis, and the current official reporting policy.

13. Exploratory `ratt_gbdt` phases
   Runs the post-optimization exploration program across context combiners,
   ranking variants, history encoders, anchored gates, explicit routers,
   multi-expert variants, and the final constrained routing synthesis through
   `X12`.

14. Consolidation and confirmation
   Not yet implemented as code. The next honest phase is a clean finalist
   rewrite plus a genuinely new confirmation benchmark, not more broad
   same-window exploration.

## Step 1: Preprocessing

Run:

```zsh
source .venv/bin/activate
python scripts/1_preprocessing.py
```

Outputs written to `data/2_preprocessed/`:

- `accounts.csv`
- `transactions.csv`
- `attempts.csv`
- `attempt_transactions.csv`

Source quirks handled in this step:

- the raw accounts and transactions files format bank IDs differently, so a
  direct raw join is unreliable until the IDs are canonicalized
- the raw transaction CSV repeats the `Account` header name twice, so the
  source columns are ambiguous until they are renamed into explicit source and
  target account fields
- `HI-Small_Patterns.txt` is a block-structured text file, not a table, and it
  refers back to positive transactions by repeating raw CSV rows rather than by
  using explicit transaction identifiers

What happens in this step:

- bank IDs are canonicalized so the accounts and transactions tables join
  reliably
- the duplicated `Account` headers in the raw transaction file become
  `from_account_number` and `to_account_number`
- each transaction row gets a stable `tx_id`
- timestamps are rewritten into ISO-like strings
- `Patterns.txt` is parsed into an attempt-level table and an
  attempt-to-transaction membership table

This step is intentionally lossless with respect to the dataset content:

- raw files are not modified
- rows are not dropped
- self-loops and `Reinvestment` rows are kept

## Step 2: RDF Conversion

Run the full export:

```zsh
source .venv/bin/activate
python scripts/2_rdf_conversion.py
```

Optional fast subset run:

```zsh
source .venv/bin/activate
python scripts/2_rdf_conversion.py --output-dir data/3_rdf_subset --transaction-limit 200000
```

Default outputs written to `data/3_rdf/`:

- `ontology.ttl`
- `reference.ttl`
- `accounts.ttl`
- `patterns.ttl`
- `transactions.nt.gz`

What happens in this step:

- the frozen ontology from `rdf/ontology.ttl` is copied into the output bundle
- resources are minted with `fd:` prefixes backed by `tag:fd,2026:`
- banks, accounts, entities, attempts, and reference concepts are written as
  Turtle
- transactions are streamed into gzipped N-Triples
- the generated RDF is validated by parsing it back with `rdflib`

## RDF Modeling Notes

- `rdf/ontology.ttl` is the frozen ontology source used by the exporter.
- `data/3_rdf/ontology.ttl` is a copied snapshot of that ontology inside a
  generated RDF bundle.
- Transactions are modeled as first-class resources because they carry
  timestamp, amount, currency, payment format, and laundering-label data.
- Attempt membership is modeled through an intermediate `AttemptStep` resource
  because the relationship has its own attribute: `position_in_attempt`.
- The RDF export deliberately materializes both account links and bank links on
  each transaction, even though bank membership is derivable through accounts,
  because that redundancy makes SPARQL queries much simpler.
- The project uses `fd:` as the visible Turtle prefix and `tag:fd,2026:` as
  the underlying namespace.

## Validation Checks

The preprocessing step should preserve these counts:

- accounts: `518581`
- transactions: `5078345`
- positive transactions: `5177`
- attempts: `370`
- attempt transactions: `3209`

The full RDF export currently yields:

- `370` laundering attempts in `patterns.ttl`
- `3209` attempt steps in `patterns.ttl`
- `8` pattern types used
- `76175175` transaction triples in `transactions.nt.gz`

That last number comes from `5078345` transactions x `15` triples per
transaction.

The full transaction feature export currently yields:

- `5078345` feature rows in `transaction_features.csv`

That matches the number of source transactions exactly, because the feature
table is one row per transaction.

The full account feature export currently yields:

- `518581` feature rows in `account_features.csv`

That matches the number of source accounts exactly, because the account
feature table preserves one row per preprocessed account.

The full engineered transaction feature export currently yields:

- `5078345` feature rows in `transaction_features_engineered.csv`

That matches the number of extracted transaction feature rows exactly, because
the engineering step preserves one row per extracted transaction.

The full engineered account feature export currently yields:

- `518581` feature rows in `account_features_engineered.csv`

That matches the number of extracted account feature rows exactly, because the
engineering step preserves one row per extracted account.

## Important Dataset Caveats

- `HI-Small_Patterns.txt` is partial motif annotation, not the full laundering
  label source. It only covers a subset of the positive transactions.
- AMLworld `HI-Small` is a synthetic dataset, so its structures and labels are
  useful for experimentation but still reflect generator assumptions rather
  than a real institution's production data.

## Step 3: SPARQL Querying

The query runner defaults to `data/3_rdf_subset/`. If the optional subset
export from Step 2 was not created, either run it first or pass
`--bundle data/3_rdf` explicitly.

Run a query against the default subset RDF bundle:

```zsh
source .venv/bin/activate
python scripts/3_run_sparql.py --query queries/01_smoke_test_counts.rq
```

Write the full SELECT result to CSV:

```zsh
source .venv/bin/activate
python scripts/3_run_sparql.py --query queries/02_pattern_type_counts.rq --save-csv
```

Run against the full RDF bundle instead of the subset:

```zsh
source .venv/bin/activate
python scripts/3_run_sparql.py --bundle data/3_rdf --query queries/03_laundering_by_payment_format.rq
```

Run a parameterized context query:

```zsh
source .venv/bin/activate
python scripts/3_run_sparql.py --query queries/context/31_transaction_context.rq --param tx_id=HI-Small-1
```

Included inspection queries:

- `queries/01_smoke_test_counts.rq`
- `queries/02_pattern_type_counts.rq`
- `queries/03_laundering_by_payment_format.rq`
- `queries/04_cross_bank_vs_same_bank.rq`
- `queries/05_first_attempt_steps.rq`
- `queries/06_currency_or_amount_mismatch_examples.rq`

Fraud-oriented query packs:

- `queries/motifs/11_attempt_sizes.rq`
- `queries/motifs/12_fan_out_candidates.rq`
- `queries/motifs/13_fan_in_candidates.rq`
- `queries/connectivity/21_account_degree_summary.rq`
- `queries/connectivity/22_cross_bank_corridors.rq`
- `queries/connectivity/23_laundering_exposed_accounts.rq`
- `queries/context/31_transaction_context.rq`
- `queries/context/32_account_context.rq`

Important note:

- the query runner defaults to `data/3_rdf_subset/` because loading the full
  RDF bundle into one in-memory `rdflib` graph is much heavier
- the subset bundle keeps the full `accounts.ttl` catalog, so account, bank,
  and entity counts can still reflect the full preprocessed account universe
- `transactions.nt.gz` is transaction-limited in subset mode, and `patterns.ttl`
  is filtered down to attempts whose transactions survived that cut
- current query results are therefore only partially subset-level by default:
  transaction-heavy and attempt-heavy queries are truncated, while queries
  driven mainly by the full account catalog can still return full-dataset
  counts

Temporary caveat:

- if the query workflow is later moved to a fuller or more scalable backend,
  this section should be updated because the "subset by default" limitation may
  no longer apply

Parameter support:

- repeated `--param name=value` flags become pre-bound SPARQL variables
- this is mainly intended for context queries such as transaction or account
  lookups

## Modeling Data Flow And Baseline Reference

The detailed owner docs for the feature pipeline and the baseline training
contract now live outside this file.

Canonical owners:

- `docs/feature_export_engineering.md`
- `docs/baseline_gbdt.md`
- `results/README.md`

This file keeps only the project-level summary needed to understand how the
modeling stages fit together.

### Modeling Tables

Current main modeling artifacts:

- `data/5_features/transaction_features.csv`
  - extracted, transaction-level, time-safe base table
- `data/6_engineered_features/transaction_features_engineered.csv`
  - engineered, transaction-level, time-safe main training table
- `data/5_features/account_features.csv`
  - descriptive full-history account snapshot
- `data/6_engineered_features/account_features_engineered.csv`
  - broader static account node-feature warehouse for later graph work

Important distinction:

- transaction feature tables are the training-safe transaction-time artifacts
- account feature tables are descriptive/static by default and should not be
  treated as transaction-time-safe model inputs unless rebuilt in a cutoff-safe
  form

### Feature-Pipeline Summary

High-level feature design contract:

- feature extraction builds deterministic base tables from the preprocessed
  data
- feature engineering refines those tables without replacing the extracted
  artifacts
- model-input transformation belongs later in learner-specific code
- historical summaries are point-in-time safe and use `(timestamp, row_number)`
  ordering
- RDF/SPARQL artifacts and `Patterns.txt` membership are diagnostic context,
  not primary model-input features

### Baseline Summary

High-level baseline contract:

- task: transaction-level binary classification
- label: `is_laundering`
- main table: `transaction_features_engineered.csv`
- extracted-table comparison remains a canonical companion benchmark
- raw identity columns stay forbidden as direct model inputs
- locked split:
  - train `2022-09-01` through `2022-09-06`
  - validation `2022-09-07` through `2022-09-08`
  - test `2022-09-09` through `2022-09-10`
  - anomaly holdout `2022-09-11` through `2022-09-18`
- primary ranking metric: average precision / PR-AUC

Use the owner docs above for:

- exact commands for scripts `4` through `11`
- full feature-scope rules
- full allow/deny training contract
- baseline ablation and diagnosis workflow

## Current Status

Completed:

- dataset selection and initial structural analysis
- preprocessing pipeline
- frozen ontology and URI rules
- RDF conversion pipeline
- subset and full RDF export runs
- starter and fraud-oriented SPARQL query workflow
- optional CSV export for query results
- transaction feature-extraction pipeline with subset and full exports
- account feature-extraction pipeline with subset and full descriptive exports
- separate transaction feature-engineering pipeline with subset and full
  engineered exports
- separate account feature-engineering pipeline with subset and full
  engineered exports
- first transaction-baseline training pipeline with fixed split and feature
  contract logic
- documented non-GNN baseline benchmark set, ablations, and model diagnosis
- graph-export, graph-off, and GNN exploratory scripts plus follow-up diagnosis
  are in place; they currently serve as exploratory evidence, not as the
  project headline direction
- official-full `ratt_gbdt` hybrid comparison and diagnosis, with a calibrated
  retrieval-plus-GBDT score blend that beats `engineered_full` on test AP,
  ROC-AUC, top `0.1%` precision, and `F1@0.5`; its main documented tradeoff is
  a narrow cold-start AP decline versus the previous stacker-only parent
- post-optimization `ratt_gbdt` exploration has been carried through `X12`
  with dedicated scripts and artifact bundles
- the current exploratory frontier is the anchored same-pair history gate:
  `core_history_set_gate_x3_current`
- the final bounded synthesis attempt `X12` did not produce a new frontier,
  which now makes consolidation and clean confirmation planning the most honest
  next phase

Not yet implemented:

- SHACL constraints
- clean finalist rewrite after the exploratory `ratt_gbdt` phase
- clean confirmation benchmark for post-optimization `ratt_gbdt` finalists

## Roadmap

Planned prediction task:

- transaction-level laundering prediction

Already done:

- raw AMLworld `HI-Small` inputs have been preprocessed into stable tabular
  outputs
- the preprocessed tables have been converted into a local RDF bundle with a
  frozen ontology and URI scheme
- the SPARQL layer now includes both inspection queries and fraud-oriented
  motif, connectivity, and context queries
- a first time-safe transaction feature-extraction pipeline is in place
- a descriptive full-history account feature snapshot is in place for
  inspection and future static node features
- a separate engineered transaction feature table is in place without
  replacing the extracted transaction features
- a separate engineered account feature table is in place for future static
  account-graph experiments without replacing the extracted account snapshot
- a first dependency-free baseline training script is in place for the
  transaction-level prediction task
- a documented canonical non-GNN baseline benchmark set is in place, including
  the full engineered model, the extracted-table comparison, the
  Transaction-Category Ablation benchmark, and feature-diagnosis outputs
- an official-full retrieval-augmented hybrid comparison is in place, and the
  current canonical calibrated `ratt_gbdt` score blend beats
  `engineered_full` on test AP, ROC-AUC, top `0.1%` precision, and `F1@0.5`
  under the locked split while retaining written failure-mode diagnostics,
  including a focused cold-start tradeoff review
- the broader exploratory `ratt_gbdt` program is also in place through `X12`;
  its strongest branch beats the official canonical line on the seen benchmark,
  but remains non-canonical under the current reporting policy
- current reporting policy is conservative:
  - effective from the current optimization step onward for future iterations
  - the calibrated probability blend remains the official canonical line
  - the stronger frozen-zscore `w050` branch is kept as an internal
    non-canonical candidate pending a genuinely new confirmation benchmark
- current official-full test headline: calibrated `ratt_gbdt` AP `0.4903`,
  top `0.1%` precision `0.5029`, and `F1@0.5` `0.5246`, versus
  `engineered_full` AP `0.4379`, top `0.1%` precision `0.4623`, and
  `F1@0.5` `0.3117`
- current exploratory frontier after the full `X1`-`X12` program:
  anchored same-pair history gate `core_history_set_gate_x3_current`
  with AP `0.5427`, top `0.1%` precision `0.5713`, and `F1@0.5` `0.5641`

Current forward-looking modeling plan:

1. Treat broad same-window exploration as complete for the current router
   family.
   - `X12` was the intended final synthesis attempt
   - it did not replace the current frontier
2. Keep official reporting frozen at the declared canonical line:
   - official canonical line remains calibrated probability-blend `w090`
   - stronger exploratory branches remain non-canonical until a clean
     confirmation path exists
3. Carry the current finalist picture into a clean rewrite:
   - exploratory frontier: X3 anchor-gate `core_history_set_gate_x3_current`
   - strongest AP-oriented Pareto branch: X5 `scores_with_gaps`
   - strongest explicit-router approximation: X8 `dual_signed_gap`
   - strongest recency-aware gate branch: X9
     `core_history_set_gate_x9_recency_stats`
   - strongest narrow X2-informed gate branch: X10
     `core_history_set_gate_x10_x2_support_gap_router`
   - strongest pair-active-oriented supporting branch: X11
     `core_history_recent_old_set_gate_x3`
4. After the clean rewrite, open a genuinely new confirmation benchmark and
   only then decide whether the current exploratory frontier deserves promotion.

Current forward-looking docs:

- `plan/ratt_gbdt/exploratory_phase.md`
- `plan/ratt_gbdt/optimization_phase.md`
- `results/ratt_gbdt_official_full.md`

Historical graph-planning reference:

- `plan/gnn/README.md`
