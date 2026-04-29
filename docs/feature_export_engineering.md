# Feature Export and Engineering

>
> This document is the owner of the detailed feature export and engineering
> documentation.

## Step 4: Transaction Feature Extraction

Run the full transaction feature export:

```zsh
source .venv/bin/activate
python scripts/4_extract_transaction_features.py
```

Run a bounded validation export first:

```zsh
source .venv/bin/activate
python scripts/4_extract_transaction_features.py --output data/5_features/transaction_features_subset.csv --transaction-limit 200000
```

Default output written to `data/5_features/`:

- `transaction_features.csv`

What happens in this step:

- the preprocessed transaction file is not globally ordered by time, so the
  script first needs a way to reorder all `5078345` transactions before
  computing time-safe historical features
- to do that, the script loads the transaction CSV into a temporary local
  SQLite database, sorts rows by `(timestamp, row_number)`, streams them back in
  that order, computes the feature rows, and then discards the temporary
  database
- one feature row is written per transaction
- the current transaction's direct attributes are kept as features
- historical source-account, target-account, and bank-pair features are built
  only from prior transactions
- the current implementation intentionally avoids label-derived features and
  heavier multi-hop graph aggregation

Current implementation scope:

- `transaction_features.csv` is implemented
- `account_features.csv` is implemented as a descriptive full-history snapshot

## Step 5: Account Feature Extraction

Run the full account feature export:

```zsh
source .venv/bin/activate
python scripts/5_extract_account_features.py
```

Run a bounded validation export first:

```zsh
source .venv/bin/activate
python scripts/5_extract_account_features.py --output data/5_features/account_features_subset.csv --transaction-limit 200000
```

Default output written to `data/5_features/`:

- `account_features.csv`

What happens in this step:

- the script preserves the full account table cardinality and writes one
  descriptive feature row per preprocessed account
- it loads both `accounts.csv` and `transactions.csv` into a temporary local
  SQLite database so multi-million-row aggregations and distinct counts can be
  computed without forcing the full grouping state into Python memory
- outbound, inbound, self-loop, counterparty-diversity, bank-diversity,
  payment-format-diversity, currency-diversity, and activity-span summaries
  are aggregated per account
- the temporary SQLite database is discarded when the script finishes

Current implementation scope:

- `transaction_features.csv` is implemented as the time-safe transaction-level
  training table
- `account_features.csv` is implemented as a descriptive full-history account
  snapshot that is useful for inspection and future static node features, but
  not transaction-time-safe by default

## Step 6: Transaction Feature Engineering

Run the full engineered export:

```zsh
source .venv/bin/activate
python scripts/6_engineer_transaction_features.py
```

Run a bounded validation export first:

```zsh
source .venv/bin/activate
python scripts/6_engineer_transaction_features.py --output data/6_engineered_features/transaction_features_engineered_subset.csv --transaction-limit 200000
```

Default output written to `data/6_engineered_features/`:

- `transaction_features_engineered.csv`

Purpose:

- keep feature extraction and feature engineering as separate, reproducible
  stages
- preserve the extracted feature tables exactly as they are
- create a new engineered transaction table rather than replacing
  `transaction_features.csv`
- improve the semantic quality of the transaction representation before any
  later model-specific transformations

What happens in this step:

- the script reads the extracted `transaction_features.csv` directly and keeps
  the engineered table in the same chronological `(timestamp, row_number)`
  order
- it validates that the extracted transaction feature table is still monotonic
  in `(timestamp, row_number)` before building any new historical summaries
- it carries the extracted columns forward so the engineered table remains wide
  and self-contained
- it replaces the old `-1` recency sentinel style with explicit prior-
  availability flags plus cleaned numeric recency columns
- it adds exact source-target account-pair history features
- it adds prior distinct-counterparty and prior distinct-bank counts for source
  and target accounts
- it adds relative amount ratios against prior source, target, bank-pair, and
  exact account-pair averages
- it adds fraction-style behavior summaries such as prior cross-bank
  fractions, self-loop fractions, same-format fractions, same-currency
  fractions, and counterparty-reuse fractions

Current implementation scope:

- the engineered output is transaction-focused
- account feature engineering is intentionally handled as a separate static
  node-feature stage, because the account table is aimed at later account-
  graph experiments rather than transaction-time scoring
- `account_features.csv` is intentionally not joined into the engineered
  transaction table, because the current account snapshot is not
  transaction-time-safe by default
- model-input transformations such as scaling, clipping, one-hot encoding,
  PCA, or whitening still belong to a later learner-specific stage

## Step 7: Account Feature Engineering

Run the full engineered export:

```zsh
source .venv/bin/activate
python scripts/7_engineer_account_features.py
```

Run a bounded validation export first:

```zsh
source .venv/bin/activate
python scripts/7_engineer_account_features.py --base-features data/5_features/account_features_subset.csv --output data/6_engineered_features/account_features_engineered_subset.csv --transaction-limit 200000
```

Default output written to `data/6_engineered_features/`:

- `account_features_engineered.csv`

Purpose:

- keep extracted and engineered account features as separate, reproducible
  stages
- preserve the descriptive extracted account snapshot exactly as it is
- create a broader static node-feature table without assuming a final
  account-label definition
- prepare a label-agnostic account representation for later account-graph work
  such as semi-supervised node classification

What happens in this step:

- the script carries the extracted `account_features.csv` columns forward so
  the engineered table remains wide and self-contained
- it loads the extracted account snapshot and the preprocessed transaction
  history into a temporary local SQLite database
- it computes broader node-level summaries such as reciprocal-counterparty
  counts, counterparty and bank concentration measures, top-share metrics,
  busiest-day and busiest-hour shares, interarrival statistics, and amount-
  shape features
- it keeps the account view static and full-history by design, because this
  stage is intended for later node-level account experiments rather than
  transaction-time scoring
- it discards the temporary SQLite database when the script finishes

Current implementation scope:

- the engineered output is static and label-agnostic; it does not use
  laundering labels or `Patterns.txt` membership as account features
- the account-engineering stage is intended to stay open to multiple future
  derived account-label definitions rather than baking one in now
- if these account-engineered features are later reused in a time-aware
  transaction task, they should be rebuilt in a cutoff-aware form rather than
  joined in directly
- model-input transformations such as scaling, clipping, one-hot encoding,
  PCA, or whitening still belong to a later learner-specific stage

Account feature-engineering decisions:

- the target downstream use case is future static account-graph work, such as
  semi-supervised node classification, rather than transaction-time scoring
- a static full-history account snapshot is therefore acceptable in this stage
- the later account graph is assumed to be account-centric and directed, so
  node features should capture both behavioral role and local structural shape
- the engineered account table should stay broad but clean: wide enough to
  support multiple future derived account-label definitions, but still free of
  label-derived features
- laundering labels, laundering exposure counts, and `Patterns.txt`
  membership are intentionally excluded from account features so the node
  representation stays open to later supervision choices
- the engineered account table is a new artifact and does not replace either
  the extracted account snapshot or the transaction feature tables

Carried-forward extracted account columns:

- metadata and ownership:
  `bank_id`, `bank_name`, `account_number`, `entity_id`, `entity_name`,
  `entity_type`
- basic usage and activity:
  `used_in_transactions`, `total_incident_tx_count`, `outbound_tx_count`,
  `inbound_tx_count`, `self_loop_tx_count`
- amount summaries:
  `outbound_total_amount_paid`, `outbound_avg_amount_paid`,
  `outbound_max_amount_paid`, `inbound_total_amount_received`,
  `inbound_avg_amount_received`, `inbound_max_amount_received`
- counterparty and bank diversity:
  `distinct_outbound_counterparty_count`,
  `distinct_inbound_counterparty_count`, `distinct_outbound_bank_count`,
  `distinct_inbound_bank_count`, `outbound_cross_bank_count`,
  `inbound_cross_bank_count`
- payment and currency diversity:
  `outbound_payment_format_diversity`, `inbound_payment_format_diversity`,
  `outbound_payment_currency_diversity`,
  `inbound_receiving_currency_diversity`
- observed activity span:
  `first_seen_timestamp`, `last_seen_timestamp`, `active_day_count`

Added engineered account features:

- neighborhood breadth and flow balance:
  `total_counterparty_count`, `total_bank_count`, `outbound_tx_fraction`,
  `inbound_tx_fraction`, `outbound_to_inbound_tx_ratio`,
  `outbound_to_inbound_amount_ratio`, `net_amount_flow`,
  `absolute_net_amount_flow`, `avg_outbound_to_inbound_amount_ratio`,
  `cross_bank_tx_fraction`, `self_loop_tx_fraction`, `tx_per_active_day`,
  `active_span_days`
- normalized diversity:
  `outbound_counterparties_per_tx`, `inbound_counterparties_per_tx`,
  `total_counterparties_per_tx`, `outbound_banks_per_tx`,
  `inbound_banks_per_tx`, `total_banks_per_tx`
- reciprocity and local graph role:
  `reciprocal_counterparty_count`, `reciprocal_counterparty_fraction`
- counterparty concentration:
  `outbound_top_counterparty_share`, `inbound_top_counterparty_share`,
  `outbound_counterparty_hhi`, `inbound_counterparty_hhi`,
  `outbound_repeat_counterparty_tx_fraction`,
  `inbound_repeat_counterparty_tx_fraction`,
  `outbound_one_off_counterparty_share`,
  `inbound_one_off_counterparty_share`
- bank, payment-format, and currency concentration:
  `outbound_top_bank_share`, `inbound_top_bank_share`,
  `outbound_bank_hhi`, `inbound_bank_hhi`,
  `outbound_top_payment_format_share`,
  `inbound_top_payment_format_share`,
  `outbound_top_currency_share`, `inbound_top_currency_share`
- temporal shape:
  `incident_busiest_day_share`, `incident_busiest_hour_share`,
  `incident_mean_interarrival_seconds`,
  `incident_std_interarrival_seconds`
- amount-shape features:
  `outbound_amount_coefficient_of_variation`,
  `inbound_amount_coefficient_of_variation`,
  `outbound_max_to_avg_amount_ratio`,
  `inbound_max_to_avg_amount_ratio`

## Feature Vector Creation

Purpose:

- the feature-extraction step is the bridge between the RDF/SPARQL layer and
  later ML or GNN experiments
- the first target is a transaction-level feature table, because the prediction
  task is transaction-level laundering prediction

Working separation of stages:

- feature extraction builds faithful, time-safe base tables from the
  preprocessed data
- feature engineering refines those extracted tables into a better semantic
  representation without replacing the extracted artifacts
- model-input transformation happens later and is learner-specific; this is
  where scaling, clipping, one-hot encoding, PCA, whitening, and similar
  transformations belong

Current outputs:

- `transaction_features.csv`: one row per transaction, including the target
  laundering label and feature columns; this is the current implemented output
- `account_features.csv`: one row per account, intended mainly for reusable
  account summaries and later node-level GNN features; this is currently
  implemented as a descriptive full-history snapshot
- `transaction_features_engineered.csv`: one row per transaction, carrying the
  extracted columns forward and adding engineered transaction-only features in
  a separate output table
- `account_features_engineered.csv`: one row per account, carrying the
  extracted account snapshot forward and adding broader static node features in
  a separate output table

Short-term vs longer-term graph assumption:

- short term, the project assumes a simpler static or cutoff-based graph view
  rather than a temporal/dynamic GNN
- this means feature construction should currently be designed around
  transaction-time or cutoff-time availability rules, not around future-aware
  sequence models
- longer term, a temporal/dynamic graph is still in scope as a more advanced
  direction once the simpler feature and baseline pipeline is stable

Working design decisions:

- the default prediction assumption is transaction-time scoring
- for a transaction at time `t`, training features may use the transaction
  itself and prior graph history, but not transactions that occur after the
  decision point
- because AMLworld timestamps only have minute precision, `row_number` should
  be used as a deterministic tiebreaker when multiple transactions share the
  same timestamp
- in practice, historical aggregates should therefore be built from rows where
  `timestamp < current_timestamp`, plus rows at the same timestamp only when
  their `row_number` is smaller than the current transaction's row number
- the current transaction's own attributes remain valid direct features; the
  restriction only applies to historical aggregates and neighborhood summaries

Feature-scope policy for v1:

- start with multi-scale but still local features
- first include transaction-local attributes
- then add source/target account history summaries
- then add bank/corridor summaries
- only after that add selected motif-style graph summaries
- avoid broad global aggregates in the first version, because they are harder
  to justify operationally and easier to overfit on synthetic structure

Transaction-feature policy:

- `transaction_features.csv` is the first implementation target because it
  matches the prediction target directly
- source-account and target-account summaries should appear there as separate
  columns rather than as a collapsed generic "account context"
- the first transaction feature set should stay interpretable and avoid
  aggressive multi-hop aggregation

Account-feature policy:

- account features serve two roles:
  - reusable summaries that can be joined into transaction-level examples
  - future node features for a GNN built over accounts and transactions
- account features used for transaction-time prediction must follow the same
  time-safety rule as transaction features: they may summarize only information
  available up to the decision point
- a single static full-history `account_features.csv` is acceptable as a
  descriptive or retrospective artifact, but it should not be treated as
  training-safe by default
- if `account_features.csv` is later used for model training, it should either
  be tied to a documented cutoff time or be generated in a transaction-aware
  manner
- under the current short-term static/cutoff-based assumption, account
  features used inside time-aware transaction tasks should be built as
  cutoff-aware summaries rather than as temporal sequences
- for future static account-graph experiments, a full-history engineered
  account table is acceptable as long as it remains label-agnostic
- account features should remain label-free in v1; laundering-label exposure is
  useful diagnostically, but should not be included as a training feature
- the engineered account table is intentionally broad and reusable, so later
  account-label definitions can be chosen without having to redesign the node
  representation from scratch

Current methodological differences across the feature tables:

- `transaction_features.csv` is prediction-oriented: it is built in
  chronological `(timestamp, row_number)` order, writes one row per
  transaction, and computes historical aggregates from prior transactions only
- `transaction_features.csv` includes the target label `is_laundering`, because
  the table is intended to be the first baseline-ready modeling artifact
- `transaction_features_engineered.csv` remains time-safe because it is built
  from the already ordered extracted transaction table and only adds new
  transaction-local or prior-history summaries
- `account_features.csv` is description-oriented: it preserves one row per
  preprocessed account and summarizes the loaded transaction history as a
  static snapshot
- `account_features.csv` is not transaction-time-safe by default, because its
  aggregates are computed over the loaded history rather than being rebuilt at
  each transaction decision point
- `account_features_engineered.csv` is also static by design, but it expands
  the account representation into a broader label-agnostic node-feature
  warehouse for later account-graph experiments
- transaction subset runs are meant as smaller chronological validation exports,
  while account subset runs are only partial static snapshots over the loaded
  transaction slice
- if account features are later used as training inputs, they should be rebuilt
  as cutoff-aware or transaction-aware account summaries rather than reused
  from the current full-history snapshot

Training-safe vs diagnostic-only information:

- training-safe features should be label-free and time-safe
- training-safe features may use raw transaction attributes, prior account
  behavior, prior bank/corridor activity, and prior structural summaries
- diagnostic-only information includes `Patterns.txt` membership, pattern type,
  or any feature that directly or indirectly uses laundering labels
- diagnostic-only information is useful for analysis and validation, but should
  not be used as model input features

Amount-feature policy:

- the raw transaction amount is kept, but it should not be treated as the main
  signal by itself
- amount features should be interpreted in context, not only as absolute values
- likely useful amount features include transformed values such as `log(amount)`
  plus relative or structural context such as repeated amounts, near-round
  values, and deviations from an account's prior behavior
- hardcoded regulatory-threshold logic should not be assumed in v1 unless the
  threshold is clearly justified and documented

Known caveats for feature extraction:

- synthetic-data artifacts can make some features look stronger than they would
  on real institution data
- full-graph feature extraction may be much heavier than subset-level SPARQL
  experimentation, so the first implementation should still be validated on a
  manageable slice before scaling up
- evaluation design is not fixed yet, so the feature layer should stay as
  split-agnostic and deterministic as possible
- account-level summaries are especially easy to leak if they are computed once
  over the full history and then reused for earlier transactions
- if the project later moves to a temporal/dynamic GNN, this section should be
  revisited because some account features may be better represented as time-
  indexed sequences or rolling states instead of static summaries
