# GNN Phase Contract

This document records the agreed design contract for the first GNN phase.

It exists so the project can move from the tabular baseline into graph modeling
without losing discipline about prediction scope, leakage rules, benchmark
comparability, or evaluation standards.

This is a planning and commitment document, not a results document. Completed
graph runs and benchmark summaries should later live under `results/` and
`data/7_modeling/` or a future graph-model artifact directory.

## Relationship To The Current Baseline

The graph phase does not replace the current tabular baseline. It builds on it.

The non-GNN baseline already established:

- the prediction unit: transaction-level laundering prediction
- the chronological split policy
- the core evaluation metrics
- the need for a stricter no-transaction-categories companion benchmark

The first GNN phase should therefore answer a narrower question:

- can graph structure and graph-derived context improve on or complement the
  current transaction-level tabular baseline under the same evaluation
  discipline?

## GNN Sub-Roadmap

The agreed sub-roadmap for the first GNN phase is:

1. Write and honor `graph_contract_v1`.
   Define the prediction unit, graph schema, feature policy, split logic,
   leakage rules, and benchmark names before training begins.
2. Build `graph_export_v1`.
   Export graph-ready artifacts plus a debug subset and a manifest that records
   how the graph was built.
3. Train one canonical first GNN.
   Do not branch into several graph models immediately.
4. Run the mandatory graph controls and ablations.
   At minimum this includes a graph-off control and a
   no-transaction-categories companion benchmark.
5. Diagnose whether the graph is helping for the right reasons.
   Check whether the learned signal appears to come from neighborhood structure
   and point-in-time behavior rather than from obvious shortcuts.
6. Only after that, consider a richer heterograph or a temporal GNN.

## Locked Carry-Over Decisions

These carry directly from the tabular baseline and should remain fixed unless a
later phase deliberately opens them back up:

- prediction unit remains transaction-level
- supervised label remains `is_laundering`
- validation/test/anomaly-holdout date ranges remain unchanged
- headline metrics remain PR-AUC, ROC-AUC, and top alert-rate precision/recall
- raw identity columns remain forbidden as direct model features
- the no-transaction-categories companion benchmark remains mandatory

## Implementation Choice Already Locked

One implementation-level choice has now also been locked:

- training library: `PyTorch` with `PyTorch Geometric`

Reason:

- it is the most standard and pragmatic path for the agreed first GraphSAGE
  baseline, especially once neighbor-sampled full-scale runs begin

## Decision Record

This section records the main GNN design decisions, including alternatives that
were considered and why they were not chosen for the first graph phase.

### 1. Prediction Unit

Locked choice:

- transaction-level classification

Alternatives considered:

- account-level node classification
- attempt-level or pattern-level classification

Tradeoffs:

- transaction-level classification matches the current label, the current
  baseline, and the strongest already-implemented features
- account-level prediction is graph-native, but it changes the project
  question and complicates direct comparison to the existing baseline
- attempt-level prediction is interesting for motif work, but the repository is
  not yet mature enough around attempt supervision for it to be the first graph
  task

Reason for the choice:

- it preserves continuity with the existing benchmark and makes graph vs
  non-graph comparison straightforward

### 2. Graph Schema

Locked choice:

- account-only graph, with a transaction classifier built on top of the source
  account embedding, target account embedding, and current transaction features

Alternatives considered:

- account-plus-transaction heterograph
- bank-plus-account-plus-transaction heterograph

Tradeoffs:

- an account-only graph is simpler, cheaper, and easier to keep leak-safe
- a heterograph with transaction nodes is more expressive, but much easier to
  contaminate with future information and substantially harder to debug
- adding banks as first-class nodes may eventually help, but it is too much
  schema complexity for the first graph baseline

Reason for the choice:

- it is the cleanest first test of whether neighborhood information around
  accounts adds value beyond the tabular transaction features

### 3. Edge Construction

Locked choice:

- directed collapsed account-pair edges with historical aggregate attributes

Alternatives considered:

- one edge per historical transaction as a multigraph
- undirected collapsed account-pair edges

Tradeoffs:

- collapsed directed edges preserve sender/receiver asymmetry while keeping the
  graph tractable
- one edge per transaction is richer but pushes the project toward a temporal
  event graph immediately
- undirected edges are simpler, but they throw away directionality that is
  materially important in payments data

Reason for the choice:

- it strikes the best balance between fidelity and tractability for the first
  graph export

### 4. Time Handling

Locked choice:

- cumulative-by-day graph snapshots, built only from history available before
  the scored day

Alternatives considered:

- one frozen graph per split
- fully temporal event graph / temporal GNN

Tradeoffs:

- one frozen graph per split is simpler, but it wastes useful within-split
  history and is too blunt for transaction-time scoring
- cumulative-by-day snapshots preserve the main time-safety constraint while
  staying much simpler than temporal event modeling
- a temporal event graph is the most faithful representation, but it adds a
  large amount of engineering and leakage-debugging complexity too early

Reason for the choice:

- it is the best middle ground between realism and operational simplicity

### 5. Allowed Node Features

Locked choice:

- use safe static account attributes plus rebuilt cutoff-safe account-history
  features per snapshot

Alternatives considered:

- reuse `account_features_engineered.csv` directly
- use only raw/static account attributes

Tradeoffs:

- reusing the current account feature tables directly would be conceptually
  wrong because those tables are descriptive full-history snapshots rather than
  point-in-time-safe GNN inputs
- using only static attributes is safe, but likely too weak to test the graph
  phase fairly
- rebuilding cutoff-safe account-history features is more work, but it aligns
  the graph phase with the same time-safety standard used in the tabular phase

Reason for the choice:

- the first graph phase should be cleaner rather than faster

### 6. Raw IDs As Features

Locked choice:

- account IDs and bank IDs may define graph structure, but they may not be fed
  to the model as direct features

Alternatives considered:

- direct learned embeddings for raw IDs

Tradeoffs:

- learned ID embeddings can improve benchmark scores, but they also turn the
  model toward memorization and weaken comparability with the tabular contract

Reason for the choice:

- the first graph phase should reward structural and behavioral learning, not
  identity memorization

### 7. Prediction Head Inputs

Locked choice:

- source embedding, target embedding, and current transaction features

Alternatives considered:

- source embedding and target embedding only
- source embedding, target embedding, current transaction features, and
  explicit pair-level features

Tradeoffs:

- embeddings only would underuse the strong transaction-local features the
  repository already has
- adding pair-level features can be powerful, but only if those features are
  rebuilt strictly at the correct cutoff time
- combining the two node embeddings with the current transaction features gives
  a clean and strong first graph baseline without overloading the first model

Reason for the choice:

- it is the minimum design that fairly tests graph context without discarding
  the proven transaction feature signal

### 8. First GNN Model

Locked choice:

- 2-layer GraphSAGE on the account graph

Recommended first-model defaults:

- `2` GraphSAGE layers
- hidden size `128`
- mean aggregation
- dropout `0.2`
- weighted binary cross-entropy for the transaction classifier

Alternatives considered:

- GAT
- graph transformers or more complex heterogeneous models
- temporal GNN families such as TGAT or TGN

Tradeoffs:

- GraphSAGE is simple, scalable, and standard enough to serve as the first
  graph baseline
- GAT is more expensive and is not clearly the best first choice here
- graph transformers and temporal GNNs are more ambitious, but they increase
  complexity before the graph contract itself has been validated

Reason for the choice:

- it is the lowest-complexity model that can still test whether neighborhood
  aggregation helps the transaction task

### 9. Training Mechanics

Locked choice:

- full-batch training on the debug subset
- neighbor-sampled mini-batch training for full-scale runs

Alternatives considered:

- full-batch training for everything
- cluster or GraphSAINT-style training from the start

Tradeoffs:

- full-batch is excellent for debugging but is not the right default for the
  full dataset
- neighbor sampling is the most practical default for real graph scale
- cluster-based strategies may eventually help, but they add another design
  layer before the base graph pipeline exists

Reason for the choice:

- it keeps the first graph phase simple without ignoring scale

### 10. Loss Function

Locked choice:

- weighted binary cross-entropy

Alternatives considered:

- focal loss
- ranking-oriented losses

Tradeoffs:

- weighted BCE is the cleanest first option for the project's class imbalance
- focal loss may eventually help, but it adds another tuning dimension
- ranking losses may become interesting later, but they are not the right
  place to start while the graph pipeline is still being established

Reason for the choice:

- the first graph phase should minimize unnecessary tuning axes

### 11. Mandatory Baselines And Ablations

Locked choice:

- compare against the canonical tabular baseline
- run a graph-off control MLP
- run the no-transaction-categories companion benchmark

Alternatives considered:

- compare only to the tabular baseline
- skip the graph-off control
- defer shortcut ablations until later

Tradeoffs:

- comparing only to the tabular baseline is not enough, because it does not
  tell whether graph message passing is adding value beyond the same feature set
- the graph-off control is the cleanest way to test whether the GNN is using
  graph structure rather than only the classifier head
- the no-transaction-categories variant is necessary because the graph phase
  should inherit the same shortcut-sensitivity discipline as the tabular phase

Reason for the choice:

- these are the minimum controls required for a credible first GNN benchmark

### 12. Export Format

Locked choice:

- export both neutral graph artifacts and, if useful, framework-friendly graph
  artifacts

Alternatives considered:

- framework-specific export only
- neutral export only

Tradeoffs:

- framework-specific export is convenient, but it makes the graph pipeline less
  durable
- neutral export is durable and inspectable, but may require extra conversion
  code when training
- supporting both keeps the graph export reusable and reduces future lock-in

Reason for the choice:

- the first graph export should be an asset for the project, not just for one
  training script

### 13. `graph_export_v1` Outputs

Locked choice:

- export explicit neutral graph artifacts plus optional framework-friendly
  cached artifacts

Exact phase-1 file layout:

- defined later in the `graph_export_v1` decision record in this same document

Alternatives considered:

- emit only one opaque framework checkpoint
- emit many ad hoc CSV files without a manifest

Tradeoffs:

- one opaque graph file is hard to inspect and hard to reuse
- many ad hoc files without schema control become difficult to maintain
- the chosen format is slightly more work up front, but much easier to reason
  about later

Reason for the choice:

- graph export should be explicit and inspectable from the beginning

### 14. Debug Subset Strategy

Locked choice:

- use a contiguous temporal slice as the main debug subset strategy, with
  optional neighborhood expansion if that slice is too sparse

Alternatives considered:

- random graph sampling
- positive-seeded induced-neighborhood sampling as the primary strategy

Tradeoffs:

- random sampling often destroys graph structure and temporal realism
- positive-seeded induced neighborhoods preserve suspicious structure, but they
  can bias debugging too strongly around positives
- a contiguous temporal slice best preserves the same temporal logic as the
  main benchmark

Reason for the choice:

- the first debugging environment should resemble the full benchmark rather
  than an artificial random fragment

### 15. Success Criteria For GNN Phase 1

Locked choice:

- the first GNN should be competitive with the tabular baseline and clearly
  outperform the graph-off control

Alternatives considered:

- require the GNN to beat the full tabular baseline immediately
- only require that the graph training pipeline runs end to end

Tradeoffs:

- demanding an immediate win over the full tabular baseline is too strict for a
  first graph pass
- merely proving that the graph code runs is no longer enough because the
  project already has a serious non-GNN baseline
- being competitive with the tabular baseline while clearly beating the
  graph-off control is the right first milestone

Reason for the choice:

- it is a meaningful but realistic standard for the first graph phase

## `graph_export_v1` Decision Record

This section records the more concrete export-side decisions that refine the
earlier phase contract into something directly implementable.

### 1. Export Granularity

Locked choice:

- one cumulative graph snapshot per scored day

Alternatives considered:

- one frozen graph per split
- one snapshot per finer-grained transaction-time bucket

Tradeoffs:

- one graph per split is simpler, but too coarse for transaction-time scoring
- finer time buckets are more faithful, but too complex for the first export
- one cumulative snapshot per scored day preserves time safety while remaining
  operationally simple

Reason for the choice:

- it is the best first implementation of transaction-time-safe graph context

### 2. Node Types In `graph_export_v1`

Locked choice:

- accounts only

Alternatives considered:

- accounts plus transactions
- accounts plus banks

Tradeoffs:

- account-only graphs are much easier to export, inspect, and keep leak-safe
- transaction nodes make the graph richer, but also much easier to contaminate
  with future information
- bank nodes may help later, but they are unnecessary schema complexity for
  phase 1

Reason for the choice:

- the first export should support the simplest graph that can still answer the
  core graph-learning question

### 3. Edge Definition

Locked choice:

- one directed collapsed edge per account pair, updated cumulatively

Alternatives considered:

- one directed edge per historical transaction
- one undirected collapsed edge per account pair

Tradeoffs:

- one edge per transaction is richer, but it effectively turns the export into
  a temporal event graph
- undirected edges are simpler, but they lose sender/receiver asymmetry
- directed collapsed pair edges preserve useful directionality without making
  the first graph too large or too hard to audit

Reason for the choice:

- it balances realism and tractability better than the other two options

### 4. Snapshot Semantics

Locked choice:

- the snapshot for day `D` contains only graph information from transactions
  strictly before day `D`

Alternatives considered:

- include transactions from day `D` itself

Tradeoffs:

- including day-`D` activity would leak same-day future information into
  earlier transactions on that day
- strict-before-day snapshots are slightly more conservative, but much cleaner

Reason for the choice:

- the first export should be unambiguously leak-safe

### 5. Edge Attribute Strategy

Locked choice:

- export a compact set of cumulative account-pair history attributes

Alternatives considered:

- no edge attributes
- a very large edge feature table mirroring transaction engineering

Tradeoffs:

- no edge attributes may undersell the value of graph structure
- a very large edge feature table is powerful, but too easy to turn into an
  unstructured feature warehouse
- a compact edge-attribute set makes the graph informative without making the
  first GNN unreadable

Reason for the choice:

- edges should carry meaningful historical context, but not overwhelm the first
  graph model

Working phase-1 edge attributes:

- `prior_tx_count`
- `prior_total_amount_paid`
- `prior_total_amount_received`
- `prior_avg_amount_paid`
- `prior_avg_amount_received`
- `prior_max_amount_paid`
- `prior_max_amount_received`
- `prior_payment_format_diversity`
- `prior_payment_currency_diversity`
- `prior_receiving_currency_diversity`
- `prior_amount_mismatch_fraction`
- `prior_currency_mismatch_fraction`
- `prior_whole_amount_fraction`
- `prior_1d_tx_count`
- `prior_seconds_since_previous_tx_clean`
- `pair_active_day_count`
- `pair_days_since_first_seen`
- `pair_days_since_last_activity`

### 6. Node Feature Policy

Locked choice:

- use safe static account attributes plus rebuilt cutoff-safe account-history
  features

Alternatives considered:

- reuse the existing descriptive account snapshot tables directly
- use only raw/static account attributes

Tradeoffs:

- the existing account snapshot tables are not point-in-time-safe GNN inputs
- static attributes alone are probably too weak for a fair first graph test
- rebuilt cutoff-safe dynamic node features are more work, but they keep the
  graph phase aligned with the tabular phase's time-safety standard

Reason for the choice:

- the first graph phase should be semantically clean, not just convenient

Working phase-1 node feature groups:

- `account_static_features.parquet` is kept as the audit/reference table for
  static account metadata, but the phase-1 model is allowed to use only one
  static feature from it:
  - `entity_type`
- the remaining static columns such as `bank_id`, `bank_name`,
  `account_number`, `entity_id`, and `entity_name` remain audit-only and are
  not allowed as model inputs
- the dynamic table itself is restricted to point-in-time-safe day-level
  account state
- rebuilt dynamic history features in `account_dynamic_features_by_day` are:
  - `snapshot_day`
  - `node_id`
  - `has_prior_activity`
  - `has_prior_outbound`
  - `has_prior_inbound`
  - `prior_outbound_tx_count`
  - `prior_inbound_tx_count`
  - `prior_total_tx_count`
  - `prior_outbound_total_amount_paid`
  - `prior_inbound_total_amount_received`
  - `prior_outbound_avg_amount_paid`
  - `prior_inbound_avg_amount_received`
  - `prior_outbound_max_amount_paid`
  - `prior_inbound_max_amount_received`
  - `prior_net_amount_flow`
  - `prior_absolute_net_amount_flow`
  - `prior_distinct_outbound_counterparty_count`
  - `prior_distinct_inbound_counterparty_count`
  - `prior_distinct_outbound_bank_count`
  - `prior_distinct_inbound_bank_count`
  - `prior_outbound_payment_format_diversity`
  - `prior_inbound_payment_format_diversity`
  - `prior_outbound_payment_currency_diversity`
  - `prior_inbound_receiving_currency_diversity`
  - `prior_outbound_cross_bank_fraction`
  - `prior_inbound_cross_bank_fraction`
  - `prior_self_loop_tx_fraction`
  - `prior_outbound_repeat_counterparty_tx_fraction`
  - `prior_inbound_repeat_counterparty_tx_fraction`
  - `prior_outbound_1d_tx_count`
  - `prior_inbound_1d_tx_count`
  - `prior_outbound_seconds_since_previous_tx_clean`
  - `prior_inbound_seconds_since_previous_tx_clean`
  - `active_day_count`
  - `days_since_first_activity`

Explicitly excluded from the dynamic node table:

- raw identity columns such as `bank_id`, `bank_name`, `account_number`,
  `entity_id`, and `entity_name` as model inputs
- label-aware counts such as incident counts
- current-transaction-conditioned fractions such as same-format or
  same-currency agreement with the scored transaction
- HHI, top-share, interarrival, and coefficient-of-variation style summaries in
  phase 1

### 7. Current Transaction Features In The Classifier Head

Locked choice:

- use source embedding, target embedding, and a reduced current-transaction
  feature set

Alternatives considered:

- embeddings only
- embeddings plus the entire engineered transaction row

Tradeoffs:

- embeddings only would throw away proven transaction-local signal
- the full engineered row would make it too easy for the graph model to become
  a wrapper around the tabular model
- a reduced current-transaction feature set preserves strong local signal while
  still forcing the graph model to justify its graph context

Reason for the choice:

- this is the cleanest first transaction-scoring head

Working phase-1 classifier-head transaction features:

- `amount_paid`
- `amount_received`
- `log_amount_paid`
- `log_amount_received`
- `absolute_amount_difference`
- `received_to_paid_ratio`
- `payment_format`
- `payment_currency`
- `receiving_currency`
- `is_cross_bank`
- `is_self_loop`
- `is_amount_mismatch`
- `is_currency_mismatch`
- `is_whole_amount_paid`
- `distance_to_nearest_100_paid`
- `distance_to_nearest_1000_paid`
- `hour_of_day`

### 8. Supervision Table Shape

Locked choice:

- keep a separate scored-transaction supervision table linked to the correct
  daily snapshot

Alternatives considered:

- store labels implicitly inside graph snapshots

Tradeoffs:

- embedding supervision directly inside snapshot artifacts makes auditing and
  benchmarking harder
- a separate supervision table keeps the graph export explicit and easier to
  compare with the tabular contract

Reason for the choice:

- transaction supervision should remain transparent and inspectable

Working phase-1 supervision table columns:

- `tx_id`
- `row_number`
- `timestamp`
- `date`
- `split_name`
- `snapshot_day`
- `source_node_id`
- `target_node_id`
- `is_laundering`
- all allowed current-transaction classifier-head features listed above

### 9. Snapshot Materialization Strategy

Locked choice:

- hybrid strategy: neutral cumulative tables plus optional framework-specific
  cached snapshots later

Alternatives considered:

- fully materialize one graph file per day
- keep only one master table plus dynamic runtime cutoffs

Tradeoffs:

- one materialized graph per day is easy to consume but duplicates data heavily
- runtime-only cutoffs are compact but harder to load and audit
- the hybrid strategy keeps the neutral export inspectable while leaving room
  for PyG-friendly cached tensors later

Reason for the choice:

- the export should be reusable outside one training script

### 10. Export File Layout

Locked choice:

- a neutral export rooted at `data/8_graph_export/graph_export_v1/`

Working layout:

- `metadata.json`
- `feature_schema.json`
- `split_manifest.json`
- `debug_subset_manifest.json`
- `node_id_map.csv`
- `account_static_features.parquet`
- `account_dynamic_features_by_day.parquet`
- `account_pair_edges_by_day.parquet`
- `scored_transactions.parquet`
- `pyg_cache/` for optional framework-specific cached tensors

Current implementation note:

- the first dependency-free debug exporter may write CSV versions of the core
  tables when no Parquet backend is available locally
- that fallback must be recorded explicitly in export metadata
- the logical contract and target steady-state layout still remain the Parquet
  table names listed above

Alternatives considered:

- one opaque framework file
- many ad hoc CSVs without a schema manifest

Tradeoffs:

- one opaque graph file is hard to inspect and hard to reuse
- ad hoc files without a manifest become hard to maintain
- the chosen layout is slightly more work up front, but much easier to reason
  about later

Reason for the choice:

- `graph_export_v1` should be a reusable project artifact, not a temporary
  training convenience

### 11. Graph-Off Control Definition

Locked choice:

- `graph_off_mlp_v1` uses source node features, target node features, and the
  current transaction features, but no message passing

Alternatives considered:

- a plain MLP on current transaction features only
- treat the existing GBDT as the only non-graph control

Tradeoffs:

- an MLP on current transaction features only is too weak and does not isolate
  the value of message passing
- the GBDT is important, but it is not the right control for the question
  "does graph propagation help beyond the same input state?"
- the chosen graph-off MLP is the cleanest message-passing ablation

Reason for the choice:

- the first graph phase needs a control that differs only in neighborhood
  aggregation, not in the overall prediction contract

Exact phase-1 `graph_off_mlp_v1` inputs:

- source account dynamic feature vector from `account_dynamic_features_by_day`
- target account dynamic feature vector from `account_dynamic_features_by_day`
- source and target `entity_type` from `account_static_features`
- current transaction feature vector from `scored_transactions`
- no graph message passing

### 12. Split Coverage Inside The Export

Locked choice:

- export train, validation, test, and anomaly-holdout supervision rows

Alternatives considered:

- export only train/validation/test

Tradeoffs:

- omitting the anomaly holdout would make the graph export less aligned with
  the tabular contract
- keeping it preserves the same diagnostic benchmark structure as the current
  baseline phase

Reason for the choice:

- the graph phase should inherit the existing evaluation layout completely

### 13. Debug Subset Construction

Locked choice:

- use a contiguous `2`-day or `3`-day temporal slice as the main debug subset,
  optionally expanded with the one-hop historical pair edges required to form
  the prior graph

Alternatives considered:

- random account/transaction sampling
- positive-seeded suspicious-neighborhood sampling as the default

Tradeoffs:

- random sampling damages graph structure and temporal realism
- positive-seeded sampling is useful later, but too biased for the primary
  debug path
- a contiguous temporal slice preserves the same temporal logic as the full
  benchmark while remaining small enough to debug

Reason for the choice:

- the first debug subset should resemble the true pipeline, not an artificial
  fragment

### 14. Edge Attributes In The Encoder

Locked choice:

- do not feed edge attributes directly into the first GraphSAGE encoder

Alternatives considered:

- consume edge attributes inside the encoder from day one

Tradeoffs:

- consuming edge attributes inside the encoder immediately would make the first
  graph implementation richer, but also harder to debug
- keeping the first encoder simpler lets the project separate "graph structure
  works" from "complex edge-conditioned message passing works"

Reason for the choice:

- phase 1 should minimize graph-specific implementation complexity

### 15. Phase-1 Success Criterion

Locked choice:

- the first GNN should be competitive with `engineered_full` and clearly beat
  `graph_off_mlp_v1`

Alternatives considered:

- require the first GNN to beat the full tabular baseline immediately
- only require that the graph code runs end to end

Tradeoffs:

- requiring an immediate win over the full tabular baseline is too strict for a
  first graph implementation
- merely proving that the graph code runs is now too weak a standard
- the chosen criterion is meaningful without being unrealistic

Reason for the choice:

- it is the right first milestone for the graph phase

## Exact Phase-1 Export Table Schemas

This section is the concrete schema record for the three core graph export
tables. These schemas should be treated as locked for `graph_export_v1` unless
implementation discovers a source-data mismatch that forces a rename or a small
 mechanical adjustment.

### `account_dynamic_features_by_day`

Purpose:

- one row per `(snapshot_day, node_id)` describing account state strictly
  before that day

Columns:

- `snapshot_day`
- `node_id`
- `has_prior_activity`
- `has_prior_outbound`
- `has_prior_inbound`
- `prior_outbound_tx_count`
- `prior_inbound_tx_count`
- `prior_total_tx_count`
- `prior_outbound_total_amount_paid`
- `prior_inbound_total_amount_received`
- `prior_outbound_avg_amount_paid`
- `prior_inbound_avg_amount_received`
- `prior_outbound_max_amount_paid`
- `prior_inbound_max_amount_received`
- `prior_net_amount_flow`
- `prior_absolute_net_amount_flow`
- `prior_distinct_outbound_counterparty_count`
- `prior_distinct_inbound_counterparty_count`
- `prior_distinct_outbound_bank_count`
- `prior_distinct_inbound_bank_count`
- `prior_outbound_payment_format_diversity`
- `prior_inbound_payment_format_diversity`
- `prior_outbound_payment_currency_diversity`
- `prior_inbound_receiving_currency_diversity`
- `prior_outbound_cross_bank_fraction`
- `prior_inbound_cross_bank_fraction`
- `prior_self_loop_tx_fraction`
- `prior_outbound_repeat_counterparty_tx_fraction`
- `prior_inbound_repeat_counterparty_tx_fraction`
- `prior_outbound_1d_tx_count`
- `prior_inbound_1d_tx_count`
- `prior_outbound_seconds_since_previous_tx_clean`
- `prior_inbound_seconds_since_previous_tx_clean`
- `active_day_count`
- `days_since_first_activity`

Notes:

- this table is dynamic only; static audit metadata belongs in
  `account_static_features.parquet`
- this table intentionally excludes direct identity features, incident counts,
  and current-transaction-conditioned agreement fractions
- the first dependency-free debug exporter may emit
  `account_dynamic_features_by_day.csv` as a temporary format fallback; that is
  an implementation detail, not a contract change

### `account_static_features.parquet`

Purpose:

- audit/reference table for static account metadata and the small static input
  subset allowed in phase 1

Phase-1 model-input policy:

- allowed static model feature:
  - `entity_type`
- audit-only static columns:
  - `bank_id`
  - `bank_name`
  - `account_number`
  - `entity_id`
  - `entity_name`

Reason for the choice:

- `entity_type` is the one clearly safe and potentially useful static signal in
  the current schema
- the remaining static fields are primarily identifiers or near-identifiers and
  would weaken the anti-memorization discipline of the first graph phase
- the first dependency-free debug exporter may emit
  `account_static_features.csv` as a temporary format fallback; that is an
  implementation detail, not a contract change

### `account_pair_edges_by_day`

Purpose:

- one row per `(snapshot_day, source_node_id, target_node_id)` describing the
  directed historical relationship strictly before that day

Columns:

- `snapshot_day`
- `source_node_id`
- `target_node_id`
- `is_cross_bank_edge`
- `is_self_loop_edge`
- `prior_tx_count`
- `prior_total_amount_paid`
- `prior_total_amount_received`
- `prior_avg_amount_paid`
- `prior_avg_amount_received`
- `prior_max_amount_paid`
- `prior_max_amount_received`
- `prior_payment_format_diversity`
- `prior_payment_currency_diversity`
- `prior_receiving_currency_diversity`
- `prior_amount_mismatch_fraction`
- `prior_currency_mismatch_fraction`
- `prior_whole_amount_fraction`
- `prior_1d_tx_count`
- `prior_seconds_since_previous_tx_clean`
- `pair_active_day_count`
- `pair_days_since_first_seen`
- `pair_days_since_last_activity`

Notes:

- these are exported as explicit pair-history attributes, but they are not fed
  directly into the first GraphSAGE encoder
- the first encoder uses graph structure plus node features; edge attributes
  are kept for later models, diagnostics, and possible downstream use
- the first dependency-free debug exporter may emit
  `account_pair_edges_by_day.csv` as a temporary format fallback; that is an
  implementation detail, not a contract change

### `scored_transactions`

Purpose:

- one row per scored transaction, linked to the correct snapshot and carrying
  the reduced direct-transaction feature set used by the phase-1 classifier

Columns:

- `tx_id`
- `row_number`
- `timestamp`
- `date`
- `split_name`
- `snapshot_day`
- `source_node_id`
- `target_node_id`
- `is_laundering`
- `amount_paid`
- `amount_received`
- `log_amount_paid`
- `log_amount_received`
- `absolute_amount_difference`
- `received_to_paid_ratio`
- `payment_format`
- `payment_currency`
- `receiving_currency`
- `is_cross_bank`
- `is_self_loop`
- `is_amount_mismatch`
- `is_currency_mismatch`
- `is_whole_amount_paid`
- `distance_to_nearest_100_paid`
- `distance_to_nearest_1000_paid`
- `hour_of_day`

Notes:

- `day_index` is intentionally excluded
- raw bank/account identifiers are intentionally excluded from this supervision
  table because node linkage already provides the structural identity
- the three transaction-category columns remain in the export so the same
  export can support both `gnn_baseline_v1` and
  `gnn_no_transaction_categories_v1`
- the first dependency-free debug exporter may emit `scored_transactions.csv`
  as a temporary format fallback; that is an implementation detail, not a
  contract change

## First Canonical Model Recommendation

The agreed first canonical model is:

- account-graph GraphSAGE with transaction-level scoring

Conceptually:

- nodes are accounts
- graph edges summarize historical directed money flow between accounts
- the GNN produces point-in-time account embeddings
- each scored transaction uses:
  - source account embedding
  - target account embedding
  - current transaction features

This should be treated as the first serious graph baseline. More expressive
architectures should wait until this simpler model is working and understood.

## Recommended Benchmark Set

The first graph benchmark set should include:

1. `gnn_baseline_v1`
   The canonical GraphSAGE account-graph benchmark.
2. `graph_off_mlp_v1`
   Same transaction prediction task and same classifier-head inputs, but no
   graph message passing.
3. `gnn_no_transaction_categories_v1`
   Same graph model as `gnn_baseline_v1`, but without:
   - `payment_format`
   - `payment_currency`
   - `receiving_currency`

These three runs are the minimum evidence package for claiming that the graph
phase is producing something meaningful.

## Explicitly Deferred Decisions

These are intentionally **not** locked yet:

- optimizer and learning-rate schedule
- exact neighbor-sampling fanout numbers
- any source-to-export column-name adjustments forced by the actual preprocessed
  schema
- whether the first full run should cover the whole dataset immediately or a
  larger but still bounded subset

They should be decided only after the export contract and the first graph smoke
run exist.

## What Is Out Of Scope For Phase 1

These are intentionally not part of the first graph phase:

- temporal event-graph GNNs
- transaction-node heterographs as the primary first implementation
- bank-node heterogeneous schemas
- graph transformers
- aggressive hyperparameter search

If the first account-graph GraphSAGE baseline is not clean and interpretable,
moving to these models would be premature.

## Working Principle

The GNN phase should be held to the same standard as the tabular phase:

- one locked contract
- one canonical baseline
- mandatory controls
- explicit shortcut checks
- diagnostics that distinguish real graph value from accidental benchmark gain

## Next GNN Steps

1. Run a tiny overfit sanity check.
- Goal: prove the GNN can nearly memorize a very small train slice.
- If it cannot, that points to an implementation or optimization problem, not a generalization problem.

2. Run edge-value ablations.
- `real edges`
- `self-loops only`
- `shuffled edges`
- This tells us whether message passing is helping at all, or just adding noise.

3. Tune the current GNN within the existing contract.
My first changes would be:
- `num_layers=1` instead of `2`
- `dropout=0.0` instead of `0.2`
- `hidden_dim=64` instead of `128`
- `epochs=10-15`
- `patience=5`
- reduce the effective positive weight instead of using the full `~975x` ratio

Why these first:
- with only `41` train positives in the debug run, the current class weight is extreme
- `2` layers may be oversmoothing on this graph
- dropout is probably hurting more than helping at this debug scale

4. Only after that, widen the debug benchmark.
- Add a test day to the debug export
- Rerun `graph_off_mlp_v1`
- Rerun `gnn_baseline_v1`
- Compare again on the same sampled contract

5. If the GNN is still weak after reasonable tuning, make one deliberate model change.
- Add raw source/target node features directly into the classifier head alongside the learned embeddings
- Reason: the graph-off control uses raw node-state features directly, while the current GNN forces all node information through GraphSAGE first, which may be washing out strong local signal

## Business Interpretation of Current GNN Findings

The current debug results are useful not just as model diagnostics, but as a
business interpretation of where the useful AML signal appears to live in this
project.

### Current empirical signal

The main debug comparisons so far are:

- widened 4-day debug slice, `graph_off_mlp_v1`:
  - validation AP `0.0899`
  - test AP `0.0145`
- widened 4-day debug slice, real-edge `gnn_baseline_v1` with raw node
  features in the head:
  - validation AP `0.0081`
  - test AP `0.0030`
- widened 4-day debug slice, `self_loops_only` `gnn_baseline_v1` with raw node
  features in the head:
  - validation AP `0.0562`
  - test AP `0.0360`

The directional conclusion is:

- preserving source and target account state helps
- current cross-account message passing hurts
- removing cross-account propagation helps materially

This does **not** mean that graph structure is useless for AML. It means that
the **current graph formulation and the current way message passing uses it**
are not yet aligned with the most useful signal in this task.

### Why local account-state features are useful

From a business perspective, many suspicious transaction patterns are strongly
visible in the source account, target account, and current transaction itself.

Examples:

- burstiness:
  - sudden spikes in recent outbound or inbound activity
- reuse behavior:
  - unusual repeat-counterparty or low-diversity behavior
- account role asymmetry:
  - accounts that mostly collect, mostly disperse, or abruptly switch roles
- transaction shape:
  - mismatch flags, round-amount behavior, unusual paid/received ratios
- recent timing:
  - short recency gaps and sharp local activity changes

These are exactly the kinds of signals already captured in:

- `account_dynamic_features_by_day`
- direct transaction features in `scored_transactions`
- the allowed static signal `entity_type`

In other words, the strongest early signal appears to be **account-local and
transaction-local** rather than broad neighborhood context.

### Why current cross-account message passing is hurting

The current account graph says that two accounts are connected if they have
historical money flow between them. That sounds reasonable, but for the first
GraphSAGE model it creates several business-level problems.

#### 1. Benign counterparties can dilute suspicious local state

An account often interacts with many counterparties across different behaviors.
When the encoder aggregates across all neighbors, it can blur together:

- normal counterparties
- operational counterparties
- occasional counterparties
- suspicious counterparties

For a transaction-level AML task, that may wash out the sharp local state of
the source and target accounts that is actually predictive.

#### 2. The current encoder uses adjacency, not edge meaning

The export contains rich pair-history attributes such as:

- prior pair transaction count
- pair recency
- mismatch fractions
- whole-amount fractions

But the first GraphSAGE encoder does **not** use those edge attributes. It only
uses the existence of an edge in the account graph.

So, from the encoder's perspective:

- a weak old connection
- a very active recent connection
- a suspicious repeated connection

all look structurally similar unless node features happen to recover the
difference indirectly.

That is a likely reason why message passing adds noise instead of useful
business context.

#### 3. The task is transaction scoring, not generic account clustering

The business question is:

- "Is this specific transaction suspicious?"

That is more specific than:

- "What kind of account is this in general?"

A broad neighborhood embedding may help with general account profiling, but it
may be too coarse for scoring one transaction at one point in time unless the
model also knows which parts of the neighborhood are relevant for that exact
transaction.

The current GraphSAGE baseline does not yet make that selection.

#### 4. Many relational signals are already summarized without message passing

A lot of the business logic we hoped graph propagation would discover is
already represented in safer engineered summaries, for example:

- recent activity counts
- counterparty reuse
- self-loop behavior
- cross-bank behavior
- role-specific prior flow statistics

If those strong local summaries are already present, then naive message passing
has to add something genuinely new. Right now it appears to be adding more
mixing than new information.

#### 5. Over-smoothing is a business problem here, not just a technical one

In GNN terminology this often looks like over-smoothing, but the business
meaning is:

- suspicious accounts become too similar to their benign neighborhoods
- sharp local anomalies get averaged away
- the representation becomes less specific to the transaction being scored

That is exactly the opposite of what we want in a high-imbalance AML ranking
task.

### Why `self_loops_only` helps

The `self_loops_only` result is valuable because it isolates what remains when
cross-account propagation is removed.

Business interpretation:

- the model still benefits from a learned nonlinear transformation of the
  source and target account state
- the model still benefits from combining those transformed node states with
  current transaction features
- the harmful part is not "GNN code exists"
- the harmful part is specifically "current cross-account neighbor mixing"

So `self_loops_only` is acting as a useful halfway point between:

- `graph_off_mlp_v1`
- full real-edge GraphSAGE

It says the current baseline is closer to a strong node-state classifier than
to a graph-structure winner.

### What seems useful right now

Based on the debug evidence so far, the most useful feature families for the
first graph phase appear to be:

- source account dynamic history features
- target account dynamic history features
- current transaction features
- the small static signal `entity_type`
- direct preservation of raw source/target node features in the classifier
  head

These are useful because they align well with how suspicious behavior often
shows up operationally: as account-local anomalies, role changes, bursts,
reused channels, and transaction-shape irregularities.

### What seems not useful enough yet

The following components are not useless in principle, but they are not useful
enough **in the current formulation**:

- bare cross-account adjacency without edge semantics in the encoder
- equal-style aggregation across heterogeneous counterparties
- forcing all node information through message passing before classification
- relying on broad neighborhood blending for a transaction-specific decision

### Practical lesson for the next design iteration

The current takeaway should be:

- do not abandon graph modeling
- do not assume more message passing is automatically better
- prefer graph designs that preserve transaction relevance and local account
  specificity

If future graph revisions are attempted, the most promising directions are
likely to be:

- edge-aware or relation-aware message passing
- pair-conditioned scoring rather than broad neighborhood averaging
- stronger recency-sensitive graph formulations
- graph structures that better isolate the neighborhood relevant to the
  specific transaction being scored

Until then, the safest interpretation is:

- the project has a working GNN pipeline
- the current graph export is useful for controls and experimentation
- the strongest proven signal still sits in local account state and current
  transaction context, not in the current form of cross-account propagation

## Stability Check Status

The current best debug configuration was checked with a small reproducible
three-seed sweep using:

- widened 4-day debug export
- `self_loops_only`
- raw source/target node features included in the classifier head
- `1` GraphSAGE layer
- hidden dimension `64`
- classifier hidden dimension `64`
- dropout `0.0`
- learning rate `0.001`
- positive class weight `100`

### Seed discipline

An important methodological change was made before interpreting stability:

- `sampling_seed` and `model_seed` are now separated in
  `scripts/15_train_gnn_baseline_v1.py`
- row sampling and graph perturbation randomness use `sampling_seed`
- parameter initialization and training-time shuffling use `model_seed`

This matters because earlier sweeps that varied one shared seed were mixing two
different sources of variance:

- sampled train/validation/test row changes
- actual model randomness

For later GNN debugging and benchmark interpretation, the correct rule is:

- hold `sampling_seed` fixed
- vary `model_seed`

### Current fixed-sampling sweep

Artifacts:

- suite runner:
  - `scripts/16_run_gnn_stability_check.py`
- output directory:
  - `data/7_modeling/gnn_stability_check_self_loops_raw_node_head_fixed_sampling_seed`

This sweep used:

- fixed `sampling_seed = 2026`
- model seeds `2026`, `2027`, `2028`

Observed summary:

- validation AP:
  - mean `0.0388`
  - median `0.0398`
  - min `0.0099`
  - max `0.0668`
- test AP:
  - mean `0.0206`
  - median `0.0144`
  - min `0.0077`
  - max `0.0396`

Interpretation:

- this setup is still not stable enough to treat as a canonical graph baseline
- however, the variance is materially more interpretable than before
- a meaningful part of the earlier instability came from changing sampled rows,
  not just from model randomness
- after separating those effects, the current `self_loops_only` variant still
  looks directionally useful, but not robust enough yet

Current practical conclusion:

- do not scale the current real-edge GraphSAGE model
- do not canonize the current `self_loops_only` variant yet
- keep the new seed discipline for all future GNN stability checks
- the next decision should be whether to:
  - test slightly larger fixed-sampling debug splits to reduce instability
    from tiny positive counts, or
  - redesign the graph/message-passing setup so that real cross-account
    structure is used in a more transaction-relevant way

### Larger fixed-sampling follow-up

A larger fixed-sampling follow-up was also run with:

- train limit `100000`
- validation limit `50000`
- test limit `50000`
- fixed `sampling_seed = 2026`
- model seeds `2026`, `2027`, `2028`

Artifacts:

- `data/7_modeling/gnn_stability_check_self_loops_raw_node_head_fixed_sampling_seed_large_limits`

Observed summary:

- validation AP:
  - mean `0.0559`
  - median `0.0550`
  - min `0.0385`
  - max `0.0741`
- test AP:
  - mean `0.00436`
  - median `0.00436`
  - min `0.00433`
  - max `0.00438`

Comparison to the smaller fixed-sampling sweep:

- validation became more stable and generally stronger
- test became extremely consistent across seeds, but consistently weak

Interpretation:

- increasing sampled positives reduced seed-noise in validation
- however, it also made clear that the current issue is not just seed
  instability
- the debug validation/test transfer is poor under this setup

Important context:

- on the same larger sampled contract, `graph_off_mlp_v1` reached validation AP
  `0.0741` but test AP only `0.00234`

So the current evidence suggests:

- there is likely a strong validation-to-test mismatch in this debug slice
- that mismatch affects both the self-loop GNN and the graph-off control
- the next investigation should focus more on split transfer and day-level
  drift, not just on seed sensitivity

## Day-Level Drift Findings

To test that hypothesis directly, a dedicated day-drift analysis was run on the
widened debug export.

Artifacts:

- script:
  - `scripts/17_analyze_gnn_debug_day_drift.py`
- output directory:
  - `data/7_modeling/gnn_debug_day_drift`
- human-readable report:
  - `data/7_modeling/gnn_debug_day_drift/drift_report.md`

Main findings:

- validation days (`2022-09-07` and `2022-09-08`) have pooled positive rate
  `0.001073`
- the test day (`2022-09-09`) has positive rate `0.000785`
- so the test day has materially lower prevalence before any model behavior is
  considered

- the test day is also structurally larger:
  - unique sources `205,694` vs `129,689` in pooled validation
  - unique targets `234,490` vs `185,878`
  - unique pairs `356,929` vs `263,958`

- direct transaction drift is real:
  - `payment_format = ACH` share rises from `0.1211` to `0.1357`
  - mean `absolute_amount_difference` rises from `962,909.89` to
    `2,076,219.54`
  - mean `log_amount_paid` rises from `7.3210` to `7.4330`
  - `is_cross_bank` rate also rises modestly

- node-state drift is also large:
  - source-side repeat behavior weakens:
    - `prior_outbound_repeat_counterparty_tx_fraction`
      `0.9428 -> 0.8397`
  - source outbound recency becomes much longer:
    - `prior_outbound_seconds_since_previous_tx_clean`
      `33,975 -> 115,996`
  - target accounts become much more hub-like:
    - `prior_total_tx_count`
      `30.08 -> 201.14`
    - `prior_outbound_1d_tx_count`
      `1.91 -> 24.18`

Interpretation:

- `2022-09-09` is not just a noisier continuation of the validation days
- it looks like a different operating regime:
  - lower yield
  - more traffic
  - more entities and pairs
  - more hub-like target behavior
  - weaker clean source-side repeat patterns

Why this matters:

- this explains why both the self-loop GNN and the graph-off control degrade on
  the same larger fixed-sampling contract
- the current transfer problem should therefore not be framed as a pure GNN
  architecture failure
- the near-term issue is benchmark transfer across shifted days

Current practical lesson:

- before redesigning the graph again, it is worth deciding whether the first
  graph debug benchmark should:
  - compare different adjacent validation/test day choices, or
  - expand to a broader multi-day validation/test window so one unusually
    shifted day does not dominate the early graph evaluation

## GraphSAGE Lessons Learned

The current GraphSAGE work should be treated as a useful completed research
step, not as wasted effort.

### What was established

The current static account-graph GraphSAGE direction now has enough evidence to
support real conclusions:

- the implementation works end to end
- the graph export contract is coherent and leak-safe at the current level of
  abstraction
- `graph_off_mlp_v1` provides a meaningful non-message-passing control
- tiny overfit checks show the GNN can fit a very small sample
- edge ablations show that graph structure choice materially changes outcomes
- the raw-node-head variant improved performance enough to clarify where useful
  signal sits
- fixed-sampling stability checks separated model randomness from sampling
  randomness
- day-drift analysis showed that part of the transfer problem comes from a real
  regime shift in the debug benchmark

So the GraphSAGE track has already answered several important questions.

### What the results say

The strongest current lesson is:

- static neighborhood aggregation without edge semantics is a weak fit for the
  current transaction-level benchmark

More specifically:

- broad cross-account message passing hurts relative to simpler alternatives
- preserving raw source and target account-state features helps materially
- `self_loops_only` consistently outperforms real-edge message passing in the
  current debug setup
- the strongest proven signal still lives in:
  - source account state
  - target account state
  - current transaction context

This is meaningful negative evidence. It narrows the search space for future
GNN work.

### Why this is still a positive result

The GraphSAGE experiments were useful because they ruled out a tempting but too
coarse assumption:

- “a static account graph plus generic neighbor aggregation should naturally
  help transaction-level AML scoring”

That assumption now looks too weak for this project.

This is valuable because it gives the project a better research boundary:

- the issue is not “GNNs are impossible here”
- the issue is “this particular GraphSAGE framing is not aligned with the most
  useful signal”

### What should not happen next

The right next move is **not** endless tuning of vanilla GraphSAGE.

At this point, “properly exploring GraphSAGE” should mean:

- keep the current evidence
- document the lessons clearly
- use those lessons to motivate the next graph hypothesis

In practical terms:

- do not discard the GraphSAGE results
- do not keep trying minor vanilla-GraphSAGE variations indefinitely
- treat the current GraphSAGE phase as a completed exploratory baseline with
  clear lessons learned

## Next Hypothesis

The next GNN phase should be framed as hypothesis testing, not as forcing a
graph model onto the dataset.

### Overall research stance

The current project stance should be:

- GBDT remains the primary strong benchmark
- GNNs remain a research track
- negative GNN results are still useful results
- the purpose of the GNN track is to test whether specific graph assumptions
  add value beyond strong engineered local features

### Promising directions worth exploring

The most promising next directions are:

- `edge-aware / relation-aware`
  - hypothesis: adjacency alone is too lossy; edge semantics are the missing
    graph signal
- `pair-conditioned`
  - hypothesis: suspiciousness depends more on the specific source-target
    relation than on broad neighborhood averaging
- `temporal`
  - hypothesis: timing and event order are the real graph signal, and static
    snapshots throw too much away
- `hybrid graph-embeddings-plus-GBDT`
  - hypothesis: graph encoders may add useful structure, but tree models may
    still be the best final decision layer

These directions are worth exploring because they respond directly to the
current GraphSAGE findings instead of ignoring them.

### Chosen next experiment

The next committed GNN experiment should be:

- a pair-conditioned, edge-aware transaction model

This should be treated as the next serious graph hypothesis for the project.

### Why this is the chosen next experiment

This choice follows directly from the strongest current lessons:

- broad neighbor mixing is hurting
- adjacency alone is too weak
- the task is transaction-level and pair-specific
- useful signal appears to depend on the relation between the source and target
  accounts, not just on generic neighborhood context

So the next model should try to answer a more precise question:

- can a model that is explicitly conditioned on the source-target relation, and
  that uses edge semantics rather than bare adjacency, recover graph value that
  static GraphSAGE missed?

That is a much better-matched graph hypothesis than simply adding more
message-passing depth to the current model.

### What this means for implementation planning

The next candidate should keep the same business task and benchmark contract:

- transaction-level classification
- same chronological split discipline
- same main comparison against the strong GBDT baseline
- same graph-off style controls where useful

But it should change the graph assumption:

- less emphasis on broad neighborhood averaging
- more emphasis on the specific source-target relation
- direct use of edge semantics in the model design

### Working intent for the next candidate

At a high level, the next candidate should aim to be:

- pair-conditioned
- edge-aware
- still comparable to the tabular baseline
- still auditable and point-in-time-safe

Temporal GNNs and hybrid graph-embeddings-plus-GBDT remain promising later
directions, but they should come after this pair-conditioned edge-aware
experiment, not before it.

## Next Candidate Decision Record

The next GNN candidate should be treated as a new research hypothesis, not as
another round of minor GraphSAGE tuning.

Working name:

- `pair_conditioned_edge_aware_gnn_v1`

Core idea:

- keep the transaction-level benchmark contract unchanged
- keep accounts as the main entities
- score each transaction using:
  - source account state
  - target account state
  - explicit source-target pair state
  - current transaction features
- avoid broad neighborhood averaging as the main source of graph signal

The decisions below lock the intended shape of this next attempt.

### Decision 1: What exact model family comes next?

Alternatives:

- another edge-agnostic GraphSAGE variant
- an edge-aware message-passing GNN
- a pair-conditioned transaction scorer with shallow or no neighborhood
  propagation
- a temporal GNN immediately

Tradeoffs:

- another edge-agnostic GraphSAGE variant would be easy to implement, but it
  does not answer the strongest failure mode already observed
- an edge-aware message-passing GNN directly addresses the weakness of bare
  adjacency, but it still risks broad neighbor mixing if designed too loosely
- a pair-conditioned scorer is much closer to the actual business question, but
  it is less “generic graph” in style
- jumping straight to a temporal GNN is attractive, but it adds much more
  implementation and debugging complexity before the pair-specific hypothesis
  is tested

Recommendation:

- start with a **pair-conditioned, edge-aware transaction scorer**
- do **not** jump to a temporal GNN yet

### Decision 2: Do we keep the same prediction task?

Alternatives:

- transaction classification
- account classification
- pattern or attempt classification

Tradeoffs:

- transaction classification preserves continuity with the current main
  benchmark and the strongest tabular baseline
- account classification may be more graph-native in appearance, but it changes
  the business question and could make the graph model look better on a less
  relevant target
- pattern or attempt classification is interesting later, but it is currently
  much less mature than the transaction-level setup

Recommendation:

- keep **transaction-level classification**

### Decision 3: What graph objects should the next model use?

Alternatives:

- account nodes only, with no explicit pair state
- account nodes plus explicit source-target pair state
- a heterograph with transaction nodes

Tradeoffs:

- account nodes only are simple, but they push too much information into
  generic neighborhood aggregation
- account nodes plus explicit pair state are a good middle ground: still simple
  enough to audit, but much better aligned with the source-target nature of
  the label
- a full transaction-node heterograph could be powerful later, but it increases
  leakage risk and implementation burden before the current pair hypothesis is
  tested

Recommendation:

- keep **account nodes**, but add **explicit pair-state features / pair relation
  state**

### Decision 4: How should edge semantics enter the model?

Alternatives:

- continue ignoring edge semantics in the encoder
- concatenate pair-edge features only in the scoring head
- use edge semantics directly inside an edge-aware layer

Tradeoffs:

- continuing to ignore edge semantics would repeat the main weakness of the
  current GraphSAGE attempt
- using pair-edge features only in the head is the simplest way to inject the
  missing source-target relation information
- using them directly in an edge-aware layer is more expressive, but also more
  invasive from an implementation standpoint

Recommendation:

- minimum requirement: use pair-edge features directly in the transaction
  scorer
- preferred direction if implementation stays clean: use them in an edge-aware
  layer as well

### Decision 5: How much neighborhood message passing should remain?

Alternatives:

- none
- one shallow edge-aware step
- multi-hop message passing

Tradeoffs:

- no neighborhood passing is the cleanest way to isolate the value of explicit
  pair-state modeling
- one shallow step may still add useful context while keeping over-mixing under
  control
- multi-hop propagation is too close to the broad-smoothing failure mode
  already observed

Recommendation:

- start with **none or one shallow step**
- do **not** start with broad multi-hop propagation

### Decision 6: What should the comparison set be?

Alternatives:

- compare only against the GBDT baseline
- compare only against `graph_off_mlp_v1`
- compare against both

Tradeoffs:

- GBDT tells us whether the graph research is competitive with the main strong
  benchmark
- `graph_off_mlp_v1` tells us whether graph structure adds anything beyond the
  same local source/target and transaction features
- using only one of them leaves too much ambiguity about what the next model
  is actually improving over

Recommendation:

- compare against **both**
  - primary benchmark: GBDT
  - local graph control: `graph_off_mlp_v1`

### Decision 7: What export changes are needed?

Alternatives:

- redesign the whole graph export
- minimally extend the current export with better pair lookup support
- avoid export changes and do all joins at training time

Tradeoffs:

- a full redesign would be expensive and premature
- training-time joins only may become messy and make the next model harder to
  audit
- a minimal extension keeps the current graph contract largely intact while
  making pair-conditioned scoring straightforward

Recommendation:

- avoid a full export redesign
- extend the current export minimally to support clean per-transaction pair
  feature lookup
- likely add a dedicated pair lookup or prejoined scoring artifact if needed

### Decision 8: What benchmark setup should be used next?

Alternatives:

- keep the current widened debug slice exactly as-is
- adjust the early debug benchmark to reduce one-day dominance
- jump straight to a broader or near-full benchmark

Tradeoffs:

- keeping the current widened debug slice would preserve continuity, but the
  day-drift analysis shows it is dominated by a strong validation-to-test
  regime shift
- adjusting the early debug benchmark makes the next model comparison more
  interpretable
- jumping directly to a much broader benchmark before the new hypothesis is
  tested would make failures harder to diagnose

Recommendation:

- first adjust the debug benchmark so test is not dominated by one unusually
  shifted day
- then evaluate the new model there before any broader run

### Decision 9: What counts as success for the next attempt?

Alternatives:

- beat the GBDT immediately
- beat `graph_off_mlp_v1` and show better transfer than current GraphSAGE
- merely run end to end

Tradeoffs:

- beating GBDT immediately is too strict for a first graph formulation change
- merely running end to end is too weak now that the infrastructure already
  exists
- improving on `graph_off_mlp_v1` locally and showing cleaner transfer would
  be strong evidence that the new graph assumption is more meaningful than the
  old GraphSAGE one

Recommendation:

- do **not** require immediate GBDT victory
- success should mean:
  - better transfer than current GraphSAGE
  - better than `graph_off_mlp_v1` on the same local contract, if possible
  - clearer evidence that explicit pair-state or edge semantics carry useful
    graph signal

### Concrete sub-roadmap

The next implementation sequence should be:

1. Lock `pair_conditioned_edge_aware_gnn_v1` as the next hypothesis.
2. Decide the exact model inputs:
   - source node features
   - target node features
   - pair-edge features
   - current transaction features
3. Decide whether neighborhood passing is:
   - none
   - or one shallow edge-aware step
4. Adjust the debug benchmark so test is less dominated by one shifted day.
5. Implement the new model.
6. Run the same controls:
   - GBDT comparison
   - graph-off comparison
   - category-drop variant if useful
7. Diagnose whether pair features are actually carrying the gain.

### Current recommendation

If this project continues the GNN research track now, the next candidate should
be:

- transaction-level
- pair-conditioned
- edge-aware
- shallow
- comparable to the tabular baseline
- implemented with minimal additional graph complexity

That is the cleanest next research step after the current GraphSAGE phase.

## Benchmark Redesign Decisions For The Next GNN Candidate

Before implementing `pair_conditioned_edge_aware_gnn_v1`, the early graph
benchmark should be redesigned so that it is less dominated by one unusually
shifted test day and more useful for comparing new graph hypotheses.

The decisions below lock that redesign.

### Decision 1: How broad should the next debug export be?

Alternatives:

- keep `2022-09-06` to `2022-09-09`
- extend to `2022-09-06` to `2022-09-10`
- extend to `2022-09-04` to `2022-09-10`

Tradeoffs:

- keeping `2022-09-06` to `2022-09-09` is cheapest, but the current evidence
  already shows that this slice is too dominated by one shifted test day
- extending to `2022-09-06` to `2022-09-10` fixes the single-day test issue,
  but train would still come from only one day
- extending to `2022-09-04` to `2022-09-10` gives multiple train days plus
  multi-day validation and test windows

Recommendation:

- use `2022-09-04` to `2022-09-10`

### Decision 2: How should the revised debug split be shaped?

Alternatives:

- one-day validation and one-day test
- two-day validation and two-day test
- rolling day-by-day windows only

Tradeoffs:

- one-day validation and test remain too fragile
- two-day validation and test are more stable while still easy to reason about
- rolling day-by-day windows are useful later, but add more structure than the
  next implementation step needs

Recommendation:

- use:
  - train: `2022-09-04` to `2022-09-06`
  - validation: `2022-09-07` to `2022-09-08`
  - test: `2022-09-09` to `2022-09-10`

### Decision 3: Do we use one redesigned benchmark or a small suite?

Alternatives:

- one revised debug benchmark
- a rolling benchmark suite
- both immediately

Tradeoffs:

- one revised debug benchmark is simplest and best for fast iteration
- a rolling benchmark suite is scientifically stronger, but heavier
- doing both immediately would add too much complexity before the next model is
  even implemented

Recommendation:

- use one revised debug benchmark first
- consider a small rolling suite later only if the next candidate looks
  promising

### Decision 4: Do we sample or use full rows?

Alternatives:

- use full rows
- use larger fixed sampled limits
- use tiny debug samples again

Tradeoffs:

- full rows are cleanest in principle, but slower and heavier for iterative
  model debugging
- larger fixed sampled limits are a strong engineering tradeoff between speed
  and stability
- tiny debug samples are too noisy at this point

Recommendation:

- use larger fixed sampled limits
- initial target:
  - train `150000`
  - validation `100000`
  - test `100000`

### Decision 5: How do we keep sampling fair across models?

Alternatives:

- let each trainer sample independently with the same seed
- materialize a shared sample manifest once and reuse it
- avoid sampling entirely

Tradeoffs:

- independent sampling with the same seed is easy, but still leaves room for
  subtle mismatch across scripts
- a shared sample manifest is cleaner and more reproducible across models
- avoiding sampling entirely would be simpler conceptually, but heavier in
  practice

Recommendation:

- materialize one shared sample manifest and reuse it across:
  - GNN runs
  - `graph_off_mlp_v1`
  - any next local control on the same benchmark

### Decision 6: What metrics should the benchmark report?

Alternatives:

- pooled validation and test metrics only
- pooled plus per-day metrics
- pooled plus per-day metrics plus an explicit transfer-gap summary

Tradeoffs:

- pooled-only reporting hides regime differences that are already known to
  matter
- pooled plus per-day metrics are much better
- pooled plus per-day metrics plus transfer-gap reporting is the most useful
  and still manageable

Recommendation:

- report:
  - pooled AP and ROC-AUC
  - per-day AP and ROC-AUC
  - explicit validation-to-test gap summaries

### Decision 7: What should drive early stopping and model selection?

Alternatives:

- pooled validation AP only
- mean per-day validation AP
- conservative worst-day validation AP

Tradeoffs:

- pooled validation AP preserves continuity with the current workflow
- mean per-day validation AP is more robust to within-validation day drift
- worst-day validation AP may be too strict for the next exploratory step

Recommendation:

- keep pooled validation AP as the selection metric
- also log per-day validation AP alongside it

### Decision 8: What counts as success for the next candidate on the redesigned benchmark?

Alternatives:

- beat the GBDT baseline immediately
- beat `graph_off_mlp_v1` and improve transfer
- just run stably

Tradeoffs:

- beating GBDT immediately is too strict for the next graph hypothesis
- just running stably is too weak now that the graph infrastructure already
  exists
- beating `graph_off_mlp_v1` locally and improving transfer is the right middle
  ground

Recommendation:

- success should mean:
  - better than the current GraphSAGE-family results
  - ideally better than `graph_off_mlp_v1` on the same local benchmark
  - smaller validation-to-test collapse

### Decision 9: What do we do with the shifted `2022-09-09` day?

Alternatives:

- exclude it
- keep it inside a broader pooled test
- keep it only as a separate stress day

Tradeoffs:

- excluding it would hide a real regime that the project should eventually
  understand
- keeping it inside a broader pooled test preserves realism while reducing
  one-day domination
- keeping it only as a separate stress day is useful later, but not enough by
  itself

Recommendation:

- keep `2022-09-09` inside a broader pooled test together with `2022-09-10`
- optionally still report `2022-09-09` separately as a stress day

### Locked redesign summary

The next debug benchmark should therefore be:

- export window: `2022-09-04` to `2022-09-10`
- train: `2022-09-04` to `2022-09-06`
- validation: `2022-09-07` to `2022-09-08`
- test: `2022-09-09` to `2022-09-10`
- larger fixed sampled limits
- one shared sample manifest reused across models
- pooled and per-day metrics
- pooled validation AP for selection, with per-day validation metrics logged

This redesigned benchmark should be used before implementing and judging
`pair_conditioned_edge_aware_gnn_v1`.

## Input Contract Decisions For `pair_conditioned_edge_aware_gnn_v1`

The next candidate should reuse the current graph export as much as possible,
but it needs a much more explicit input contract than the current GraphSAGE
baseline.

The decisions below lock that contract.

### Decision 1: Should source and target use the same base node feature schema?

Alternatives:

- same schema for both, with role preserved by position
- different source-only and target-only feature sets
- minimal node features and rely mostly on pair features

Tradeoffs:

- the same schema for both source and target is the simplest and most
  comparable option
- different source-only and target-only feature sets could be more tailored,
  but they add complexity early without strong evidence they are needed
- minimal node features would under-test the value of account state, which is
  currently the strongest proven graph-side signal

Recommendation:

- use the same node feature schema for both source and target
- preserve role by position in the scorer

### Decision 2: Which source and target node features should be included?

Alternatives:

- all current dynamic node features plus `entity_type`
- a trimmed “core” subset only
- static-only or very small node state

Tradeoffs:

- using all current dynamic node features plus `entity_type` preserves
  continuity with what already works and avoids confounding the next model with
  a node-feature redesign
- using only a core subset may reduce noise, but it also risks weakening the
  strongest currently proven signal
- static-only or very small node state is too weak given the current findings

Recommendation:

- use all current allowed dynamic node features from
  `account_dynamic_features_by_day`
- keep `entity_type` as the only static model feature

### Decision 3: Should the scorer see raw node features, learned node representations, or both?

Alternatives:

- raw node features only
- learned node representations only
- both raw node features and learned node representations

Tradeoffs:

- raw node features only may work, but then the graph encoder contributes very
  little
- learned node representations only already underperformed in the current
  GraphSAGE phase
- using both matches the strongest lesson so far: preserving raw node-state
  signal helps materially

Recommendation:

- use both raw node features and learned node representations

### Decision 4: Should identity-like static features beyond `entity_type` be included?

Alternatives:

- `entity_type` only
- add bank or account identifiers or near-identifiers
- no static features at all

Tradeoffs:

- keeping `entity_type` only preserves the current anti-memorization
  discipline
- adding identifiers or near-identifiers risks shortcut learning and weakens
  comparability with the clean tabular benchmark
- dropping all static features would remove one safe and plausible signal for
  little gain

Recommendation:

- keep `entity_type` only

### Decision 5: Should the next scorer include explicit pair features?

Alternatives:

- no explicit pair features, only source and target node state
- explicit pair features in the scorer
- pair features only, with weaker node context

Tradeoffs:

- omitting explicit pair features would fail to test the actual next
  hypothesis
- adding pair features directly into the scorer tests whether source-target
  relation state adds value
- relying on pair features alone would throw away proven account-local signal

Recommendation:

- include explicit pair features in the scorer

### Decision 6: Which pair features should be included?

Alternatives:

- a small core pair set only
- the full current exported prior-only pair state
- learned pair embeddings only, without explicit engineered pair features

Tradeoffs:

- a small core pair set is cleaner, but it risks under-testing the
  pair-conditioned hypothesis
- the full current exported prior-only pair state is broader and more faithful
  to the “edge-aware” goal, though it may include some redundant or weak
  features
- learned pair embeddings only would be more opaque in the first serious
  pair-conditioned attempt

Recommendation:

- use the full current exported prior-only directed pair state:
  - `is_cross_bank_edge`
  - `is_self_loop_edge`
  - `prior_tx_count`
  - `prior_total_amount_paid`
  - `prior_total_amount_received`
  - `prior_avg_amount_paid`
  - `prior_avg_amount_received`
  - `prior_max_amount_paid`
  - `prior_max_amount_received`
  - `prior_payment_format_diversity`
  - `prior_payment_currency_diversity`
  - `prior_receiving_currency_diversity`
  - `prior_amount_mismatch_fraction`
  - `prior_currency_mismatch_fraction`
  - `prior_whole_amount_fraction`
  - `prior_1d_tx_count`
  - `prior_seconds_since_previous_tx_clean`
  - `pair_active_day_count`
  - `pair_days_since_first_seen`
  - `pair_days_since_last_activity`

Confidence:

- medium
- this is one of the two decisions that should stay easy to revisit later

### Decision 7: How should a scored transaction with no prior pair row be handled?

Alternatives:

- drop those rows
- impute zero or default pair values and add an explicit availability flag
- materialize dense zero rows for every possible scored pair

Tradeoffs:

- dropping those rows would remove an important kind of case, especially new
  source-target relations
- imputation plus an explicit flag is simple, auditable, and semantically clear
- dense zero materialization is wasteful and unnecessary

Recommendation:

- use sparse pair lookup
- if no prior pair row exists:
  - fill pair features with zero or default values
  - add `has_prior_pair = 0`
- if a prior pair row exists:
  - set `has_prior_pair = 1`

### Decision 8: Should pair features be strictly prior-only?

Alternatives:

- prior-only pair state
- current-transaction-conditioned pair features
- both immediately

Tradeoffs:

- prior-only pair state is clean and leak-safe
- current-transaction-conditioned pair features may be powerful, but they
  introduce leakage risk and make the first interpretation harder
- using both immediately adds too much complexity

Recommendation:

- use strictly prior-only pair state

### Decision 9: Which current transaction features should the scorer include?

Alternatives:

- a minimal amount-and-flag set
- the full reduced `scored_transactions` feature set
- the full engineered transaction row

Tradeoffs:

- a minimal set is too weak and throws away useful current-transaction context
- the full reduced `scored_transactions` feature set keeps the next candidate
  aligned with the current graph phase
- the full engineered transaction row would make the next candidate too close
  to a tabular replay and too easy to misuse

Recommendation:

- keep the current reduced transaction feature set:
  - `amount_paid`
  - `amount_received`
  - `log_amount_paid`
  - `log_amount_received`
  - `absolute_amount_difference`
  - `received_to_paid_ratio`
  - `payment_format`
  - `payment_currency`
  - `receiving_currency`
  - `is_cross_bank`
  - `is_self_loop`
  - `is_amount_mismatch`
  - `is_currency_mismatch`
  - `is_whole_amount_paid`
  - `distance_to_nearest_100_paid`
  - `distance_to_nearest_1000_paid`
  - `hour_of_day`

### Decision 10: Should transaction-category fields stay in the main version?

Alternatives:

- keep them in the main version and run a no-category companion later
- drop them from the main version immediately
- run two equal-status versions from day one

Tradeoffs:

- keeping them in the main version preserves comparability with the current
  baseline policy
- dropping them immediately is cleaner from a shortcut-control perspective, but
  makes the main graph candidate harder to compare to the main tabular
  benchmark
- running two equal-status versions immediately is possible later, but not
  necessary to define the first input contract

Recommendation:

- keep:
  - `payment_format`
  - `payment_currency`
  - `receiving_currency`
- plan a companion `no_transaction_categories` variant later

### Decision 11: Should bank-pair, corridor, or broader global context features be added now?

Alternatives:

- no, keep the next candidate focused on source, target, pair, and current
  transaction
- add bank-pair or corridor context now
- add day-level global context now

Tradeoffs:

- keeping the next candidate focused on source, target, pair, and current
  transaction isolates the pair-conditioned hypothesis cleanly
- adding bank-pair or corridor context now would introduce another relational
  layer before pair-state itself is tested properly
- adding day-level global context would test a different hypothesis entirely

Recommendation:

- do not add corridor or broader global context features yet
- keep the next candidate focused on source, target, pair, and current
  transaction

### Decision 12: Should explicit source-target interaction features derived from node state be added?

Alternatives:

- no explicit hand-built source-target crosses; let the scorer learn them
- add explicit differences or products such as `abs(source-target)` or
  `source-target`
- both

Tradeoffs:

- letting the scorer learn them keeps `v1` cleaner and makes the role of pair
  features easier to interpret
- adding explicit source-target interaction features may help performance, but
  it makes it harder to tell whether gains come from pair-state or from manual
  interaction engineering
- doing both immediately maximizes flexibility but weakens interpretability in
  the first try

Recommendation:

- do not add explicit source-target interaction features in `v1`

Confidence:

- medium
- this is the second decision that should stay easy to revisit later

### Decision 13: How should features be encoded and scaled?

Alternatives:

- standardize numeric features and one-hot categorical features
- learn embeddings for all categorical features immediately
- use minimal preprocessing and let the model handle raw scales

Tradeoffs:

- standardization plus one-hot encoding is simplest and consistent with current
  work
- learned embeddings for all categorical features may help later, but they add
  more moving parts
- minimal preprocessing is risky for neural optimization

Recommendation:

- standardize all numeric node, pair, and transaction features
- one-hot:
  - `entity_type`
  - transaction categories

### Decision 14: Should source-target pair state be directional or symmetric?

Alternatives:

- directional pair state `source -> target`
- symmetric pair state
- both

Tradeoffs:

- directional pair state matches the business meaning of payment direction
- symmetric pair state throws away useful sender-receiver asymmetry
- using both may be interesting later, but is unnecessary now

Recommendation:

- use directional pair state `source -> target`

### Locked input summary

The input contract for `pair_conditioned_edge_aware_gnn_v1` should therefore
be:

- Source input:
  - all current dynamic node features
  - `entity_type`
  - raw source features plus learned source representation
- Target input:
  - same schema as source
  - raw target features plus learned target representation
- Pair input:
  - full current exported prior-only directed pair state
  - plus `has_prior_pair`
- Transaction input:
  - the current reduced `scored_transactions` feature set
  - including transaction categories in the main version
- Explicit exclusions:
  - raw IDs
  - bank or account near-identifiers
  - current-transaction-conditioned pair features
  - corridor or global context features for now

Medium-confidence decisions to revisit later if needed:

- full pair feature set vs a trimmed core pair set
- no explicit source-target cross features vs adding handcrafted interactions

## Model Skeleton Decisions For `pair_conditioned_edge_aware_gnn_v1`

The next candidate should be structurally simple, explicitly pair-conditioned,
and hard to misinterpret.

The decisions below lock that first model skeleton.

### Decision 1: What should the main model family be?

Alternatives:

- a pair-conditioned MLP with no neighborhood passing
- a shallow edge-aware transaction model with one contextual graph step
- a deeper message-passing model

Tradeoffs:

- a pair-conditioned MLP is the cleanest way to test whether pair-state helps,
  but it does not really test graph context
- a shallow edge-aware transaction model still tests graph structure while
  staying closer to the business question
- a deeper message-passing model risks repeating the same over-mixing problem
  already seen in the GraphSAGE phase

Recommendation:

- main candidate: one shallow edge-aware transaction model
- mandatory local control: a pair-conditioned MLP with the same inputs but no
  graph step

Confidence:

- medium
- this is one of the core design points to revisit quickly if `v1`
  underperforms badly

### Decision 2: Should source and target share the same node encoder?

Alternatives:

- shared node encoder
- separate source and target encoders

Tradeoffs:

- a shared encoder is simpler and more data-efficient
- separate encoders might capture role asymmetry better, but they add
  parameters and complexity early

Recommendation:

- use a shared node encoder
- preserve source versus target by position in the final scorer

### Decision 3: Should there be a dedicated pair encoder?

Alternatives:

- no dedicated pair encoder, feed raw pair features directly to the scorer
- a small dedicated pair encoder
- a large or deep pair encoder

Tradeoffs:

- feeding raw pair features directly to the scorer is simplest, but less
  expressive
- a small pair encoder lets the model compress relation state cleanly
- a large or deep pair encoder is too much for `v1`

Recommendation:

- use a small dedicated pair encoder

### Decision 4: Should there be a dedicated transaction encoder?

Alternatives:

- raw transaction features directly to the scorer
- a small transaction encoder
- a deeper transaction tower

Tradeoffs:

- raw transaction features are workable, but a small encoder gives cleaner
  representation learning
- a deeper tower is unnecessary for the first try

Recommendation:

- use a small transaction encoder

### Decision 5: How much neighborhood passing should remain?

Alternatives:

- none
- one shallow directed edge-aware step
- multi-hop propagation

Tradeoffs:

- no neighborhood passing is safest and easiest to interpret
- one shallow step is the best compromise if graph context is still to be
  tested
- multi-hop propagation is too close to the broad-smoothing failure mode
  already observed

Recommendation:

- use one shallow directed edge-aware step
- do not use multi-hop propagation in `v1`

Confidence:

- medium
- if this fails, the next fallback should be “no graph step, pair-conditioned
  scorer only”

### Decision 6: How should edge semantics enter the model?

Alternatives:

- final scorer only
- edge-aware update only
- both

Tradeoffs:

- scorer-only is simplest and already useful
- update-only is too indirect
- using both lets the model use pair semantics for local context and for the
  final decision

Recommendation:

- use both
- full pair representation in the final scorer
- compact edge-conditioned signal in the shallow graph step

Confidence:

- medium
- this is another decision that should remain easy to revisit

### Decision 7: What should the shallow graph step actually update?

Alternatives:

- update both source and target node representations from their neighborhoods
- update only source-side context
- update neither, and keep graph context out of `v1`

Tradeoffs:

- updating both source and target is more symmetric and general
- source-only is tempting, but too assumption-heavy this early
- updating neither collapses back toward the pair-conditioned MLP control

Recommendation:

- update both source and target contextual representations
- do this with only one shallow step and strong residual preservation

### Decision 8: Should raw node features bypass the graph step?

Alternatives:

- no, only learned contextual node states go to the scorer
- yes, raw node features bypass the graph step and are concatenated at the end
- both, but through a learned gate

Tradeoffs:

- no bypass repeats a known failure mode
- direct bypass preserves the strongest proven signal
- a learned gate may help later, but adds complexity now

Recommendation:

- raw node features must bypass the graph step
- concatenate raw and contextual representations in the scorer

### Decision 9: Should the final scorer also see the pair representation directly?

Alternatives:

- no
- yes
- yes, plus explicit hand-built source-target interaction features

Tradeoffs:

- not giving the final scorer direct pair representation would undercut the
  whole pair-conditioned hypothesis
- giving the scorer the pair representation is the cleanest test of that
  hypothesis
- adding explicit hand-built cross features now would blur interpretation

Recommendation:

- yes
- the final scorer should take:
  - raw source features
  - raw target features
  - contextual source representation
  - contextual target representation
  - pair representation
  - transaction representation

### Decision 10: What should the final scorer architecture be?

Alternatives:

- linear layer
- small MLP
- bilinear or matching-heavy architecture

Tradeoffs:

- a linear layer is too weak
- a small MLP is flexible and easy to debug
- bilinear or matching-heavy designs are interesting later, but too much for
  the first attempt

Recommendation:

- use a small MLP scorer
- likely one or two hidden layers, not deep

### Decision 11: Should the next candidate include a pair-conditioned non-GNN control?

Alternatives:

- no, compare only to graph-off and GBDT
- yes, add a pair-conditioned MLP control with the same source, target, pair,
  and transaction inputs

Tradeoffs:

- without this control, it would be hard to tell whether gains come from pair
  features or actual graph context
- with it, the interpretation becomes much cleaner

Recommendation:

- yes
- add `pair_conditioned_mlp_v1` as a mandatory local control

### Decision 12: Should the edge-aware step use the full pair feature vector or a compact subset?

Alternatives:

- full pair vector
- compact subset for graph update, full pair vector only in the scorer
- no pair features in graph update

Tradeoffs:

- using the full pair vector everywhere may be noisy and overcomplicated
- using a compact subset in the update plus the full pair vector in the scorer
  is a good middle ground
- using no pair features in the graph update weakens the “edge-aware” part too
  much

Recommendation:

- use a compact subset in the graph step
- use the full pair vector in the final scorer

Suggested compact subset for the graph step:

- `has_prior_pair`
- `prior_tx_count`
- `prior_1d_tx_count`
- `prior_seconds_since_previous_tx_clean`
- `prior_total_amount_paid`
- `prior_total_amount_received`
- `prior_amount_mismatch_fraction`
- `prior_currency_mismatch_fraction`
- `is_cross_bank_edge`
- `is_self_loop_edge`

Confidence:

- medium
- this edge-feature selection should remain easy to revisit later

### Decision 13: What objective should be used first?

Alternatives:

- weighted BCE
- focal loss
- ranking loss

Tradeoffs:

- weighted BCE keeps comparability with the current graph phase
- focal loss may help later, but adds another tuning axis
- ranking loss is interesting, but not the cleanest first choice

Recommendation:

- use weighted BCE first

### Decision 14: What should count as the “real graph” contribution in this model?

Alternatives:

- pair features alone
- shallow edge-aware contextualization alone
- pair features plus shallow edge-aware contextualization

Tradeoffs:

- pair features alone are important, but they are more relation-state modeling
  than graph-context modeling
- contextualization alone is too weak given current evidence
- combining both gives the next candidate the fairest shot

Recommendation:

- define the graph contribution as pair features plus shallow edge-aware
  contextualization
- always compare against:
  - `graph_off_mlp_v1`
  - `pair_conditioned_mlp_v1`

### Locked model skeleton summary

The first model skeleton for `pair_conditioned_edge_aware_gnn_v1` should be:

- shared source and target node encoder
- small pair encoder
- small transaction encoder
- one shallow directed edge-aware contextual step
- raw source and target node features bypassed directly to the scorer
- final scorer MLP over:
  - raw source features
  - raw target features
  - contextual source representation
  - contextual target representation
  - pair representation
  - transaction representation

Required comparison set:

- GBDT as the primary strong benchmark
- `graph_off_mlp_v1`
- `pair_conditioned_mlp_v1`
- `pair_conditioned_edge_aware_gnn_v1`

Medium-confidence decisions to revisit later if needed:

- one shallow edge-aware step vs no graph step at all
- pair features entering both the graph step and the scorer
- compact edge-update subset vs some other edge-feature selection

## Architecture Sketch Decisions For `pair_conditioned_edge_aware_gnn_v1`

The first version of the next candidate should be modular, easy to ablate, and
easy to compare against its controls.

The decisions below lock the intended architecture sketch.

### Decision 1: What should the overall module layout be?

Alternatives:

- one monolithic scorer on concatenated raw inputs
- modular encoders plus one shallow edge-aware contextual step plus final
  scorer
- a deeper multi-stage architecture

Tradeoffs:

- a monolithic scorer is simple, but it makes it harder to understand where
  any gain comes from
- a modular layout is much easier to diagnose and compare against controls
- a deeper multi-stage architecture adds too much complexity for `v1`

Recommendation:

- use a modular layout:
  - node encoder
  - pair encoder
  - transaction encoder
  - one shallow edge-aware contextual step
  - final scorer

### Decision 2: What should the node encoder be?

Alternatives:

- linear projection only
- small MLP
- deeper tower

Tradeoffs:

- a linear projection may be too weak
- a small MLP is flexible and still easy to debug
- a deeper tower is unnecessary early

Recommendation:

- use a small shared node MLP

### Decision 3: What should the pair encoder be?

Alternatives:

- raw pair features directly into the scorer
- small pair MLP
- deeper pair tower

Tradeoffs:

- raw pair features are simplest, but less expressive
- a small pair MLP gives a compact learned relation representation
- a deeper pair tower is too much for `v1`

Recommendation:

- use a small pair MLP

### Decision 4: What should the transaction encoder be?

Alternatives:

- raw transaction features directly into the scorer
- small transaction MLP
- separate numeric and categorical towers

Tradeoffs:

- raw transaction features are workable, but a small encoder gives cleaner
  representation learning
- separate numeric and categorical towers may help later, but they add
  complexity too early

Recommendation:

- use a small transaction MLP

### Decision 5: Should incoming and outgoing graph context be kept separate?

Alternatives:

- one merged neighborhood context
- separate incoming and outgoing contexts
- outgoing-only context

Tradeoffs:

- one merged context is simpler, but it loses payment directionality
- separate incoming and outgoing contexts fit the business meaning better
- outgoing-only context is too assumption-heavy this early

Recommendation:

- keep incoming and outgoing contexts separate

Confidence:

- medium
- this should stay easy to revisit later if `v1` becomes too complex or
  unstable

### Decision 6: What should each message depend on?

Alternatives:

- neighbor node representation plus edge representation
- self node representation plus neighbor node representation plus edge
  representation
- edge representation only

Tradeoffs:

- neighbor plus edge is already decent
- self plus neighbor plus edge gives the update more context about the
  relation relative to the current node
- edge-only is too weak

Recommendation:

- use:
  - self node representation
  - neighbor node representation
  - edge representation

Confidence:

- medium
- this is a reasonable default, but a simpler message function might turn out
  to be better in practice

### Decision 7: What aggregation operator should the shallow graph step use?

Alternatives:

- mean aggregation
- sum aggregation
- attention-weighted aggregation

Tradeoffs:

- mean is stable and simple
- sum is more degree-sensitive, which may be undesirable here
- attention is expressive, but adds another layer of complexity before the
  simpler version is tested

Recommendation:

- use mean aggregation over learned messages

Confidence:

- medium
- this is one of the first things to revisit if `v1` underperforms

### Decision 8: What should the node update rule be after aggregation?

Alternatives:

- replace the node state with aggregated context
- residual update with the previous node state preserved
- GRU-style recurrent update

Tradeoffs:

- full replacement risks repeating the “wash out local signal” problem
- residual preservation directly addresses the strongest current lesson
- GRU-style updates are interesting later, but too much for `v1`

Recommendation:

- use a residual update
- preserve the base node representation strongly

### Decision 9: What exact representations should go into the final scorer?

Alternatives:

- raw source and target features plus pair plus transaction
- contextual source and target only plus pair plus transaction
- raw source and target plus contextual source and target plus pair plus
  transaction

Tradeoffs:

- raw-only would underuse the graph step
- contextual-only repeats a known failure mode
- using both is most aligned with current evidence

Recommendation:

- use:
  - raw source features
  - raw target features
  - contextual source representation
  - contextual target representation
  - pair representation
  - transaction representation

### Decision 10: What should the final scorer be?

Alternatives:

- linear layer
- small MLP
- more structured matching architecture

Tradeoffs:

- a linear layer is too weak
- a small MLP is flexible and easy to ablate
- a more structured matching architecture is interesting later, but not first

Recommendation:

- use a small MLP scorer

### Decision 11: What should `pair_conditioned_mlp_v1` look like?

Alternatives:

- a loosely related simpler baseline
- the same encoders and final scorer, but no graph step
- no pair-conditioned control at all

Tradeoffs:

- a loosely related control is harder to interpret
- a structurally parallel control makes comparisons much cleaner
- no pair-conditioned control leaves too much ambiguity

Recommendation:

- use the same encoders and the same final scorer family, but with no graph
  step
- in that control, use:
  - raw source and target features
  - base encoded source and target representations
  - pair representation
  - transaction representation

### Decision 12: Should the edge-aware step use the full pair feature vector or a compact subset?

Alternatives:

- full pair vector in the graph step
- compact subset in the graph step, full pair vector only in the scorer
- no pair features in the graph step

Tradeoffs:

- the full pair vector in the graph step may be noisy and harder to optimize
- a compact subset in the graph step plus the full pair vector in the scorer
  is a good middle ground
- no pair features in the graph step weakens the “edge-aware” claim too much

Recommendation:

- use a compact subset in the graph step
- use the full pair vector in the scorer

Suggested compact subset for the graph step:

- `has_prior_pair`
- `prior_tx_count`
- `prior_1d_tx_count`
- `prior_seconds_since_previous_tx_clean`
- `prior_total_amount_paid`
- `prior_total_amount_received`
- `prior_amount_mismatch_fraction`
- `prior_currency_mismatch_fraction`
- `is_cross_bank_edge`
- `is_self_loop_edge`

Confidence:

- medium
- this edge-feature selection should remain easy to revisit later

### Decision 13: What hidden width should `v1` use?

Alternatives:

- `32`
- `64`
- `128`

Tradeoffs:

- `32` may be too narrow for all the input families
- `64` is a good balance between capacity and stability
- `128` may be too much for the first attempt

Recommendation:

- use `64` as the common working width:
  - node encoder output: `64`
  - pair encoder output: `64`
  - transaction encoder output: `64`
  - contextual node representation: `64`

Confidence:

- medium
- this is a sensible default, but still a tuning-sensitive choice

### Decision 14: What objective should the first version use?

Alternatives:

- weighted BCE
- focal loss
- ranking loss

Tradeoffs:

- weighted BCE preserves continuity with current graph work
- focal loss may help later, but adds another tuning axis
- ranking loss is interesting, but not first

Recommendation:

- use weighted BCE

### Locked architecture sketch summary

The first architecture sketch for `pair_conditioned_edge_aware_gnn_v1` should
be:

- `raw_node_features -> shared NodeMLP -> base_node_repr`
- `raw_pair_features -> PairMLP -> pair_repr`
- `raw_tx_features -> TxMLP -> tx_repr`

Then one shallow directed edge-aware contextual step:

- for each node, compute:
  - incoming aggregated message
  - outgoing aggregated message
- each message depends on:
  - self base node representation
  - neighbor base node representation
  - compact edge feature subset
- aggregate with mean
- update node context with a residual rule

Then final scoring:

- `score_tx(source, target) = ScorerMLP([raw_source, raw_target, ctx_source, ctx_target, pair_repr, tx_repr])`

The paired local control should be:

- `pair_conditioned_mlp_v1 = ScorerMLP([raw_source, raw_target, base_source, base_target, pair_repr, tx_repr])`
- no graph step

Medium-confidence decisions to revisit later if needed:

- separate incoming and outgoing contexts vs one merged context
- message function using self + neighbor + edge
- mean aggregation vs something more expressive
- compact edge-update subset selection
- width `64` vs some nearby alternative

## Implementation Plan For `pair_conditioned_edge_aware_gnn_v1`

The next candidate should be built in a staged way so that benchmark design,
controls, and main-model behavior stay interpretable throughout the
implementation.

The goal of this section is to lock the build order, required artifacts, and
verification checkpoints before coding starts.

### Implementation philosophy

The next phase should follow these principles:

- benchmark first, then model
- controls before the main candidate
- minimal export change before broad refactor
- every stage should leave reusable artifacts behind
- each stage should have a clear stop/go interpretation

### Decision 1: Should benchmark preparation happen before the new model code?

Alternatives:

- implement the new model first and adjust the benchmark later
- prepare the redesigned benchmark first, then implement models
- do both in parallel

Tradeoffs:

- implementing the model first would make later results hard to compare if the
  benchmark changes underneath it
- preparing the benchmark first keeps the next model evaluation interpretable
- doing both in parallel adds avoidable confusion

Recommendation:

- prepare the redesigned benchmark first

### Decision 2: Should export changes be minimal or broad?

Alternatives:

- full export redesign before the next model
- minimal export extension for pair-conditioned scoring
- no export changes, all joins inside the trainer

Tradeoffs:

- a full export redesign is too expensive before the next hypothesis is tested
- minimal export extension keeps the graph contract stable while making the
  next model much easier to audit
- pushing all joins inside the trainer would make the implementation harder to
  reason about and easier to mismatch across models

Recommendation:

- use a minimal export extension
- do not do a full export redesign first

### Decision 3: Should a shared sample manifest be created before training?

Alternatives:

- no, let each trainer sample its own rows
- yes, materialize one shared sample manifest first

Tradeoffs:

- independent sampling keeps each trainer simpler, but weakens comparability
- a shared sample manifest makes cross-model comparisons cleaner and removes a
  known source of confusion from the earlier GNN stability work

Recommendation:

- materialize one shared sample manifest first

### Decision 4: Which model should be implemented first?

Alternatives:

- the main pair-conditioned edge-aware GNN first
- `pair_conditioned_mlp_v1` first
- both together

Tradeoffs:

- implementing the main GNN first skips the most important new local control
- implementing `pair_conditioned_mlp_v1` first isolates the value of pair
  features before graph context is added
- doing both together is possible, but it weakens stage-by-stage diagnosis

Recommendation:

- implement `pair_conditioned_mlp_v1` first
- then implement `pair_conditioned_edge_aware_gnn_v1`

### Decision 5: Should `graph_off_mlp_v1` be rerun on the redesigned benchmark?

Alternatives:

- no, rely on earlier graph-off results
- yes, rerun it on the redesigned benchmark

Tradeoffs:

- earlier graph-off results are tied to older debug slices and are no longer
  sufficient once the benchmark changes
- rerunning graph-off keeps the local comparison set coherent

Recommendation:

- rerun `graph_off_mlp_v1` on the redesigned benchmark

### Proposed script sequence

The next implementation should be split into explicit stages with dedicated
scripts.

Recommended new scripts:

1. `scripts/18_prepare_pair_conditioned_benchmark_v1.py`
   Responsibilities:
   - build or reuse the redesigned debug export window
   - create one shared sample manifest for train/validation/test
   - create any minimal pair-lookup or joined benchmark artifacts needed by the
     next models
   - write benchmark metadata and manifest files

2. `scripts/19_train_pair_conditioned_mlp_v1.py`
   Responsibilities:
   - train the pair-conditioned non-GNN control
   - use the shared sample manifest
   - write metrics and prediction artifacts in the same style as other
     modeling scripts

3. `scripts/20_train_pair_conditioned_edge_aware_gnn_v1.py`
   Responsibilities:
   - train the main next GNN candidate
   - use the same benchmark artifacts and same sample manifest
   - expose the shallow edge-aware step cleanly

4. Optional next utility after that:
   - `scripts/21_compare_pair_conditioned_models.py`
   Responsibilities:
   - summarize results across:
     - `graph_off_mlp_v1`
     - `pair_conditioned_mlp_v1`
     - `pair_conditioned_edge_aware_gnn_v1`
   - report pooled and per-day metrics
   - report validation-to-test gaps

### Recommended artifact layout

The next phase should create a dedicated benchmark-preparation directory under
`data/8_graph_export/` and dedicated modeling directories under
`data/7_modeling/`.

Recommended benchmark-prep output:

- `data/8_graph_export/pair_conditioned_benchmark_v1_debug/`
  - benchmark metadata
  - shared sample manifest
  - split manifests
  - any minimal pair lookup or joined scoring artifacts
  - validation report for the prepared benchmark

Recommended modeling outputs:

- `data/7_modeling/graph_off_mlp_v1_pair_conditioned_benchmark/`
- `data/7_modeling/pair_conditioned_mlp_v1/`
- `data/7_modeling/pair_conditioned_edge_aware_gnn_v1/`

### Stage-by-stage execution order

Stage 1: benchmark preparation

- implement `18_prepare_pair_conditioned_benchmark_v1.py`
- target benchmark:
  - export window `2022-09-04` to `2022-09-10`
  - train `2022-09-04` to `2022-09-06`
  - validation `2022-09-07` to `2022-09-08`
  - test `2022-09-09` to `2022-09-10`
- materialize one shared sample manifest
- verify:
  - row counts by split
  - positive counts by split
  - pair lookup coverage
  - consistent source/target/pair joins

Stage 2: rerun local non-graph control

- rerun `graph_off_mlp_v1` on the redesigned benchmark
- verify:
  - pooled metrics
  - per-day metrics
  - validation-to-test gap

Stage 3: implement `pair_conditioned_mlp_v1`

- build the pair-conditioned non-GNN control first
- verify:
  - it consumes the intended source/target/pair/transaction inputs
  - it matches the shared benchmark manifest
  - it writes standard artifacts

Stop/go interpretation after Stage 3:

- if `pair_conditioned_mlp_v1` does not beat or at least clarify the behavior
  of `graph_off_mlp_v1`, then the pair-conditioned hypothesis may already be
  weaker than expected
- if it does improve over graph-off, then the value of explicit pair-state is
  supported before graph context is added

Stage 4: implement `pair_conditioned_edge_aware_gnn_v1`

- add the shallow edge-aware contextual step on top of the same benchmark and
  same base inputs
- verify:
  - it consumes the same sample manifest
  - it uses the locked compact edge subset in the graph step
  - it preserves raw node bypass into the scorer

Stop/go interpretation after Stage 4:

- if the main GNN does not beat `pair_conditioned_mlp_v1`, then explicit pair
  modeling may be sufficient and graph context may still not be helping
- if it beats `pair_conditioned_mlp_v1`, then the added graph step is
  contributing meaningful value

Stage 5: comparison and diagnosis

- compare:
  - `graph_off_mlp_v1`
  - `pair_conditioned_mlp_v1`
  - `pair_conditioned_edge_aware_gnn_v1`
- report:
  - pooled validation/test AP and ROC-AUC
  - per-day metrics
  - validation-to-test gap
  - feature/input family interpretation where possible

### Verification checklist

The next implementation should not be treated as complete until the following
checks pass:

- benchmark-prep artifacts are reproducible
- shared sample manifest is reused across all compared models
- source/target/pair joins are consistent and auditable
- missing-pair handling is explicit through `has_prior_pair`
- pair-conditioned MLP and pair-conditioned GNN consume the same input contract
- per-day metrics are reported, not just pooled metrics
- validation-to-test transfer is explicitly inspected

### Current recommended build order

The next coding sequence should therefore be:

1. `18_prepare_pair_conditioned_benchmark_v1.py`
2. rerun `graph_off_mlp_v1` on the redesigned benchmark
3. `19_train_pair_conditioned_mlp_v1.py`
4. `20_train_pair_conditioned_edge_aware_gnn_v1.py`
5. optional comparison utility if needed

This is the cleanest implementation order for the next GNN hypothesis.

## Pair-Conditioned Edge-Aware GNN Lessons Learned

The first edge-aware candidate was implemented and benchmarked against the same
shared sampled benchmark used by `graph_off_mlp_v1` and
`pair_conditioned_mlp_v1`.

The short result is:

- `pair_conditioned_mlp_v1` is currently the stronger local model
- the first shallow edge-aware graph step did not improve on it
- the failure is concentrated rather than uniform

Current benchmark takeaways:

- `pair_conditioned_mlp_v1`
  - validation AP around `0.234`
  - test AP around `0.233`
- `pair_conditioned_edge_aware_gnn_v1`
  - validation AP around `0.193`
  - test AP around `0.018`

So the graph step did not simply add noise everywhere. It raised validation
performance somewhat, but transferred very poorly to the hardest test day.

### Focused Diagnosis

A dedicated diagnosis was run with:

- `scripts/21_diagnose_pair_conditioned_edge_aware_failure.py`

Key saved artifacts:

- `data/7_modeling/pair_conditioned_edge_aware_diagnosis/diagnosis_report.md`
- `data/7_modeling/pair_conditioned_edge_aware_diagnosis/diagnosis_summary.json`
- `data/7_modeling/pair_conditioned_edge_aware_diagnosis/bucket_comparison.csv`
- `data/7_modeling/pair_conditioned_edge_aware_diagnosis/top_target_concentration.csv`

### What The Diagnosis Showed

The strongest negative evidence is on `2022-09-09`:

- on that day, MLP AP is about `0.228`
- on that day, GNN AP is about `0.011`
- at the top `0.1%` alert slice:
  - the MLP still captures real positives
  - the GNN captures `0` positives

The failure is especially concentrated in two places:

- prior-pair rows (`has_prior_pair = 1`)
- high-hub target rows, especially targets with very large prior total volume

The most operationally important finding is that the GNN top `0.1%` slice on
`2022-09-09` is almost entirely concentrated on two target accounts, with one
target alone accounting for about `91%` of the slice.

Those targets are extreme hubs with:

- extremely large prior total transaction counts
- very large prior outbound `1d` activity
- very recent outbound activity

This is strong evidence that the current shallow graph step is over-amplifying
hub-centered neighborhood structure and washing out pair-specific suspiciousness
instead of improving it.

### Current Interpretation

The project should treat this as meaningful negative evidence about this
specific shallow graph design:

- graph context is not helping yet in the way currently formulated
- explicit pair-state remains useful
- broad or hub-sensitive contextualization is still a major failure mode

So the current working conclusion is:

- keep `pair_conditioned_mlp_v1` as the stronger local control
- keep `pair_conditioned_edge_aware_gnn_v1` as a documented negative result
- do not add more graph depth on top of this exact design before changing the
  inductive bias

### Implication For The Next Iteration

The next graph iteration should focus on reducing hub contamination rather than
increasing graph complexity. Plausible directions include:

- stronger pair-preserving gating before any neighborhood aggregation
- context restricted to a smaller or more selective neighborhood
- edge-aware updates that explicitly discount extreme hub traffic
- hybrid approaches where graph structure contributes features without being
  allowed to dominate the final ranking

### New Lessons Learned

The pair-conditioned edge-aware GNN iteration produced a new set of lessons
that are distinct from the earlier GraphSAGE findings.

- pair state is real signal. That is the biggest positive result. The jump from
  `graph_off_mlp_v1` to `pair_conditioned_mlp_v1` proves it.
- graph context is dangerous if it overrides pair signal. That is the biggest
  negative result from the first edge-aware GNN.
- hub contamination is now a concrete diagnosed failure mode, not just a vague
  suspicion. On `2022-09-09`, the GNN top alerts collapsed onto two hub targets
  (`data/7_modeling/pair_conditioned_edge_aware_diagnosis/diagnosis_report.md`).
- validation improvement is not enough. The edge-aware GNN reached validation
  AP around `0.193`, but test AP collapsed to about `0.018`, so transfer on
  shifted days matters more than local fit
  (`data/7_modeling/pair_conditioned_edge_aware_gnn_v1/metrics.json`).
- the next GNN should keep graph context subordinate. That is now the right
  design principle for the next graph iteration, and it is already reflected in
  the planning direction above.

## Recommended Next GNN Architecture (Big Picture)

- Keep the transaction-level benchmark contract unchanged so the next GNN stays
  directly comparable to `GBDT`, `graph_off_mlp_v1`, and
  `pair_conditioned_mlp_v1`.
- Keep the pair-conditioned scorer as the backbone. The next GNN should start
  from the already-strong source, target, pair, and current-transaction setup
  rather than replacing it.
- Make graph context explicitly subordinate to pair-specific signal. The next
  design should use strong pair-preserving gating or residual controls so
  neighborhood context cannot overwhelm the source-target relation.
- Reduce hub contamination by construction. The next model should use a more
  selective context mechanism than broad hub-sensitive aggregation, especially
  around extreme high-volume targets.
- Prefer graph context as a constrained additive signal rather than the main
  decision path. In practical terms, the next GNN should behave more like
  “pair-conditioned scorer plus carefully filtered graph context” than “graph
  model that also sees pair features.”
- Keep `pair_conditioned_mlp_v1` as the mandatory local control. The next GNN
  only counts as an improvement if it adds value beyond that stronger baseline,
  not just beyond earlier GraphSAGE-style models.
