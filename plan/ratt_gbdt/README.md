# RATT-GBDT Phase Contract (`ratt_gbdt_v1`)

This document defines the planning contract for the next non-mainstream baseline
candidate.

- **RATT-GBDT** = retained family name for a **Pair-Conditioned
  Retrieval-Augmented Transaction scorer + GBDT Stacker**

The intent is to test whether pair-conditioned local scoring enriched with
strictly historical analog retrieval can improve transfer robustness and
challenge the current non-GNN headline baseline, while keeping graph-like
context **additive**, **diagnosable**, and **subordinate** to the local query
path.

This is a planning and commitment document. Completed runs and benchmark
summaries should later be recorded under `results/` and `data/7_modeling/`.

---

## Relationship To Existing Baselines

This phase does **not** replace the current baselines. It extends them.

Current known facts that motivate this phase:

- The official non-GNN baseline (`engineered_full`) is strong and stable enough
  to act as the main benchmark to beat.
- Pair-conditioned local scoring is a strong concept and should remain central.
- Broad graph context can hurt transfer when it dominates local pair signal.
- Validation-to-test regime shift exists and should be explicitly addressed.

So the question for `ratt_gbdt_v1` is:

- Can retrieval-augmented pair-conditioned scoring improve shifted-day transfer
  without sacrificing the strengths of the current tabular contract?

---

## Locked Carry-Over Decisions

These decisions are inherited and remain fixed unless a future phase explicitly
reopens them:

- prediction unit remains **transaction-level classification**
- label remains `is_laundering`
- chronological split contract remains unchanged
- primary ranking focus remains AP / PR-AUC, with top alert-slice metrics
- raw identity columns remain forbidden as direct model features
- strict no-leakage point-in-time discipline remains mandatory
- all new model claims must be compared to the current official baseline

---

## Benchmark Scope And Claim Ladder

Locked choice:

- use a two-stage claim ladder

Stage A: sampled benchmark proof

- use the existing pair-conditioned sampled benchmark as the first proving
  ground for retrieval design, ablations, and diagnostics
- treat these results as **exploratory and directional**, not as headline
  project claims

Stage B: official full-split rerun

- only make canonical project-level "beats the baseline" claims after rerunning
  the chosen configuration on the full locked chronological split comparable to
  `engineered_full`

Why this is locked:

- the sampled benchmark is the right place to debug retrieval and stacking
- the full locked split is the right place to make canonical claims
- collapsing those two scopes into one would either slow iteration too much or
  overstate exploratory results

Reporting rule:

- every run must explicitly state whether it belongs to `sampled_debug` or
  `official_full` scope

---

## Phase Objectives

Primary objective:

- produce one retrieval-augmented, pair-conditioned model family that has a
  realistic chance to beat the official non-GNN baseline under the same
  benchmark discipline

Secondary objectives:

- improve transfer robustness under shifted-day test conditions
- expose where retrieval helps or fails through mandatory ablations
- keep the architecture interpretable enough for diagnosis and future iteration

Non-objectives:

- proving production-grade AML realism
- replacing the current baseline reporting contract
- introducing unbounded model complexity without controls

---

## High-Level Architecture

`ratt_gbdt_v1` has two stages:

1. **RATT scorer**
   - pair-conditioned transaction scorer
   - retrieval-augmented with strictly historical analog context
   - local query path remains dominant
   - outputs score/logit plus retrieval diagnostics

2. **GBDT stacker**
   - consumes:
     - engineered tabular features
     - RATT score/logit outputs
     - retrieval summary features
   - outputs final ranked score used for benchmark comparisons

First-iteration implementation rule:

- the first exact `v1` implementation should start with the already-strong
  pair-conditioned local path plus deterministic retrieval summaries
- a lightweight token-attention variant is an immediate follow-up ablation
  inside the same family, not a prerequisite for the first proof

Guiding principle:

- retrieval context is supportive, not dominant
- final ranking can fall back to strong tabular structure if neural or
  retrieval signals drift

---

## Decision Record

### 1. Prediction Task

Locked choice:

- transaction-level binary classification (`is_laundering`)

Alternatives considered:

- account-level risk prediction
- attempt-level prediction

Tradeoffs:

- account/attempt tasks may be interesting but break direct comparability with
  current benchmark artifacts
- transaction-level keeps continuity with existing model records and alert-slice
  metrics

Reason for the choice:

- continuity and comparability are critical for judging whether the new model
  actually improves the project

Confidence:

- **high**

### 2. Model Family

Locked choice:

- pair-conditioned retrieval-augmented scorer + GBDT stacker, with a staged
  `v1` implementation path

Alternatives considered:

- pure GBDT with manual retrieval features only
- pure neural end-to-end model without stacker
- immediate temporal GNN

Tradeoffs:

- pure GBDT is simpler but may underuse richer analogy context
- pure neural is flexible but riskier under drift and less aligned with current
  robust baseline practice
- immediate temporal GNN adds heavy complexity before proving retrieval value

Reason for the choice:

- this hybrid is the best balance between novelty and practical robustness
- the staged `v1` path reduces complexity without abandoning the overall family

Confidence:

- **high**

### 3. Retrieval Unit (What Is Retrieved)

Locked choice:

- retrieve **historical transaction episodes** with pair/account anchors and
  point-in-time-safe metadata

Alternatives considered:

- retrieve only source-target pair aggregates
- retrieve only nearest raw transactions
- retrieve graph neighborhoods directly

Tradeoffs:

- pair-only aggregates are cheap but can miss useful context diversity
- raw nearest transactions are expressive but noisy without schema discipline
- full neighborhoods are high-variance and can reintroduce hub contamination

Reason for the choice:

- episode retrieval can keep pair specificity while preserving controlled
  context diversity

Confidence:

- **medium** (episode schema quality will strongly affect outcomes)

### 4. Retrieval Eligibility Window

Locked choice:

- strictly historical retrieval with cutoff at query transaction timestamp

Alternatives considered:

- split-level static index built once per split
- relaxed rolling window with potential post-cutoff leakage

Tradeoffs:

- split-level static index is easier but can blur point-in-time integrity
- relaxed windows are faster but unacceptable for leakage standards

Reason for the choice:

- preserving point-in-time safety is non-negotiable

Confidence:

- **high**

### 5. Retrieval Candidate Pools

Locked choice:

- candidate pools defined by tiers:
  1. same source-target pair
  2. same source with different targets
- canonical `v1` uses only the first two tiers:
  - `same_pair`
  - `same_source`
- behaviorally similar cross-pair analogs remain available only as an explicit
  probe / ablation tier, not as part of the base canonical path
- these tiers must remain **semantically disjoint** in implementation:
  - `same_source` excludes the query target and excludes same-pair spillover
  - `analog` excludes the query source, the query target, and the query pair
- the same-target tier is deferred from the canonical `v1` path and may appear
  only as an explicit later ablation

Alternatives considered:

- same-pair-only retrieval
- same source-target pair + same source + same target + analog
- global ANN over all historical transactions only

Tradeoffs:

- same-pair-only retrieval is precise but brittle on new or sparse pairs
- adding a same-target tier too early is dangerous because high-volume targets
  are a known contamination source under regime shift
- global-only retrieval may overfit spurious similarity and miss explicit pair
  structure

Reason for the choice:

- pair + same-source is the strongest current balance between pair specificity,
  cold-start support, and hub-risk control
- analog retrieval remains useful as a probe, but the sampled-debug suite did
  not show additive value from keeping it in the canonical path

Confidence:

- **high**

### 6. Similarity Signals For Retrieval

Locked choice:

- composite similarity over:
  - transaction-local features
  - source/target dynamic state summaries
  - pair-state summaries
  - coarse temporal regime indicators
- any retrieval configuration that uses transaction-category features must be
  paired with a matched no-transaction-categories ablation

Alternatives considered:

- semantic embedding similarity only
- handcrafted rules only
- strict no-category retrieval similarity in every run

Tradeoffs:

- embedding-only retrieval may be brittle early in training
- rule-only retrieval is stable but too rigid
- forbidding transaction-category similarity entirely may be too restrictive for
  the first pass, but allowing it without ablation would weaken the project's
  shortcut-discipline

Reason for the choice:

- composite retrieval keeps both robustness and adaptability
- the matched ablation keeps the retrieval phase aligned with the existing
  baseline discipline around shortcut-heavy categories

Confidence:

- **medium**

### 7. Number Of Retrieved Episodes (`k`)

Locked choice:

- fixed top-`k` per tier with a global cap and **pair-biased allocation**
- initial default should remain small

Alternatives considered:

- uniform fixed `k` per tier
- very small `k` (1-8)
- very large `k` (128+)
- variable `k` without hard cap

Tradeoffs:

- uniform allocation wastes budget on weaker tiers
- too small misses context
- too large increases noise and memory cost
- uncapped retrieval harms reproducibility and debugging

Reason for the choice:

- pair-biased fixed caps support stable training while keeping the dominant
  evidence source where the project currently expects it

Confidence:

- **medium**

### 8. Retrieval Representation

Locked choice:

- represent retrieved context using typed, interpretable descriptors only:
  - age/recency features
  - role tags (`same_pair`, `same_source`, `analog`)
  - key numeric descriptors
  - key categorical descriptors when allowed by the run contract
  - compact aggregated retrieval summaries for the canonical scorer path
- exclude historical label-derived retrieval features from canonical `v1`

Alternatives considered:

- dense embedding tokens only
- raw feature vectors only
- historical label-derived risk statistics inside retrieval features

Tradeoffs:

- dense-only is compact but opaque
- raw-only is transparent but can be inefficient
- historical label-derived stats may help score, but they weaken realism and
  create an undesirable asymmetry between training-era and future deployment-era
  retrieval

Reason for the choice:

- typed descriptors preserve interpretability and keep the retrieval system
  auditable
- excluding historical label-derived retrieval features makes the first phase
  cleaner and easier to trust

Confidence:

- **high**

### 9. Base RATT Scorer Backbone

Locked choice:

- staged backbone policy:
  - first canonical scorer path uses a strong pair-conditioned local encoder
    plus deterministic retrieval summary features
  - lightweight token-attention over retrieved context is the immediate
    follow-up ablation, not the first mandatory implementation

Alternatives considered:

- immediate transformer-style token attention from day one
- deep MLP with pooling only, forever
- large transformer

Tradeoffs:

- immediate attention adds too many moving parts before retrieval value itself
  is established
- summary-only forever may leave useful token interactions on the table
- a large transformer is costly and risk-prone for this phase

Reason for the choice:

- the first step should prove that retrieval helps at all
- heavier attention can be justified only after that proof exists

Confidence:

- **high**

### 10. Pair-Conditioned Query Path

Locked choice:

- dedicated pair-conditioned query encoder remains the dominant pathway, with
  retrieval attending or feeding into it rather than replacing it

Alternatives considered:

- fully symmetric encoder over all inputs
- retrieval-dominant encoder

Tradeoffs:

- symmetric encoders can blur the source-target relation priority
- retrieval-dominant design risks repeating known context-overrides-local-signal
  failures

Reason for the choice:

- preserve known strong signal location: source, target, pair, current
  transaction

Confidence:

- **high**

### 11. Gating And Fallback Between Local And Retrieval Signals

Locked choice:

- use explicit learned gating with upper-bound clipping on retrieval
  contribution
- when retrieval is empty, weak, or low-confidence, the scorer must reduce
  toward the pair-conditioned local path rather than forcing weak analogs

Alternatives considered:

- unconstrained additive fusion
- hard-coded scalar blend
- forced retrieval even in low-history regimes

Tradeoffs:

- unconstrained fusion can let retrieval overpower local evidence under shift
- fixed blend is safer but less adaptive
- forced retrieval is brittle in exactly the rows where evidence is weakest

Reason for the choice:

- clipped learned gating balances adaptability with robustness
- explicit fallback behavior protects cold-start and sparse-history regimes

Confidence:

- **high**

### 12. Output Of Stage 1 (RATT)

Locked choice:

- emit:
  - raw logit
  - probability
  - retrieval confidence diagnostics
  - retrieval concentration diagnostics
  - empty/low-retrieval indicators

Alternatives considered:

- emit probability only
- emit latent embeddings only

Tradeoffs:

- probability-only hides important debugging information
- embedding-only weakens stacker transparency

Reason for the choice:

- rich but compact outputs enable better stacker behavior and diagnosis

Confidence:

- **high**

### 13. Stage 2 Stacker Choice

Locked choice:

- GBDT stacker over engineered features + RATT outputs

Alternatives considered:

- logistic regression stacker
- neural stacker
- no stacker (`RATT` only)

Tradeoffs:

- logistic stacker is simple but may miss nonlinear interactions
- neural stacker adds instability without obvious advantage here
- no stacker gives less drift resilience

Reason for the choice:

- aligns with the project's strongest proven learner style and
  interpretability goals

Confidence:

- **high**

### 14. Leakage Contract For Stacker

Locked choice:

- stacker trained only on **chronologically safe out-of-fold** RATT predictions
  for training rows
- the required protocol is rolling or expanding time folds, not random OOF

Alternatives considered:

- train stacker on in-sample RATT outputs
- random OOF folds
- holdout-only stacker fit

Tradeoffs:

- in-sample stacking leaks and inflates performance
- random OOF is common in generic stacking, but it violates this repository's
  chronology discipline
- holdout-only may underfit due to limited data

Reason for the choice:

- rolling or expanding time-fold stacking is the cleanest way to preserve both
  stacking safety and the project's time-aware benchmark contract

Confidence:

- **high**

### 15. Handling Regime Shift

Locked choice:

- include explicit regime-aware diagnostics and retrieval features, but do not
  feed raw split/day identity as a direct predictor

Alternatives considered:

- no regime handling
- direct day index / split identity as feature

Tradeoffs:

- no regime handling ignores a known failure mode
- direct split/day identifiers invite dataset-anchored shortcut behavior

Reason for the choice:

- the phase must address shift without introducing a new shortcut channel

Confidence:

- **high**

### 16. Loss Functions

Locked choice:

- primary binary classification loss + optional ranking-aware auxiliary term

Alternatives considered:

- classification loss only
- pairwise ranking loss only

Tradeoffs:

- classification-only may under-optimize top-slice ranking quality
- ranking-only can be unstable on extreme imbalance

Reason for the choice:

- the blended objective remains available as an optional axis, but it should
  not outrun the simpler retrieval-design questions

Confidence:

- **medium**

### 17. Calibration Strategy

Locked choice:

- keep ranking metrics primary; optionally calibrate final probabilities in a
  post-hoc step using validation data only

Alternatives considered:

- no calibration ever
- calibration baked into the training objective

Tradeoffs:

- no calibration may reduce operational usability
- integrated calibration can complicate optimization and comparability

Reason for the choice:

- preserve clean ranking comparisons first, add calibration only if later
  needed for operations

Confidence:

- **medium**

### 18. Compute Scope For First Iteration

Locked choice:

- start with bounded retrieval + reproducible seeds + the staged summary-first
  scorer path
- expand only if the first controlled result is promising

Alternatives considered:

- large-scale end-to-end from day one
- tiny toy-only smoke run

Tradeoffs:

- full-scale immediately is expensive and hard to diagnose
- toy-only can mislead on real behavior

Reason for the choice:

- staged scaling reduces wasted cycles and preserves interpretability

Confidence:

- **high**

---

## Required Artifacts (`ratt_gbdt_v1`)

The first implementation must produce a structured artifact directory similar to
other project model phases.

Minimum expected outputs:

- `run_summary.json`
  - contract identifiers
  - benchmark scope (`sampled_debug` or `official_full`)
  - config hash
  - data split counts
  - run seed(s)
  - retrieval index version hash
  - stacking fold schedule
- `ratt_metrics.json`
  - pooled split metrics
  - per-day metrics when available
- `stacker_metrics.json`
  - pooled split metrics
  - per-day metrics when available
- `retrieval_diagnostics.json`
  - retrieval tier usage
  - tier caps
  - empty-retrieval and low-retrieval rates
  - cold-start coverage stats
  - retrieval concentration stats
  - top-alert concentration by target, source, and pair
- `feature_importance_or_gain.csv`
  - stacker gain/importance summary
- `oof_ratt_train_predictions.csv` (or compact equivalent)
  - training-row OOF RATT outputs used by the stacker
- `predictions_<split>.csv` (or compact equivalent)
  - transaction id
  - score
  - probability
  - label
  - split

Optional but recommended:

- `hardest_day_report.md`
- `top_alert_slice_comparison.csv`
- `failure_buckets.csv`
- `retrieval_category_drift.csv`

---

## Mandatory Benchmark Comparisons

`ratt_gbdt_v1` has two comparison scopes.

Stage A: sampled benchmark comparisons

- compare against the strongest pair-conditioned local non-graph model
  available at run time
- compare against the no-retrieval ablation
- compare against the retrieval-only weak control

Stage B: canonical full-split comparisons

- compare against official `engineered_full`
- compare against `engineered_no_transaction_categories`
- compare against the strongest pair-conditioned local non-graph model on a
  comparable scope

All comparisons should include:

- pooled validation/test AP and ROC-AUC
- top `0.1%`, `0.5%`, and `1%` precision/recall
- per-day AP on validation/test days

Interpretation rules:

- a higher pooled validation AP alone is insufficient
- sampled-benchmark gains alone are insufficient for a project-level headline
  claim
- an improvement claim should require either:
  - stronger test top-slice precision at comparable recall, or
  - meaningfully better worst-day / hard-day transfer behavior

---

## Mandatory Ablations

The first phase should include, at minimum:

1. **No retrieval ablation**
   - pair-conditioned local scorer only
2. **Retrieval-only weak control**
   - deterministic retrieval summaries + simple scorer, no richer interaction
     modeling
3. **No stacker ablation**
   - direct `RATT` score evaluated without the `GBDT` stacker
4. **No engineered features in stacker**
   - stacker with `RATT` outputs + retrieval diagnostics only
5. **Tier drop ablation**
   - remove one retrieval tier at a time
6. **No-transaction-categories retrieval ablation**
   - retrieval similarity and retrieval summaries must be rerun without the
     transaction-category shortcut family

Why these are mandatory:

- they identify whether gains come from retrieval, the scorer, the stacker, or
  shortcut-heavy retrieval signals

---

## Failure Modes To Monitor

1. **Retrieval dominance**
   - model ignores query-local pair state
2. **Hub contamination by retrieval**
   - top alerts collapse onto a few large-volume entities
3. **Shortcut drift**
   - retrieval overuses unstable category artifacts
4. **Cold-start brittleness**
   - poor behavior on unseen or low-history pairs
5. **Stacking leakage**
   - overly optimistic train/validation gaps due to bad stacking protocol

Each run should record diagnostics for all five.

Minimum diagnostic views:

- top-alert concentration by target, source, and pair
- retrieval-tier usage by split and by hardest day
- empty/low-retrieval rates by split and by hardest day
- cold-start bucket metrics
- category-share drift in retrieved context when category features are enabled

---

## Implementation Plan (Suggested Script Phasing)

Planned script progression:

1. `22_prepare_retrieval_index_v1.py`
   - build cutoff-safe retrieval index artifacts
   - support both sampled-benchmark development and later official full-split
     reruns
2. `23_train_ratt_scorer_v1.py`
   - train the summary-first pair-conditioned retrieval-augmented scorer
   - allow a token-attention submode or follow-up companion experiment
3. `24_train_ratt_gbdt_stacker_v1.py`
   - train the chronologically safe rolling/expanding-fold stacker
   - export auditable OOF predictions
4. `25_run_ratt_gbdt_ablation_suite_v1.py`
   - run mandatory ablations on the sampled benchmark first
   - rerun the chosen configuration on the official full split only if the
     sampled result is promising
5. `26_diagnose_ratt_gbdt_failure_modes_v1.py`
   - produce hard-day, concentration, cold-start, and shortcut-drift
     diagnostics

Contract rules:

- do not skip step 4 before making claims
- do not make official project-level claims before the full-split rerun

---

## Data Contract For Retrieval Index

The retrieval index should be materialized as inspectable local artifacts.

Recommended index tables:

- `episodes.csv` (or parquet)
  - `episode_id`
  - `tx_id`
  - `timestamp`
  - source account key
  - target account key
  - pair key
  - selected transaction descriptors
  - selected source/target dynamic state descriptors
  - selected pair-state descriptors
  - no historical label-derived retrieval fields in canonical `v1`
- `episode_keys_by_pair.csv`
- `episode_keys_by_source.csv`
- `episode_candidates_by_analog_bucket.csv` or a deterministic equivalent
- optional ANN helper structures with deterministic build metadata
- optional `episode_keys_by_target.csv` only for deferred same-target ablations,
  not for canonical `v1`

Design requirements:

- deterministic ordering
- deterministic tie-breaks
- explicit schema version
- explicit build hash
- explicit benchmark-scope compatibility

---

## Reproducibility Contract

Every canonical run must log:

- benchmark scope
- code commit hash
- config fingerprint
- random seeds for data order, model init, and training ops
- retrieval index version hash
- exact feature-column contract
- exact stacking fold boundaries

Any benchmark number without this metadata is non-canonical.

---

## Reporting Contract

When reporting `ratt_gbdt_v1` outcomes:

Always report together:

- benchmark scope (`sampled_debug` or `official_full`)
- pooled validation/test AP and ROC-AUC
- top-slice precision/recall
- hardest-day AP
- baseline deltas vs `engineered_full` when the scope is `official_full`

Do not report as headline claim:

- train metrics
- validation-only gains
- anomaly-holdout as the main performance line
- sampled-benchmark gains as if they were full-split wins

---

## Open Decisions Marked Medium Confidence

The following items are intentionally flagged as medium-confidence and should be
revisited after first ablation results:

1. exact retrieval `k` and tier caps
2. exact similarity weighting between local and analog terms
3. whether token-attention adds enough beyond the summary-first scorer to earn
   its complexity
4. whether the ranking auxiliary helps more than it destabilizes
5. whether post-hoc calibration should be promoted to standard output
6. whether the same-target tier should be reinstated later

Decision rule for reopening:

- only reopen these after ablation evidence, not ad hoc intuition

---

## Success Criteria (`ratt_gbdt_v1`)

Stage A success on the sampled benchmark requires all of the following:

1. retrieval-augmented scoring beats the strongest pair-conditioned local
   non-graph control on at least one meaningful test ranking criterion or
   hardest-day metric
2. the gain is not explained away by mandatory ablations
3. no new collapse mode appears in target/source/pair concentration or
   cold-start buckets

Stage B canonical project success requires all of the following:

1. the chosen configuration is rerun on the official full split
2. it beats the official baseline on at least one headline test ranking
   criterion without degrading others unacceptably
3. it survives the no-transaction-categories companion benchmark and other
   mandatory ablations
4. it remains reproducible under fixed seeds and contracts

If these are not met:

- treat the phase as informative negative evidence
- retain artifacts and diagnostics
- use failure analysis to guide the next hypothesis

---

## Short Practical Summary

Build a pair-first local scorer that can consult strictly historical, tightly
capped analogs, prove that retrieval helps on the sampled benchmark, then let a
time-safe GBDT stacker decide the final ranking and only afterward rerun on the
full official split for canonical claims.

In one sentence:

- **RATT-GBDT should behave like "strong pair-conditioned local scoring plus
  carefully controlled retrieval context," not like "retrieval-heavy black-box
  replacement of the existing baseline contract."**

---

## Implementation Checklist

This checklist turns the contract above into an implementation order that is
meant to be executed with minimal ambiguity.

Principles for the checklist:

- build `sampled_debug` support first, because that is the correct proving
  ground for retrieval design
- keep the first scorer path summary-first and pair-first
- do not open new complexity axes until the previous checkpoint passes
- do not promote a result to project-headline status until the full official
  rerun is complete

Suggested artifact-root convention:

- retrieval index artifacts:
  - `data/8_graph_export/ratt_retrieval_index_v1_sampled_debug/`
  - `data/8_graph_export/ratt_retrieval_index_v1_official_full/`
- model artifacts:
  - `data/7_modeling/ratt_gbdt_v1_sampled_debug/`
  - `data/7_modeling/ratt_gbdt_v1_official_full/`

### 0. Benchmark Scope Plumbing And Preconditions

- [ ] Add an explicit `benchmark_scope` field to every new `ratt_gbdt` artifact.
- [ ] Reuse `data/8_graph_export/pair_conditioned_benchmark_v1_debug/` as the
  initial `sampled_debug` benchmark source.
- [ ] Decide and implement the `official_full` benchmark-preparation path before
  any canonical rerun.
- [ ] Keep the logical row contract aligned across scopes:
  - current transaction row
  - source dynamic state
  - target dynamic state
  - pair-state row or lookup
  - split/day metadata
- [ ] Write a validation report for any new or extended benchmark-preparation
  path before building the retrieval index on top of it.

Recommended implementation note:

- if `official_full` support requires extending
  `scripts/18_prepare_pair_conditioned_benchmark_v1.py` or adding a sibling
  preparation script, treat that as a prerequisite rather than trying to hide it
  inside the later retrieval scripts

Checkpoint to pass before script `22`:

- `sampled_debug` benchmark directory is validated and frozen enough to act as
  the source of truth for `ratt_gbdt_v1`

### 1. `22_prepare_retrieval_index_v1.py`

Purpose:

- build the cutoff-safe, inspectable retrieval index used by all later
  `ratt_gbdt` steps

Implementation checklist:

- [ ] Accept `--benchmark-dir`, `--output-dir`, and `--benchmark-scope`.
- [ ] Validate required benchmark files before index construction begins.
- [ ] Build `episodes.csv` ordered deterministically by
  `(timestamp, row_number, tx_id)`.
- [ ] Populate each episode with:
  - `episode_id`
  - `tx_id`
  - timestamp and ordering fields
  - source account key
  - target account key
  - pair key
  - selected transaction descriptors
  - selected source/target dynamic descriptors
  - selected pair-state descriptors
- [ ] Exclude historical label-derived retrieval fields from canonical `v1`.
- [ ] Build `episode_keys_by_pair.csv`.
- [ ] Build `episode_keys_by_source.csv`.
- [ ] Build an analog-candidate structure such as
  `episode_candidates_by_analog_bucket.csv`.
- [ ] Do **not** make `episode_keys_by_target.csv` part of the canonical `v1`
  path; reserve it for deferred same-target ablations if later needed.
- [ ] Record deterministic build metadata:
  - schema version
  - build hash
  - benchmark scope
  - source benchmark metadata hash
- [ ] Write `metadata.json` and `validation_report.json`.

Required validation checks:

- [ ] deterministic ordering is preserved
- [ ] episode count matches eligible benchmark rows
- [ ] no duplicate `episode_id`
- [ ] no post-cutoff candidate can be returned for any query
- [ ] required keys exist for pair and source retrieval

Checkpoint to pass before script `23`:

- retrieval index is validated on `sampled_debug`
- index metadata is frozen and hashable

### 2. `23_train_ratt_scorer_v1.py`

Purpose:

- train the first pair-first retrieval-augmented scorer and export direct
  `RATT` metrics plus retrieval diagnostics

Canonical first-path implementation:

- summary-first pair-conditioned scorer
- deterministic retrieval summaries
- explicit local fallback when retrieval is weak or absent

Implementation checklist:

- [ ] Start from the local pair-conditioned control as the structural template.
- [ ] Add retrieval lookup against the index built by script `22`.
- [ ] Implement canonical tiers:
  - `same_pair`
  - `same_source`
- [ ] Keep `analog` as a non-canonical probe tier that can be re-enabled
  explicitly in ablations or later follow-up runs.
- [ ] Apply small, pair-biased caps and record them in artifacts.
- [ ] Build deterministic retrieval summaries per scored row, including:
  - per-tier hit flags
  - per-tier retrieved counts
  - recency summaries
  - similarity summaries
  - retrieval concentration indicators
  - empty/low-retrieval indicators
- [ ] Keep the pair-conditioned local query path dominant in the scorer.
- [ ] Implement clipped learned gating on retrieval contribution.
- [ ] Implement explicit fallback behavior for empty or low-confidence retrieval.
- [ ] Export direct scorer metrics without the stacker.
- [ ] Export per-split predictions for the scorer-only benchmark.
- [ ] Export `retrieval_diagnostics.json`.

Required ablation flags in this script or its immediate runner:

- [ ] no retrieval
  this must zero the entire retrieval path, including availability-style
  summary fields, rather than leaving passive retrieval metadata behind
- [ ] retrieval-only weak control
- [ ] no transaction-category retrieval similarity / summaries
- [ ] optional token-attention follow-up mode, clearly marked as non-canonical
  unless later promoted

Checkpoint to pass before script `24`:

- the summary-first scorer shows that retrieval is at least competitive with the
  local control on `sampled_debug`, or it produces strong enough diagnostics to
  justify the stacker step

### 3. `24_train_ratt_gbdt_stacker_v1.py`

Purpose:

- generate chronologically safe `OOF` RATT predictions and train the final GBDT
  stacker

Implementation checklist:

- [ ] Accept `--benchmark-dir`, `--retrieval-index-dir`, `--output-dir`, and
  `--benchmark-scope`.
- [ ] Define rolling or expanding time folds over the training range.
- [ ] For each fold:
  - train the `RATT` scorer only on earlier rows or earlier day blocks
  - score the held-out later block
  - write fold metadata and fold predictions
- [ ] Concatenate all fold outputs into `oof_ratt_train_predictions.csv`.
- [ ] Train a final scorer on the full train split to produce
  validation/test-stage `RATT` outputs.
- [ ] Build the stacker table from:
  - engineered tabular features
  - `RATT` logit/probability outputs
  - retrieval summaries and diagnostics
- [ ] Keep raw identity fields forbidden in the stacker table.
- [ ] Train the final GBDT stacker.
- [ ] Export `stacker_metrics.json`, `feature_importance_or_gain.csv`, and
  final predictions.

Implementation note:

- if reusing code from `scripts/8_train_gbdt_baseline.py`, do so carefully
  because `ratt_gbdt_v1` needs different split plumbing and direct access to
  chronologically safe `OOF` predictions
- under a strictly chronological sampled benchmark, the earliest train slice
  may need to act as an explicit warmup prefix rather than receiving an invalid
  `OOF` prediction from a model with no earlier sampled supervision

Required validation checks:

- [ ] no fold trains on future rows relative to its holdout block
- [ ] every stacker-training row receives exactly one `OOF` `RATT` prediction
- [ ] any warmup prefix excluded from stacker training is written explicitly and
  justified as the earliest strictly prior-only block
- [ ] stacker input rows match the intended split counts
- [ ] stacker feature contract is logged exactly

Checkpoint to pass before script `25`:

- full scorer-plus-stacker path works on `sampled_debug`
- `OOF` safety is auditable from written artifacts

### 4. `25_run_ratt_gbdt_ablation_suite_v1.py`

Purpose:

- run the mandatory ablation matrix in a reproducible and reportable way

Implementation checklist:

- [ ] Run the ablation suite on `sampled_debug` first.
- [ ] Freeze a reproducible config manifest for each run.
- [ ] Include at minimum:
  - no retrieval
  - retrieval-only weak control
  - no stacker
  - no engineered features in stacker
  - analog re-enabled probe
  - no-transaction-categories retrieval ablation
- [ ] Optionally include token-attention as a follow-up family member if the
  summary-first scorer is already stable.
- [ ] Write:
  - `suite_manifest.json`
  - `suite_summary.json`
  - `suite_summary.csv`
  - a short report markdown file
- [ ] Add an explicit gate that decides whether a candidate is allowed to
  advance to `official_full`.

Recommended advancement gate:

- sampled-debug candidate beats the strongest local non-graph control on at
  least one meaningful test or hardest-day metric
- sampled-debug candidate survives mandatory ablations
- sampled-debug candidate does not introduce new concentration or cold-start
  collapse

Checkpoint to pass before any `official_full` rerun:

- one frozen sampled-debug configuration is selected as the canonical candidate

### 5. `26_diagnose_ratt_gbdt_failure_modes_v1.py`

Purpose:

- turn model behavior into auditable failure analysis and hard-day diagnostics

Implementation checklist:

- [ ] Join predictions, retrieval diagnostics, benchmark metadata, and
  comparison-baseline outputs.
- [ ] Produce hardest-day summaries.
- [ ] Produce top-alert concentration tables by:
  - target
  - source
  - pair
- [ ] Produce bucket comparisons for:
  - has prior pair / no prior pair
  - empty or low retrieval
  - high-volume targets
  - cold-start rows
  - category-sensitive rows when category features are enabled
- [ ] Compare:
  - direct local scorer
  - direct `RATT` scorer
  - final stacker
  - strongest available baseline for the same benchmark scope
- [ ] Export:
  - `hardest_day_report.md`
  - `failure_buckets.csv`
  - `top_alert_slice_comparison.csv`
  - concentration tables

Checkpoint to pass before updating project-level results docs:

- the chosen configuration has both benchmark metrics and a written failure-mode
  interpretation

### 6. `official_full` Promotion Checklist

This checklist should be executed only after the sampled-debug gate passes.

- [ ] Freeze the sampled-debug winning configuration.
- [ ] Freeze retrieval schema, tier caps, and similarity policy for the
  official rerun.
- [ ] Freeze the stacker fold policy.
- [ ] Prepare or validate the `official_full` benchmark source.
- [ ] Rerun scripts `22` through `26` on `official_full`.
- [ ] Compare against `engineered_full` and
  `engineered_no_transaction_categories`.
- [ ] Update `results/` only after the official full rerun succeeds.

Final promotion rule:

- no `ratt_gbdt` result should be described as a project-headline improvement
  until this checklist is complete

---

## Historical Handoff

The core `ratt_gbdt_v1` validation stage defined in this document is complete
and should now be treated as frozen historical contract material.

This file remains the source of truth for:

- the original `ratt_gbdt_v1` design contract
- the staged validation logic for scripts `22` through `26`
- the original promotion rules that governed the first validated `v1` line

Follow-on work is intentionally tracked elsewhere:

- `plan/ratt_gbdt/optimization_phase.md`
  - bounded post-`v1` optimization record
  - official-full optimization outcomes
  - forward-looking reporting policy split between official canonical lines,
    validation-selected Pareto branches, and diagnosed non-canonical branches
- `plan/ratt_gbdt/exploratory_phase.md`
  - post-optimization exploration record
  - exploratory tracks `X1` through `X12`
  - current exploratory frontier, finalist picture, and stop-rule conclusions
- `results/ratt_gbdt_official_full.md`
  - official benchmark-facing result note for the current declared canonical
    line and its documented alternatives

Interpretation:

- this `README` should no longer be used as a rolling status hub
- if a question is about what the original `v1` contract required, use this
  file
- if a question is about what happened after `v1` was validated, use the
  follow-on documents above
