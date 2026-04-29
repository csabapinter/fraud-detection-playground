# RATT-GBDT Optimization Phase Plan (`ratt_gbdt_opt_v1`)

This document defines the follow-on optimization phase for the `ratt_gbdt`
model family after the core `ratt_gbdt_v1` validation contract was completed.

Scope of this document:

- record the current official-full starting point
- define which parts of `v1` remain frozen
- define the remaining bounded improvement workstreams

---

## 1. Current Starting Point

The current canonical official-full `ratt_gbdt` run is:

- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated`

This promoted canonical run is a calibrated score blend over:

- direct `RATT` probability with weight `0.90`
- the previous stacker-only incumbent probability with weight `0.10`

The previous stacker-only optimization incumbent remains the direct parent and
main internal comparison reference:

- `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10`

The previous validated `v1` official-full canonical reference remains important
as a comparison point inside this optimization document:

- `data/7_modeling/ratt_gbdt_ablation_suite_v1_official_full_iter1_pair_source_only/01_canonical_stacker`

Its current benchmark standing is:

| Run | Split | AP / PR-AUC | ROC-AUC | Top `0.1%` Precision | Top `0.1%` Recall | Top `1%` Precision | Top `1%` Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `engineered_full` | validation | `0.4739` | `0.9750` | `0.4824` | `0.4498` | `0.0802` | `0.7471` |
| `engineered_full` | test | `0.4379` | `0.9725` | `0.4623` | `0.4174` | `0.0735` | `0.6632` |
| `ratt_gbdt_official_full_pair_source_only` | validation | `0.4491` | `0.9677` | `0.4576` | `0.4266` | `0.0796` | `0.7423` |
| `ratt_gbdt_official_full_pair_source_only` | test | `0.4468` | `0.9684` | `0.4577` | `0.4132` | `0.0810` | `0.7312` |
| `ratt_gbdt_opt_pair_active_interactions_iter2_n10` | validation | `0.4674` | `0.9692` | `0.4876` | `0.4546` | `0.0830` | `0.7732` |
| `ratt_gbdt_opt_pair_active_interactions_iter2_n10` | test | `0.4665` | `0.9695` | `0.4762` | `0.4299` | `0.0816` | `0.7364` |
| `ratt_gbdt_probability_blend_w090_calibrated` | validation | `0.4978` | `0.9857` | `0.5083` | `0.4739` | `0.0829` | `0.7722` |
| `ratt_gbdt_probability_blend_w090_calibrated` | test | `0.4903` | `0.9826` | `0.5029` | `0.4540` | `0.0831` | `0.7500` |

Current standing:

- the current calibrated `ratt_gbdt` blend is ahead of `engineered_full` on
  official-full test AP, ROC-AUC, top `0.1%` precision, top `1%` precision,
  and `F1@0.5`
- the previous stacker-only incumbent remains important because it is the
  trained hybrid whose outputs are blended with direct `RATT`
- the previous `v1` canonical run remains the key internal reference because it
  was the last fully diagnosed official-full winner before this optimization
  pass

Thresholded classification refresh:

- refreshed baseline metrics:
  `data/7_modeling/gbdt_transaction_category_ablation/01_engineered_full_f1_refresh/metrics.json`
- calibrated blend metrics:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated/stacker_metrics.json`
- previous stacker-only refresh:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10_f1_refresh/stacker_metrics.json`

Current thresholded `F1` comparison on the official test split:

- `engineered_full` `F1@0.5`: `0.3117`
- previous stacker-only `ratt_gbdt` `F1@0.5`: `0.2783`
- calibrated blend `ratt_gbdt` `F1@0.5`: `0.5246`
- `engineered_full` `F1@validation-best-threshold`: `0.5082`
- previous stacker-only `ratt_gbdt` `F1@validation-best-threshold`: `0.5199`
- calibrated blend `ratt_gbdt` `F1@validation-best-threshold`: `0.5246`

Interpretation:

- the calibrated blend is the strongest current ranking model
- the validation calibration also makes the calibrated blend stronger than the
  engineered baseline at fixed-threshold `F1@0.5`
- the previous threshold caveat remains relevant for older uncalibrated hybrid
  artifacts, but no longer describes the current canonical calibrated blend
- AMLWorld-style `F1` comparisons must therefore specify the threshold rule
  explicitly and identify whether the reported hybrid is calibrated

Matched official-full ablations already completed:

- `02_no_retrieval`
  - test AP `0.3178`
  - confirms retrieval is doing substantial real work in the locked setting
- `06_no_transaction_categories`
  - test AP `0.4006`
  - useful diagnostic line, but not a strict apples-to-apples companion to
    `engineered_no_transaction_categories` because the engineered stacker still
    used the direct transaction category columns
- strict no-transaction-categories companion
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10_no_transaction_categories_strict`
  - test AP `0.3324`
  - test top `0.1%` precision `0.4044`
  - this is now the clean comparison line against
    `engineered_no_transaction_categories`

Official-full diagnosis already completed:

- hardest test day: `2022-09-09`
- calibrated blend hardest-day AP: `0.4795`
- top-alert concentration is healthy and diffuse
- previous important caution bucket `has_prior_pair` is materially improved by
  the calibrated blend
- focused cold-start diagnosis is complete; `cold_start_rows` remains the only
  material tradeoff versus the previous stacker-only incumbent

Relevant artifact dirs:

- current calibrated canonical:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated`
- calibrated canonical diagnosis:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated_diagnosis`
- calibrated canonical cold-start diagnosis:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated_cold_start_diagnosis`
- previous stacker-only incumbent:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10`
- thresholded F1 refresh:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10_f1_refresh`
- suite summary:
  `data/7_modeling/ratt_gbdt_ablation_suite_v1_official_full_iter1_pair_source_only`
- diagnosis:
  `data/7_modeling/ratt_gbdt_v1_official_full_iter1_pair_source_only_diagnosis`
- official result note:
  `results/ratt_gbdt_official_full.md`

---

## 2. What This Phase Does And Does Not Reopen

### Frozen Inputs

The optimization phase does **not** reopen these decisions:

- prediction task remains transaction-level `is_laundering`
- chronological split remains:
  - train: `2022-09-01` through `2022-09-06`
  - validation: `2022-09-07` through `2022-09-08`
  - test: `2022-09-09` through `2022-09-10`
- point-in-time leakage contract remains fixed
- raw identity columns remain forbidden
- canonical retrieval path remains:
  - `same_pair`
  - `same_source`
- `same_target` remains deferred
- `analog` remains a probe / ablation tier, not part of the default canonical
  path
- the final model family remains:
  - pair-conditioned scorer
  - retrieval summaries
  - pure-Python GBDT stacker
  - explicit calibrated score-blend layer when documented as such

### What This Phase Is Allowed To Change

The optimization phase may change:

- stacker capacity and sampling budget
- candidate-selection rules among official-full hybrid runs
- interaction features or routing logic that specifically target the weak
  `has_prior_pair` bucket
- stricter no-transaction-categories hybrid evaluation
- calibrated score blending between direct `RATT` and the stacker output
- diagnosis depth and reporting detail

### What This Phase Should Avoid

This phase should avoid:

- reopening broad architecture debates unless the bounded optimization work
  clearly fails
- reintroducing same-target retrieval into the canonical path
- adding unbounded retrieval complexity before the simpler optimization levers
  are exhausted
- claiming a new project headline result unless the updated candidate clearly
  improves the current canonical official-full hybrid

---

## 3. Optimization Objectives

Primary objective:

- improve the current official-full hybrid without breaking its diagnosis story

Concrete optimization goals:

1. maintain or improve official-full test AP beyond the promoted stacker-only
   parent value `0.4665`
2. preserve or improve the new official-full top `0.1%` precision lead
3. understand and, if possible, repair the previously weak `has_prior_pair`
   bucket
4. produce a strict end-to-end no-transaction-categories hybrid companion line
5. preserve healthy concentration behavior and hardest-day robustness

Non-goals:

- proving the direct `RATT` scorer alone is a new standalone headline model
- replacing the official non-GNN baseline record retroactively
- expanding the scope into a new graph family or GNN phase inside this document

---

## 4. Remaining Gaps

The current calibrated winner resolves the original bounded gaps:

- refreshed diagnosis has been run against the previous stacker-only incumbent
- `has_prior_pair` is materially improved by the calibrated blend
- a strict no-transaction-categories companion now exists
- top `0.1%` precision is improved beyond both `engineered_full` and the
  previous stacker-only incumbent

Remaining optional gaps:

- cold-start AP is weaker than the previous stacker-only incumbent, but the
  focused diagnosis shows this as a narrow documented tradeoff rather than a
  blocking promotion issue
- frozen z-score follow-up is now diagnosed:
  - the validation-selected `w065` branch is a real Pareto variant with
    stronger top-slice and pair-active behavior, but it is not a clean
    canonical replacement
  - the calibrated `w050` branch is the strongest diagnosed ranking candidate
    seen so far, but its selection inside the frozen-zscore family is still
    test-chosen rather than validation-chosen
- these follow-ups should stay inside the frozen `v1` family definition unless
  a new model family is explicitly opened

---

## 5. Workstream Overview

| Priority | Workstream | Main Question | Why It Matters |
| --- | --- | --- | --- |
| `Done` | refreshed diagnosis on the promoted winner | did the new incumbent repair the pair-active weakness? | yes; pair-active AP improved from `0.0364` to `0.0674` |
| `Done` | `has_prior_pair` repair | does the pair-active weakness still require a stronger targeted repair? | not as a blocking issue for `v1`; the calibrated blend materially repaired it |
| `Done` | strict no-category hybrid companion | does the hybrid still remain strong when categories are removed end-to-end? | yes; strict no-category hybrid test AP is `0.3324` vs engineered no-category `0.2391` |
| `Done` | top `0.1%` precision preservation / extension | can the new head-ranking lead be preserved while keeping AP high? | yes; calibrated blend test top `0.1%` precision is `0.5029` |
| `Done` | cold-start tradeoff review | should the cold-start decline be repaired or accepted? | accepted as a narrow documented tradeoff; no immediate repair branch is justified |
| `Done` | frozen z-score blend follow-up | can the ranking probe beat the calibrated probability blend after proper calibration and diagnosis? | yes as a diagnosed ranking branch at `w050`, but the promotion rule is still methodologically open |
| `P2` | low-priority retrieval probes | do any deferred retrieval tweaks add value after the core fixes? | only worth testing after the higher-signal workstreams |

Recommended execution order:

1. accept the calibrated probability blend as the optimized `v1` canonical
   line
2. treat the cold-start tradeoff as documented and accepted for this canonical
   line
3. keep the diagnosed frozen-zscore `w050` branch as the leading
   non-canonical ranking variant
4. if continuing, decide the promotion handling for `w050` explicitly rather
   than implicitly selecting by test
5. optional low-priority retrieval probes

---

## 6. Workstream A: Stronger Stacker Budget

### Problem Statement

Workstream A was launched from the earlier frozen official-full reference,
which at that point used a very small stacker budget:

- `5` estimators
- `25k` train subsample size
- `20k` bin sample rows

That setting was intentionally conservative during stabilization, and this
workstream tested whether broader stacker scaling alone could replace that
reference.

### Historical Hypothesis

A moderately stronger stacker can:

- improve final AP further
- recover the small remaining top `0.1%` precision gap
- do so without changing the core retrieval contract

### Historical Experiments

Recommended first sweep:

1. estimator budget sweep
   - `10`
   - `20`
   - `40`

2. train subsample sweep
   - `100k`
   - `250k`
   - `500k`

3. bin-sample sweep
   - `50k`
   - `100k`

Keep fixed during this workstream:

- retrieval path: `same_pair + same_source`
- scorer warmup / ramp policy
- chronological fold policy
- feature contract

### What Must Be Compared

Every candidate from this workstream must be compared against:

- current canonical hybrid
- `engineered_full`
- matched `no_retrieval`

### Success Rule

Promote a candidate if it:

- beats current canonical test AP, or
- matches current canonical test AP closely while improving top `0.1%`
  precision, and
- does not introduce worse hardest-day behavior or new concentration collapse

### Stop Rule

Stop this workstream if:

- a bounded sweep over estimator / subsample settings yields no meaningful
  improvement, or
- improvements appear only on validation while degrading official-full test

---

## 7. Completed Workstream A Results And Updated Conclusions

Workstream A has now been completed.

Sweep artifact dir:

- `data/7_modeling/ratt_gbdt_opt_v1_official_full_stacker_capacity_sweep`

Reference run used for comparison:

- `data/7_modeling/ratt_gbdt_ablation_suite_v1_official_full_iter1_pair_source_only/01_canonical_stacker`

Official baseline used for comparison:

- `engineered_full`

Completed sweep runs:

| Run | Retrieval Mode | Estimators | Train Subsample | Bin Sample Rows | Validation AP | Test AP | Test Top `0.1%` Precision | Delta Vs Reference Test AP | Delta Vs Reference Top `0.1%` Precision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_medium_budget_canonical` | canonical | `10` | `100k` | `50k` | `0.4163` | `0.4109` | `0.4183` | `-0.0360` | `-0.0394` |
| `01_medium_budget_no_retrieval` | no retrieval | `10` | `100k` | `50k` | `0.4125` | `0.3692` | `0.4079` | `-0.0776` | `-0.0498` |
| `02_large_budget_canonical` | canonical | `20` | `250k` | `100k` | `0.4410` | `0.4281` | `0.4635` | `-0.0187` | `+0.0058` |
| `02_large_budget_no_retrieval` | no retrieval | `20` | `250k` | `100k` | `0.4488` | `0.4380` | `0.4554` | `-0.0088` | `-0.0023` |

Reference official-full canonical metrics for context:

- validation AP `0.4491`
- test AP `0.4468`
- test top `0.1%` precision `0.4577`

Official baseline metrics for context:

- validation AP `0.4739`
- test AP `0.4379`
- test top `0.1%` precision `0.4623`

### Direct Outcome

The completed sweep did **not** produce a new canonical winner.

The strongest conclusions from the finished runs are:

- the frozen official-full canonical hybrid remains the best AP configuration
  tested so far
- the medium-budget stacker profile regressed badly and should not be revisited
  as a canonical candidate
- the large-budget canonical profile improved top `0.1%` precision beyond the
  frozen reference, but lost too much AP to justify promotion
- the large-budget no-retrieval profile nearly matched the frozen reference on
  AP and slightly exceeded `engineered_full` on AP, but still did not beat the
  frozen reference

So the capacity sweep closed Workstream A with a negative promotion result:

- no bounded estimator / subsample increase produced a clean official-full
  replacement for the frozen hybrid winner

### New Learnings

#### 7.1 The Frozen Canonical Run Is More Stable Than The Sweep Candidates

The reference run was not only the AP winner, it was also the most stable in
validation-to-test transfer:

- reference AP gap from validation to test: about `-0.0022`
- `01_medium_budget_canonical`: about `-0.0055`
- `01_medium_budget_no_retrieval`: about `-0.0433`
- `02_large_budget_canonical`: about `-0.0128`
- `02_large_budget_no_retrieval`: about `-0.0107`

The same pattern mostly holds on top `0.1%` precision:

- reference top `0.1%` precision gap from validation to test: about `+0.0001`
- all sweep candidates moved away from that stability point

Interpretation:

- the frozen reference now looks less like an underfit placeholder and more
  like a well-balanced official-full operating point

#### 7.2 Capacity Scaling Alone Creates An AP Vs Top-Slice Tradeoff

The most important ranking change in the sweep is this:

- larger stacker capacity helped the canonical retrieval-enabled run on top
  `0.1%` precision
- larger stacker capacity did **not** preserve AP

Concrete result:

- `02_large_budget_canonical` test AP: `0.4281`
- `02_large_budget_canonical` test top `0.1%` precision: `0.4635`
- reference test AP: `0.4468`
- reference test top `0.1%` precision: `0.4577`

So larger capacity moved the model toward sharper head ranking while making the
full ranking worse.

This is a stronger conclusion than “capacity did not help enough.” The sweep
shows a real objective tradeoff:

- AP and top-slice precision are no longer moving together under simple stacker
  scaling

#### 7.3 Retrieval Is No Longer A Uniformly AP-Positive Story

Before this sweep, the simplest official-full statement was:

- retrieval is doing substantial real work in the locked setting

That statement needs to be narrowed.

It is still true for the frozen canonical configuration:

- frozen canonical AP `0.4468`
- matched official-full no-retrieval AP `0.3178`

But it is **not** robustly true across the new stacker regimes:

- `02_large_budget_canonical` AP `0.4281`
- `02_large_budget_no_retrieval` AP `0.4380`

Under the larger stacker, retrieval:

- improved top `0.1%` precision by about `+0.0081`
- reduced test AP by about `-0.0099`

Updated interpretation:

- retrieval remains useful, but its effect is configuration-dependent
- in the larger-capacity regime it behaves more like a head-of-ranking enhancer
  than a guaranteed full-ranking improvement

#### 7.4 The Engineered Tabular Side Remains Extremely Strong

The large-budget no-retrieval result is important even though it is not the
chosen hybrid winner:

- `02_large_budget_no_retrieval` test AP `0.4380`
- official baseline `engineered_full` test AP `0.4379`
- frozen hybrid reference test AP `0.4468`

This means:

- a stronger stacker can recover almost all of the AP advantage using mostly
  non-retrieval signal
- the engineered tabular side is still powerful enough to sit very near the
  current hybrid best result

This does **not** mean retrieval is unnecessary. It means:

- retrieval is not the only reason the hybrid family works
- the tabular feature base remains a first-class contributor, not just a helper
  around a retrieval-driven model

#### 7.5 Higher Capacity Changes The Feature Balance, Not Just The Score

The feature-importance profile changed materially across the sweep.

Reference top-gain pattern:

- balanced mix around `ratt_logit`
- retrieval share / recency features such as
  `retrieval_same_source_share` and `same_source__mean_recency_score`
- a smaller set of engineered priors such as
  `target_prior_counterparty_reuse_fraction`,
  `target_prior_inbound_seconds_since_previous_tx_clean`,
  `source_prior_outbound_total_amount`, and `payment_format`

Large-budget canonical top-gain pattern:

- `source_prior_same_currency_fraction`
- `ratt_logit`
- `has_source_prior_outbound`
- `retrieval_same_source_share`
- `payment_format`
- `ratt_probability`

Large-budget no-retrieval top-gain pattern:

- `target_prior_counterparty_reuse_fraction`
- `payment_format`
- `has_bank_pair_prior`
- `source_prior_same_currency_fraction`
- `source_prior_outbound_self_loop_count`
- `source_prior_same_format_fraction`

Interpretation:

- the higher-capacity stacker is not simply fitting the same hybrid logic more
  accurately
- it is reweighting the model toward stronger source-heavy engineered priors
  and, in the canonical case, toward retrieval-share features
- that shift appears to improve the sharpest alert slice while making the
  broader ranking less balanced

#### 7.6 Medium Budget Is Not A Useful Compromise

The medium-budget runs were weak enough that they remove the case for exploring
that region further:

- both medium-budget runs were far below the frozen reference
- both were also clearly below the large-budget versions

So the sweep does **not** support a “slightly larger stacker is enough” story.

If stacker scaling is revisited later, it should only be with a materially
different objective, feature contract, or regularization idea. More of the same
budget tuning is low-value.

### Changes Versus Earlier Beliefs

This sweep updates several earlier beliefs from the start of the optimization
phase.

#### 7.7 Belief Updated: “The Current Winner Is Probably Underfit At The Stacker Layer”

Earlier working belief:

- the then-current winner used only `5` estimators and small subsample budgets
- therefore the most likely low-risk improvement path was a stronger stacker

Updated belief after the completed sweep:

- the winner may be conservative, but it is not obviously underfit in a way
  that simple capacity scaling fixes
- bounded estimator / subsample increases do not improve the current hybrid in
  a clean way

#### 7.8 Belief Updated: “Retrieval Is Clearly Doing Substantial Real Work In Official-Full”

Earlier belief:

- retrieval is clearly AP-positive in the locked setting

Updated belief:

- retrieval is clearly important in the frozen canonical regime
- retrieval is **not** uniformly AP-positive across stacker configurations
- larger stackers can flip retrieval from AP-positive to AP-negative while
  still helping top-slice precision

So the robust claim is now narrower:

- retrieval contributes real signal, but its effect must be judged jointly with
  stacker regime and ranking objective

#### 7.9 Belief Updated: “More Capacity May Close The Remaining Top-Slice Gap Without Side Effects”

Earlier belief:

- stronger stacker capacity might close the small top `0.1%` precision gap
  versus `engineered_full` without much downside

Updated belief:

- stronger capacity **can** close that gap and even slightly surpass the frozen
  reference on top-slice precision
- it does so by giving back too much AP

So capacity-only tuning is not the right way to solve the remaining top-slice
gap if the project wants to preserve the current AP win.

#### 7.10 Belief Updated: “Workstream A Is The Highest Expected-Value Next Step”

Earlier belief:

- Workstream A was the cleanest next optimization pass and should run first

That was still the correct sequencing decision. But after completion, the
updated operational conclusion is:

- Workstream A is now closed as a completed negative-result workstream
- the next useful progress is no longer raw budget tuning

### What This Means For The Rest Of The Optimization Phase

Workstream A changes the priorities of the remaining phase.

Updated carry-forward conclusions:

- do not run more stacker-capacity sweeps that only scale estimators,
  subsample size, or bin sample rows
- treat the frozen official-full canonical run as the AP reference point to
  preserve unless a later workstream clearly beats it
- treat `02_large_budget_canonical` as evidence that top-slice precision can be
  improved, but not by the current capacity-only route
- treat `02_large_budget_no_retrieval` as evidence that the engineered stacker
  side remains strong enough that retrieval must now justify itself more
  carefully under alternative regimes

Updated remaining focus:

1. deepen diagnosis around the weak `has_prior_pair` region
2. treat top-slice improvement as a calibration / selection / targeted-repair
   problem rather than a raw-capacity problem
3. keep the strict no-category hybrid companion on the roadmap for clearer
   reporting

Workstream A therefore becomes a completed record, not an open avenue.

---

## 8. Workstream B: `has_prior_pair` Diagnostic Expansion

### Problem Statement

The current diagnosis shows a severe weak bucket:

- `has_prior_pair` bucket AP: `0.0112`

That number is too weak to ignore, even though the bucket is also highly
imbalanced and may have different ranking dynamics than the rest of the test
set.

### First Principle

Do **not** jump straight into a fix before measuring the failure shape more
precisely.

### Required Diagnostic Additions

Before testing repairs, extend `26` or a small sibling helper so it reports:

1. pair-history depth buckets
   - `prior_tx_count = 0`
   - `prior_tx_count = 1`
   - `prior_tx_count = 2-5`
   - `prior_tx_count = 6-20`
   - `prior_tx_count > 20`

2. bucketed score distributions for:
   - direct `RATT`
   - final stacker

3. top-slice behavior inside pair-active rows:
   - top `0.1%`
   - top `0.5%`
   - top `1%`

4. retrieval support detail inside pair-active rows:
   - same-pair hit rate
   - same-pair support quality
   - same-source share

5. calibration-like summaries inside pair-active rows:
   - average predicted probability by decile
   - observed positive rate by decile

### Questions This Must Answer

- is the weakness concentrated in shallow prior-pair rows or deep prior-pair
  rows?
- is the stacker making the bucket worse than the direct scorer, or only
  failing to improve it?
- are pair-active rows underusing same-pair retrieval support?
- is the problem ranking quality, score compression, or both?

### Stop Rule

Do not propose a repair candidate until these diagnostics are written down.

### Completed Official-Full Diagnostic Results

Workstream B has now been completed on the frozen official-full canonical run.

Expanded diagnosis artifact dir:

- `data/7_modeling/ratt_gbdt_v1_official_full_iter1_pair_source_only_diagnosis_expanded`

The main outputs added in this pass are:

- `pair_history_depth_buckets.csv`
- `pair_active_top_slice_comparison.csv`
- `pair_active_support_by_depth.csv`
- `pair_active_support_by_slice.csv`
- `pair_active_calibration_deciles.csv`
- `pair_active_score_quantiles.csv`

Key findings from the completed diagnosis:

1. the stacker is not merely failing to help `has_prior_pair`; it is actively
   making pair-active ranking worse than the direct `RATT` scorer
2. the weakness is not concentrated in the deepest pair-history rows
3. pair-active top alerts under the final stacker are skewed toward low
   same-pair share and weak same-pair support quality
4. the final stacker compresses pair-active probabilities very aggressively,
   which makes the pair-active score distribution much flatter than the direct
   scorer

Concrete official-full results:

- overall pair-active bucket:
  - direct `RATT` AP `0.0663`
  - final stacker AP `0.0112`
- pair-history bucket `1`:
  - direct `RATT` AP `0.0345`
  - final stacker AP `0.0193`
- pair-history bucket `2-5`:
  - direct `RATT` AP `0.3207`
  - final stacker AP `0.0317`
- pair-history bucket `6-20`:
  - direct `RATT` AP `0.1453`
  - final stacker AP `0.0276`
- pair-history bucket `>20`:
  - direct `RATT` AP `0.1123`
  - final stacker AP `0.0746`

Interpretation:

- the most severe degradation is in shallow-to-mid pair-history rows rather
  than in the deepest pair-history rows
- the `2-5` prior-transfer bucket is especially important because the direct
  scorer is strong there while the final stacker collapses

Pair-active top-slice behavior:

- direct `RATT` pair-active top `0.1%` precision: `0.0750`
- final stacker pair-active top `0.1%` precision: `0.0314`

Pair-active retrieval-support behavior:

- pair-active rows have same-pair hit rate `1.0` across the pair-active depth
  buckets, so the failure is **not** due to missing same-pair retrieval hits
- final-stacker top `0.1%` pair-active rows show:
  - average pair prior count only about `1.69`
  - same-pair share about `0.312`
  - same-source share about `0.688`
  - negative average same-pair support quality

This means the final stacker is over-prioritizing shallow pair-active rows with
source-driven context and weak same-pair evidence.

Pair-active score-shape / calibration findings:

- direct `RATT` pair-active positive rows have median predicted probability
  around `0.766`
- final stacker pair-active positive rows have median predicted probability
  around `0.00144`
- final stacker pair-active all-row median predicted probability is about
  `0.000409`

Interpretation:

- pair-active probabilities under the final stacker are heavily compressed
- this looks like both a ranking problem and a score-compression problem

Updated implication for Workstream C on the frozen reference:

- begin with `C1` explicit interaction features
- do **not** start with routing yet
- the first repair candidate should explicitly condition the stacker on:
  - pair-active status
  - pair-history depth
  - same-pair support quality / recency

---

## 9. Workstream C: Targeted `has_prior_pair` Repair

This workstream starts only after Workstream B produces a clear failure shape.

### Ordered Repair Options

#### C1. Explicit Interaction Features

Lowest-risk first repair:

- add stacker interaction features such as:
  - `ratt_probability x has_prior_pair`
  - `ratt_logit x pair__prior_tx_count`
  - `same_pair_hit x has_prior_pair`
  - `same_pair_support_quality x pair__prior_tx_count`
  - `same_pair_mean_recency_score x pair__prior_tx_count`

Notes:

- this keeps the architecture stable
- it directly targets pair-history conditioning

#### C2. Pair-Active Routing Inside The Stacker

If interaction features are insufficient:

- test a simple routing strategy:
  - one stacker for `no_prior_pair`
  - one stacker for `has_prior_pair`
  - deterministic routing at inference time

Notes:

- pair-active and pair-new rows may be materially different ranking problems
- this remains simpler than introducing a new neural family

Risk:

- easier to overfit if the pair-active subpopulation is not large enough

#### C3. Pair-Active Retrieval Summary Enrichment

Only if C1 and C2 fail:

- enrich the canonical retrieval summary set with pair-active-specific
  descriptors such as:
  - capped log prior-pair count
  - pair-age bucket
  - pair-recentness bucket
  - same-pair support depth bucket

Notes:

- useful, but easier to let feature growth become uncontrolled

### Promotion Rule

A `has_prior_pair` repair is worth keeping only if it:

- materially improves the `has_prior_pair` bucket, and
- does not cost more headline AP than it earns in robustness

### Completed C1 Results And Updated Interpretation

Workstream `C1` has now produced a promoted official-full optimization winner.

Two `C1` runs matter:

1. first `C1` attempt under the frozen `5`-tree stacker budget:
   - `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter1`
   - exact tie with the frozen reference on validation AP, test AP, and test
     top `0.1%` precision
   - interpretation: the new pair-active interaction features were effectively
     inert under the original tiny stacker budget

2. constrained `C1` follow-up with the same interaction features but a narrow
   tree-budget increase from `5` to `10`:
   - `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10`
   - this run replaced the earlier official-full winner

Official-full metrics for the promoted `C1` follow-up:

- validation AP `0.4674`
- test AP `0.4665`
- test top `0.1%` precision `0.4762`

Delta versus the previous official-full canonical reference:

- validation AP: `+0.0183`
- test AP: `+0.0197`
- test top `0.1%` precision: `+0.0185`

Delta versus `engineered_full`:

- test AP: about `+0.0287`
- test top `0.1%` precision: about `+0.0139`

Important interpretation:

- this is a real new official-full winner, not a marginal tie
- the improvement is strong on both headline metrics rather than trading AP for
  top-slice precision
- this means the earlier negative Workstream A conclusion should be read
  narrowly:
  - broad capacity-only sweeps are still closed
  - narrow hypothesis-driven capacity adjustments tied to a concrete repair
    idea can still be worthwhile

Attribution nuance:

- the visible tree roots and top feature gains in the promoted run are still
  dominated by features such as:
  - `ratt_logit`
  - `retrieval_same_source_share`
  - `payment_format`
  - `source_prior_same_currency_fraction`
  - `same_source__mean_recency_score`
- the newly added explicit pair-active interaction features do **not** appear
  among the top gains in the promoted run

This matters for interpretation.

The current evidence supports these narrower claims:

- the `C1` workstream succeeded operationally because the targeted `iter2_n10`
  candidate produced a better official-full model
- the document cannot yet claim that the explicit pair-active interaction
  features themselves are the direct learned mechanism of improvement
- the result may instead reflect a better operating regime unlocked by the
  targeted follow-up rather than direct usage of the new interaction terms

Updated implication for the next step inside Workstream C:

- do **not** jump to routed stackers yet
- first rerun the official-full diagnosis on the new `iter2_n10` incumbent
- compare the refreshed `has_prior_pair` behavior against the older frozen
  reference
- only open `C2` if the pair-active weakness remains materially unresolved

### Refreshed Diagnosis On The Promoted `iter2_n10` Winner

The official-full diagnosis has now been rerun on the promoted optimization
winner:

- `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10_diagnosis`

This refreshed pass used the earlier frozen official-full hybrid as a direct
slice-by-slice comparison anchor:

- `data/7_modeling/ratt_gbdt_ablation_suite_v1_official_full_iter1_pair_source_only/01_canonical_stacker`

Key refreshed findings:

1. the promoted winner materially improved the pair-active weakness, but did
   not eliminate it
2. the improvement is real inside the `has_prior_pair` bucket rather than only
   in aggregate headline metrics
3. the pair-active final stacker is still materially weaker than the direct
   `RATT` scorer inside the pair-active region

Concrete official-full comparison:

- overall test AP:
  - promoted winner: `0.4665`
  - earlier frozen reference: `0.4468`
- hardest-day AP (`2022-09-09`):
  - promoted winner: `0.4388`
  - earlier frozen reference: `0.4317`
- pair-active final stacker AP:
  - promoted winner: `0.0364`
  - earlier frozen reference: `0.0112`
- pair-active direct `RATT` AP on the promoted run:
  - `0.0663`

Updated pair-history comparison versus the earlier frozen reference:

- bucket `1` final AP:
  - promoted winner: `0.0304`
  - earlier frozen reference: `0.0193`
- bucket `2_5` final AP:
  - promoted winner: `0.1100`
  - earlier frozen reference: `0.0317`
- bucket `6_20` final AP:
  - promoted winner: `0.0621`
  - earlier frozen reference: `0.0276`
- bucket `gt_20` final AP:
  - promoted winner: `0.1052`
  - earlier frozen reference: `0.0746`

Interpretation:

- the promoted winner did repair a substantial part of the pair-active
  collapse, especially in the `2_5` and `6_20` history buckets
- the pair-active weakness is still not fully solved, because:
  - final stacker pair-active AP `0.0364` remains well below direct `RATT`
    pair-active AP `0.0663`
  - the weakest depth bucket remains bucket `1`
- so Workstream C should stay open

Updated implication for Workstream C:

- `C2` routed stackers are now justified
- this is no longer a speculative complexity increase; it is the next bounded
  repair path after a refreshed diagnosis showed real but incomplete progress

### Completed `C2` Routed Stacker Result

Workstream `C2` has now produced its first official-full routed candidate:

- `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_routed_iter1`

This candidate used:

- the same official-full retrieval contract as the current incumbent
- the same long-local scorer schedule as the current incumbent
- deterministic routing by `has_prior_pair`
- one stacker for `no_prior_pair`
- one stacker for `has_prior_pair`

Headline official-full result:

- validation AP: `0.4676`
- test AP: `0.4662`
- test top `0.1%` precision: `0.4902`

Comparison versus the current incumbent
`ratt_gbdt_opt_pair_active_interactions_iter2_n10`:

- test AP:
  - routed candidate: `0.4662`
  - current incumbent: `0.4665`
  - delta: about `-0.0004`
- test top `0.1%` precision:
  - routed candidate: `0.4902`
  - current incumbent: `0.4762`
  - delta: about `+0.0139`
- hardest-day AP (`2022-09-09`):
  - routed candidate: `0.4638`
  - current incumbent: `0.4388`
  - delta: about `+0.0250`

So the routed candidate is materially stronger at the head of the ranking and
on the hardest day, while remaining nearly flat on overall AP.

However, the refreshed diagnosis on the routed candidate shows that it does
**not** improve the pair-active diagnosis story:

- diagnosis output:
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_routed_iter1_diagnosis`

Key pair-active comparison versus the current incumbent:

- pair-active final AP:
  - routed candidate: `0.0067`
  - current incumbent: `0.0364`
  - delta: about `-0.0297`
- pair-history bucket `1` final AP:
  - routed candidate: `0.0168`
  - current incumbent: `0.0304`
- pair-history bucket `2_5` final AP:
  - routed candidate: `0.0280`
  - current incumbent: `0.1100`
- pair-history bucket `6_20` final AP:
  - routed candidate: `0.0023`
  - current incumbent: `0.0621`
- pair-history bucket `gt_20` final AP:
  - routed candidate: `0.0020`
  - current incumbent: `0.1052`

Interpretation:

- routing sharpened the top of the global ranking
- routing materially worsened the pair-active diagnosis story
- the routed `has_prior_pair` stacker underperformed badly enough that it
  erased most of the earlier pair-active repair gained by the promoted `C1`
  incumbent

Promotion decision:

- do **not** promote this first routed candidate as the new canonical
  official-full winner

Reason:

- the routed candidate is attractive on top `0.1%` precision and hardest-day
  AP
- but it fails the Workstream C promotion rule because it makes the
  `has_prior_pair` diagnosis materially worse instead of better

Updated implication:

- `C2` is not closed yet, but this first routed formulation should be treated
  as a negative-result candidate for canonical promotion
- any follow-up routed attempt should be judged as a top-slice / pair-active
  tradeoff experiment, not as an already validated repair path

### Completed `C3` Pair-Active Enrichment Result

Workstream `C3` has now produced its first official-full enrichment candidate:

- `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_enrichment_iter1`

This candidate used:

- the same official-full retrieval contract as the current incumbent
- the same long-local scorer schedule as the current incumbent
- the existing `C1` pair-active interaction features
- additional explicit pair-active history and retrieval-depth descriptors:
  - pair-history bucket flags
  - log active-day count
  - log days since first seen
  - capped days since last activity
  - prior amount-mismatch fraction
  - prior currency-mismatch fraction
  - same-pair available count
  - same-pair mean prior transaction count

Headline official-full result:

- validation AP: `0.4674`
- test AP: `0.4665`
- test top `0.1%` precision: `0.4762`
- test F1 at threshold `0.5`: `0.2783`
- test F1 at the validation-selected F1 threshold: `0.5199`

Comparison versus the current incumbent
`ratt_gbdt_opt_pair_active_interactions_iter2_n10`:

- validation final prediction file: byte-identical
- test final prediction file: byte-identical
- test AP: unchanged at `0.4665`
- test top `0.1%` precision: unchanged at `0.4762`
- test F1 at threshold `0.5`: unchanged at `0.2783`
- test F1 at the validation-selected F1 threshold: unchanged at `0.5199`

Feature-use check:

- `pair_active_enrichment` is correctly recorded as enabled
- the stacker feature count increased to `125`
- the `11` enrichment feature names are recorded in `run_summary.json`
- none of the enrichment features appear in `feature_importance_or_gain.csv`
- the final validation and test predictions are exactly unchanged, so a
  separate diagnosis run would duplicate the current incumbent diagnosis

Interpretation:

- the current shallow `10`-tree stacker regime rejected the new enrichment
  features
- this is a no-op result for the tested regime, not evidence that pair-active
  history descriptors are intrinsically useless
- repeating the same enrichment under the same stacker budget is not useful

Promotion decision:

- do **not** promote this enrichment candidate

Updated Workstream `C` status:

- `C1` explicit pair-active interactions plus a narrow `10`-tree stacker
  adjustment produced the previous stacker-only incumbent
- `C2` simple `has_prior_pair` routing improved global top-slice behavior but
  failed the pair-active diagnosis rule
- `C3` pair-active enrichment was accepted by the input pipeline but ignored by
  the current shallow stacker
- remaining pair-active work now requires a more specialized experiment rather
  than another low-risk repeat of the same `C1`/`C2`/`C3` settings

---

## 10. Workstream D: Top `0.1%` Precision Optimization

### Problem Statement

The original official headline top-slice gap has now been closed by the current
optimization incumbent:

- current calibrated `ratt_gbdt` test top `0.1%` precision: `0.5029`
- `engineered_full` test top `0.1%` precision: `0.4623`

So this workstream is no longer about closing an open headline gap. It is now
about preserving or extending the new lead without giving back AP or creating a
worse diagnosis story.

### Working Rule

Start with selection and capacity changes before adding a specialized new
objective.

### Ordered Options

#### D1. Capacity First

Workstream A has already been completed.

Result:

- stronger stacker capacity did improve one candidate on top `0.1%` precision
- it did not preserve AP well enough to replace the frozen canonical run

Updated implication:

- further top-slice work should not start with more raw stacker budget
- it should start with targeted selection, calibration, or repair ideas

#### D2. Candidate Selection By Pareto Rule

If several candidates are close on AP:

- do not select by AP alone
- prefer a Pareto-style choice over:
  - test AP
  - test top `0.1%` precision
  - hardest-day AP

#### D3. Score-Blending Probe

Only if needed:

- test a light blend between:
  - final stacker score
  - direct `RATT` score

Notes:

- the direct scorer is weak overall, so this should remain a probe

Completed probe artifacts:

- coarse blend grid:
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probe_iter1`
- frozen validation-standardized z-score refinement:
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probe_iter2_frozen_zscore`
- probability-blend refinement:
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probe_iter3_probability`
- materialized probability-blend candidate:
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090`
- calibrated probability-blend candidate:
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated`
- probability-blend diagnosis:
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated_diagnosis`

Probe setup:

- source model:
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10`
- blends use existing official-full prediction files:
  - final stacker validation/test predictions
  - direct `RATT` validation/test predictions
- no scorer retraining is involved

Main result:

- direct `RATT` remains weak as a standalone model
- but direct `RATT` is strongly complementary to the final stacker score
- this materially changes the earlier interpretation of the direct scorer:
  - not strong enough to replace the hybrid
  - still valuable as a second ranking signal if consumed with an explicit
    calibration/blending layer

Key official-full test results:

| Candidate | Validation Selection Rule | Test AP | Test Top `0.1%` Precision | Test F1 At Validation-Best Threshold |
| --- | --- | ---: | ---: | ---: |
| incumbent stacker only | existing incumbent | `0.4665` | `0.4762` | `0.5199` |
| probability blend, direct-RATT weight `0.90` | best validation AP inside probability refinement | `0.4903` | `0.5029` | `0.5246` |
| frozen z-score blend, direct-RATT weight `0.65` | best validation AP inside frozen z-score refinement | `0.4890` | `0.5284` | `0.4818` |
| frozen z-score blend, direct-RATT weight `0.50` | strongest test AP inside the frozen z-score refinement band | `0.5019` | `0.5319` | `0.5222` |

Interpretation:

- the probability blend is the simplest deployable candidate and already
  improves AP, top `0.1%` precision, and validation-thresholded test `F1`
- the frozen z-score blend is the stronger ranking probe, especially for
  top-slice precision, but it needs cleaner promotion handling because the best
  validation AP weight is not the same as the best observed test AP weight
- the original transductive split-normalized z-score probe reached test AP
  `0.5014`, but it should be treated as an exploratory upper-bound signal
  rather than a directly promotable model
- fixed-threshold `F1@0.5` becomes poor for z-score and high-weight probability
  blends because the probability scale is no longer calibrated for threshold
  `0.5`

Updated implication:

- Workstream `D3` has produced a proper calibrated candidate artifact
- the calibrated probability blend is promoted as the current canonical line
- remaining follow-up should focus on:
  - explicit promotion handling for the strongest diagnosed frozen-zscore
    branch
  - any later low-priority in-family probes only after that promotion question
    is resolved

### Completed Frozen-Zscore Materialization And Diagnosis

Diagnosed frozen-zscore artifacts:

- validation-selected calibrated branch:
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w065_calibrated`
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w065_calibrated_diagnosis`
- strongest observed test-AP branch inside the frozen-zscore band:
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w050_calibrated`
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w050_calibrated_diagnosis`
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w050_calibrated_cold_start_diagnosis`

Comparison reference:

- current canonical calibrated probability blend:
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated`

Comparison summary versus the current canonical calibrated probability blend:

| Candidate | Selection Rule Inside Frozen-Zscore Family | Test AP | Test Top `0.1%` Precision | Test Top `1%` Precision | Test `F1@0.5` | Hardest-Day AP | Pair-Active AP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| calibrated probability blend `w090` | current canonical reference | `0.4903` | `0.5029` | `0.0831` | `0.5246` | `0.4795` | `0.0674` |
| frozen-zscore calibrated `w065` | best validation AP inside frozen-zscore refinement | `0.4890` | `0.5284` | `0.0844` | `0.4818` | `0.4946` | `0.0878` |
| frozen-zscore calibrated `w050` | strongest observed test AP inside frozen-zscore refinement band | `0.5019` | `0.5319` | `0.0846` | `0.5222` | `0.4903` | `0.0748` |

Additional slice checks versus the current canonical calibrated probability
blend:

- frozen-zscore calibrated `w065`
  - `has_prior_pair` AP delta: `+0.0204`
  - `cold_start_rows` AP delta: `+0.0069`
  - `high_volume_targets` AP delta: `+0.0092`
  - `no_prior_pair` AP delta: `-0.0060`
  - `category_sensitive_rows` AP delta: `-0.0014`
- frozen-zscore calibrated `w050`
  - `has_prior_pair` AP delta: `+0.0074`
  - `cold_start_rows` AP delta: `+0.0222`
  - `no_prior_pair` AP delta: `+0.0139`
  - `category_sensitive_rows` AP delta: `+0.0124`
  - `high_volume_targets` AP delta: `-0.0083`

Cold-start review for frozen-zscore calibrated `w050` versus the current
canonical calibrated probability blend:

- cold-start AP: `0.4574` vs `0.4351`
- cold-start median positive rank: `65.0` vs `80.0`
- positives ranked better by `w050`: `13`
- positives ranked better by canonical probability blend: `7`
- tied positive ranks: `3`

Interpretation:

- the frozen-zscore family is not a false positive; both calibrated variants
  materially improve top-slice behavior and hardest-day AP over the current
  calibrated probability blend
- the validation-selected `w065` branch validates that this is a stable family
  effect, but it is not a clean canonical replacement because it gives back a
  little test AP and a large amount of `F1@0.5`
- the calibrated `w050` branch is the strongest diagnosed ranking candidate
  seen so far in the optimization phase:
  - better test AP than the current canonical line
  - better top `0.1%` precision
  - better hardest-day AP
  - better pair-active AP
  - better cold-start AP
- the calibrated `w050` branch still gives back a small amount of `F1@0.5`
  and ROC-AUC relative to the current canonical probability blend
- the main methodological caution is selection:
  - `w065` is the validation-selected frozen-zscore weight
  - `w050` is the strongest observed test-AP weight inside the frozen-zscore
    band

Decision:

- keep the calibrated probability blend as the current canonical official-full
  line for now
- record frozen-zscore calibrated `w050` as the leading diagnosed ranking
  branch and promotion candidate
- do not silently replace the canonical line with `w050` without an explicit
  promotion rule that is comfortable with this selection story

### Completed Probability-Blend Candidate Diagnosis

The probability blend at direct-RATT weight `0.90` has now been materialized and
diagnosed.

Calibrated candidate:

- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated`

Calibration:

- method: intercept shift learned from validation
- source validation threshold before calibration: `0.9069542714907766`
- after calibration, the validation-best F1 threshold is `0.5`
- this changes probability scale only; ranking metrics are unchanged

Calibrated official-full test metrics:

- AP: `0.4903`
- ROC-AUC: `0.9826`
- top `0.1%` precision: `0.5029`
- top `0.1%` recall: `0.4540`
- top `1%` precision: `0.0831`
- top `1%` recall: `0.7500`
- `F1@0.5`: `0.5246`

Comparison versus the current incumbent:

- test AP:
  - blend candidate: `0.4903`
  - incumbent: `0.4665`
  - delta: `+0.0238`
- test top `0.1%` precision:
  - blend candidate: `0.5029`
  - incumbent: `0.4762`
  - delta: `+0.0267`
- hardest-day AP (`2022-09-09`):
  - blend candidate: `0.4795`
  - incumbent: `0.4388`
  - delta: `+0.0406`
- pair-active final AP:
  - blend candidate: `0.0674`
  - incumbent: `0.0364`
  - delta: `+0.0309`

Pair-history bucket comparison versus the incumbent:

- bucket `1` AP: `0.0442` vs `0.0304`
- bucket `2_5` AP: `0.2142` vs `0.1100`
- bucket `6_20` AP: `0.1162` vs `0.0621`
- bucket `gt_20` AP: `0.1222` vs `0.1052`

Failure-bucket comparison versus the incumbent:

- `has_prior_pair` AP improves by `+0.0309`
- `no_prior_pair` AP improves by `+0.0140`
- `high_volume_targets` AP improves by `+0.1059`
- `category_sensitive_rows` AP improves by `+0.0248`
- `cold_start_rows` AP declines by `-0.0383`

Interpretation:

- this is the strongest clean candidate produced in the optimization phase so
  far
- it improves the main ranking metrics, the hardest day, and the previously
  weak pair-active diagnosis
- the main new caution is the cold-start bucket decline
- because the candidate is a post-hoc blend, it should be described as a
  calibrated score-blend hybrid rather than as a newly trained stacker

Promotion status:

- promoted as the current canonical official-full `ratt_gbdt` result
- the cold-start decline is accepted as a documented tradeoff because the
  candidate improves AP, ROC-AUC, top-slice precision, hardest-day AP,
  pair-active AP, and `F1@0.5`
- keep the previous stacker-only incumbent as the parent/reference run

### Completed Cold-Start Tradeoff Review

Focused diagnosis artifact:

- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated_cold_start_diagnosis`

Cold-start definition:

- `source_has_prior_activity == 0 OR target_has_prior_activity == 0`

Headline comparison versus the previous stacker-only incumbent:

| Scope | Current Calibrated Blend AP | Previous Stacker-Only AP | Delta | Rows | Positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| all cold-start rows | `0.4351` | `0.4735` | `-0.0383` | `1,579` | `23` |
| source-new rows | `0.2667` | `0.3068` | `-0.0401` | `865` | `11` |
| target-new rows | `0.6215` | `0.6357` | `-0.0142` | `662` | `12` |
| cold-start rows on `2022-09-09` | `0.5352` | `0.7090` | `-0.1737` | `788` | `10` |
| cold-start rows on `2022-09-10` | `0.3680` | `0.3468` | `+0.0211` | `791` | `13` |

Other cold-start checks:

- cold-start top `0.1%` precision is unchanged at `1.0` for both the current
  blend and the previous stacker-only incumbent
- current median positive rank is `80.0`; previous stacker-only median positive
  rank is `77.0`
- current mean positive rank is `338.6`; previous stacker-only mean positive
  rank is `220.2`
- positive rows ranked better by the current blend: `11`
- positive rows ranked better by the previous stacker-only incumbent: `12`
- tied positive ranks: `0`

Interpretation:

- the cold-start decline is real, but it is concentrated in a small evaluation
  slice with only `23` positives
- the decline does not damage the very top cold-start alert position; both
  models place positives at the top `0.1%` of the cold-start slice
- the larger AP decline is driven by mid-rank ordering differences and a small
  number of positives moving deeper, especially on `2022-09-09`
- the calibrated blend still improves the full official test set, hardest day,
  pair-active slice, high-volume-target slice, no-prior-pair slice, and
  fixed-threshold `F1@0.5`

Decision:

- do not open an immediate cold-start repair branch for the promoted
  probability blend
- keep the cold-start report as a known-tradeoff artifact
- if cold-start behavior becomes a product priority later, treat it as a
  specialized objective with its own promotion gate rather than as a reason to
  undo the current canonical promotion

### Success Rule

This workstream succeeds if the official-full hybrid:

- preserves or improves the current top `0.1%` precision lead, while
- keeping the current AP advantage or at least not giving it back materially

---

## 11. Workstream E: Strict No-Category Hybrid Companion

### Problem Statement

The current `06_no_transaction_categories` run is useful but incomplete as a
reporting companion:

- it removes categories from the `RATT` scorer and retrieval similarity
- it does **not** remove the transaction-category family from the engineered
  stacker table

So it is not a fair one-line companion to:

- `engineered_no_transaction_categories`

### Required Change

Add a strict hybrid companion run that removes transaction-category features
from **both**:

- `RATT` / retrieval
- engineered stacker inputs

Implementation status:

- `scripts/24_train_ratt_gbdt_stacker_v1.py` now has
  `--strict-no-transaction-categories`
- this strict flag implies the existing `--no-transaction-categories` behavior
  for the local `RATT` scorer and retrieval similarity
- it also drops these engineered stacker input columns:
  - `payment_format`
  - `payment_currency`
  - `receiving_currency`
- artifacts record:
  - `no_transaction_categories`
  - `strict_no_transaction_categories`
  - `stacker_dropped_features`
  - `stacker_engineered_feature_count`

Smoke validation:

- smoke output:
  - `data/7_modeling/ratt_gbdt_opt_v1_sampled_debug_strict_no_transaction_categories_smoke`
- the materialized stacker input header does not contain exact columns
  `payment_format`, `payment_currency`, or `receiving_currency`
- derived historical-count features such as
  `source_prior_outbound_same_payment_format_count` remain present; these are
  not the direct transaction category columns removed by the engineered
  no-category baseline
- the smoke run is only an implementation check, not a benchmark result

### Desired Output

Produce a clean official-full comparison set:

- `engineered_full`
- `engineered_no_transaction_categories`
- `ratt_gbdt_opt_pair_active_interactions_iter2_n10`
- `ratt_gbdt_opt_pair_active_interactions_iter2_n10_no_transaction_categories_strict`

### Success Rule

The strict no-category hybrid does **not** need to beat the main hybrid.

It only needs to answer this question credibly:

- does the hybrid still retain substantial non-shortcut signal when categories
  are removed end-to-end?

### Official-Full Result

The strict official-full companion is complete:

- `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10_no_transaction_categories_strict`

This run used the current incumbent schedule and stacker settings, with
`--strict-no-transaction-categories` added.

Strict companion metrics:

| Split | AP / PR-AUC | ROC-AUC | Top `0.1%` Precision | Top `0.1%` Recall | Top `1%` Precision | Top `1%` Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| validation | `0.3275` | `0.9556` | `0.4006` | `0.3736` | `0.0676` | `0.6303` |
| test | `0.3324` | `0.9443` | `0.4044` | `0.3651` | `0.0631` | `0.5690` |

Thresholded test metrics:

- `F1@0.5`: `0.0329`
- `F1@validation-best-threshold`: `0.4449`
- validation-selected threshold: `0.056691`

Comparison on the official test split:

- versus `engineered_no_transaction_categories`:
  - AP: `0.3324` vs `0.2391`, delta `+0.0933`
  - top `0.1%` precision: `0.4044` vs `0.2827`, delta `+0.1217`
- versus full optimized stacker-only `ratt_gbdt`:
  - AP: `0.3324` vs `0.4665`, delta `-0.1342`
  - top `0.1%` precision: `0.4044` vs `0.4762`, delta `-0.0718`
- versus the older non-strict hybrid `06_no_transaction_categories`:
  - AP: `0.3324` vs `0.4006`, delta `-0.0682`
  - top `0.1%` precision: `0.4044` vs `0.3975`, delta `+0.0069`

Interpretation:

- the strict companion confirms that the hybrid retains substantial
  non-shortcut signal when direct transaction category columns are removed
  end-to-end
- the full model still depends meaningfully on direct transaction-category
  information, especially for AP
- the older non-strict no-category hybrid should remain labeled as diagnostic,
  not as the fair no-category companion

Workstream `E` status:

- completed

---

## 12. Workstream F: Low-Priority Retrieval Probes

These probes are explicitly lower priority.

### F1. Analog Re-Enable Probe

Only revisit after Workstreams A through E.

Notes:

- analog added no value in the sampled-debug canonical comparison

### F2. Token-Attention Variant

Only revisit after simpler optimization levers plateau.

Notes:

- this is lower priority than the simpler optimization workstreams

### F3. Same-Target Retrieval

Still deferred.

Notes:

- keep this deferred unless the optimization phase explicitly reopens it later

---

## 13. Exact Recommended Execution Order

### Phase 0. Freeze The Current Winner

Before new sweeps:

- treat the current canonical official-full run as the reference point
- keep the older frozen `v1` official-full reference as a comparison anchor
- compare all new candidates against it directly

### Phase 1. Stronger Stacker Sweep

Status:

- completed

Result:

- no broad capacity-only sweep candidate replaced the frozen official-full
  canonical run
- do not continue with more capacity-only sweeps as the default next step

Historical work completed:

- estimator and subsample sweeps from Workstream A

Advance decision:

- treat Workstream A as closed in its broad sweep form
- note that a later narrow `C1` follow-up with `10` trees did produce a new
  winner, so the negative lesson from Workstream A applies to broad
  capacity-only tuning rather than every targeted capacity adjustment

### Phase 2. `has_prior_pair` Diagnostic Expansion

Status:

- completed on the older frozen official-full reference
- completed again on the promoted `C1` winner

Result:

- the promoted `C1` winner materially improved the pair-active bucket
- the pair-active final stacker remained weaker than direct `RATT`
- this justified the bounded `C2` and `C3` repair attempts that followed

Current decision:

- no additional diagnosis-only work is needed before choosing the next branch

### Phase 3. `has_prior_pair` Repair

Status:

- completed for the low-risk repair sequence

Completed sequence:

1. explicit interaction features plus narrow `10`-tree follow-up:
   promoted as the current incumbent
2. refreshed diagnosis on the promoted `C1` winner:
   pair-active behavior improved but remained weaker than direct `RATT`
3. simple `has_prior_pair` routed stacker:
   not promoted
4. pair-active retrieval summary enrichment:
   not promoted; final predictions were byte-identical to the incumbent

Current decision:

- do not rerun the same pair-active enrichment under the same shallow stacker
  regime
- if pair-active repair is reopened, treat it as a new specialized research
  branch with an explicit tradeoff budget

### Phase 4. Strict No-Category Hybrid

Run:

- full official-full strict no-category hybrid companion

Purpose:

- better project reporting and shortcut accounting

### Phase 5. Optional Low-Priority Probes

Run only if:

- higher-priority workstreams plateau, and
- there is still a clear reason to invest more in this family

---

## 14. Artifact And Naming Contract

Recommended naming pattern:

- optimization suites:
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_<short_name>/`
- diagnosis outputs:
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_<short_name>_diagnosis/`

Minimum artifacts per optimization suite:

- `suite_manifest.json`
- `suite_summary.json`
- `suite_report.md`
- canonical candidate subdirectories
- comparison note if a new candidate replaces the current canonical run

Minimum artifacts per optimized canonical candidate:

- `stacker_metrics.json`
- `ratt_metrics.json`
- `run_summary.json`
- `feature_importance_or_gain.csv`
- full official diagnosis outputs from `26`

---

## 15. Promotion Rule Inside The Optimization Phase

A new candidate should replace the current official-full canonical hybrid only
if it satisfies one of these:

1. clearly higher official-full test AP with no major new diagnosis issue
2. roughly flat AP with clearly better top `0.1%` precision and no worse
   hardest-day behavior
3. slightly lower AP only if it fixes a major diagnosis problem and still
   remains clearly above `engineered_full`

Default preference order:

- stable official-full test performance
- top-slice precision
- hardest-day robustness
- cleaner diagnosis story

### 15.1 Explicit Handling For Post-Hoc Selected Branches

Not every stronger diagnosed branch is automatically eligible to replace the
current canonical line.

This policy is effective from the current optimization step onward for future
iterations. It is not intended to retroactively relabel every earlier
intermediate branch in the project history.

Status labels used in this document:

- `official canonical`
  - the branch currently allowed to represent the official-full model family in
    top-level reporting
- `validation-selected Pareto branch`
  - a branch selected by a declared validation-side rule that is useful to
    report as a real alternative, but not necessarily the canonical line
- `diagnosed non-canonical ranking branch`
  - a branch whose diagnosed metrics are strong, but whose selection story is
    not clean enough to let it silently replace the canonical line

Governance rule:

- if a branch inside a tuned family is chosen by observed test performance, it
  does **not** automatically replace the canonical line, even if its diagnosed
  test metrics are stronger
- such a branch may still be recorded and discussed, but it must be described
  as non-canonical unless the project explicitly adopts a different promotion
  rule

Clean promotion paths for a post-hoc-selected branch:

1. keep it non-canonical and use it only as a diagnosed ranking reference
2. confirm it under an untouched later benchmark or other genuinely new
   evaluation slice with a declared selection rule
3. explicitly change the project reporting policy to allow post-hoc-selected
   branches to become official winners, and then restate the official results
   accordingly

Recommended handling for the current frozen-zscore branches:

- official canonical:
  - calibrated probability blend `w090`
- validation-selected Pareto branch:
  - calibrated frozen-zscore `w065`
- diagnosed non-canonical ranking branch:
  - calibrated frozen-zscore `w050`

Reason for `w050` status:

- it is the strongest diagnosed ranking branch so far
- its full diagnosis story is strong enough to keep and cite
- but its weight inside the frozen-zscore family was chosen by observed test
  performance rather than by validation selection

Operational rule:

- do not silently promote frozen-zscore `w050`
- if the team wants it to become the official canonical line, treat that as an
  explicit promotion decision with one of the clean paths above

### 15.2 Clean Confirmation Path For Frozen-Zscore `w050`

Goal:

- define the minimum process required for frozen-zscore `w050` to move from
  `diagnosed non-canonical ranking branch` to `official canonical`

Current constraint:

- with the current repository artifacts, there is no untouched later benchmark
  already available for a clean confirmation rerun
- the official-full `2022-09-09` through `2022-09-10` test window has already
  been used to observe that `w050` is the strongest ranking branch inside the
  frozen-zscore family
- therefore a clean confirmation cannot be honestly claimed by doing more work
  on the same official-full test rows

What does **not** count as clean confirmation:

- rerunning more diagnosis scripts on the same official-full test split
- resampling, bootstrapping, or slicing the already-seen official-full test
  rows and treating that as a new benchmark
- choosing among more frozen-zscore weights after already seeing official-full
  test outcomes
- using the validation-selected `w065` result as retrospective evidence that
  `w050` should be canonical

What does count as a clean confirmation path:

1. untouched later benchmark
   - evaluate the already-frozen candidate set on a genuinely new benchmark
     that was not used during frozen-zscore weight selection
2. newly declared untouched evaluation slice
   - only valid if the slice is declared before execution and is genuinely new
     relative to the data used for current official-full family selection
3. explicit reporting-policy change
   - allow post-hoc-selected branches to become official winners and restate
     the project results accordingly

Recommended confirmation protocol if a new benchmark becomes available:

1. freeze the candidate set before running anything
   - calibrated probability blend `w090`
   - calibrated frozen-zscore `w065`
   - calibrated frozen-zscore `w050`
2. do not retune blend weights on the new benchmark
   - carry over the existing weights exactly
   - allow only the already-documented calibration step if it is applied
     symmetrically to all compared candidates
3. run the same evaluation stack for all candidates
   - aggregate metrics
   - full failure-mode diagnosis
   - cold-start review if relevant
4. apply the existing promotion rule on the new benchmark rather than the old
   official-full test window
5. only after that, decide whether `w050` becomes official canonical

Minimal execution checklist for that future confirmation run:

- create and validate the new benchmark artifact directory
- materialize all three frozen candidates on that benchmark with no weight
  retuning
- run the standard `26` diagnosis for all compared candidates
- run the focused `29` cold-start review if cold-start behavior matters on that
  benchmark
- write one short comparison note that records:
  - the declared selection rule
  - the confirmation-benchmark winner
  - whether canonical status changes

Promotion gate for a confirmed `w050`:

- `w050` may replace the current canonical line if, on the untouched
  confirmation benchmark, it satisfies one of these:
  1. higher AP with no major new diagnosis issue
  2. roughly flat AP with clearly better top `0.1%` precision and no worse
     hardest-day behavior
  3. slightly lower AP only if it fixes a materially more important diagnosis
     problem and still remains clearly above `engineered_full`

Recommended naming if a future confirmation benchmark is opened:

- benchmark:
  - `data/8_graph_export/pair_conditioned_benchmark_v1_confirmation_<name>`
- canonical-probability candidate on confirmation benchmark:
  - `data/7_modeling/ratt_gbdt_opt_v1_confirmation_<name>_score_blend_probability_w090_calibrated`
- frozen-zscore `w065` candidate on confirmation benchmark:
  - `data/7_modeling/ratt_gbdt_opt_v1_confirmation_<name>_score_blend_frozen_zscore_w065_calibrated`
- frozen-zscore `w050` candidate on confirmation benchmark:
  - `data/7_modeling/ratt_gbdt_opt_v1_confirmation_<name>_score_blend_frozen_zscore_w050_calibrated`

Current operational conclusion:

- no further work on the already-seen official-full test window can upgrade
  `w050` from non-canonical to canonical in a methodologically clean way
- the next honest step is therefore either:
  - open a genuinely new confirmation benchmark, or
  - keep `w050` non-canonical, or
  - explicitly change the reporting policy

---

## 16. Phase Completion Rule

This family should be considered optimized enough for now when:

- a bounded stacker-capacity sweep is complete
- the `has_prior_pair` weakness has either been improved or shown to be
  resistant to low-risk fixes
- the strict no-category hybrid companion exists
- no remaining low-risk candidate clearly beats the current official-full
  winner
- any stronger diagnosed post-hoc-selected branch has an explicit status:
  promoted, confirmed later, or recorded as non-canonical

At that point, the project should treat further `ratt_gbdt` work as optional
research, not as a blocked roadmap item.

---

## 17. Recommended Next Concrete Action

Default next action:

- if consolidating immediately, keep the calibrated probability blend as the
  optimized `v1` canonical result, keep frozen-zscore `w065` as the
  validation-selected Pareto branch, and keep frozen-zscore `w050` as the
  strongest diagnosed non-canonical ranking branch
- if continuing performance exploration with the goal of replacing the
  canonical line, open a clean confirmation path for frozen-zscore `w050`
  instead of treating the current test-chosen result as automatically promoted

Reason:

- the low-risk `has_prior_pair` repair sequence has now been exercised
- the current canonical incumbent is now
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated`
- the previous stacker-only parent remains
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10`
- `C2` and `C3` produced useful negative results but did not replace the
  stacker-only parent
- the strict no-category companion is complete and confirms substantial
  non-shortcut signal
- score blending produced the clearest new performance signal in the current
  optimization phase
- the calibrated probability blend reached test AP `0.4903`
- the frozen z-score blend family reached a stable AP/top-slice improvement
  band, with observed test AP up to `0.5019`
- frozen-zscore `w050` has now passed the standard diagnosis and a focused
  cold-start review with stronger ranking metrics than the current canonical
  line
- the cold-start tradeoff has been reviewed separately and is accepted as a
  narrow documented tradeoff, not as a blocking issue
- the only remaining unresolved issue for frozen-zscore `w050` is promotion
  governance rather than slice quality
- that promotion governance is now explicit in this document
- there is no untouched confirmation benchmark already present in the current
  repo assets, so this step is protocol design first, not an immediate rerun

Practical operating rule:

- external / official reporting:
  - use calibrated probability blend `w090` as the canonical line
  - mention frozen-zscore `w065` only as a validation-selected Pareto branch
  - mention frozen-zscore `w050` only as a diagnosed non-canonical ranking
    branch
- internal model-development priority:
  - treat frozen-zscore `w050` as the leading candidate to confirm next if a
    genuinely new benchmark becomes available

Immediate candidate-artifact options:

- calibrated probability blend with direct-RATT weight `0.90`
  - simplest to explain
  - improves AP, top `0.1%` precision, hardest-day AP, pair-active AP, and
    `F1@0.5`
  - promoted as canonical
- frozen z-score blend with direct-RATT weight in the `0.50` to `0.65` band
  - now fully materialized and diagnosed in calibrated form
  - `w065` is the validation-selected Pareto variant
  - `w050` is the strongest diagnosed ranking candidate but remains
    non-canonical under the current promotion rule

If the next priority is pure performance optimization instead of reporting,
open explicitly specialized branches rather than repeating the same low-risk
settings. Reasonable candidates are:

- clean confirmation path for frozen-zscore `w050` if the priority is to
  replace the current canonical line
- a more permissive but bounded stacker regime specifically for the `C3`
  enrichment columns
- a regularized second routed attempt whose promotion gate is pair-active
  diagnosis, not global top `0.1%` precision alone
- a different in-family model that keeps the retrieval-conditioned feature
  contract but changes how the final ranker consumes it

---

## 18. Independent Reviewer Footguns (Optional Second Opinions)

This section is intentionally non-binding. It records optional caution notes
from an external review pass; these can be ignored, deferred, or adopted.

- treat Workstream A as closed for the tested sweep settings, but avoid
  over-generalizing “capacity is solved” beyond the explored profile range
- avoid promoting or rejecting close candidates from single-seed evidence when
  deltas are very small on top-slice metrics
- do not optimize `has_prior_pair` AP in isolation; require support-aware
  bucket diagnostics so repairs do not overfit a narrow subpopulation
- treat Pareto-style selection (AP, top `0.1%` precision, hardest-day behavior)
  as a practical default when objectives move in different directions
- consider running the strict end-to-end no-category hybrid companion earlier
  if interpretability and deconfounding become bottlenecks during repair work

---

## 19. Handoff To The Isolated Exploratory Phase

This optimization document should now be treated as a completed bounded phase
record.

Forward-looking post-optimization exploration now lives at:

- `plan/ratt_gbdt/exploratory_phase.md`

That follow-on document is the active home for:

- X1 context-aware final combiner / ranker `v2`
- X2 learning-to-rank final stage
- X3 retrieved-history encoder

Operational split from this point onward:

- use this optimization document for the official optimization-stage result
  history and policy decisions
- use the exploratory-phase document for new track-level experimentation and
  exploratory labels
- do not treat exploratory same-window wins as silent replacements for the
  official canonical line recorded here
