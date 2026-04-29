# RATT-GBDT Official-Full Note

This file records the official-full comparison results for the
pair-conditioned retrieval-augmented hybrid model family, including the later
optimization-phase winner and the thresholded `F1` refresh used for AMLWorld-
style comparisons.

## Official Position

The current canonical official-full `ratt_gbdt` run is:

- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated`

This canonical run is a calibrated score blend:

- `90%` direct `RATT` probability
- `10%` previous stacker-only incumbent probability
- validation-fitted intercept calibration so the validation-best F1 threshold
  is probability `0.5`

The previous stacker-only incumbent remains the trained hybrid parent:

- `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10_f1_refresh`
- `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10`

The refreshed official-full engineered baseline used for the thresholded `F1`
comparison is:

- `data/7_modeling/gbdt_transaction_category_ablation/01_engineered_full_f1_refresh`

Future exploratory work note:

- post-optimization exploratory tracks through `X12` are now tracked separately
  in
  `plan/ratt_gbdt/exploratory_phase.md`
- unless the project explicitly changes reporting policy later, exploratory
  track labels do not change the official status recorded in this note

What this result supports:

- the repository now has a calibrated retrieval-augmented hybrid model that
  beats the current `engineered_full` headline baseline on official-full test
  AP
- the current calibrated incumbent also beats `engineered_full` on official-
  full test top `0.1%` precision and fixed-threshold `F1@0.5`
- the gain is real enough to survive a matched `no_retrieval` ablation on the
  stacker-only parent, and the direct `RATT` score adds complementary signal

What this result does **not** support yet:

- claiming every diagnostic slice improves

Reason:

- the calibrated blend improves the previously weak `has_prior_pair` bucket
- the official diagnosis now shows one important tradeoff bucket:
  `cold_start_rows`
- the canonical model is a calibrated post-hoc score blend, not a newly trained
  single stacker

## Canonical Comparison

Current ranking comparison:

| Run | Split | AP / PR-AUC | ROC-AUC | Top `0.1%` Precision | Top `0.1%` Recall | Top `1%` Precision | Top `1%` Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `engineered_full` | validation | `0.4739` | `0.9750` | `0.4824` | `0.4498` | `0.0802` | `0.7471` |
| `engineered_full` | test | `0.4379` | `0.9725` | `0.4623` | `0.4174` | `0.0735` | `0.6632` |
| `ratt_gbdt_opt_pair_active_interactions_iter2_n10` | validation | `0.4674` | `0.9692` | `0.4876` | `0.4546` | `0.0830` | `0.7732` |
| `ratt_gbdt_opt_pair_active_interactions_iter2_n10` | test | `0.4665` | `0.9695` | `0.4762` | `0.4299` | `0.0816` | `0.7364` |
| `ratt_gbdt_probability_blend_w090_calibrated` | validation | `0.4978` | `0.9857` | `0.5083` | `0.4739` | `0.0829` | `0.7722` |
| `ratt_gbdt_probability_blend_w090_calibrated` | test | `0.4903` | `0.9826` | `0.5029` | `0.4540` | `0.0831` | `0.7500` |

Calibrated blend test deltas versus `engineered_full`:

- AP / PR-AUC: `+0.0525`
- ROC-AUC: `+0.0102`
- top `0.1%` precision: `+0.0406`
- top `1%` precision: `+0.0096`

Calibrated blend test deltas versus the previous stacker-only incumbent:

- AP / PR-AUC: `+0.0238`
- ROC-AUC: `+0.0132`
- top `0.1%` precision: `+0.0267`
- top `1%` precision: `+0.0015`

Historical `v1` reference for context:

- `data/7_modeling/ratt_gbdt_ablation_suite_v1_official_full_iter1_pair_source_only/01_canonical_stacker`
- historical test AP `0.4468`
- historical test top `0.1%` precision `0.4577`

## Promoted Calibrated Score-Blend Candidate

A later optimization probe found that the direct `RATT` score is strongly
complementary to the final stacker score even though direct `RATT` is weak as a
standalone model.

Candidate artifact:

- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated`

This candidate uses:

- `90%` direct `RATT` probability
- `10%` final stacker probability
- an intercept-only validation calibration that maps the validation-best F1
  threshold to probability `0.5`

Official-full test comparison:

| Run | AP / PR-AUC | ROC-AUC | Top `0.1%` Precision | Top `1%` Precision | `F1@0.5` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `engineered_full` | `0.4379` | `0.9725` | `0.4623` | `0.0735` | `0.3117` |
| `ratt_gbdt_opt_pair_active_interactions_iter2_n10` | `0.4665` | `0.9695` | `0.4762` | `0.0816` | `0.2783` |
| `ratt_gbdt_probability_blend_w090_calibrated` | `0.4903` | `0.9826` | `0.5029` | `0.0831` | `0.5246` |

Diagnosis summary versus the previous stacker-only incumbent:

- hardest-day AP improves from `0.4388` to `0.4795`
- pair-active AP improves from `0.0364` to `0.0674`
- `has_prior_pair`, `no_prior_pair`, high-volume-target, and
  category-sensitive buckets improve
- cold-start AP declines from `0.4735` to `0.4351`

Promotion decision:

- promote this calibrated score blend as the current canonical official-full
  `ratt_gbdt` result
- keep the previous stacker-only run as the parent/reference model
- track `cold_start_rows` as the main known tradeoff

## Diagnosed Frozen-Zscore Branches

The frozen-zscore family has now also been materialized, calibrated, and
diagnosed against the current canonical probability blend.

Artifacts:

- validation-selected calibrated frozen-zscore branch:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w065_calibrated`
- validation-selected branch diagnosis:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w065_calibrated_diagnosis`
- strongest observed test-AP calibrated frozen-zscore branch:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w050_calibrated`
- strongest observed test-AP branch diagnosis:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w050_calibrated_diagnosis`
- strongest observed test-AP branch cold-start diagnosis:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w050_calibrated_cold_start_diagnosis`

Comparison versus the current canonical calibrated probability blend:

| Run | Test AP / PR-AUC | Test Top `0.1%` Precision | Test Top `1%` Precision | Test `F1@0.5` | Hardest-Day AP | Pair-Active AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ratt_gbdt_probability_blend_w090_calibrated` | `0.4903` | `0.5029` | `0.0831` | `0.5246` | `0.4795` | `0.0674` |
| `ratt_gbdt_frozen_zscore_w065_calibrated` | `0.4890` | `0.5284` | `0.0844` | `0.4818` | `0.4946` | `0.0878` |
| `ratt_gbdt_frozen_zscore_w050_calibrated` | `0.5019` | `0.5319` | `0.0846` | `0.5222` | `0.4903` | `0.0748` |

Interpretation:

- the frozen-zscore family is real signal, not a fragile one-off
- the validation-selected `w065` variant is a top-slice / pair-active Pareto
  branch, but it is not a clean official replacement because it gives back a
  little test AP and a larger amount of `F1@0.5`
- the calibrated `w050` branch is the strongest diagnosed ranking candidate
  seen so far:
  - higher test AP than the current canonical blend
  - higher top `0.1%` precision
  - higher hardest-day AP
  - higher pair-active AP
  - higher cold-start AP
- the calibrated `w050` branch still gives back a small amount of `F1@0.5`
  and ROC-AUC versus the current canonical probability blend

Reporting position:

- keep the probability blend as the official canonical line for now
- keep frozen-zscore `w065` as the validation-selected Pareto branch
- treat frozen-zscore `w050` as the leading diagnosed non-canonical ranking
  branch
- do not describe frozen-zscore `w050` as the official winner without also
  stating that its weight was chosen inside the frozen-zscore family by
  observed test performance rather than by validation selection

## Promotion Handling For Frozen-Zscore `w050`

This reporting policy is effective from the current optimization step onward
for future iterations. It is not intended to retroactively relabel every
earlier intermediate candidate in the project history.

Status labels used in the official-full notes:

- `official canonical`
  - the line used for top-level official reporting
- `validation-selected Pareto branch`
  - a declared validation-side alternative that is worth reporting but is not
    the canonical line
- `diagnosed non-canonical ranking branch`
  - a stronger diagnosed branch whose selection story is not clean enough to
    let it silently replace the canonical line

Current assignments:

- official canonical:
  - `ratt_gbdt_probability_blend_w090_calibrated`
- validation-selected Pareto branch:
  - `ratt_gbdt_frozen_zscore_w065_calibrated`
- diagnosed non-canonical ranking branch:
  - `ratt_gbdt_frozen_zscore_w050_calibrated`

What `w050` can be called today:

- strongest diagnosed ranking branch in the current optimization phase
- leading non-canonical frozen-zscore promotion candidate

What `w050` should **not** be called today:

- official canonical winner
- validation-selected winner

Clean ways to promote `w050` later:

1. confirm the same branch under a genuinely new evaluation setting with a
   declared selection rule
2. explicitly change the project reporting policy so post-hoc-selected
   branches are allowed to become official winners

Current repo implication:

- there is no untouched later confirmation benchmark already available in the
  current repository artifacts
- therefore more analysis on the already-seen official-full test window would
  not count as clean confirmation for `w050`

Recommended current handling:

- keep the probability blend as the official line
- keep `w050` visible and documented
- do not hide the selection story when discussing it

Practical reporting split:

- external / official summary:
  - report `ratt_gbdt_probability_blend_w090_calibrated` as the official
    canonical result
- internal research prioritization:
  - treat `ratt_gbdt_frozen_zscore_w050_calibrated` as the leading candidate to
    confirm next if a genuinely new benchmark is opened

## Thresholded F1 Refresh

Thresholded classification refresh artifacts:

- baseline refresh:
  `data/7_modeling/gbdt_transaction_category_ablation/01_engineered_full_f1_refresh`
- hybrid refresh:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10_f1_refresh`
- calibrated blend:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated`

The stacker-only refresh was performed only to populate the extended metric
fields. The calibrated blend artifact already contains the extended metric
fields.

### Test Thresholded Comparison

| Run | `F1@0.5` | `F1@validation-best-threshold` | Validation-Best Threshold |
| --- | ---: | ---: | ---: |
| `engineered_full` | `0.3117` | `0.5082` | `0.105747` |
| `ratt_gbdt_opt_pair_active_interactions_iter2_n10` | `0.2783` | `0.5199` | `0.084039` |
| `ratt_gbdt_probability_blend_w090_calibrated` | `0.5246` | `0.5246` | `0.500000` |

Interpretation:

- the previous stacker-only incumbent still has a threshold-sensitive story:
  it loses to `engineered_full` at `F1@0.5` but slightly beats it at a
  validation-selected threshold
- the calibrated blend removes that practical threshold issue for the current
  canonical line: its validation-selected threshold is `0.5`, and its test
  `F1@0.5` is above both `engineered_full` and the previous stacker-only
  incumbent
- AMLWorld-style comparisons still need to state the threshold convention and
  the exact artifact being compared

### Validation Thresholded Comparison

| Run | `F1@0.5` | `F1@validation-best-threshold` |
| --- | ---: | ---: |
| `engineered_full` | `0.2727` | `0.5362` |
| `ratt_gbdt_opt_pair_active_interactions_iter2_n10` | `0.2596` | `0.5230` |
| `ratt_gbdt_probability_blend_w090_calibrated` | `0.5299` | `0.5299` |

Interpretation:

- on validation, `engineered_full` still has slightly higher
  validation-selected-threshold F1 than the calibrated blend
- the calibrated blend is stronger than the previous stacker-only incumbent on
  validation `F1@0.5`

### Reporting Rule For AMLWorld-Style Comparisons

If a paper reports minority-class `F1` at probability threshold `0.5`:

- compare against `F1@0.5`
- do not substitute AP or validation-selected-threshold `F1` in its place

If the comparison is meant to summarize the model family under a fair,
validation-tuned operating point:

- report both `F1@0.5` and `F1@validation-best-threshold`
- keep AP / PR-AUC beside them, because the ranking and thresholded stories are
  not identical here

## What This Run Actually Is

Locked retrieval path:

- `same_pair`
- `same_source`

Important exclusions:

- `analog` is not part of the canonical path anymore; it remains an explicit
  probe / ablation tier only
- `same_target` is still deferred

Training structure:

- summary-first pair-conditioned scorer
- chronologically safe `OOF` scorer predictions with a warmup prefix
- pure-Python GBDT stacker over engineered tabular features, `RATT` outputs,
  and retrieval summaries
- calibrated score-blend layer over direct `RATT` and stacker probabilities

Relevant artifact dirs:

- current calibrated canonical model dir:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated`
- current canonical diagnosis:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated_diagnosis`
- current canonical cold-start diagnosis:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated_cold_start_diagnosis`
- previous stacker-only parent model dir:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10`
- previous stacker-only thresholded F1 refresh dir:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10_f1_refresh`
- historical `v1` suite summary:
  `data/7_modeling/ratt_gbdt_ablation_suite_v1_official_full_iter1_pair_source_only`
- historical `v1` canonical model dir:
  `data/7_modeling/ratt_gbdt_ablation_suite_v1_official_full_iter1_pair_source_only/01_canonical_stacker`
- official diagnosis:
  `data/7_modeling/ratt_gbdt_v1_official_full_iter1_pair_source_only_diagnosis`

## Why The Result Looks Credible

Strong signs:

- official-full test AP is above `engineered_full`
- official-full test top `0.1%` precision is also above `engineered_full`
- matched `no_retrieval` collapses to `0.3178` test AP, so retrieval is doing
  substantial real work in the stacker-only parent comparison
- direct `RATT` is weak alone but strongly complementary when blended with the
  stacker output
- hardest-day test split remains `2022-09-09`, and the canonical model still
  reaches AP `0.4795` there
- top-alert concentration is healthy: no single target or source dominates the
  top `0.1%` slice

Important caution:

- the canonical run is a calibrated blend, so it should be reported as such
  rather than as a single trained stacker
- the direct `RATT` scorer is still weak on its own; the working model is the
  calibrated hybrid, not the scorer in isolation
- official diagnosis shows a cold-start decline versus the previous
  stacker-only parent, even though `has_prior_pair`, no-prior-pair,
  high-volume-target, and category-sensitive buckets improve
- focused cold-start diagnosis shows the decline is a narrow tradeoff on
  `1,579` rows and `23` positives, with cold-start top `0.1%` precision still
  unchanged at `1.0`
- the retrieval-side `06_no_transaction_categories` run is useful
  diagnostically, but it is **not** a strict apples-to-apples replacement for
  `engineered_no_transaction_categories` because the engineered stacker table
  remains enabled
- the strict no-transaction-categories companion now exists; it retains clear
  signal versus `engineered_no_transaction_categories`, but it is materially
  weaker than the full optimized hybrid on AP

## Cold-Start Tradeoff Review

Focused diagnosis artifact:

- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated_cold_start_diagnosis`

Definition:

- `source_has_prior_activity == 0 OR target_has_prior_activity == 0`

Official-full test comparison inside the cold-start slice:

| Scope | Current Calibrated Blend AP | Previous Stacker-Only AP | Delta | Rows | Positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| all cold-start rows | `0.4351` | `0.4735` | `-0.0383` | `1,579` | `23` |
| source-new rows | `0.2667` | `0.3068` | `-0.0401` | `865` | `11` |
| target-new rows | `0.6215` | `0.6357` | `-0.0142` | `662` | `12` |
| cold-start rows on `2022-09-09` | `0.5352` | `0.7090` | `-0.1737` | `788` | `10` |
| cold-start rows on `2022-09-10` | `0.3680` | `0.3468` | `+0.0211` | `791` | `13` |

Rank-level summary:

- cold-start top `0.1%` precision is `1.0` for both the current blend and the
  previous stacker-only parent
- current median positive rank is `80.0`; previous stacker-only median positive
  rank is `77.0`
- the current blend ranks `11` cold-start positives better than the parent and
  ranks `12` worse

Interpretation:

- the cold-start decline is real, but it is a small-slice ordering tradeoff
  rather than a failure of the promoted model's top cold-start alerts
- this tradeoff should be mentioned when reporting the canonical blend, but it
  does not overturn the promotion because the calibrated blend improves the
  full test set, hardest day, pair-active slice, top-slice precision, and
  fixed-threshold `F1@0.5`

## Strict No-Transaction-Categories Companion

Strict companion artifact:

- `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10_no_transaction_categories_strict`

This run removes direct transaction categories from:

- local `RATT` scorer inputs
- retrieval similarity
- engineered stacker inputs

Official-full test comparison:

| Run | AP / PR-AUC | ROC-AUC | Top `0.1%` Precision | Top `1%` Precision |
| --- | ---: | ---: | ---: | ---: |
| `engineered_no_transaction_categories` | `0.2391` | `0.9516` | `0.2827` | `0.0591` |
| `ratt_gbdt_strict_no_transaction_categories` | `0.3324` | `0.9443` | `0.4044` | `0.0631` |
| `ratt_gbdt_opt_pair_active_interactions_iter2_n10` | `0.4665` | `0.9695` | `0.4762` | `0.0816` |
| `ratt_gbdt_probability_blend_w090_calibrated` | `0.4903` | `0.9826` | `0.5029` | `0.0831` |

Interpretation:

- the strict companion is the fair no-category comparison line for the hybrid
- it remains clearly above the engineered no-category baseline on AP and top
  `0.1%` precision
- it is not close to the full optimized hybrid, so direct transaction-category
  information is still an important part of the full model's AP

## Reporting Guidance

Safest current reporting pattern:

- state `engineered_full`, the previous stacker-only
  `ratt_gbdt_opt_pair_active_interactions_iter2_n10`, and the current
  calibrated `ratt_gbdt_probability_blend_w090_calibrated` together
- explicitly say that the calibrated blend is the current best official-full
  result on AP, ROC-AUC, top `0.1%` precision, and `F1@0.5`
- if thresholded classification is relevant, immediately specify whether the
  comparison is `F1@0.5` or `F1@validation-best-threshold`
- mention the cold-start tradeoff if describing the calibrated blend as the new
  preferred official result

The claim this note supports:

- the project now has an official-full hybrid result that is clearly better
  than `engineered_full` on the current ranking headline metrics and `F1@0.5`
- the earlier thresholded `F1` ambiguity has been addressed for the current
  calibrated canonical line

The claim this note does **not** support:

- every diagnostic slice improves
- the calibrated blend is a standalone neural scorer

## Supporting Files

- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated/stacker_metrics.json`
- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated/run_summary.json`
- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated_diagnosis/comparison_summary.json`
- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated_cold_start_diagnosis/cold_start_summary.json`
- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated_cold_start_diagnosis/cold_start_report.md`
- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w050_calibrated/stacker_metrics.json`
- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w050_calibrated/run_summary.json`
- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w050_calibrated_diagnosis/comparison_summary.json`
- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w050_calibrated_cold_start_diagnosis/cold_start_summary.json`
- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w065_calibrated/stacker_metrics.json`
- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w065_calibrated/run_summary.json`
- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w065_calibrated_diagnosis/comparison_summary.json`
- `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10/run_summary.json`
- `data/7_modeling/ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10_f1_refresh/stacker_metrics.json`
- `data/7_modeling/gbdt_transaction_category_ablation/01_engineered_full_f1_refresh/metrics.json`
- `data/7_modeling/ratt_gbdt_ablation_suite_v1_official_full_iter1_pair_source_only/suite_summary.json`
- `data/7_modeling/ratt_gbdt_ablation_suite_v1_official_full_iter1_pair_source_only/suite_report.md`
- `data/7_modeling/ratt_gbdt_v1_official_full_iter1_pair_source_only_diagnosis/hardest_day_report.md`
- `data/7_modeling/ratt_gbdt_v1_official_full_iter1_pair_source_only_diagnosis/failure_buckets.csv`
- `data/7_modeling/ratt_gbdt_v1_official_full_iter1_pair_source_only_diagnosis/top_alert_slice_comparison.csv`
