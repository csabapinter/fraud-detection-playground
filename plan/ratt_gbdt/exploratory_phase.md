# RATT-GBDT Exploratory Phase Plan

This document defines the post-optimization exploratory phase for the
`ratt_gbdt` family.

It is intentionally separate from the earlier optimization plan.

Reason:

- the optimization phase already produced a clean official line
- the current priority is broader model exploration and learning collection
- this phase is allowed to be exploratory and somewhat messy in ideas, but not
  messy in reporting or script ownership

This policy is effective from this exact step onward for future iterations. It
is not intended to retroactively relabel every earlier intermediate branch in
the project history.

Related documents:

- `plan/ratt_gbdt/README.md`
  - original `ratt_gbdt_v1` contract and locked validation-stage decisions
- `plan/ratt_gbdt/optimization_phase.md`
  - completed bounded optimization record that produced the current official
    line and reporting-policy split
- `results/ratt_gbdt_official_full.md`
  - official result note for the current canonical line and its documented
    alternatives

---

## 1. Current Starting Point

Current official reporting status:

- official canonical line:
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated`
- validation-selected Pareto branch:
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w065_calibrated`
- strongest diagnosed non-canonical ranking branch:
  - `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w050_calibrated`

Current interpretation:

- the project already has a clean official-full `ratt_gbdt` result that beats
  `engineered_full` on AP, ROC-AUC, top `0.1%` precision, and `F1@0.5`
- the family also has stronger diagnosed ranking signal in non-canonical
  branches, especially frozen-zscore `w050`
- the remaining ambiguity is no longer “is there signal here?” but “which
  final model family deserves a later clean confirmation benchmark?”

---

## 2. Why This Phase Exists

The next research question is not a small local tuning question.

The main lesson from the latest work is:

- the final ranking / combination layer is now the main bottleneck

So this phase is designed to explore the most promising post-optimization model
directions before doing a clean rewrite and confirmation phase.

The intended sequence is:

1. exploratory phase
2. clean rewrite around the finalists
3. clean confirmation benchmark and final publishable comparison

---

## 3. What Is Frozen During Exploration

These things remain frozen during this exploratory phase:

- official external reporting still uses the calibrated probability blend
  `w090`
- no exploratory branch becomes official canonical just by looking better on
  the already-seen official-full test window
- the current broad evaluation stack remains the default learning tool:
  - aggregate metrics
  - failure-mode diagnosis
  - cold-start review when relevant
- the current official-full benchmark remains useful for exploratory learning,
  but not for clean promotion of post-hoc-selected branches

What is **not** frozen:

- final combiner design
- ranking objective
- how retrieved history is consumed by the model
- exploratory track-specific modeling scripts

---

## 4. Phase Objectives

Primary objective:

- identify the 3-4 most promising post-`ratt_gbdt` model variants for a later
  clean rewrite and confirmation benchmark

Secondary objectives:

- collect clear learning on what improves ranking in this family
- document negative results and dead ends explicitly
- avoid turning the current scripts into an unreadable monolith

Non-objectives:

- immediate official promotion of a new branch
- pretending the already-seen official-full test window is a fresh
  confirmation benchmark
- prematurely rewriting the repo before the strongest directions are known

---

## 5. Exploratory Philosophy

Working approach:

- explore broadly enough to learn what works big picture
- keep official reporting conservative
- document everything important
- stop weak branches quickly
- keep script ownership clean even if the phase itself is exploratory

Practical split:

- external / official reporting:
  - official canonical line remains `w090`
  - `w065` may be mentioned as a validation-selected Pareto branch
  - `w050` may be mentioned only as a diagnosed non-canonical ranking branch
- internal exploratory priority:
  - treat `w050` as the strongest current directional signal
  - use that lesson to motivate the next model families

---

## 6. Track Overview

This phase explicitly opens three tracks.

Priority order for serious exploratory work:

1. X1 context-aware final combiner / ranker v2
   - most direct response to the `w090` versus `w050` lesson
2. X2 learning-to-rank final stage
   - most aligned with the recent ranking-shaped gains
3. X3 retrieved-history encoder
   - highest architectural upside, but also the largest engineering jump

### X1. Context-Aware Final Combiner / Ranker v2

Hypothesis:

- the family already has multiple useful score streams, but a single global
  blend weight is too blunt
- a small learned final combiner can decide more intelligently when to trust
  different score paths

Why this track matters:

- it is the most direct lesson from the `w090` versus `w050` split
- it stays inside the current family and uses already-proven signals

Initial candidate variants:

- tiny logistic combiner over:
  - stacker score / probability
  - direct `RATT` score / probability
  - a small context block such as:
    - `has_prior_pair`
    - retrieval support / share features
    - cold-start flags
    - pair-history bucket indicators
- small tree-based combiner over the same inputs
- simple gated combiner with a narrow feature contract and explicit routing by
  context

Minimum bar to continue:

- shows a credible ranking gain over the current official canonical line
- or clearly explains a slice-specific tradeoff worth keeping

Stop rule:

- close the track if it behaves like another cosmetic blend sweep without a new
  diagnosis story

### X2. Learning-To-Rank Final Stage

Hypothesis:

- recent gains are increasingly ranking-shaped, so a pointwise final objective
  may no longer be the best fit

Why this track matters:

- AP, top `0.1%`, hardest-day, and pair-active behavior are driving the latest
  improvements

Initial candidate variants:

- pairwise ranking-style final combiner
- listwise or top-slice-oriented final ranker
- ranking-optimized tree or boosting variant if it can be kept simple enough

Minimum bar to continue:

- produces a real ranking improvement that is not just a threshold artifact

Stop rule:

- close the track if calibration becomes too unstable and the ranking gains are
  too small to justify the added complexity

### X3. Retrieved-History Encoder

Hypothesis:

- summary-only retrieval may now be the main information bottleneck
- a model that consumes retrieved episodes more directly may capture richer
  temporal / relational structure

Why this track matters:

- retrieval is already carrying real signal
- the project may now be losing information by over-compressing retrieved
  history into summary statistics only

Initial candidate variants:

- lightweight set encoder over retrieved episodes
- simple attention over retrieved histories
- narrow temporal encoder for retrieved pair/source episodes

Minimum bar to continue:

- shows signal beyond summary-only retrieval with a diagnosis story worth
  preserving

Stop rule:

- close the track quickly if the engineering cost rises faster than the
  observable gain

Lower-priority directions for this phase:

- more stacker-budget sweeps of the already-exercised kind
- more shallow same-window blend probing without a new model idea
- more tiny routing tweaks of the current stacker-only family unless one track
  clearly points back there
- revisiting plain baseline GNNs as the main forward path

---

## 7. Evaluation Policy During Exploration

The current broad evaluation system is considered good enough for this phase.

That means:

- it is acceptable to use the current official-full evaluation stack to learn
  what works and what does not
- it is acceptable to compare exploratory branches against the current official
  canonical line for directional learning
- it is acceptable to use the same diagnosis stack repeatedly during
  exploration

What it does **not** mean:

- same-window exploratory wins become official promotions
- repeated same-window comparisons count as clean confirmation

Default evaluation ladder for a serious exploratory branch:

1. implementation / smoke validation
   - usually on a lighter scope first if needed
2. full official-full exploratory evaluation
   - aggregate metrics
   - standard diagnosis
   - focused cold-start review if the branch meaningfully changes cold-start
     behavior
3. short interpretation note
   - what changed
   - what improved
   - what got worse
   - whether the branch stays alive

Minimum artifact bundle for a serious exploratory run:

- metrics JSON
- run summary JSON
- standard diagnosis outputs
- any focused follow-up diagnosis if that track needs it

Required comparisons:

- compare against the official canonical line `w090`
- compare against the current best branch inside the same track when relevant
- only compare against `w050` when it is directly helpful as a directional
  internal reference

---

## 8. Naming And Status Rules

Exploratory naming should be explicit.

Recommended naming pattern:

- `data/7_modeling/ratt_gbdt_exp_x1_<short_name>/`
- `data/7_modeling/ratt_gbdt_exp_x2_<short_name>/`
- `data/7_modeling/ratt_gbdt_exp_x3_<short_name>/`

Recommended status labels during this phase:

- `track candidate`
  - a new run that has not yet earned continuation
- `track leader`
  - the strongest current branch inside one exploratory track
- `exploratory front-runner`
  - the strongest current branch across exploratory tracks on the seen
    benchmark

These labels are **internal exploratory labels only**.

They do **not** change:

- official canonical status
- validation-selected Pareto status
- non-canonical status under the project reporting policy

Disallowed language during this phase unless the reporting policy changes:

- “official winner”
- “new canonical line”
- “confirmed replacement”

---

## 9. Script Hygiene Rules

This phase is exploratory, but the codebase should still stay readable.

Required code hygiene:

- prefer separate entry scripts for X1, X2, and X3 families
- shared helper functions may be factored into existing stable utilities when
  that clearly reduces duplication
- do not keep mutating the same giant training script for every new idea
- do not rewrite stable official-evaluation scripts just to serve one
  exploratory variant
- keep comments short and factual

Suggested practical rule:

- if a change only supports one track family, give that track its own script
- if a helper is reused across multiple tracks, it may be shared

---

## 10. When To Stop A Branch

Kill a branch early if one of these becomes true:

- it is clearly weaker than the current official canonical line with no new
  lesson
- it only reproduces `w050`-style gains through another opaque post-hoc trick
- it adds major engineering weight without a strong diagnosis story
- it becomes too hard to explain what the model is actually doing

Keep a branch alive if:

- it teaches a new lesson
- it creates a clear Pareto tradeoff
- it looks like a serious finalist for the later clean rewrite

---

## 11. End Of Exploratory Phase

This exploratory phase should stop when these are true:

- X1, X2, and X3 have all been exercised seriously enough to learn from
- weak branches have been explicitly closed
- the project can name roughly 3-4 finalists worth keeping
- the likely winner family for a clean rewrite is clear enough

Expected output of this phase:

- one shortlist of finalists
- one shortlist of dead ends / lessons learned
- one recommendation for the later clean rewrite phase

---

## 12. Handoff To The Clean Phase

The later clean phase is expected to do all of these:

- rewrite the code around only the finalists
- redesign the benchmark / confirmation path cleanly
- clean up script structure and naming
- rerun only the strongest families in a more publishable way
- then perform final tuning and selection under the cleaner protocol

Current operational conclusion:

- use this document for exploration
- keep the official reporting line frozen
- treat the current evaluation stack as a learning tool, not as a promotion
  shortcut

---

## 13. Initial X1 Iteration Record

First live X1 implementation:

- script:
  - `scripts/30_probe_ratt_gbdt_context_combiner_x1.py`
- first reusable context cache:
  - `data/7_modeling/ratt_gbdt_exp_x1_context_cache_ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10.csv`

Important implementation note:

- the first attempted X1 path tried to rebuild richer retrieval summaries again
  from the full retrieval index
- that was too expensive for a tight exploratory loop
- the implemented first X1 probe was therefore narrowed to a benchmark-native
  context block built from:
  - `pair_feature_lookup.csv`
  - `account_dynamic_features_by_day.csv`
- this still gives X1 direct access to:
  - prior-pair depth
  - pair activity history
  - source / target cold-start state

### 13.1. First Hyperparameter Lesson

Two regimes were exercised immediately:

- long-budget default exploratory run:
  - artifact:
    `data/7_modeling/ratt_gbdt_exp_x1_context_combiner_probe_iter1/`
  - result:
    the tiny logistic combiner overfit badly under the long fit budget
- bounded fit budget:
  - artifact:
    `data/7_modeling/ratt_gbdt_exp_x1_context_combiner_probe_iter1_e80_p20/`
  - result:
    much better generalization

Locked practical lesson for the current X1 loop:

- use a bounded fit budget for the tiny logistic combiner
- current script defaults were changed to:
  - `epochs = 80`
  - `patience = 20`

### 13.2. Initial X1 Variant Outcomes

Bounded `e80_p20` probe summary:

- `core_context`
  - test AP: `0.5071569251875725`
  - test top `0.1%` precision: `0.5376593279258401`
  - test `F1@0.5`: `0.5324597974985111`
- `scores_only`
  - test AP: `0.5008543503016675`
  - test top `0.1%` precision: `0.5318655851680185`
  - test `F1@0.5`: `0.5002683843263553`
- `extended_context`
  - test AP: `0.2313910639916161`
  - test top `0.1%` precision: `0.35341830822711473`
  - test `F1@0.5`: `0.2777954762663269`
- official canonical `w090` reference
  - test AP: `0.4903481403713612`
  - test top `0.1%` precision: `0.5028968713789108`
  - test `F1@0.5`: `0.5245901639344261`

Interpretation:

- `scores_only` already confirms that a small learned final combiner can
  recover the main signal behind the earlier hand-crafted blend family
- `core_context` is the first strong X1 track leader and the first
  cross-track exploratory front-runner so far
- `extended_context` is a clear negative result in its current form and should
  not be treated as a finalist

### 13.3. Initial Diagnosis For `core_context`

Diagnosis artifact:

- `data/7_modeling/ratt_gbdt_exp_x1_context_combiner_probe_iter1_e80_p20/core_context_diagnosis/`

Headline comparison versus official canonical `w090`:

- full test AP:
  - `0.5071569251875725` versus `0.4903481403713612`
- hardest-day AP:
  - `0.5014651834412388` versus `0.4794659818309237`
- pair-active AP:
  - `0.11450267197273979` versus `0.06736787917130732`
- cold-start AP:
  - `0.4572958875605491` versus `0.4351284737295986`
- top `0.1%` precision:
  - `0.5376593279258401` versus `0.5028968713789108`
- `F1@0.5`:
  - `0.5324597974985111` versus `0.5245901639344261`

Slice notes from the first diagnosis:

- `has_prior_pair` improves strongly
- `no_prior_pair` also improves, so the gain is not limited to pair-active
  rows only
- pair-history buckets `1`, `2_5`, and `6_20` all improve in AP
- `gt_20` is roughly flat and should be treated as a follow-up caution bucket

Current X1 status after the first live iteration:

- `core_context` = X1 track leader
- `scores_only` = useful supporting branch
- `extended_context` = current negative branch
- official reporting status remains unchanged

### 13.4. Focused Follow-Up Ablations Around `core_context`

Focused follow-up probe:

- artifact:
  - `data/7_modeling/ratt_gbdt_exp_x1_context_combiner_probe_iter2_core_ablations/`

Variants exercised:

- `pair_presence_only`
  - simpler bridge variant between `scores_only` and `core_context`
- `core_no_cold_start`
  - removes the cold-start flag and its interactions from `core_context`
- `core_no_pair_depth`
  - removes the pair-depth / pair-activity context from `core_context`

Results:

- `core_no_cold_start`
  - test AP: `0.5071774563481765`
  - test top `0.1%` precision: `0.5388180764774044`
  - test `F1@0.5`: `0.5356500898741761`
- `core_context`
  - test AP: `0.5071569251875725`
  - test top `0.1%` precision: `0.5376593279258401`
  - test `F1@0.5`: `0.5324597974985111`
- `core_no_pair_depth`
  - test AP: `0.4957785494621529`
  - test top `0.1%` precision: `0.5318655851680185`
  - test `F1@0.5`: `0.519174041297935`
- `pair_presence_only`
  - test AP: `0.4954290926565084`
  - test top `0.1%` precision: `0.5330243337195828`
  - test `F1@0.5`: `0.5204505038529935`

Interpretation:

- the first X1 gain does **not** seem to depend on the explicit cold-start
  interaction block
- removing cold-start interactions is slightly better than keeping them in the
  current narrow logistic combiner
- pair-depth / pair-activity context appears to be the more important signal
  family
- removing the pair-depth block gives back a large part of the AP gain and
  most of the `F1@0.5` lift
- the simple bridge variant confirms that `has_prior_pair` alone is not enough
  to explain the full X1 improvement

Updated X1 status:

- `core_no_cold_start` = current X1 track leader
- `core_context` = strong close companion
- `scores_only` = robust low-complexity supporting branch
- `pair_presence_only` and `core_no_pair_depth` = useful ablation evidence,
  not leaders
- the detailed slice-level diagnosis currently exists for `core_context`; a
  separate full diagnosis for `core_no_cold_start` has not yet been completed

### 13.5. Regime-Stability Sweep For The Leading X1 Variants

Important methodological correction:

- a seed sweep is not the right stability check for the current X1 logistic
  combiner
- the current fitter is effectively deterministic enough that random-seed
  reruns would not provide honest robustness evidence
- the right follow-up check is therefore bounded fit-regime stability

Regime-sweep helper:

- script:
  - `scripts/31_run_ratt_gbdt_x1_regime_sweep.py`
- artifact:
  - `data/7_modeling/ratt_gbdt_exp_x1_context_combiner_regime_sweep_iter1/`

Regimes exercised:

- default bounded regime
- lower learning rate
- higher learning rate
- lighter `L2`
- stronger `L2`
- shorter fit budget

Summary:

- `core_no_cold_start` leads by test AP in `4 / 6` regimes
- `core_context` leads by test AP in `2 / 6` regimes
- pairwise AP delta
  - definition:
    `core_no_cold_start` minus `core_context`
  - mean: `0.0074215479858060944`
  - min: `-0.00035568097949234545`
  - max: `0.027724294980915887`

Mean test metrics across the six regimes:

- `core_no_cold_start`
  - AP mean: `0.5039949469413585`
  - top `0.1%` precision mean: `0.5357280803398996`
  - `F1@0.5` mean: `0.5283996658633529`
- `core_context`
  - AP mean: `0.4965733989555525`
  - top `0.1%` precision mean: `0.5332174584781769`
  - `F1@0.5` mean: `0.5233727516519194`

Interpretation:

- the earlier tiny single-regime gap was not just noise in the favorable
  direction for `core_no_cold_start`
- the simpler `core_no_cold_start` variant is the more robust current X1
  leader
- `core_context` still belongs in the same family and same performance band,
  but the extra cold-start interaction block does not appear necessary to get
  the main X1 gain

Operational conclusion for X1:

- current X1 leader:
  - `core_no_cold_start`
- current X1 supporting companion:
  - `core_context`
- the durable lesson is:
  - pair-depth / pair-activity context matters
  - explicit cold-start interaction routing is optional in this first X1 form

---

## 14. Initial X2 Iteration Record

First live X2 implementation:

- script:
  - `scripts/32_probe_ratt_gbdt_pairwise_ranker_x2.py`

X2 design goal:

- keep the final combiner linear
- change the training objective from pointwise fitting to pairwise ranking
- reuse the X1 cached context table instead of rebuilding large retrieval
  summaries again

Important implementation note:

- the first brute-force X2 probe tried to cover the full objective family in
  one long run
- that was acceptable for the first screen, but too blunt as a standing X2
  workflow
- the low-value objectives were therefore pruned early once their behavior was
  clear enough

### 14.1. Initial `scores_only` Objective Screen

First probe artifact:

- `data/7_modeling/ratt_gbdt_exp_x2_pairwise_ranker_probe_iter1/`

Completed `scores_only` objectives:

- `pairwise_uniform`
  - test AP: `0.5015598792723498`
  - test top `0.1%` precision: `0.5307068366164542`
  - test `F1@0.5`: `0.49812934259754144`
- `pairwise_hardneg`
  - test AP: `0.5014272190465716`
  - test top `0.1%` precision: `0.5318655851680185`
  - test `F1@0.5`: `0.49839572192513365`
- `pairwise_topslice`
  - test AP: `0.4951777914618384`
  - test top `0.1%` precision: `0.5330243337195828`
  - test `F1@0.5`: `0.4981172673480366`
- `pairwise_same_day_hardneg`
  - test AP: `0.5013784643393854`
  - test top `0.1%` precision: `0.5318655851680185`
  - test `F1@0.5`: `0.49759743726641753`

Interpretation:

- pure pairwise ranking is real even without extra context
- ordinary `uniform` and ordinary `hardneg` are the only viable first-stage
  objectives from this screen
- `topslice` gives back too much full-test AP
- `same_day_hardneg` is materially slower without giving a useful gain over
  ordinary `hardneg`

Practical pruning decision:

- do **not** carry `pairwise_topslice` forward as a serious X2 finalist branch
- do **not** carry `pairwise_same_day_hardneg` forward as a serious X2 finalist
  branch

### 14.2. Targeted `core_no_cold_start` Screen

Focused X2 follow-up artifact:

- `data/7_modeling/ratt_gbdt_exp_x2_pairwise_ranker_probe_iter2_core_screen/`

Objectives exercised:

- `core_no_cold_start__pairwise_uniform`
  - test AP: `0.49465489355572273`
  - test top `0.1%` precision: `0.541135573580533`
  - test `F1@0.5`: `0.5295169946332736`
- `core_no_cold_start__pairwise_hardneg`
  - test AP: `0.48714996698422636`
  - test top `0.1%` precision: `0.5168018539976825`
  - test `F1@0.5`: `0.5173652694610779`

Reference lines from the same probe summary:

- X1 leader `core_no_cold_start`
  - test AP: `0.5071774563481765`
  - test top `0.1%` precision: `0.5388180764774044`
  - test `F1@0.5`: `0.5356500898741761`
- official canonical `w090`
  - test AP: `0.4903481403713612`
  - test top `0.1%` precision: `0.5028968713789108`
  - test `F1@0.5`: `0.5245901639344261`

Interpretation:

- adding the X1 pair-depth context to the pairwise ranker changes the shape of
  the gain
- `core_no_cold_start__pairwise_uniform` becomes a ranking-specialist branch:
  - stronger top `0.1%` precision than X1
  - slightly lower full-test AP than X1
  - slightly lower `F1@0.5` than X1
- `core_no_cold_start__pairwise_hardneg` is a weak branch and should not be
  carried forward

### 14.3. Targeted Repair: `pairwise_hybrid_uniform`

Important repair decision:

- the right repair was **not** `pairwise_hybrid_hardneg`
- that would have mixed the pointwise-anchor question with the already weaker
  hard-negative sampler
- the cleaner test was therefore a new objective:
  - `pairwise_hybrid_uniform`

Script update:

- `scripts/32_probe_ratt_gbdt_pairwise_ranker_x2.py`
  - added `pairwise_hybrid_uniform`

Repair artifact:

- `data/7_modeling/ratt_gbdt_exp_x2_pairwise_ranker_probe_iter3_core_hybrid_uniform/`

Result:

- `core_no_cold_start__pairwise_hybrid_uniform`
  - test AP: `0.5008167278376727`
  - test top `0.1%` precision: `0.5365005793742758`
  - test `F1@0.5`: `0.5301492537313433`

Interpretation:

- the pointwise anchor repairs a meaningful part of the pure pairwise AP loss
- the repaired branch is much more balanced than pure `pairwise_uniform`
- even after the repair, X2 still does **not** overtake the X1 leader on the
  full default metric bundle

### 14.4. Lightweight Slice Readout For X2

The full official-full diagnosis script was started for an intermediate X2
branch and then deliberately stopped:

- reason:
  - it is too expensive for routine intermediate exploratory branches
- process lesson:
  - X2 should use a lighter slice-summary readout during exploration
  - the full diagnosis should be reserved for cleaner finalist branches only

Using the cached X1 context table and final prediction CSVs directly, the
following lightweight slice readout was computed on the test split:

- official canonical `w090`
  - pair-active AP: `0.067368`
  - cold-start AP: `0.598974`
  - official hardest-day AP (`2022-09-09`): `0.479466`
- X1 leader `core_no_cold_start`
  - pair-active AP: `0.114392`
  - cold-start AP: `0.612724`
  - official hardest-day AP (`2022-09-09`): `0.500909`
- `scores_only__pairwise_uniform`
  - pair-active AP: `0.078056`
  - cold-start AP: `0.611088`
- `scores_only__pairwise_hardneg`
  - pair-active AP: `0.078313`
  - cold-start AP: `0.610769`
- `core_no_cold_start__pairwise_uniform`
  - pair-active AP: `0.113319`
  - cold-start AP: `0.610399`
  - official hardest-day AP (`2022-09-09`): `0.501151`
- `core_no_cold_start__pairwise_hybrid_uniform`
  - pair-active AP: `0.123026`
  - cold-start AP: `0.612198`
  - official hardest-day AP (`2022-09-09`): `0.501293`

Main X2 slice lesson:

- the extra pair-depth context is doing real work inside X2
- without that context, pairwise ranking only lifts pair-active AP modestly
- with that context, X2 becomes very strong on pair-active structure
- `pairwise_hybrid_uniform` is the cleanest evidence:
  - it materially exceeds X1 on pair-active AP
  - it roughly preserves X1-level cold-start behavior
  - it slightly improves hardest-day AP
  - but it still gives back too much full-test AP to replace X1 as the current
    default finalist

### 14.5. Current X2 Status

Current branch ranking:

- balanced X2 leader:
  - `core_no_cold_start__pairwise_hybrid_uniform`
- ranking-specialist X2 companion:
  - `core_no_cold_start__pairwise_uniform`
- pruned X2 branches:
  - `pairwise_topslice`
  - `pairwise_same_day_hardneg`
  - `core_no_cold_start__pairwise_hardneg`

Operational interpretation:

- X2 is a **real** exploratory family and should remain in the finalist set
- however, it is **not** the new general-purpose project leader
- X1 remains the stronger current default family when judged on the broader
  current metric bundle
- X2 currently earns its place because it produces a meaningfully different
  profile:
  - stronger pair-active specialization
  - competitive hardest-day behavior
  - a plausible ranking-specialist branch

Practical next-step guidance for X2 if revisited later:

- start from `pairwise_hybrid_uniform`
- keep `pairwise_uniform` only as the ranking-specialist companion
- do **not** spend more time on `same_day_hardneg` or `topslice`
- prefer lighter slice-summary diagnostics during exploration

---

## 15. Initial X3 Iteration Record

First live X3 implementation:

- script:
  - `scripts/33_probe_ratt_gbdt_history_encoder_x3.py`

X3 design goal:

- keep the overall exploratory probe shape close to X1 / X2
- replace summary-only retrieval consumption with a learned encoder over
  selected historical episodes
- test whether raw retrieved history carries signal beyond the current
  summary-driven score streams

The first X3 implementation uses:

- the cached X1 context rows as the shared row order and base feature source
- a reusable selected-history cache aligned to those rows
- a small neural final combiner that pools selected episodes either with:
  - set mean/max pooling
  - query-conditioned attention

### 15.1. Implementation Stabilization And Smoke Validation

Initial smoke artifact:

- `data/7_modeling/ratt_gbdt_exp_x3_history_encoder_probe_smoke/`

Important implementation lessons from the first smoke:

- a reusable X3 history cache is necessary; rebuilding selected episode sets
  inside every variant run is too expensive
- the first cache build exposed numeric instability in a small number of
  ratio-derived retrieval fields
- that was fixed by:
  - finite-value sanitization at parse time
  - clipping to a float16-safe range before cache write
  - zeroing padded history slots before event encoding

Operational result:

- after those fixes, the X3 cache build, fit loop, calibration path, and output
  bundle all completed cleanly on the bounded smoke slice

### 15.2. First Full X3 Probe

First full X3 artifacts:

- probe:
  - `data/7_modeling/ratt_gbdt_exp_x3_history_encoder_probe_iter1/`
- reusable full cache:
  - `data/7_modeling/ratt_gbdt_exp_x3_history_cache_ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10_sp6_ss4_an2.pt`

Variant outcomes:

- `scores_history_set`
  - test AP: `0.5148593181548122`
  - test top `0.1%` precision: `0.5422943221320974`
  - test `F1@0.5`: `0.500523560209424`
- `core_history_attention`
  - test AP: `0.512924422509215`
  - test top `0.1%` precision: `0.5353418308227115`
  - test `F1@0.5`: `0.5222482435597191`
- `core_history_set`
  - test AP: `0.5048545614236769`
  - test top `0.1%` precision: `0.5307068366164542`
  - test `F1@0.5`: `0.5064281721632196`

Reference lines:

- X1 leader `core_no_cold_start`
  - test AP: `0.5071774563481765`
  - test top `0.1%` precision: `0.5388180764774044`
  - test `F1@0.5`: `0.5356500898741761`
- official canonical `w090`
  - test AP: `0.4903481403713612`
  - test top `0.1%` precision: `0.5028968713789108`
  - test `F1@0.5`: `0.5245901639344261`

Interpretation:

- X3 is a real family immediately
- even the low-context `scores_history_set` branch beats X1 on full-test AP and
  top `0.1%` precision
- the simple set-pooling branch is weaker than the attention branch
- however, the first full X3 pass does **not** beat X1 on the broader default
  metric bundle because `F1@0.5` falls back materially

### 15.3. Lightweight Slice Readout For The First Full X3 Probe

Using the cached X1 context table and final prediction CSVs directly, the
following slice readout was computed on the official-full test split:

- official canonical `w090`
  - pair-active AP: `0.067368`
  - cold-start AP: `0.598974`
  - official hardest-day AP (`2022-09-09`): `0.479466`
- X1 leader `core_no_cold_start`
  - pair-active AP: `0.114392`
  - cold-start AP: `0.612724`
  - official hardest-day AP (`2022-09-09`): `0.500909`
- `scores_history_set`
  - pair-active AP: `0.048236`
  - cold-start AP: `0.636193`
  - official hardest-day AP (`2022-09-09`): `0.500008`
- `core_history_attention`
  - pair-active AP: `0.048821`
  - cold-start AP: `0.633801`
  - official hardest-day AP (`2022-09-09`): `0.494608`
- `core_history_set`
  - pair-active AP: `0.031889`
  - cold-start AP: `0.630206`
  - official hardest-day AP (`2022-09-09`): `0.484402`

Main first-pass X3 lesson:

- the initial X3 gains are **not** coming from the same slice profile as X1
- X3 is acting first as a cold-start specialist, not as a pair-active
  specialist
- the family can improve overall AP while still collapsing pair-active AP
- this means raw history encoding is adding signal, but not yet in the same
  way that the X1 pair-depth context does

### 15.4. Targeted Repair: Remove Analog History

First repair hypothesis:

- perhaps the pair-active collapse is caused by analog retrieval diluting the
  more precise pair / source history signal

Repair artifacts:

- probe:
  - `data/7_modeling/ratt_gbdt_exp_x3_history_encoder_probe_iter2_core_attention_no_analog/`
- cache:
  - `data/7_modeling/ratt_gbdt_exp_x3_history_cache_ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10_sp6_ss4_an0.pt`

Result:

- `core_history_attention` with `analog_k = 0`
  - test AP: `0.5061022106332419`
  - test top `0.1%` precision: `0.5388180764774044`
  - test `F1@0.5`: `0.5341981132075472`

Slice readout:

- pair-active AP: `0.019118`
- cold-start AP: `0.662379`
- official hardest-day AP (`2022-09-09`): `0.467648`

Interpretation:

- removing analog history does **not** repair the pair-active failure mode
- instead it intensifies the cold-start-heavy behavior even further
- analog retrieval was therefore **not** the root cause of the initial X3
  pair-active collapse

### 15.5. Targeted Isolation: Same-Pair-Only Attention

Second repair hypothesis:

- if the broader retrieval scopes are not the root cause, isolate the X3
  family down to same-pair history only and test whether the encoder can still
  learn a better pair-history signal directly

Isolation artifacts:

- probe:
  - `data/7_modeling/ratt_gbdt_exp_x3_history_encoder_probe_iter3_core_attention_same_pair_only/`
- cache:
  - `data/7_modeling/ratt_gbdt_exp_x3_history_cache_ratt_gbdt_opt_v1_official_full_pair_active_interactions_iter2_n10_sp6_ss0_an0.pt`

Result:

- `core_history_attention` with `same_source_k = 0` and `analog_k = 0`
  - test AP: `0.5297259943062961`
  - test top `0.1%` precision: `0.5561993047508691`
  - test `F1@0.5`: `0.5444964871194379`

Slice readout versus X1:

- X1 leader `core_no_cold_start`
  - pair-active AP: `0.114392`
  - cold-start AP: `0.612724`
  - official hardest-day AP (`2022-09-09`): `0.500909`
- same-pair-only `core_history_attention`
  - pair-active AP: `0.052088`
  - cold-start AP: `0.651618`
  - official hardest-day AP (`2022-09-09`): `0.517318`

Interpretation:

- this is the first X3 branch that clearly beats X1 across the main top-level
  metrics
- the gain is large enough to matter:
  - higher AP
  - higher top `0.1%` precision
  - higher `F1@0.5`
- however, the slice story remains unusual:
  - pair-active AP is still far below X1
  - cold-start AP is much stronger than X1
  - hardest-day AP also improves over X1
- so the same-pair-only X3 leader is **not** simply reproducing the X1 pair
  signal more effectively
- instead, it appears to be extracting a different ranking signal from raw
  pair history that improves overall ordering without preserving the old
  pair-active slice profile

### 15.5B. Narrow Same-Pair-Only Family Screen

After the same-pair-only attention win, one additional narrow X3 pass was run
to separate the history-scope effect from the pooling-form effect.

Focused family-screen artifact:

- `data/7_modeling/ratt_gbdt_exp_x3_history_encoder_probe_iter4_same_pair_only_family_screen/`

Variants exercised on the existing same-pair-only cache:

- same-pair-only `core_history_set`
  - test AP: `0.530120888010661`
  - test top `0.1%` precision: `0.5550405561993047`
  - test `F1@0.5`: `0.5512282804074295`
- same-pair-only `scores_history_set`
  - test AP: `0.5284163926022096`
  - test top `0.1%` precision: `0.5527230590961761`
  - test `F1@0.5`: `0.5340974212034384`

Comparison to the previous same-pair-only attention leader:

- same-pair-only `core_history_attention`
  - test AP: `0.5297259943062961`
  - test top `0.1%` precision: `0.5561993047508691`
  - test `F1@0.5`: `0.5444964871194379`

Interpretation:

- the same-pair-only X3 win is **not** attention-specific
- the same-pair-only history contract itself is the dominant discovery
- within that contract, simple set pooling is now slightly stronger than
  attention on the broader default metric bundle
- attention still keeps a tiny edge on top `0.1%` precision, but the set
  branch wins on AP and `F1@0.5`

Initial lightweight cached slice readout for the same-pair-only family:

- same-pair-only `core_history_attention`
  - pair-active AP: `0.052088`
  - cold-start AP: `0.651618`
  - official hardest-day AP (`2022-09-09`): `0.517318`
- same-pair-only `core_history_set`
  - pair-active AP: `0.05534`
  - cold-start AP: `0.652615`
  - official hardest-day AP (`2022-09-09`): `0.513828`
- same-pair-only `scores_history_set`
  - pair-active AP: `0.060693`
  - cold-start AP: `0.65421`
  - official hardest-day AP (`2022-09-09`): `0.511038`

Main narrow-pass lesson:

- all of the useful same-pair-only X3 branches remain cold-start-heavy rather
  than pair-active-heavy
- but within that slice profile, same-pair-only `core_history_set` is now the
  best current X3 leader
- the same-pair-only attention branch should now be treated as the strongest
  supporting companion inside X3, not the main X3 leader

### 15.5C. Narrow Pair-Active Repair Pass

After the same-pair-only family screen, one more narrow X3 pass was run with a
single question:

- can the current same-pair-only `core_history_set` leader be nudged away from
  its cold-start-heavy bias without opening a broader architectural search?

The first repair idea was **not** architectural:

- keep the same-pair-only `core_history_set` form
- keep the same cached history tensor
- only change the validation-fit row weighting

The validation fit split revealed an important structural fact:

- validation rows: `965,524`
- validation positives: `1,036`
- pair-active rows (`has_prior_pair = 1`): `927,351`
- pair-active positives: `214`
- cold-start rows: `1,737`
- cold-start positives: `32`

That means weighting **all** pair-active rows is not targeted enough, because
that slice covers almost the entire fit split. The real choices are much
smaller:

- aggressively upweight pair-active positives
- or mildly damp the cold-start-positive pull

Focused repair artifacts:

- `data/7_modeling/ratt_gbdt_exp_x3_history_encoder_probe_iter5_pair_active_repair_bonus2/`
- `data/7_modeling/ratt_gbdt_exp_x3_history_encoder_probe_iter5_pair_active_repair_bonus4/`
- `data/7_modeling/ratt_gbdt_exp_x3_history_encoder_probe_iter5_pair_active_repair_cold075/`
- `data/7_modeling/ratt_gbdt_exp_x3_history_encoder_probe_iter5_pair_active_repair_cold050/`

Results:

- pair-active-positive upweight, `pair_active_positive_bonus = 2.0`
  - test AP: `0.45874399146673317`
  - test top `0.1%` precision: `0.5063731170336037`
  - test `F1@0.5`: `0.4769147202607279`
- pair-active-positive upweight, `pair_active_positive_bonus = 4.0`
  - test AP: `0.41364106533312334`
  - test top `0.1%` precision: `0.4947856315179606`
  - test `F1@0.5`: `0.43135391923990496`
- cold-start-positive damping, `cold_start_positive_weight = 0.75`
  - test AP: `0.5268438909123065`
  - test top `0.1%` precision: `0.5550405561993047`
  - test `F1@0.5`: `0.543108504398827`
- cold-start-positive damping, `cold_start_positive_weight = 0.5`
  - test AP: `0.5303396480114628`
  - test top `0.1%` precision: `0.5561993047508691`
  - test `F1@0.5`: `0.5555555555555556`

Comparison to the previous same-pair-only `core_history_set` leader:

- unweighted same-pair-only `core_history_set`
  - test AP: `0.530120888010661`
  - test top `0.1%` precision: `0.5550405561993047`
  - test `F1@0.5`: `0.5512282804074295`

Benchmark-derived slice readout for the repair pass:

- this readout was recomputed from the exported official benchmark context
  rather than only from the cached X1 context table
- the cold-start AP level is therefore the authoritative number for this
  repair pass and should not be compared mechanically to the earlier cached
  quick readout above

- unweighted same-pair-only `core_history_set`
  - pair-active AP: `0.05534`
  - cold-start AP: `0.481001`
  - official hardest-day AP (`2022-09-09`): `0.513828`
- `cold_start_positive_weight = 0.75`
  - pair-active AP: `0.048359`
  - cold-start AP: `0.481533`
  - official hardest-day AP (`2022-09-09`): `0.515467`
- `cold_start_positive_weight = 0.5`
  - pair-active AP: `0.053355`
  - cold-start AP: `0.48175`
  - official hardest-day AP (`2022-09-09`): `0.515495`

Main repair-pass lesson:

- direct pair-active-positive upweighting is sharply harmful in this X3 family
- mild cold-start-positive damping is the only fit-weighting repair that
  helped
- that damping does produce a small new top-level X3 best point
- but it does **not** actually repair the pair-active weakness:
  - pair-active AP is still far below X1
  - pair-active AP is slightly worse than the unweighted X3 leader

So this pass succeeded in only one narrow sense:

- it found a slightly stronger X3 leader

It did **not** solve the original structural problem:

- X3 still needs a different repair form if the goal is to recover pair-active
  behavior rather than just improve the global metric bundle a little more

### 15.5D. First X1-Anchored Residual Repair

The first explicit X1-anchored repair did **not** open the intended path.

Residual-repair script:

- `scripts/35_probe_ratt_gbdt_x3_anchor_residual.py`

Artifacts:

- `data/7_modeling/ratt_gbdt_exp_x3_anchor_residual_probe_iter1_scale1/`
- `data/7_modeling/ratt_gbdt_exp_x3_anchor_residual_probe_iter1_scale2/`
- `data/7_modeling/ratt_gbdt_exp_x3_anchor_residual_probe_iter1_scale1_cold050/`

Idea:

- keep X1 `core_no_cold_start` as the raw anchor score
- keep the same same-pair-only X3 history cache
- ask a new bounded residual head to learn a history-conditioned correction on
  top of the X1 anchor

Results:

- residual scale `1.0`
  - test AP: `0.5073168814279629`
  - test top `0.1%` precision: `0.5388180764774044`
  - test `F1@0.5`: `0.5356500898741761`
- residual scale `2.0`
  - test AP: `0.5073708814618756`
  - test top `0.1%` precision: `0.5388180764774044`
  - test `F1@0.5`: `0.5356500898741761`
- residual scale `1.0` with `cold_start_positive_weight = 0.5`
  - test AP: `0.5071969288238696`
  - test top `0.1%` precision: `0.5388180764774044`
  - test `F1@0.5`: `0.5356500898741761`

Interpretation:

- the anchored residual form did **not** recover the X3 gains
- after calibration, every branch collapsed almost exactly to X1-level
  behavior
- so the free residual head mostly spent its capacity on offset-like shifts,
  not on meaningful row-level selective corrections

Main residual-repair lesson:

- simply anchoring X3 to X1 is **not** enough
- the repair needs an explicit mechanism that says *which existing X3 delta to
  trust*, not just a generic free residual head

### 15.5E. X1-Anchored Gate Over The Current X3 Delta

The next repair form was much more explicit:

- keep X1 `core_no_cold_start` as the raw anchor score
- take the current best ungated X3 score as a fixed candidate
- learn only a small history-conditioned **gate** over the X3 candidate delta

Gate-repair script:

- `scripts/36_probe_ratt_gbdt_x3_anchor_gate.py`

Artifacts:

- `data/7_modeling/ratt_gbdt_exp_x3_anchor_gate_probe_iter1_biasm4/`
- `data/7_modeling/ratt_gbdt_exp_x3_anchor_gate_probe_iter1_biasm2/`

This repair form is deliberately constrained:

- it cannot invent an arbitrary new score
- it can only decide how much of the existing X3 delta to admit on top of the
  X1 anchor

Results:

- gate init bias `-4.0`
  - test AP: `0.5418295114051441`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5615942028985507`
  - mean test gate: `0.7195470028448839`
- gate init bias `-2.0`
  - test AP: `0.5426741497558292`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5641337386018237`
  - mean test gate: `0.7296444859955832`

Comparison references:

- current ungated X3 best (`cold_start_positive_weight = 0.5`)
  - test AP: `0.5303396480114628`
  - test top `0.1%` precision: `0.5561993047508691`
  - test `F1@0.5`: `0.5555555555555556`
- X1 `core_no_cold_start`
  - test AP: `0.5071774563481765`
  - test top `0.1%` precision: `0.5388180764774044`
  - test `F1@0.5`: `0.5356500898741761`

Lightweight slice readout from the cached X1 context table:

- X1 `core_no_cold_start`
  - pair-active AP: `0.114392`
  - cached cold-start AP: `0.457603`
  - official hardest-day AP (`2022-09-09`): `0.500909`
- current ungated X3 best
  - pair-active AP: `0.053355`
  - cached cold-start AP: `0.48175`
  - official hardest-day AP (`2022-09-09`): `0.515495`
- anchor-gate, bias `-4.0`
  - pair-active AP: `0.102859`
  - cached cold-start AP: `0.482573`
  - official hardest-day AP (`2022-09-09`): `0.53281`
- anchor-gate, bias `-2.0`
  - pair-active AP: `0.1157`
  - cached cold-start AP: `0.482573`
  - official hardest-day AP (`2022-09-09`): `0.534305`

Main anchor-gate lesson:

- this is the first X3 repair form that actually works in the intended way
- it keeps most of the X3 top-level gain
- it materially repairs the pair-active weakness
- it also strengthens hardest-day behavior beyond both X1 and the ungated X3
  leader

Most importantly:

- the better bias `-2.0` gate does **not** merely split the difference
- it slightly exceeds X1 on pair-active AP
- and it materially exceeds the ungated X3 branch on AP, top-slice precision,
  and `F1@0.5`

### 15.5F. Focused Diagnosis Of The Gate Leader

After the anchor-gate win, one focused diagnosis pass was run on the winning
`gate_init_bias = -2.0` checkpoint.

Diagnosis script:

- `scripts/37_diagnose_ratt_gbdt_x3_anchor_gate.py`

Diagnosis artifact:

- `data/7_modeling/ratt_gbdt_exp_x3_anchor_gate_probe_iter1_biasm2/core_history_set_gate_x3_current_diagnosis/`

The diagnosis was designed to answer three concrete questions:

- where does the gate open?
- where does it stay near the X1 anchor?
- which slices are actually benefiting?

Core diagnosis summary:

- mean test gate: `0.7296444859955832`
- test gate `q10 / q50 / q90`:
  - `7.2810457822924946e-06`
  - `1.0`
  - `1.0`

So the gate is not behaving like a soft global blend. It is much closer to a
two-regime router:

- many rows stay almost fully at X1
- many rows accept almost the full current X3 delta

The most important slice findings were:

- pair-active AP:
  - X1: `0.11439172889748385`
  - ungated X3: `0.053354872934801394`
  - gate final: `0.11569964823751544`
- hardest-day AP (`2022-09-09`):
  - X1: `0.5009085952719584`
  - ungated X3: `0.5154951312387553`
  - gate final: `0.534304548206463`
- cached cold-start AP:
  - X1: `0.4576032357272613`
  - ungated X3: `0.481750374465675`
  - gate final: `0.4825731618314028`

The pair-active repair mechanism is now much clearer:

- pair-active positives:
  - mean gate: `0.00019660832649226085`
  - median gate: `8.695082215126604e-06`
- pair-active negatives:
  - mean gate: `0.7614737104940823`
  - median gate: `1.0`

Interpretation:

- on pair-active **positives**, the model almost completely stays near X1
- on pair-active **negatives**, the model very often admits the X3 delta

That is the key reason the repair works:

- it preserves the X1 anchor where X1 is already doing the right thing
- and it uses the X3 candidate mostly to push pair-active negatives further
  away from the positives

Cold-start behavior shows the opposite pattern:

- cold-start rows overall:
  - mean gate: `0.0076038523793897075`
  - median gate: `5.27033262187615e-06`
- cold-start negatives:
  - mean gate: `0.001301614621440439`
  - median gate: `5.246301952865906e-06`
- cold-start positives:
  - mean gate: `0.4339639372215234`
  - median gate: `1.3269436749396846e-05`

Interpretation:

- the gate stays almost entirely at X1 for most cold-start rows
- only a minority of cold-start positives receive substantial X3 admission
- so the gate leader is **not** winning by globally leaning harder into the
  old X3 cold-start-heavy behavior

Pair-history depth explains where the gate opens:

- pair-history bucket `0`: mean gate `0.017867223775557883`
- bucket `1`: mean gate `0.10747243003322092`
- bucket `2_5`: mean gate `0.5185798384170073`
- bucket `6_20`: mean gate `0.878406269196916`
- bucket `gt_20`: mean gate `0.9158494565881987`

That means the gate is strongly depth-aware even without being given an
explicit hard rule:

- almost closed for no-history rows
- partly open for shallow same-pair history
- almost fully open for deeper same-pair history

Focused diagnosis lesson:

- the winning gate model is not a generic smoother between X1 and X3
- it is acting much more like a depth-aware admission controller
- it trusts the X3 delta mainly on deeper pair-history regimes
- it preserves X1 on cold-start and on many positive-support rows

### 15.5G. Final Narrow Gate-Regime Sweep

One last narrow pass was run around the gate family itself to see whether the
current `gate_init_bias = -2.0` winner could be displaced by a nearby regime.

Gate-regime sweep artifacts:

- `data/7_modeling/ratt_gbdt_exp_x3_anchor_gate_probe_iter2_biasm3/`
- `data/7_modeling/ratt_gbdt_exp_x3_anchor_gate_probe_iter2_biasm1/`
- `data/7_modeling/ratt_gbdt_exp_x3_anchor_gate_probe_iter2_bias0/`

Test-bundle results:

- current gate leader, `gate_init_bias = -2.0`
  - test AP: `0.5426741497558292`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5641337386018237`
- bias `-3.0`
  - test AP: `0.5414723175500706`
  - test top `0.1%` precision: `0.5724217844727694`
  - test `F1@0.5`: `0.5612552806276403`
- bias `-1.0`
  - test AP: `0.5421462653169488`
  - test top `0.1%` precision: `0.5701042873696408`
  - test `F1@0.5`: `0.5655836341756919`
- bias `0.0`
  - test AP: `0.5413840571888275`
  - test top `0.1%` precision: `0.5701042873696408`
  - test `F1@0.5`: `0.5625374027528426`

Lightweight cached slice readout:

- bias `-3.0`
  - pair-active AP: `0.1028126569539993`
  - cached cold-start AP: `0.4825731618314028`
  - hardest-day AP (`2022-09-09`): `0.5324396797178682`
- bias `-2.0`
  - pair-active AP: `0.11569964823751544`
  - cached cold-start AP: `0.4825731618314028`
  - hardest-day AP (`2022-09-09`): `0.534304548206463`
- bias `-1.0`
  - pair-active AP: `0.09480110982037365`
  - cached cold-start AP: `0.4825999869651658`
  - hardest-day AP (`2022-09-09`): `0.5344809270377573`
- bias `0.0`
  - pair-active AP: `0.10250602806923319`
  - cached cold-start AP: `0.4825731618314028`
  - hardest-day AP (`2022-09-09`): `0.532536363460152`

Main sweep lesson:

- the gate family is stable
- nearby biases remain strong, so the anchor-gate result is not a fragile
  one-off
- but none of the nearby regimes cleanly displace `-2.0`

Tradeoff by neighbor:

- bias `-3.0`
  - slightly better top `0.1%`
  - clearly worse pair-active AP
  - lower AP and lower `F1@0.5`
- bias `-1.0`
  - slightly better `F1@0.5`
  - slightly better hardest-day AP
  - worse AP
  - materially worse pair-active AP
- bias `0.0`
  - no clear advantage over `-2.0`

Final gate-regime conclusion:

- keep `gate_init_bias = -2.0` as the current best all-around gate checkpoint
- treat bias `-1.0` only as a small `F1@0.5`-leaning Pareto neighbor
- stop the local bias sweep here

### 15.6. Current X3 Status

Current branch ranking:

- current X3 leader:
  - X1-anchored gate over the current X3 delta
  - branch:
    - `core_history_set_gate_x3_current`
  - current best fit regime:
    - `gate_init_bias = -2.0`
  - local gate-bias sweep status:
    - still the best all-around checkpoint
- strongest ungated X3 companion:
  - same-pair-only `core_history_set`
  - current best fit regime:
    - `cold_start_positive_weight = 0.5`
- supporting X3 companion inside the raw-history family:
  - same-pair-only `core_history_attention`
- de-prioritized supporting evidence branches:
  - X1-anchored free residual branches
  - unweighted same-pair-only `core_history_set`
  - same-pair-only `scores_history_set`
  - full-scope `core_history_attention`
  - `core_history_set`
  - no-analog `core_history_attention`

Operational interpretation:

- X3 is now a **serious** finalist family
- unlike X2, it is no longer only an interesting side branch
- the current X3 leader beats X1 on the main current metric bundle
- the family now also has its first repair form that genuinely repairs the
  pair-active weakness rather than merely shifting the top-line bundle

Durable X3 lesson so far:

- raw retrieved history carries real signal beyond the current summary-first
  pipeline
- broader retrieval scopes do not automatically help; in this first X3 family
  they often push the model toward a cold-start-heavy regime
- the most promising branch so far is surprisingly the narrowest one:
  same-pair-only history only
- within that narrow contract, simple set pooling is currently the strongest
  raw-history form
- mild cold-start-positive damping can slightly improve the global metric
  bundle
- pair-active repair needs a **bounded anchored mechanism**, not free
  fit-weight shaping and not a free residual head
- the first successful repair is a history-conditioned gate over an existing
  strong X3 candidate delta on top of the X1 anchor
- focused diagnosis shows that this gate behaves like a depth-aware admission
  controller rather than a soft global blend

Practical next-step guidance for X3 if revisited later:

- start from `core_history_set_gate_x3_current`
- use the `gate_init_bias = -2.0` run as the current best X3 checkpoint
- keep the ungated same-pair-only `core_history_set` branch only as the
  strongest raw-history companion
- treat free residual anchoring as closed unless a materially different
  residual mechanism is proposed
- if the gate family is extended later, preserve the current diagnosis-driven
  design principle:
  - keep X1 near cold-start and positive-support rows
  - only admit large X3 deltas when the pair-history regime justifies it
- if X3 is extended later, explicitly monitor pair-active AP from the start,
  but the family now has one demonstrated repair path that can preserve that
  slice instead of sacrificing it

---

## 16. Initial X1+X3 Bridge Iteration Record

Bridge motivation:

- X1 and X3 now look complementary rather than redundant
- X1 is much stronger on pair-active structure
- X3 is much stronger on cold-start / hardest-day behavior and on the current
  top-level metric bundle

First live bridge implementation:

- script:
  - `scripts/34_probe_ratt_gbdt_x1_x3_bridge_v1.py`

The bridge family was deliberately kept narrow:

- logistic combiner only
- validation-fit only
- shared X1 context cache only
- no large new neural layer

### 16.1. First Full Bridge Probe

First bridge artifact:

- `data/7_modeling/ratt_gbdt_exp_x1_x3_bridge_probe_iter1/`

Variants exercised:

- `scores_only`
  - features:
    - `x1_logit`
    - `x3_logit`
  - test AP: `0.5126009028678277`
  - test top `0.1%` precision: `0.541135573580533`
  - test `F1@0.5`: `0.5371498172959805`
- `pair_router`
  - test AP: `0.5102472298950601`
  - test top `0.1%` precision: `0.5376593279258401`
  - test `F1@0.5`: `0.5313782991202346`
- `slice_router`
  - test AP: `0.4852580179922566`
  - test top `0.1%` precision: `0.5318655851680185`
  - test `F1@0.5`: `0.524330900243309`
- `slice_router_with_gap`
  - test AP: `0.4764134579790976`
  - test top `0.1%` precision: `0.5237543453070683`
  - test `F1@0.5`: `0.5030881527231892`

Reference lines at the time of the first bridge probe:

- then-current X3 leader `core_history_attention` same-pair-only
  - test AP: `0.5297259943062961`
  - test top `0.1%` precision: `0.5561993047508691`
  - test `F1@0.5`: `0.5444964871194379`
- X1 leader `core_no_cold_start`
  - test AP: `0.5071774563481765`
  - test top `0.1%` precision: `0.5388180764774044`
  - test `F1@0.5`: `0.5356500898741761`

Interpretation:

- the only useful bridge variant is the simplest one:
  - `scores_only`
- adding explicit context routing inside this first bridge family hurts rather
  than helps
- the context-routed bridge variants appear to overfit the validation-fit
  regime instead of exploiting the X1/X3 complementarity cleanly

### 16.2. Lightweight Slice Readout For The Useful Bridge Variant

Using the cached X1 context table and final prediction CSVs directly, the
simple dual-score bridge produced:

- X3 leader
  - pair-active AP: `0.052088`
  - cold-start AP: `0.651618`
  - official hardest-day AP (`2022-09-09`): `0.517318`
- X1 leader
  - pair-active AP: `0.114392`
  - cold-start AP: `0.612724`
  - official hardest-day AP (`2022-09-09`): `0.500909`
- bridge `scores_only`
  - pair-active AP: `0.111149`
  - cold-start AP: `0.619064`
  - official hardest-day AP (`2022-09-09`): `0.504366`

Main bridge lesson:

- the simple dual-score bridge really does combine the two families in a
  meaningful way
- it recovers pair-active behavior almost back to X1
- it retains some cold-start and hardest-day advantage over X1
- but it does **not** beat the X3 leader on the top-level metric bundle

So the current bridge is best understood as a balanced compromise branch:

- lower AP than the X3 leader
- lower top `0.1%` precision than the X3 leader
- lower `F1@0.5` than the X3 leader
- but much better pair-active behavior than the X3 leader

### 16.3. Cheap Anchor Check: Add Raw Base Scores

One final low-cost bridge check was run:

- artifact:
  - `data/7_modeling/ratt_gbdt_exp_x1_x3_bridge_probe_iter2_scores_with_base/`
- variant:
  - `scores_with_base`
  - features:
    - `x1_logit`
    - `x3_logit`
    - `stacker_logit`
    - `ratt_logit`

Result:

- test AP: `0.50546079690359`
- test top `0.1%` precision: `0.5307068366164542`
- test `F1@0.5`: `0.527876631079478`

Interpretation:

- the raw stacker / direct-RATT logits do **not** improve the bridge once the
  X1 and X3 leader scores are already present
- so the bridge family should stay focused on the cross-track score streams,
  not on reintroducing the older base logits again

### 16.4. Current Bridge Status

Current branch ranking:

- useful bridge leader:
  - `scores_only`
- negative bridge branches:
  - `pair_router`
  - `slice_router`
  - `slice_router_with_gap`
  - `scores_with_base`

Operational interpretation:

- the bridge family is **not** the current overall project leader
- the current X3 anchor-gate branch now holds that role
- however, the simple bridge is a real supporting finalist because it offers
  the cleanest current compromise between:
  - X1-like pair-active behavior
  - some X3-like cold-start / hardest-day behavior

Durable bridge lesson:

- the X1/X3 complementarity is real
- but the first successful way to exploit it is **not** an elaborate
  context-routed logistic bridge
- the complementarity survives much better under an X1-anchored gate over the
  current X3 delta than under a direct linear bridge

Practical next-step guidance for the bridge family if revisited later:

- start from the simple `scores_only` bridge
- do **not** spend more time on the current additive context-router design
- if a stronger bridge is needed later, change the bridge form itself
  rather than adding more linear routing features

---

## 17. Current Exploratory Standings

After the first serious X1 / X2 / X3 / bridge passes and the narrow X3
same-pair-only family screen, the current exploratory shortlist is now clear
enough to state explicitly.

### 17.1. Current Shortlist

Current exploratory leader:

- X3 anchor-gate `core_history_set_gate_x3_current`
  - current best fit regime:
    - `gate_init_bias = -2.0`
  - test AP: `0.5426741497558292`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5641337386018237`

Strong supporting finalists:

- ungated X3 same-pair-only `core_history_set`
  - strongest raw-history companion
- X1 `core_no_cold_start`
  - strongest robust base anchor companion
- X2 `core_no_cold_start__pairwise_hybrid_uniform`
  - supporting finalist family
  - useful because it expresses a different ranking-specialist shape, not
    because it is the current front-runner
- X1+X3 bridge `scores_only`
  - useful historical supporting branch
  - now superseded on the current frontier by the X3 anchor-gate repair

### 17.2. Current Reading Of The Families

X1:

- strongest robust base family so far
- still the anchor that made the current X3 repair possible

X2:

- real and worth preserving
- not the center of gravity anymore
- currently a supporting finalist family rather than a front-runner

X3:

- now the most important exploratory family
- raw retrieved history clearly carries signal beyond the summary-first path
- the strongest raw-history candidate is still the narrow same-pair-only
  set-pooling form
- but the best **current** X3 branch is now the anchored gate over that
  candidate delta on top of the X1 base
- this is the first X3 repair that recovers pair-active behavior while also
  improving the top-line metric bundle

Bridge family:

- complementarity between X1 and X3 is real
- the current useful bridge is still the simplest dual-score blend
- but the bridge family is no longer on the frontier after the X3 anchor-gate
  repair
- the current additive linear routing family is not worth further tuning

### 17.3. Current Decision Boundaries

What remains open:

- X3 as the current frontier family
- X1 as the strongest base anchor
- the possibility of even stronger anchored-X3 gating or successor repair
  forms

What is now closed for this exploratory phase unless a genuinely different
model form is proposed:

- further tuning of the current linear X1+X3 bridge family
- further tuning of the first free X1-anchored residual X3 family
- further tuning of the current X2 same-day / topslice objective branches
- further tuning of the broad-scope X3 history variants that already showed
  the cold-start-heavy collapse pattern

Practical forward-looking interpretation:

- the project no longer needs broad brainstorming about what to try next
- the repo now has a real finalist shortlist
- the next stage can therefore be described much more concretely as:
  - either one last narrow pass around the current X3 anchor-gate leader
  - or finalist consolidation / clean rewrite planning

---

## 18. Exploratory Phase II

This chapter opens a second bounded exploratory phase on top of the first
X1 / X2 / X3 cycle.

Reason:

- the first exploratory phase did not stall out in noise
- it produced another material frontier move, ending at the X3 anchor-gate
  leader
- the diagnosis of that leader now gives a much sharper picture of where the
  remaining upside might still live

This phase is still exploratory, but it is narrower and more hypothesis-driven
than the first one.

### 18.1. Why Open A Second Exploratory Phase

The current state of the project does **not** look exhausted yet.

Current reading:

- the X3 anchor-gate leader is materially stronger than the official canonical
  `w090` line and materially stronger than the early X1 / X2 leaders
- the gate diagnosis suggests that routing and expert selection are now more
  important than reopening broad retrieval-policy churn
- the most promising next ideas are no longer broad family guesses; they are
  concrete follow-on hypotheses around routing, expert combination, encoder
  refinement, and objective choice

So the right next move is not immediate consolidation.

It is one more bounded research phase with explicit candidate tracks and clear
stop rules.

### 18.2. Phase II Core Hypothesis

The main Phase II hypothesis is:

- the strongest remaining upside is likely to come from **better use of the
  existing expert families** rather than from a broad new retrieval scope

More specific sub-hypotheses:

- an explicit structured router may beat or clarify the current generic
  anchor-gate behavior
- X2 may still carry useful complementary signal as a third expert even though
  it is not the current overall leader
- the same-pair-only X3 contract may still improve through better history
  encoding without reopening the broad-scope history variants
- ranking-aware training may improve the current best family more effectively
  than more local score-shaping or fit-weight tinkering

### 18.3. Naming Convention For Phase II

Phase II will continue the existing exploratory numbering and use:

- `X4`
- `X5`
- `X6`
- `X7`

Reason:

- it preserves continuity with `X1` / `X2` / `X3`
- it avoids retroactive relabeling of the earlier tracks
- it keeps script names, artifact names, and later writeups easy to follow

This is the simplest and most professional convention for the current repo
state.

### 18.4. Phase II Candidate Tracks

Priority order for this phase:

1. `X4`: structured router v2
2. `X5`: three-expert combiner
3. `X6`: anchored same-pair encoder follow-up
4. `X7`: ranking-aware best-family training

### 18.5. `X4` Structured Router V2

Working hypothesis:

- the current anchor-gate winner behaves more like a depth-aware router than a
  soft global blend
- a more explicit routing form may outperform the current generic gate or at
  least make the frontier behavior more stable and interpretable

Starting point:

- current X3 anchor-gate leader:
  - `core_history_set_gate_x3_current`
  - best current fit regime:
    - `gate_init_bias = -2.0`

Candidate ideas:

- bucket-aware router over a very small context set:
  - pair-history-depth bucket
  - `has_prior_pair`
  - score disagreement / score gap between anchor and history expert
- sparse score-and-context router with stronger structural bias than the
  current generic MLP gate
- explicit anchored routing that keeps the X1 base fixed and only decides
  whether to admit the X3 delta in a more structured way

Success criteria:

- beat or match the current gate leader on the main metric bundle
- preserve the pair-active repair
- remain at least as interpretable as the current gate diagnosis

Stop rule:

- if two to three disciplined router variants fail to improve the current gate
  meaningfully, close `X4`

### 18.6. `X5` Three-Expert Combiner

Working hypothesis:

- the project may now have three useful experts with different strengths:
  - X1 as robust base anchor
  - X2 as ranking / pair-active specialist
  - X3 as strongest same-pair-history specialist
- a tiny three-expert combiner may exploit complementarity that a two-expert
  structure leaves unused

Starting point:

- keep the current winners from each family fixed as the candidate experts
- do **not** reopen broad internal tuning of those source families just to make
  `X5` work

Candidate ideas:

- score-only three-expert combiner
- lightly context-routed three-expert combiner
- anchored form where X1 stays the base and X2 / X3 are admitted as selective
  deltas

Success criteria:

- show clear complementarity beyond the current X3 anchor-gate leader
- avoid collapsing into a more complicated version of the already-closed linear
  bridge family

Stop rule:

- if the three-expert family cannot show a meaningful advantage after a small
  bounded screen, close `X5`

### 18.7. `X6` Anchored Same-Pair Encoder Follow-Up

Working hypothesis:

- the durable X3 discovery was the **same-pair-only** contract, not any single
  encoder choice
- there may still be upside in a slightly better same-pair encoder inside the
  anchored-X3 setup

Starting point:

- keep the same-pair-only retrieval contract fixed
- use the current anchored-X3 family as the evaluation shell

Candidate ideas:

- recency-weighted set pooling
- tiny temporal-convolution or recency-summary variant
- another small same-pair sequence/set summary that stays strictly narrower
  than the earlier broad-scope history variants

Success criteria:

- improve the raw X3 history expert or the anchored-X3 final result without
  reintroducing the broad-scope collapse pattern

Stop rule:

- if the same-pair-only family does not improve after one narrow encoder pass,
  close `X6`

### 18.8. `X7` Ranking-Aware Best-Family Training

Working hypothesis:

- the recent improvements still look strongly ranking-shaped
- the best current family may benefit from a ranking-aware objective more than
  from more threshold or calibration shaping

Starting point:

- begin from the best family available when `X7` starts
- prefer applying ranking-aware training to the current frontier family rather
  than reviving X2 as a standalone frontier attempt

Candidate ideas:

- pairwise ranking fine-tune on the best current family
- hybrid pointwise-plus-ranking objective
- bounded top-slice-aware ranking objective if it can be implemented cleanly

Success criteria:

- improve AP / top-slice behavior without destroying the pair-active repair or
  collapsing threshold behavior

Stop rule:

- if ranking-aware training repeatedly improves one metric only by clearly
  damaging the rest of the bundle, close `X7`

### 18.9. Phase II Evaluation Policy

Phase II keeps the same evaluation posture as the first exploratory phase.

What remains true:

- official canonical reporting remains frozen at `w090`
- the already-seen official-full test window is still allowed for exploratory
  directional learning
- same-window wins still do **not** count as clean promotion

Phase II comparison references should default to:

- current exploratory leader:
  - X3 anchor-gate `core_history_set_gate_x3_current`
- strongest base reference:
  - X1 `core_no_cold_start`
- official canonical line:
  - `w090`

Minimum artifact bundle for each serious Phase II branch:

- aggregate metrics summary
- saved run summary
- one short interpretation note
- diagnosis artifact when the branch becomes a serious candidate

### 18.10. Phase II Exit Criteria

Phase II should end when one of these conditions becomes true:

- one Phase II branch clearly becomes the new exploratory frontier and the
  remaining candidate list looks exhausted enough to stop
- all four candidate tracks have been explored narrowly and none beats the
  current frontier decisively
- repo complexity starts rising faster than the expected research value, making
  clean finalist consolidation the higher-value move

Expected output of Phase II:

- an updated finalist shortlist
- clearer evidence on whether the remaining upside is mostly:
  - routing
  - expert combination
  - same-pair encoder refinement
  - ranking-aware optimization
- a better basis for the later clean rewrite and confirmation benchmark phase

### 18.11. `X4` First Structured Router Screen

This first `X4` screen tested whether the current anchor-gate frontier depends
on the generic gate MLP itself or whether a smaller explicit router can recover
most of the same behavior.

Probe script:

- `scripts/38_probe_ratt_gbdt_structured_router_x4.py`

Probe artifact:

- `data/7_modeling/ratt_gbdt_exp_x4_structured_router_probe_iter1`

Variants tested:

- `bucket_depth_only`
- `bucket_signed_gap`
- `bucket_piecewise_signed_gap`

Reference comparison rows in the same screen:

- official canonical `w090`
- X1 `core_no_cold_start`
- X2 `core_no_cold_start__pairwise_hybrid_uniform`
- ungated X3 `core_history_set`
- current X3 anchor-gate leader

Headline result:

- the current anchor-gate leader was **not** displaced
- but the best explicit router recovered almost all of the current gate
  strength

Exact test metrics:

- current X3 anchor-gate leader
  - test AP: `0.5426741497558292`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5641337386018237`
- `bucket_signed_gap`
  - test AP: `0.5406320829638718`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5597189695550352`
- `bucket_piecewise_signed_gap`
  - test AP: `0.5406156455404431`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5597189695550352`
- `bucket_depth_only`
  - test AP: `0.506040673791663`
  - test top `0.1%` precision: `0.5365005793742758`
  - test `F1@0.5`: `0.5354141656662665`

Interpretation:

- pair-depth routing **alone** is not enough
- once explicit signed score-disagreement features are added, the structured
  router recovers nearly all of the current gate leader's performance
- adding extra piecewise bucket-specific signed-gap interactions did **not**
  improve the simple signed-gap router in this first pass

Most important learning:

- the current frontier behavior does **not** appear to depend on the opaque MLP
  gate form
- a much smaller explicit router can recover essentially the same top-slice
  behavior and almost the same AP
- this makes the project frontier more defensible and easier to simplify later

Useful weight-pattern readout from `bucket_signed_gap`:

- cold-start weight stays negative
- deeper pair-history support still carries positive routing signal
- signed gap magnitude matters materially

Operational decision after this screen:

- keep `bucket_signed_gap` as the current `X4` leader
- keep the generic X3 anchor-gate leader as the overall project frontier
- treat `bucket_piecewise_signed_gap` as a negative complexity increase
- treat `bucket_depth_only` as evidence that context-only routing is
  insufficient

Recommended next move inside `X4`:

- if `X4` is revisited, do one narrow diagnosis or one narrow refinement around
  `bucket_signed_gap`
- do **not** broaden `X4` into a large router-feature sweep

### 18.12. `X4` Narrow Diagnosis Of `bucket_signed_gap`

The next `X4` step diagnosed whether the explicit signed-gap router is winning
for the same reasons as the current X3 anchor-gate leader or whether it is
expressing a materially different slice profile.

Diagnosis script:

- `scripts/39_diagnose_ratt_gbdt_structured_router_x4.py`

Diagnosis artifact:

- `data/7_modeling/ratt_gbdt_exp_x4_structured_router_probe_iter1/bucket_signed_gap_diagnosis`

Headline diagnosis:

- `bucket_signed_gap` is **meaningfully aligned** with the current gate leader,
  but it is a much smoother router
- that smoother routing is enough to preserve nearly all of the cold-start
  behavior
- but it gives back part of the pair-active and hardest-day repair that makes
  the current X3 anchor-gate leader the overall frontier

Top-line alignment:

- gate correlation on the test split: `0.7338376037507341`
- mean absolute gate difference on the test split: `0.314686908320119`
- mean X3 gate on test: `0.7296444859955832`
- mean X4 gate on test: `0.43069914174816`

So the explicit router is not acting randomly or incoherently.

It is acting like a more conservative, less extreme version of the current gate
leader.

Key slice comparison:

- all-test AP:
  - X3 gate leader: `0.5426741497558292`
  - X4 router: `0.5406320829638718`
- pair-active AP:
  - X1: `0.11439172889748385`
  - ungated X3: `0.053354872934801394`
  - X3 gate leader: `0.11569964823751544`
  - X4 router: `0.10116203887784223`
- cold-start AP:
  - X3 gate leader: `0.4825731618314028`
  - X4 router: `0.4825731618314028`
- hardest-day AP:
  - X3 gate leader: `0.534304548206463`
  - X4 router: `0.5312223805432228`

Main interpretation:

- the remaining gap is **not** coming from cold-start handling
- the remaining gap comes mainly from support-rich regimes where the explicit
  router does not open as aggressively as the learned gate leader

This is clearest in the pair-history bucket alignment:

- bucket `0`
  - X3 gate mean: `0.017867223775557883`
  - X4 gate mean: `0.03306305160845292`
- bucket `1`
  - X3 gate mean: `0.10747243003322092`
  - X4 gate mean: `0.04936922983400043`
- bucket `2_5`
  - X3 gate mean: `0.5185798384170073`
  - X4 gate mean: `0.13603915919897985`
- bucket `6_20`
  - X3 gate mean: `0.878406269196916`
  - X4 gate mean: `0.48634882966817883`
- bucket `gt_20`
  - X3 gate mean: `0.9158494565881987`
  - X4 gate mean: `0.7345667935883271`

The key gap is therefore in the **mid-depth and deep same-pair-support
regimes**, especially `2_5` and `6_20`.

The explicit router eventually opens in very deep support regimes, but it opens
too slowly relative to the current gate leader.

Additional behavioral nuance:

- on pair-active positives, the X3 gate leader is almost fully shut
- X4 also stays fairly conservative there, but not as aggressively
- on pair-active negatives, the X3 gate leader opens much more strongly than
  X4

So the main missing behavior is:

- the current explicit router does not push enough X3 correction into
  support-rich negatives

Operational conclusion for `X4`:

- `X4` has now delivered its main Phase II learning
- the current simple signed-gap router is a real, interpretable near-frontier
  companion
- but it does **not** replace the current X3 anchor-gate leader

If `X4` is revisited later, the next sensible refinement is narrow:

- focus specifically on stronger admission in the `2_5` and `6_20`
  pair-history regimes
- do **not** reopen broad router-feature churn

### 18.13. `X5` First Three-Expert Screen

The first `X5` screen tested whether the fixed winners from X1, X2, and the
current X3 frontier could produce a stronger three-expert combiner than the
current two-stage X3 anchor-gate frontier.

Probe script:

- `scripts/40_probe_ratt_gbdt_three_expert_combiner_x5.py`

First probe artifact:

- `data/7_modeling/ratt_gbdt_exp_x5_three_expert_probe_iter1`

Variants tested:

- `scores_only`
- `scores_with_gaps`
- `anchored_dual_delta_router`

Reference rows in the same screen:

- official canonical `w090`
- X1 `core_no_cold_start`
- X2 `core_no_cold_start__pairwise_hybrid_uniform`
- current X3 anchor-gate leader
- parent stacker-only model

First-pass result:

- `scores_only`
  - test AP: `0.5427036024640823`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.01335547418320134`
- `scores_with_gaps`
  - test AP: `0.5442268327810259`
  - test top `0.1%` precision: `0.5643105446118193`
  - test `F1@0.5`: `0.01075207710580453`
- `anchored_dual_delta_router`
  - test AP: `0.5096715874551495`
  - test top `0.1%` precision: `0.541135573580533`
  - test `F1@0.5`: `0.01795913560619443`

Initial interpretation:

- `anchored_dual_delta_router` is not competitive and can be closed as a weak
  first anchored-X5 form
- `scores_only` is suspiciously close to the current X3 gate leader and needed
  calibration inspection
- `scores_with_gaps` is the only branch that looked like a real new candidate,
  because it was the only one to move AP above the current X3 frontier

Why the thresholded `F1@0.5` values were not yet interpretable:

- both direct three-expert logistic variants learned very large positive
  intercepts
- so the first uncalibrated pass was useful for AP / ranking learning, but not
  for threshold comparison

### 18.14. `X5` Calibrated Follow-Up And Narrow Diagnosis

The correct follow-up for `X5` was to rerun the two promising direct-combiner
branches with the standard validation-threshold refresh and then diagnose the
only real surviving branch.

Calibrated follow-up artifact:

- `data/7_modeling/ratt_gbdt_exp_x5_three_expert_probe_iter2_calibrated`

Calibrated result:

- `scores_only`
  - test AP: `0.5427036024640823`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5641337386018237`
- current X3 anchor-gate leader
  - test AP: `0.5426741497558292`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5641337386018237`
- `scores_with_gaps`
  - test AP: `0.5442268327810259`
  - test top `0.1%` precision: `0.5643105446118193`
  - test `F1@0.5`: `0.5624242424242424`

This resolves the track cleanly:

- `scores_only` is **not** a real new branch
- after calibration it is effectively the current X3 gate leader again
- `scores_with_gaps` is the only real `X5` branch

Useful structural reading:

- the direct three-expert combiner does **not** seem to gain by simply
  averaging strong experts together
- the gain appears to come from score-gap structure between the experts, not
  from raw equal-status expert voting

Leading `X5` diagnosis:

- diagnosis script:
  - `scripts/41_diagnose_ratt_gbdt_three_expert_x5.py`
- diagnosis artifact:
  - `data/7_modeling/ratt_gbdt_exp_x5_three_expert_probe_iter2_calibrated/scores_with_gaps_diagnosis`

Diagnosis summary:

- all-test AP:
  - X3 gate leader: `0.5426741497558292`
  - X5 `scores_with_gaps`: `0.5442268327810259`
- pair-active AP:
  - X3 gate leader: `0.11569964823751544`
  - X5 `scores_with_gaps`: `0.11359409679559433`
- cold-start AP:
  - X3 gate leader: `0.4825731618314028`
  - X5 `scores_with_gaps`: `0.48254301124544624`
- hardest-day AP:
  - X3 gate leader: `0.534304548206463`
  - X5 `scores_with_gaps`: `0.5351141487043253`

Interpretation:

- `X5` gives a **real but narrow** AP gain
- that gain is not coming from cold-start repair
- it gives back a small amount of pair-active strength
- it gives back a small amount of top `0.1%` precision and `F1@0.5`
- it adds a small hardest-day gain on top of the current X3 gate leader

Operational conclusion for `X5`:

- keep `scores_with_gaps` as the `X5` leader
- treat it as an AP-oriented Pareto companion, not as a clean new overall
  project leader
- close `scores_only` as a collapse-to-X3 branch
- close `anchored_dual_delta_router` as a negative first anchored-X5 form

Current reading:

- the three-expert idea is real enough to keep
- but its current useful form is narrower than a full leadership takeover
- the project frontier still remains the current X3 anchor-gate leader when
  judged by the broader metric bundle rather than AP alone

### 18.15. `X6` Same-Pair Encoder Follow-Up

The `X6` pass kept the same-pair-only retrieval contract fixed and changed only
the history pooling form.

Probe script:

- `scripts/42_probe_ratt_gbdt_same_pair_encoder_x6.py`

Probe artifact:

- `data/7_modeling/ratt_gbdt_exp_x6_same_pair_encoder_probe_iter1`

Variants tested:

- `core_history_recency_set`
- `core_history_recency_mix`

Each variant was evaluated in two ways:

- as a raw same-pair history expert
- inside the existing anchored-X3 gate shell

Reference rows in the same screen:

- official canonical `w090`
- X1 `core_no_cold_start`
- current raw same-pair-only `core_history_set`
- current X3 anchor-gate leader
- parent stacker-only model

Result summary:

- current X3 anchor-gate leader
  - test AP: `0.5426741497558292`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5641337386018237`
- `core_history_recency_mix_gate_x3`
  - test AP: `0.5371333644526443`
  - test top `0.1%` precision: `0.5677867902665121`
  - test `F1@0.5`: `0.5544437904649795`
- `core_history_recency_set_gate_x3`
  - test AP: `0.5329493162122325`
  - test top `0.1%` precision: `0.5643105446118193`
  - test `F1@0.5`: `0.5507418397626113`
- `core_history_recency_mix`
  - test AP: `0.5319133776522479`
  - test top `0.1%` precision: `0.5585168018539977`
  - test `F1@0.5`: `0.5422171165996553`
- current raw same-pair-only `core_history_set`
  - test AP: `0.5303396480114628`
  - test top `0.1%` precision: `0.5561993047508691`
  - test `F1@0.5`: `0.5555555555555556`
- `core_history_recency_set`
  - test AP: `0.521182697075739`
  - test top `0.1%` precision: `0.5504055619930475`
  - test `F1@0.5`: `0.5414691943127963`

Interpretation:

- `core_history_recency_mix` is a **real** raw same-pair encoder improvement
  over the current raw `core_history_set` baseline on AP and top `0.1%`
  precision
- `core_history_recency_set` is weaker and can be closed as the worse recency
  form
- once placed inside the anchored-X3 shell, `core_history_recency_mix_gate_x3`
  remains strong but still does **not** beat the current X3 anchor-gate leader

Main learning:

- the same-pair-only contract still matters more than the exact pooling form
- recency-aware pooling is useful inside that contract
- but the best current anchored frontier is still the original
  `core_history_set_gate_x3_current`

Operational conclusion for `X6`:

- keep `core_history_recency_mix` as the `X6` raw-encoder leader
- keep `core_history_recency_mix_gate_x3` as a supporting anchored companion
- close `core_history_recency_set`
- close `X6` after this narrow encoder pass, because the track did not produce
  a clean frontier replacement

Current reading:

- `X6` adds a useful supporting lesson:
  recency-aware pooling can improve the raw same-pair encoder
- but it does **not** overturn the broader X3 conclusion:
  the existing anchored gate over the original same-pair set encoder remains
  the strongest overall branch

### 18.16. `X7` Ranking-Aware Frontier Training

The `X7` pass tested whether ranking-aware residual training could improve the
current best anchored frontier family without reopening the earlier standalone
X2 regime.

Probe script:

- `scripts/43_probe_ratt_gbdt_rank_aware_frontier_x7.py`

Probe artifact:

- `data/7_modeling/ratt_gbdt_exp_x7_rank_aware_frontier_probe_iter1`

What `X7` actually did:

- kept the current X3 anchor-gate score as the base score
- added a bounded linear residual over frontier-family score/context features
- evaluated four ranking-aware objectives:
  - `pairwise_uniform`
  - `pairwise_hardneg`
  - `pairwise_hybrid_uniform`
  - `pairwise_hybrid_hardneg`
- applied the standard validation-threshold refresh so `F1@0.5` remained
  comparable

Reference rows in the same screen:

- current X3 anchor-gate leader
- current raw same-pair-only `core_history_set`
- X1 `core_no_cold_start`
- official canonical `w090`
- parent stacker-only model

Result summary:

- current X3 anchor-gate leader
  - test AP: `0.5426741497558292`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5641337386018237`
- `pairwise_uniform`
  - test AP: `0.5333520450845614`
  - test top `0.1%` precision: `0.5573580533024334`
  - test `F1@0.5`: `0.5453467694131595`
- `pairwise_hardneg`
  - test AP: `0.5317906862893333`
  - test top `0.1%` precision: `0.5561993047508691`
  - test `F1@0.5`: `0.5502392344497606`
- current raw same-pair-only `core_history_set`
  - test AP: `0.5303396480114628`
  - test top `0.1%` precision: `0.5561993047508691`
  - test `F1@0.5`: `0.5555555555555556`
- `pairwise_hybrid_uniform`
  - test AP: `0.5283659793363481`
  - test top `0.1%` precision: `0.5573580533024334`
  - test `F1@0.5`: `0.5358577165806081`
- `pairwise_hybrid_hardneg`
  - test AP: `0.5205583842550302`
  - test top `0.1%` precision: `0.5434530706836617`
  - test `F1@0.5`: `0.5179458862506903`
- X1 `core_no_cold_start`
  - test AP: `0.5071774563481765`
  - test top `0.1%` precision: `0.5388180764774044`
  - test `F1@0.5`: `0.5356500898741761`
- official canonical `w090`
  - test AP: `0.4903481403713612`
  - test top `0.1%` precision: `0.5028968713789108`
  - test `F1@0.5`: `0.5245901639344261`

Interpretation:

- `X7` did **not** improve the current frontier family
- all four ranking-aware residual variants underperformed the current X3
  anchor-gate leader on the top-level metric bundle
- the closest branch was `pairwise_uniform`, but even that gave back AP, top
  `0.1%` precision, and `F1@0.5`
- the hybrid pointwise-plus-ranking variants were worse than the pure pairwise
  variants in this first X7 form
- the hard-negative variants were much more expensive to train and did not
  repay that cost with better test behavior

Main learning:

- the current anchored frontier family already seems to be using the available
  ranking signal effectively enough that this simple residual ranker does not
  add value
- a ranking-aware objective is **not** automatically helpful once the model
  family already contains a strong router/gating layer
- if ranking-aware work is revisited later, it should probably use a different
  form than this linear residual head over the existing frontier scores

Operational conclusion for `X7`:

- close `X7` in its current bounded forms
- keep the current X3 anchor-gate leader unchanged as the overall exploratory
  frontier
- do not spend more time on this exact residual-ranking formulation

Current reading after `X7`:

- `X4`, `X5`, `X6`, and `X7` have now all been explored narrowly
- `X4` produced a simpler near-frontier router
- `X5` produced a narrow AP-oriented Pareto companion
- `X6` produced a useful recency-aware raw same-pair encoder variant
- `X7` closed as a clean negative result
- the overall project frontier still remains the current X3 anchor-gate leader

## 19. Exploratory Phase III

Phase II did not exhaust the family.

It narrowed the remaining search space.

The frontier is no longer pointing toward broader retrieval, generic ranking
layers, or larger free-form model capacity. It is pointing toward more precise
admission logic around the already-successful X1-anchor / X3-history
interaction.

### 19.1. Why Open A Third Exploratory Phase

The reason to open Phase III is not that Phase II was inconclusive.

The opposite is true:

- Phase II produced a cleaner map of where the remaining upside is likely to
  live
- the project now has one stable frontier family and several supporting
  companions
- that makes it possible to launch another exploratory phase with much tighter
  hypotheses than before

Phase III is therefore intended as one more hypothesis-driven exploratory
phase before the eventual cleanup / finalist-consolidation rewrite.

### 19.2. Aggregate Learnings From `X1` Through `X7`

The useful aggregate lessons now look coherent enough to state directly.

What the project has learned so far:

- global context-aware combination is real
  - `X1` established that pair-depth / pair-activity context materially helps
  - explicit cold-start interaction blocks were optional in the first useful
    form
- broad ranking pressure is real in principle, but not sufficient by itself
  - `X2` showed ranking-specialist behavior, especially on pair-active slices
  - but it did not become the best overall family on its own
- the strongest raw retrieval signal is narrow same-pair history
  - `X3` showed that broader retrieval scopes do not automatically help
  - same-pair-only history was the key discovery
- raw same-pair history by itself is not enough
  - ungated X3 repeatedly improved the top-line bundle while collapsing
    pair-active AP
  - free fit-shaping and free residual corrections did not repair that failure
- the first successful repair was a bounded anchored mechanism
  - the X3 anchor-gate repaired pair-active behavior while keeping the X3
    upside
  - diagnosis showed that the gate behaves like a depth-aware admission
    controller, not a soft global blend
- the current frontier does not depend on a large opaque gate
  - `X4` showed that a much smaller signed-gap router can recover most of the
    frontier behavior
  - the remaining gap is concentrated in mid-depth and deep support regimes
- expert disagreement is more useful than naive expert averaging
  - `X5` showed that score-gap structure can produce a real AP-oriented Pareto
    branch
  - raw three-expert averaging / direct voting was not the useful mechanism
- recency helps, but not yet in the strongest place
  - `X6` showed that recency-aware pooling helps the raw same-pair encoder
  - but replacing the current anchored frontier with that encoder was not
    enough
- simple ranking-aware residual heads on top of the frontier are negative
  - `X7` showed that the current anchored family is already exploiting the
    accessible ranking signal better than a linear residual ranker can

Condensed interpretation:

- the remaining upside is probably not in broader scope
- it is probably not in generic loss engineering
- it is probably not in adding more free global combination layers
- it is most likely in:
  - better admission asymmetry
  - better temporally-aware gate context
  - more conditional use of supporting experts
  - richer same-pair history structure without breaking the narrow contract

### 19.3. Phase III Core Hypothesis

The main Phase III hypothesis is:

- the current frontier can still improve if the anchored X1-to-X3 admission
  logic becomes more selective along three axes:
  - sign of the candidate correction
  - recency structure of same-pair support
  - regime-specific use of supporting expert disagreement

In simpler terms:

- Phase II discovered that the project mostly wins by deciding **when** to
  admit the X3 correction
- Phase III will test whether the next gains come from making that admission
  rule more asymmetric, more temporally aware, and more conditional

### 19.4. Naming Convention For Phase III

Phase III continues the existing exploratory numbering and uses:

- `X8`
- `X9`
- `X10`
- `X11`

This keeps the document consistent with the earlier exploratory phases and
makes it easy to reference the tracks later during cleanup and consolidation.

### 19.5. Phase III Candidate Tracks

The ordered Phase III tracks are:

1. `X8` Asymmetric Gate / Admission Router
2. `X9` Recency-Aware Gate Features
3. `X10` Conditional Third-Expert Admission
4. `X11` Dual-Timescale Same-Pair History

The ordering is intentional:

- `X8` is the most direct continuation of the current winning mechanism
- `X9` builds on the strongest supporting lesson from `X6`
- `X10` reuses the useful part of `X5` without reopening global three-expert
  churn
- `X11` is the broadest same-pair-history extension and is therefore placed
  last

### 19.6. `X8` Asymmetric Gate / Admission Router

Working hypothesis:

- the current gate is already behaving asymmetrically in practice, even though
  its parameterization is still fairly generic
- making that asymmetry explicit may improve the frontier by preserving the
  successful repair pattern more cleanly

Why this track exists:

- the current diagnosis suggests the gate should stay close to X1 on
  pair-active positives and many cold-start rows
- the same diagnosis suggests the gate should open much more aggressively for
  support-rich negatives or for specific classes of X3 deltas
- the current generic gate learned that pattern implicitly
- `X8` tests whether a more explicit admission design can do it better

Candidate ideas:

- sign-aware gating
  - separate admission behavior for positive vs negative X3 deltas
- label-agnostic regime splitting proxies
  - separate gate branches for support-rich vs support-poor contexts
- asymmetric delta admission
  - stronger admission only when X3 is trying to push a score downward in the
    regimes where the current diagnosis suggests that behavior is useful
- explicit pair-active regime routing
  - allow different gate parameters for pair-active positives vs pair-active
    negatives using train-time labels only in diagnosis, but feature-time
    proxies in the actual model

Success criteria:

- improve the current frontier without giving back the pair-active repair
- or preserve the current frontier while making the mechanism more explicit and
  simpler

Stop rule:

- if asymmetric admission forms collapse back to the current gate behavior or
  degrade the broader metric bundle after a narrow screen, close `X8`

### 19.7. `X9` Recency-Aware Gate Features

Working hypothesis:

- recency is a real same-pair signal, but it may matter more as gate context
  than as a full encoder replacement

Why this track exists:

- `X6` showed that recency-aware pooling improves the raw same-pair encoder
- but simply swapping the current frontier over to the recency-aware encoder
  did not beat the anchored leader
- that suggests the best use of recency may be to help the gate decide when
  the existing X3 correction should be admitted

Candidate ideas:

- keep the current `core_history_set` X3 expert fixed and augment the gate with
  recency summaries derived from the `recency_mix` family
- add short-vs-long recency imbalance features to the gate only
- add simple recency concentration features:
  - recent-count share
  - recent-amount share
  - last-k same-pair intensity summaries
- test whether recency helps especially in the `2_5` and `6_20` support
  buckets where `X4` under-opened relative to the current frontier

Success criteria:

- improve the current frontier or produce a cleaner gate/readout that retains
  the current top-line bundle

Stop rule:

- if recency-aware gate context does not outperform the current gate after one
  focused screen, close `X9`

### 19.8. `X10` Conditional Third-Expert Admission

Working hypothesis:

- the useful part of `X5` was not full three-expert fusion
- it was conditional information carried by expert score gaps

Why this track exists:

- `X5` produced a real AP-oriented Pareto branch from score-gap structure
- the current frontier still appears to be fundamentally X1-plus-X3
- so the most plausible way to use the third expert is not global averaging,
  but narrow conditional admission in regimes where disagreement is informative

Candidate ideas:

- allow X2- or X5-style score-gap features to influence the gate only in
  support-rich buckets
- build a narrow companion path that activates only when X1 and X3 disagree
  strongly
- add third-expert features only as auxiliary gate context, not as a full new
  equal-status expert
- test whether the AP benefit seen in `X5` can be kept while avoiding the
  top-slice and pair-active giveback

Success criteria:

- produce a branch that preserves the broader frontier bundle while keeping at
  least part of the narrow AP improvement seen in `X5`

Stop rule:

- if conditional third-expert use again collapses to the current frontier or
  only produces narrow AP gains with broader regressions, close `X10`

### 19.9. `X11` Dual-Timescale Same-Pair History

Working hypothesis:

- the same-pair-only contract is still correct
- but a single pooled history summary may be compressing together useful
  short-horizon and long-horizon behavior

Why this track exists:

- `X3` and `X6` suggest that narrow same-pair history is the right raw signal
- `X6` also suggests that temporal weighting matters, but not enough by itself
- this points toward a more structured same-pair summary rather than a broader
  retrieval scope

Candidate ideas:

- split same-pair history into recent vs older windows
- split into last-k vs long-tail summaries
- derive separate recency buckets and let the anchored gate decide when each
  matters
- test a compact dual-timescale history expert before considering any more
  complex temporal sequence form

Success criteria:

- improve either the raw same-pair expert or the anchored frontier family
  without reopening the old broad-scope failure modes

Stop rule:

- if a dual-timescale same-pair summary does not beat the existing anchored
  frontier after one narrow screen, close `X11`

### 19.10. Phase III Evaluation And Execution Policy

Phase III keeps the same evaluation posture as the earlier exploratory phases.

What remains true:

- official canonical reporting remains frozen at `w090`
- same-window wins remain exploratory only
- the current X3 anchor-gate stays the main frontier reference until displaced

Default comparison references for Phase III:

- current exploratory leader:
  - X3 anchor-gate `core_history_set_gate_x3_current`
- strongest robust anchor reference:
  - X1 `core_no_cold_start`
- interpretable near-frontier router:
  - X4 `bucket_signed_gap`
- AP-oriented Pareto companion:
  - X5 `scores_with_gaps`
- useful recency-aware raw encoder companion:
  - X6 `core_history_recency_mix`

Execution policy for this phase:

- longer bounded runs are acceptable when the hypothesis justifies them
- multi-hour probes are fine if they are still narrow, interpretable, and do
  not reopen already-closed directions
- the project should prefer fully exhausting each Phase III hypothesis over
  running many shallow partial screens

Minimum artifact bundle for each serious Phase III branch:

- aggregate metrics summary
- saved run summary
- one short interpretation note
- diagnosis artifact whenever the branch becomes a serious candidate

### 19.11. Phase III Exit Criteria

Phase III should end when one of these conditions becomes true:

- one of `X8` through `X11` clearly becomes the new exploratory frontier
- the four Phase III tracks are all explored narrowly and none displaces the
  current frontier
- the remaining ideas become obviously more cleanup-oriented than
  discovery-oriented

Expected output of Phase III:

- a final exploratory map of the remaining admission / history directions
- one updated shortlist of the 3-4 most defensible finalist families
- a much cleaner basis for the later rewrite, confirmation-benchmark work, and
  publishable consolidation phase

### 19.12. `X8` First Asymmetric Admission Screen

The first `X8` pass tested whether the current frontier could improve if the
single admission gate were replaced with explicit asymmetric treatment for
positive and negative X3 deltas.

Probe script:

- `scripts/44_probe_ratt_gbdt_asymmetric_gate_x8.py`

Probe artifact:

- `data/7_modeling/ratt_gbdt_exp_x8_asymmetric_gate_probe_iter1`

Variants tested:

- `dual_depth_only`
- `dual_signed_gap`
- `dual_signed_gap_piecewise`

Reference rows in the same screen:

- official canonical `w090`
- X1 `core_no_cold_start`
- current raw same-pair-only `core_history_set`
- current X3 anchor-gate leader
- X4 `bucket_signed_gap`
- X5 `scores_with_gaps`
- X6 `core_history_recency_mix`
- parent stacker-only model

Headline result:

- `X8` is real, but it did **not** displace the current frontier
- `dual_signed_gap` is the strongest AP / top-slice variant inside `X8`
- `dual_depth_only` is the strongest `F1@0.5` variant inside `X8`
- the piecewise variant did not meaningfully improve the simpler signed-gap
  form

Exact test metrics:

- X5 `scores_with_gaps`
  - test AP: `0.5442268327810259`
  - test top `0.1%` precision: `0.5643105446118193`
  - test `F1@0.5`: `0.5624242424242424`
- current X3 anchor-gate leader
  - test AP: `0.5426741497558292`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5641337386018237`
- `dual_signed_gap`
  - test AP: `0.5407016354897158`
  - test top `0.1%` precision: `0.5701042873696408`
  - test `F1@0.5`: `0.5618649133293485`
- `dual_signed_gap_piecewise`
  - test AP: `0.5406729712000894`
  - test top `0.1%` precision: `0.5701042873696408`
  - test `F1@0.5`: `0.5615292712066906`
- X4 `bucket_signed_gap`
  - test AP: `0.5406320829638718`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5597189695550352`
- `dual_depth_only`
  - test AP: `0.5386496638334498`
  - test top `0.1%` precision: `0.5689455388180765`
  - test `F1@0.5`: `0.5679012345679012`

Interpretation:

- explicit admission asymmetry is useful enough to keep
- but the first X8 family still behaves more like a smoother explicit router
  than like a true frontier replacement
- `dual_signed_gap` slightly exceeds X4 on AP while giving back a small amount
  of top-slice precision
- `dual_depth_only` is surprisingly strong on threshold behavior, but it is too
  weak on AP to become the main X8 candidate
- the piecewise signed-gap extension is a negative complexity increase in this
  first pass

Operational conclusion after the first screen:

- keep `dual_signed_gap` as the `X8` leader
- keep `dual_depth_only` as the threshold-oriented companion inside the track
- close `dual_signed_gap_piecewise` as unnecessary extra complexity
- run one narrow diagnosis of `dual_signed_gap` before deciding whether `X8`
  is exhausted

### 19.13. `X8` Narrow Diagnosis Of `dual_signed_gap`

The `X8` diagnosis asked whether the asymmetric admission family failed for the
same reason as the earlier structured routers or whether it exposed a new
mechanism.

Diagnosis script:

- `scripts/45_diagnose_ratt_gbdt_asymmetric_gate_x8.py`

Diagnosis artifact:

- `data/7_modeling/ratt_gbdt_exp_x8_asymmetric_gate_probe_iter1/dual_signed_gap_diagnosis`

Diagnosis summary:

- all-test AP:
  - current X3 anchor-gate leader: `0.5426741497558292`
  - X8 `dual_signed_gap`: `0.5407016354897158`
- pair-active AP:
  - X1 anchor: `0.11439172889748385`
  - raw X3: `0.053354872934801394`
  - current X3 anchor-gate leader: `0.11569964823751544`
  - X8 `dual_signed_gap`: `0.10030647388481144`
- cold-start AP:
  - current X3 anchor-gate leader: `0.4825731618314028`
  - X8 `dual_signed_gap`: `0.4825731618314028`
- hardest-day AP:
  - current X3 anchor-gate leader: `0.534304548206463`
  - X8 `dual_signed_gap`: `0.5312883937271958`

The main diagnosis is clear:

- `X8` is **not** losing on cold-start behavior
- the remaining gap is mostly in pair-active handling, especially on the
  negative side where the current frontier gate is much more aggressive

Useful gate-alignment readout:

- effective X8 gate vs X3 gate correlation: `0.7307810218460656`
- mean X8 effective gate: `0.4469736336338697`
- mean X3 gate: `0.7296444859955832`
- median X8 effective gate: `0.49279114603996277`
- median X3 gate: `1.0`

So the first X8 leader is not incoherent.

It is again a much smoother, lower-admission router than the current frontier.

The special-slice gate means make the failure mode more specific:

- pair-active positives:
  - X8 effective gate mean: `0.05338155373838028`
  - X3 gate mean: `0.00019660832649226085`
- pair-active negatives:
  - X8 effective gate mean: `0.4661252788915252`
  - X3 gate mean: `0.7614737104940823`
- cold-start positives:
  - X8 effective gate mean: `0.43501860272574605`
  - X3 gate mean: `0.4339639372215234`
- cold-start negatives:
  - X8 effective gate mean: `0.0019796460791531223`
  - X3 gate mean: `0.001301614621440439`

Interpretation:

- the asymmetric design is already matching the current frontier well on
  cold-start behavior
- the real remaining gap is that it still under-admits the X3 correction on
  pair-active negatives
- that means the next useful asymmetric extension, if `X8` is revisited later,
  should target stronger negative-delta admission in support-rich pair-active
  regimes rather than more general asymmetry

Operational conclusion for `X8`:

- `X8` delivered a useful learning signal
- but it did **not** produce a new frontier branch in this first bounded pass
- the track is close enough to the frontier to keep its ideas for later, but
  not strong enough to displace the current X3 anchor-gate leader now

### 19.14. `X9` First Recency-Aware Gate Screen

The first `X9` pass kept the current raw same-pair X3 expert fixed and tested
whether the current anchor-gate could improve if it were given stronger
recency-aware context.

Probe script:

- `scripts/46_probe_ratt_gbdt_recency_gate_x9.py`

Probe artifact:

- `data/7_modeling/ratt_gbdt_exp_x9_recency_gate_probe_iter1`

Variants tested:

- `recency_pool`
- `recency_stats`
- `recency_pool_stats`

Reference rows in the same screen:

- official canonical `w090`
- X1 `core_no_cold_start`
- current raw same-pair-only `core_history_set`
- current X3 anchor-gate leader
- X4 `bucket_signed_gap`
- X5 `scores_with_gaps`
- X6 `core_history_recency_mix`
- X8 `dual_signed_gap`
- parent stacker-only model

Headline result:

- `X9` is a **real near-frontier** track
- it did not displace the current X3 anchor-gate leader on AP
- but two of the three variants came extremely close while matching the current
  top `0.1%` precision and slightly improving `F1@0.5`

Exact test metrics:

- X5 `scores_with_gaps`
  - test AP: `0.5442268327810259`
  - test top `0.1%` precision: `0.5643105446118193`
  - test `F1@0.5`: `0.5624242424242424`
- current X3 anchor-gate leader
  - test AP: `0.5426741497558292`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5641337386018237`
- `core_history_set_gate_x9_recency_stats`
  - test AP: `0.5424643584155511`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5650602409638553`
- `core_history_set_gate_x9_recency_pool`
  - test AP: `0.5421658845046363`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5659241420830825`
- `core_history_set_gate_x9_recency_pool_stats`
  - test AP: `0.5421312587711382`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5631067961165048`

Interpretation:

- recency-aware gate context is clearly useful enough to stay in the research
  picture
- explicit recency summary scalars are slightly stronger than recency-weighted
  pooling on AP
- recency-weighted pooling is slightly stronger on `F1@0.5`
- combining both did **not** improve on the simpler single-mechanism variants

Operational conclusion after the first screen:

- keep `core_history_set_gate_x9_recency_stats` as the leading X9 branch
- keep `core_history_set_gate_x9_recency_pool` as the threshold-oriented X9
  companion
- treat `core_history_set_gate_x9_recency_pool_stats` as a negative complexity
  increase
- run one narrow diagnosis of `core_history_set_gate_x9_recency_stats` before
  deciding whether `X9` is exhausted

### 19.15. `X9` Narrow Diagnosis Of `core_history_set_gate_x9_recency_stats`

The `X9` diagnosis asked whether the recency-aware gate was helping for the
same reasons as the current frontier or whether it was moving the gate in a
different way.

Diagnosis script:

- `scripts/47_diagnose_ratt_gbdt_recency_gate_x9.py`

Diagnosis artifact:

- `data/7_modeling/ratt_gbdt_exp_x9_recency_gate_probe_iter1/core_history_set_gate_x9_recency_stats_diagnosis`

Diagnosis summary:

- all-test AP:
  - current X3 anchor-gate leader: `0.5426741497558292`
  - X9 `recency_stats`: `0.5424643584155511`
- pair-active AP:
  - X1 anchor: `0.11439172889748385`
  - raw X3: `0.053354872934801394`
  - current X3 anchor-gate leader: `0.11569964823751544`
  - X9 `recency_stats`: `0.09327786685964601`
- cold-start AP:
  - current X3 anchor-gate leader: `0.4825731618314028`
  - X9 `recency_stats`: `0.4825999869651658`
- hardest-day AP:
  - current X3 anchor-gate leader: `0.534304548206463`
  - X9 `recency_stats`: `0.5356951115187126`

The main diagnosis is now clear:

- `X9` is **not** a broad behavioral departure from the current frontier
- the recency-aware gate is extremely close to the current leader overall
- but it opens too much on pair-active positives while also opening somewhat
  more on pair-active negatives

Useful gate-alignment readout:

- X9 gate vs X3 gate correlation: `0.9572713584819504`
- mean X9 gate: `0.7598739805563007`
- mean X3 gate: `0.7296444859955832`
- mean absolute gate difference: `0.03023079847728978`

So the first X9 leader is almost a **small perturbation** of the current gate,
not a different gate family.

The special-slice gate means explain the tradeoff:

- pair-active positives:
  - X9 gate mean: `0.12897962386268785`
  - X3 gate mean: `0.00019660832649226085`
- pair-active negatives:
  - X9 gate mean: `0.7928472017048293`
  - X3 gate mean: `0.7614737104940823`
- cold-start positives:
  - X9 gate mean: `0.43453418330274785`
  - X3 gate mean: `0.4339639372215234`
- cold-start negatives:
  - X9 gate mean: `0.0015664811861456753`
  - X3 gate mean: `0.001301614621440439`

Interpretation:

- recency-aware gate features are not mainly changing cold-start behavior
- they are nudging the current gate upward in support-rich regimes
- that helps hardest-day ordering a little
- but the extra admission on pair-active positives is enough to damage the
  pair-active slice and keep AP just below the current frontier

Operational conclusion for `X9`:

- `X9` delivered a meaningful new learning:
  recency is useful **inside the gate**, not just inside the raw history
  encoder
- but the first recency-aware gate form is still too permissive on pair-active
  positives
- if `X9` is revisited later, the next sensible direction is not “more
  recency features in general”
- the right next repair would be to combine recency-aware context with a
  stronger positive-side admission constraint

### 19.16. `X10` First Conditional Third-Expert Screen

`X10` asked a narrower question than the original `X5` three-expert combiner:
instead of doing global three-way score fusion, can X2-like score-gap signal
help **inside the current X3 anchor-gate shell** if it is only admitted through
support-rich / disagreement-aware gate features?

Probe script:

- `scripts/48_probe_ratt_gbdt_conditional_third_expert_x10.py`

Probe artifact:

- `data/7_modeling/ratt_gbdt_exp_x10_conditional_third_expert_probe_iter1`

Variants tested:

- `x2_support_flags`
- `x2_support_gap_router`
- `x2_support_gap_disagreement`

Reference rows in the same screen:

- official canonical `w090`
- X1 `core_no_cold_start`
- X2 `core_no_cold_start__pairwise_hybrid_uniform`
- current raw same-pair-only `core_history_set`
- current X3 anchor-gate leader
- X5 `scores_with_gaps`
- X8 `dual_signed_gap`
- X9 `core_history_set_gate_x9_recency_stats`
- parent stacker-only model

Headline result:

- `X10` is a **real but very narrow near-frontier** track
- `x2_support_flags` alone is not enough to matter
- the only real X10 branches are the two gap-aware variants:
  `x2_support_gap_router` and `x2_support_gap_disagreement`
- those variants edge the current X3 anchor-gate leader on AP and
  `F1@0.5`, but they give back a little top `0.1%` precision
- neither branch displaces the broader project frontier

Exact test metrics:

- current X3 anchor-gate leader
  - test AP: `0.5426741497558292`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5641337386018237`
- `x2_support_flags`
  - test AP: `0.5427976694283376`
  - test top `0.1%` precision: `0.5701042873696408`
  - test `F1@0.5`: `0.5608591885441527`
- `x2_support_gap_router`
  - test AP: `0.542850580630359`
  - test top `0.1%` precision: `0.5701042873696408`
  - test `F1@0.5`: `0.5654008438818565`
- `x2_support_gap_disagreement`
  - test AP: `0.542800835767577`
  - test top `0.1%` precision: `0.5701042873696408`
  - test `F1@0.5`: `0.5660832830416415`
- X5 `scores_with_gaps`
  - test AP: `0.5442268327810259`
  - test top `0.1%` precision: `0.5643105446118193`
  - test `F1@0.5`: `0.5624242424242424`

Interpretation after the screen:

- global X2 support flags do not create a useful new routing mode
- explicit X2/X1 and X2/X3 gap features do contain signal
- but the effect is small enough that the first X10 pass looked more like a
  **micro-adjustment of the current gate** than a genuinely new family
- run one narrow diagnosis of the AP-leading branch and one of the
  `F1@0.5`-leaning branch before deciding whether X10 is exhausted

### 19.17. `X10` Narrow Diagnosis Of The Two Real Gap-Aware Branches

The X10 diagnosis focused on the two only real branches from the first screen:

- AP-oriented: `x2_support_gap_router`
- threshold-oriented: `x2_support_gap_disagreement`

Diagnosis script:

- `scripts/49_diagnose_ratt_gbdt_conditional_third_expert_x10.py`

Diagnosis artifacts:

- `data/7_modeling/ratt_gbdt_exp_x10_conditional_third_expert_probe_iter1/core_history_set_gate_x10_x2_support_gap_router_diagnosis`
- `data/7_modeling/ratt_gbdt_exp_x10_conditional_third_expert_probe_iter1/core_history_set_gate_x10_x2_support_gap_disagreement_diagnosis`

The main conclusion is now clear:

- `X10` is **not** a distinct new routing regime
- it is a very small perturbation of the current X3 anchor-gate leader
- the extra X2-derived features change the gate only slightly
- those small changes can move AP or `F1@0.5` a little, but not enough to
  create a clean new frontier branch

AP-oriented branch diagnosis (`x2_support_gap_router`):

- all-test AP:
  - current X3 anchor-gate leader: `0.5426741497558292`
  - X10 router: `0.542850580630359`
- pair-active AP:
  - X1 anchor: `0.11439172889748385`
  - X2 specialist: `0.12302630250193626`
  - raw X3: `0.053354872934801394`
  - current X3 anchor-gate leader: `0.11569964823751544`
  - X10 router: `0.11349506702610633`
- cold-start AP:
  - current X3 anchor-gate leader: `0.4825731618314028`
  - X10 router: `0.4825731618314028`
- hardest-day AP:
  - current X3 anchor-gate leader: `0.534304548206463`
  - X10 router: `0.5341062839370025`

Threshold-oriented branch diagnosis (`x2_support_gap_disagreement`):

- all-test AP:
  - current X3 anchor-gate leader: `0.5426741497558292`
  - X10 disagreement: `0.542800835767577`
- pair-active AP:
  - current X3 anchor-gate leader: `0.11569964823751544`
  - X10 disagreement: `0.11449584565981565`
- cold-start AP:
  - current X3 anchor-gate leader: `0.4825731618314028`
  - X10 disagreement: `0.4825731618314028`
- hardest-day AP:
  - current X3 anchor-gate leader: `0.534304548206463`
  - X10 disagreement: `0.5340851419386917`

The gate-alignment readout explains why the track stayed so close to the
frontier:

- router branch
  - gate correlation vs current leader: `0.9877555646398442`
  - mean X10 gate: `0.7293534765202884`
  - mean current-leader gate: `0.7296444859955832`
  - mean absolute gate difference: `0.012259424311425307`
- disagreement branch
  - gate correlation vs current leader: `0.9873430658528125`
  - mean X10 gate: `0.7361666561087724`
  - mean current-leader gate: `0.7296444859955832`
  - mean absolute gate difference: `0.013414327345400122`

So the X10 branches are **almost the same gate** as the current leader.
The extra X2-derived inputs only nudge the router in a few regimes.

The special-slice gate means show the concrete tradeoff:

- pair-active positives
  - current X3 anchor-gate leader: `0.00019660832649226085`
  - X10 router: `0.007650583888914707`
  - X10 disagreement: `0.005377262582185704`
- pair-active negatives
  - current X3 anchor-gate leader: `0.7614737104940823`
  - X10 router: `0.7612826579229042`
  - X10 disagreement: `0.7684314090051149`
- cold-start positives
  - current X3 anchor-gate leader: `0.4339639372215234`
  - X10 router: `0.4335974354571267`
  - X10 disagreement: `0.43365351320341006`
- cold-start negatives
  - current X3 anchor-gate leader: `0.001301614621440439`
  - X10 router: `0.0012907672229813913`
  - X10 disagreement: `0.0012891164362842365`

Interpretation:

- `X10` does **not** change cold-start behavior in any meaningful way
- the useful X2-derived signal lives in already-supported regimes, not in
  cold-start recovery
- the AP gain is tiny because the gate barely moves on pair-active negatives
- the price is that even a very small extra opening on pair-active positives is
  enough to give back some pair-active AP

The pair-history bucket readout gives the clearest regime-level explanation:

- router branch
  - bucket `2_5`: X10 gate mean `0.5701225453299058` vs current leader
    `0.5185798384170073`, AP `0.2829258285327759` vs `0.28249531958426755`
  - bucket `1`: X10 AP `0.04832051234316076` vs current leader
    `0.0690326764301152`
  - bucket `6_20`: X10 AP `0.19053004272559323` vs current leader
    `0.1909473842771672`
- disagreement branch
  - bucket `2_5`: X10 gate mean `0.602755892538999` vs current leader
    `0.5185798384170073`, AP `0.28290750646559526` vs `0.28249531958426755`
  - bucket `1`: X10 AP `0.06811683059156114` vs current leader
    `0.0690326764301152`
  - bucket `6_20`: X10 AP `0.18208942153161012` vs current leader
    `0.1909473842771672`

So the extra X2-derived features mostly matter in the shallow-to-mid same-pair
regime (`2_5`). They do not help once the gate is already saturated in the
deeper support buckets.

The disagreement-bucket readout says the same thing another way:

- the X10 changes are concentrated in the low-to-moderate disagreement
  quartiles
- once `abs(X2 - X3)` reaches the upper half of its test distribution, both the
  current leader and the X10 branches are already effectively at gate `1.0`
- that means there is limited headroom for X10 to create a broader new routing
  behavior inside the current anchored shell

Operational conclusion for `X10`:

- `X10` delivered a useful new learning:
  X2-derived specialist signal is real **inside the gate**, but only as a
  narrow correction
- the current bounded X10 forms are too close to the X3 anchor-gate leader to
  justify further local tuning
- keep `x2_support_gap_router` as the AP-oriented X10 leader
- keep `x2_support_gap_disagreement` as the threshold-oriented X10 companion
- keep the current X3 anchor-gate as the overall exploratory frontier
- if X10 ideas are revisited later, the most promising path is to combine them
  with a more explicitly constrained asymmetric / recency-aware gate rather
  than to keep adding more raw X2 gap terms to the current shell

### 19.18. `X11` First Dual-Timescale Same-Pair Screen

`X11` kept the same-pair-only retrieval contract fixed and asked whether the raw
history expert could improve if it stopped compressing all same-pair support
into a single pooled summary.

Probe script:

- `scripts/50_probe_ratt_gbdt_dual_timescale_same_pair_x11.py`

Probe artifact:

- `data/7_modeling/ratt_gbdt_exp_x11_dual_timescale_same_pair_probe_iter1`

Variants tested:

- `core_history_recent_old_set`
- `core_history_top2_tail_set`
- `core_history_top4_tail_set`

Each raw same-pair expert was also re-evaluated inside the existing anchored-X3
shell:

- `*_gate_x3`

Headline result:

- `X11` is a **real supporting branch**, but it did not displace the current
  anchored frontier
- the only useful dual-timescale form is the direct recent-vs-old split
- top-k / tail splitting was clearly weaker
- the best `X11` branch is `core_history_recent_old_set_gate_x3`
- that branch got close to the current leader, but did not beat it on the
  broader metric bundle

Exact test metrics:

- current X3 anchor-gate leader
  - test AP: `0.5426741497558292`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5641337386018237`
- `core_history_recent_old_set_gate_x3`
  - test AP: `0.5409876287663836`
  - test top `0.1%` precision: `0.5701042873696408`
  - test `F1@0.5`: `0.5636692818346409`
- `core_history_top4_tail_set_gate_x3`
  - test AP: `0.5368912356228507`
  - test top `0.1%` precision: `0.5701042873696408`
  - test `F1@0.5`: `0.5563380281690141`
- `core_history_top2_tail_set_gate_x3`
  - test AP: `0.5296089788657257`
  - test top `0.1%` precision: `0.5643105446118193`
  - test `F1@0.5`: `0.5375275938189844`

Raw same-pair expert comparison:

- current raw same-pair-only `core_history_set`
  - test AP: `0.5303396480114628`
  - test top `0.1%` precision: `0.5561993047508691`
  - test `F1@0.5`: `0.5555555555555556`
- `core_history_recent_old_set`
  - test AP: `0.529365710195167`
  - test top `0.1%` precision: `0.5596755504055619`
  - test `F1@0.5`: `0.5454545454545454`
- `core_history_top4_tail_set`
  - test AP: `0.5275837996678344`
  - test top `0.1%` precision: `0.5573580533024334`
  - test `F1@0.5`: `0.5452436194895591`
- `core_history_top2_tail_set`
  - test AP: `0.5127714395129114`
  - test top `0.1%` precision: `0.5492468134414832`
  - test `F1@0.5`: `0.5266666666666667`

Interpretation after the screen:

- the dual-timescale hypothesis is real enough to matter
- but only the explicit recent-vs-old split survives as a useful compact form
- top-k / tail splitting looks too brittle in this family
- run one diagnosis of `core_history_recent_old_set_gate_x3` before deciding
  whether `X11` is exhausted

### 19.19. `X11` Diagnosis Of `core_history_recent_old_set_gate_x3`

The best `X11` branch was diagnosed using the existing anchor-gate diagnosis
path, because the model form stayed inside the same anchored shell.

Diagnosis script:

- `scripts/37_diagnose_ratt_gbdt_x3_anchor_gate.py`

Diagnosis artifact:

- `data/7_modeling/ratt_gbdt_exp_x11_dual_timescale_same_pair_probe_iter1/core_history_recent_old_set_gate_x3_diagnosis`

The main conclusion is now clear:

- `X11` did **not** create a new overall frontier
- but it did reveal a useful structural tradeoff:
  dual-timescale same-pair pooling improves the pair-active slice more than the
  current leader, while giving back some hardest-day / global ranking quality

Diagnosis summary:

- all-test AP:
  - current X3 anchor-gate leader: `0.5426741497558292`
  - X11 `recent_old` gate: `0.5409876287663836`
- pair-active AP:
  - X1 anchor: `0.11439172889748385`
  - raw X11 `recent_old`: `0.066777119144172`
  - X11 `recent_old` gate: `0.12140818183361841`
- cold-start AP:
  - current X3 anchor-gate leader: `0.4825731618314028`
  - X11 `recent_old` gate: `0.4825731618314028`
- hardest-day AP:
  - current X3 anchor-gate leader: `0.534304548206463`
  - X11 `recent_old` gate: `0.5322009795073225`

So `X11` is not mainly a cold-start story. It is a **pair-active-support
story**.

The gate behavior supports that reading:

- test gate mean: `0.7707346370565186`
- test gate `q10`: `0.00035111073520965874`
- test gate `q50`: `1.0`
- test gate `q90`: `1.0`

Special-slice gate means:

- pair-active positives
  - gate mean: `0.011620230105189576`
- pair-active negatives
  - gate mean: `0.8051384856783959`
- cold-start positives
  - gate mean: `0.043510758049112905`
- cold-start negatives
  - gate mean: `0.0006975710375113019`

This means the dual-timescale branch still behaves like a conservative gate on
positives and cold-start rows, but it is willing to open very strongly on
pair-active negatives.

The pair-history bucket summary makes the regime shift explicit:

- bucket `0`
  - gate mean: `0.0012204736889481992`
- bucket `1`
  - gate mean: `0.32430079917316584`
- bucket `2_5`
  - gate mean: `0.6952628665110888`
- bucket `6_20`
  - gate mean: `0.8775170068503904`
- bucket `gt_20`
  - gate mean: `0.916427135510038`

Interpretation:

- the dual-timescale split is especially aggressive in the shallow-to-mid
  same-pair support regime
- that helps repair pair-active ordering beyond the current leader
- but it does not improve the hardest-day/global ordering enough to become the
  new frontier

Operational conclusion for `X11`:

- `X11` delivered a useful new learning:
  dual-timescale same-pair summaries are real, especially for pair-active
  structure
- the best bounded form is `core_history_recent_old_set_gate_x3`
- `X11` should stay as a supporting finalist idea, not the main frontier
- top-k / tail variants can be closed
- if `X11` ideas are revisited later, the promising path is to combine the
  `recent_old` split with the stronger routing ideas from `X8` / `X9`, rather
  than to keep tuning standalone dual-timescale pooling forms

### 19.20. Phase III Synthesis

Phase III is now complete in the sense defined earlier:

- all four tracks `X8` through `X11` were explored narrowly
- none displaced the current X3 anchor-gate frontier on the broader metric
  bundle
- but all four delivered meaningful new information about **why** the current
  frontier is hard to beat

The most important belief updates from Phase III are the following.

#### 19.20.1. What Changed In Our Beliefs

Before Phase III, it was still plausible that several different families might
be competing to become the next frontier.

After Phase III, the picture looks more specific:

- the project is no longer bottlenecked mainly by raw model family choice
- it is bottlenecked by a **very specific routing / admission policy**
- the current X3 anchor-gate is strong because it already sits near a hard
  tradeoff surface across several conflicting regimes

That means the remaining upside is likely to come from a **better constrained
router**, not from broad family hopping.

#### 19.20.2. Why The Near-Frontier Branches Kept Stalling

Phase III repeatedly produced branches that came close to the current frontier:

- `X8` asymmetric gate
- `X9` recency-aware gate
- `X10` conditional third-expert gate
- `X11` dual-timescale same-pair gate

At first glance, this can feel surprising:

- multiple directions got close
- but none clearly replaced the current leader

The current best explanation is that these branches were **not as independent as
they seemed**.

They were mostly learning different small perturbations of the same anchored
gate shell:

- `X8` showed that a more explicit asymmetric router can recover most of the
  frontier
- `X9` showed that recency-aware gate context is real, but the first form
  opened too much on pair-active positives
- `X10` showed that X2-derived specialist signal is real inside the gate, but
  only as a very narrow correction
- `X11` showed that dual-timescale same-pair summaries improve pair-active
  behavior, but do not fix the full global bundle by themselves

So Phase III did **not** discover four equally strong competing families.
It discovered four different ways in which the current frontier can be nudged.

#### 19.20.3. The Frontier Is Already Near A Pareto Balance

The current anchor-gate frontier appears to be near a Pareto balance over:

- all-test AP
- top `0.1%` precision
- hardest-day AP
- pair-active AP
- cold-start AP
- `F1@0.5`

Phase III repeatedly exposed this:

- `X8` matched cold-start behavior but gave back pair-active and hardest-day
- `X9` slightly improved hardest-day AP and threshold behavior but hurt the
  pair-active slice
- `X10` made only very small AP / `F1` improvements because it was almost the
  same gate as the current leader
- `X11` improved pair-active AP above the current leader but gave back overall
  AP and hardest-day quality

So the failure to find a simple additive “winner” is **not** evidence that the
exploration failed.
It is evidence that the current leader is already balancing several
counteracting objectives.

#### 19.20.4. What Now Looks Structurally True

The current evidence supports all of the following:

- same-pair history remains the right raw retrieval scope
- cold-start behavior is mostly **not** the remaining bottleneck
- pair-active support regimes, especially shallow-to-mid support regimes, are
  still where the router has the most room to improve
- recency is a real signal, but it is safer as **gate context** than as a broad
  standalone replacement
- X2-derived specialist signal is real, but only in narrow regimes and only if
  used carefully
- dual-timescale same-pair structure is real, but it should probably inform the
  router rather than be expected to replace the frontier on its own

#### 19.20.5. Supporting Finalist Picture After Phase III

At the end of Phase III, the project picture is:

- current overall exploratory frontier:
  - X3 anchor-gate `core_history_set_gate_x3_current`
- strongest AP-oriented Pareto branch:
  - X5 `scores_with_gaps`
- strongest explicit-router approximation:
  - X8 `dual_signed_gap`
- strongest recency-aware gate branch:
  - X9 `core_history_set_gate_x9_recency_stats`
- strongest narrow X2-informed gate branch:
  - X10 `core_history_set_gate_x10_x2_support_gap_router`
- strongest pair-active-oriented same-pair branch:
  - X11 `core_history_recent_old_set_gate_x3`

So the project now has enough information to stop opening broad new family
tracks and instead try one last **targeted synthesis**.

### 19.21. Next-Phase Hypothesis: One Last Targeted Routing Phase

The next phase should be a single bounded routing phase rather than another
wide exploratory chapter.

Working hypothesis:

- the current frontier can still be improved
- but only by building a router that explicitly combines the strongest *regime
  lessons* from Phase III instead of trying another standalone family

#### 19.21.1. Core Hypothesis

The most promising next model is a **constrained multi-regime gate** that keeps
the strongest behaviors of the current leader while selectively importing the
useful signals exposed by `X8`, `X9`, `X10`, and `X11`.

In plain terms:

- keep the current strong positive-side suppression
- keep cold-start behavior effectively unchanged
- admit stronger negative-side corrections where support is real
- let recency and dual-timescale same-pair structure tell the gate **when** it
  should open
- only let X2-derived specialist disagreement matter in the narrow regimes
  where Phase III showed it actually helps

#### 19.21.2. What This Phase Should *Not* Be

This next phase should **not** be:

- a new broad retrieval family
- a new generic ranking-loss family
- another global three-expert combiner
- another unconstrained gate with many loosely motivated extra features

The point is not “more model.”
The point is one final, better-specified router.

#### 19.21.3. Proposed New Track

The next track should be named:

- `X12` constrained multi-regime router

The design goal of `X12` is to synthesize the strongest Phase III learnings:

- `X8`: asymmetry is real
- `X9`: recency-aware gate context is real
- `X10`: X2 specialist gaps matter only narrowly
- `X11`: dual-timescale same-pair structure helps pair-active regimes

#### 19.21.4. Target Router Properties For `X12`

`X12` should aim to satisfy all of the following:

- preserve the near-zero gate behavior on pair-active positives that protects
  the current frontier
- preserve the near-zero gate behavior on cold-start negatives
- preserve the current cold-start AP profile
- allow stronger negative-side admission in shallow-to-mid same-pair support
  regimes
- let recency-aware and dual-timescale context refine admission *within* those
  support regimes
- keep X2-derived specialist features conditional, not global

#### 19.21.5. Most Natural First `X12` Design

The most natural first bounded `X12` form is:

- current X1 anchor
- current raw X3 same-pair expert
- asymmetric gate form
- recency-aware gate features
- one compact dual-timescale same-pair summary block
- one compact conditional X2 disagreement block

But with a strong design principle:

- the extra feature blocks should only modify admission where the existing
  frontier still shows headroom
- not globally across all rows

#### 19.21.6. What Counts As Success For `X12`

`X12` should count as successful if it does **one** of the following:

- becomes the new overall exploratory frontier on the broader metric bundle
- or clearly dominates the current frontier on the most important slices
  without giving back too much elsewhere

If it only reproduces the same “tiny AP gain, tiny top-slice loss” or
“pair-active gain, hardest-day loss” pattern, that should be treated as evidence
that the family is genuinely near saturation and that consolidation should
begin.

#### 19.21.7. Stop Rule For The Next Phase

The stop rule should be stricter than in earlier exploratory phases:

- if one bounded `X12` screen and one narrow diagnosis do not produce a clear
  new winner or a clearly better synthesis branch, close the exploratory
  chapter and move to consolidation / clean rewrite planning

That is the right boundary now:

- broad exploration has already done its job
- the project has enough supporting finalist ideas
- the remaining question is whether one carefully designed router can turn
  those lessons into a real improvement

### 19.22. `X12` Constrained Multi-Regime Router First Screen

The first `X12` pass implemented the Phase III synthesis hypothesis directly:

- asymmetric dual-head admission
- recency-aware gate context
- dual-timescale same-pair pooling
- conditional X2 specialist gaps

Probe script:

- `scripts/51_probe_ratt_gbdt_constrained_router_x12.py`

Probe artifact:

- `data/7_modeling/ratt_gbdt_exp_x12_constrained_router_probe_iter1`

Variants tested:

- `full_router`
- `full_disagreement`
- `no_x2`
- `no_timescale`
- `no_recency`

Headline result:

- `X12` is a **real synthesis attempt**, but it did not produce a new frontier
- all five bounded variants clustered very tightly below the current leader
- the architecture was far less sensitive to the ingredient blocks than the
  Phase III synthesis hypothesis had hoped

Exact test metrics:

- current X3 anchor-gate leader
  - test AP: `0.5426741497558292`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5641337386018237`
- `X10` support-gap router
  - test AP: `0.542850580630359`
  - test top `0.1%` precision: `0.5701042873696408`
  - test `F1@0.5`: `0.5654008438818565`
- `X9` recency stats
  - test AP: `0.5424643584155511`
  - test top `0.1%` precision: `0.5712630359212051`
  - test `F1@0.5`: `0.5650602409638553`
- `X11` recent-old gate
  - test AP: `0.5409876287663836`
  - test top `0.1%` precision: `0.5701042873696408`
  - test `F1@0.5`: `0.5636692818346409`
- `X12` `full_disagreement`
  - test AP: `0.5408715308510197`
  - test top `0.1%` precision: `0.5701042873696408`
  - test `F1@0.5`: `0.5615292712066906`
- `X12` `full_router`
  - test AP: `0.5408088686462231`
  - test top `0.1%` precision: `0.5701042873696408`
  - test `F1@0.5`: `0.5615292712066906`
- `X12` `no_x2`
  - test AP: `0.5407070553405499`
  - test top `0.1%` precision: `0.5701042873696408`
  - test `F1@0.5`: `0.5615292712066906`
- `X12` `no_timescale`
  - test AP: `0.5406994823845664`
  - test top `0.1%` precision: `0.5701042873696408`
  - test `F1@0.5`: `0.5615292712066906`
- `X12` `no_recency`
  - test AP: `0.5406789823017337`
  - test top `0.1%` precision: `0.5701042873696408`
  - test `F1@0.5`: `0.5615292712066906`

Interpretation after the first screen:

- the synthesis architecture is real, but it is behaving more like another
  near-frontier side branch than like a clean new winner
- the ablations were almost flat, which means the first X12 shell is not using
  the extra ingredient blocks in a strongly differentiated way
- the next high-value move is not another feature expansion
- it is a gate-regime sweep focused on stronger positive-side suppression and
  slightly different negative-side admission

### 19.23. `X12` Gate-Regime Sweep

Because the first `X12` screen clustered tightly and the likely failure mode was
over-permissive admission, the next step was a bounded regime sweep over the
best first-screen architecture:

- `full_disagreement`

Sweep runner:

- `scripts/52_run_x12_regime_sweep.py`

Sweep artifact:

- `data/7_modeling/ratt_gbdt_exp_x12_regime_sweep_iter1`

Regimes tested:

- `pbiasm5_nbiasm15`
- `pbiasm6_nbiasm15`
- `pbiasm5_nbiasm10`
- `pbiasm6_nbiasm10`
- `pbiasm6_nbias05`
- `pbiasm7_nbias10`

where:

- `pbias` = positive-gate init bias
- `nbias` = negative-gate init bias

Sweep result:

- the bias sweep was worth doing
- it confirmed that stronger positive-side suppression is directionally correct
- but it still did **not** produce a new winner

Best regime:

- `pbiasm6_nbias05`
  - test AP: `0.5409647503065916`
  - test top `0.1%` precision: `0.5701042873696408`
  - test `F1@0.5`: `0.5618649133293485`

Full regime ranking by test AP:

- `pbiasm6_nbias05`
  - test AP: `0.5409647503065916`
- `pbiasm6_nbiasm15`
  - test AP: `0.540850865311615`
- `pbiasm5_nbiasm10`
  - test AP: `0.5408456565729955`
- `pbiasm5_nbiasm15`
  - test AP: `0.5408418163172541`
- `pbiasm7_nbias10`
  - test AP: `0.5407773083905775`
- `pbiasm6_nbiasm10`
  - test AP: `0.5407107877390215`

So the sweep produced only a **very small** gain over the first-screen X12
branch:

- first-screen best X12 AP: `0.5408715308510197`
- best X12 regime AP: `0.5409647503065916`

That is far too small to change the project-level conclusion.

The saved best-regime slice comparison is in:

- `data/7_modeling/ratt_gbdt_exp_x12_regime_sweep_iter1/best_regime_slice_comparison.json`

Its key readout is:

- all-test AP:
  - current X3 anchor-gate leader: `0.5426741497558292`
  - best X12 regime: `0.5409647503065916`
- pair-active AP:
  - current X3 anchor-gate leader: `0.11569964823751544`
  - best X12 regime: `0.10094002879806631`
- cold-start AP:
  - current X3 anchor-gate leader: `0.4825731618314028`
  - best X12 regime: `0.4825731618314028`
- hardest-day AP:
  - current X3 anchor-gate leader: `0.534304548206463`
  - best X12 regime: `0.5316995588403232`

So the best-calibrated X12 regime still misses in the **same places** as the
first screen:

- cold-start behavior is matched
- pair-active behavior is still worse than the current leader
- hardest-day ordering is still worse than the current leader

Operational conclusion for `X12`:

- `X12` was the right final synthesis attempt to make
- it did not turn the Phase III lessons into a better frontier branch
- the architecture family is real, but it appears to be genuinely near
  saturation on the current benchmark
- stronger admission calibration helped only marginally
- the best X12 regime still did not beat the current leader, the best X10
  branch, or the strongest AP-oriented Pareto branch

Final belief update after `X12`:

- the project has likely exhausted the main same-window exploratory upside in
  this current router family
- the remaining work should now shift away from more local exploration and
  toward consolidation, clean rewrite, and later clean confirmation benchmarking
