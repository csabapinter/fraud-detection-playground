# Results

This directory is the benchmark and reporting record for the
project’s official model lines.

It does not replace the raw artifacts under `data/7_modeling/`. The intended
split of responsibilities is:

- `data/7_modeling/...`: exact machine artifacts such as `model.json`,
  `metrics.json`, `run_summary.json`, manifests, and diagnosis CSV/JSON files
- `results/...`: curated explanation of what was run, why each benchmark
  exists, what decisions were locked, which artifact directories are canonical,
  and what the current official reporting position is
- `README.md`: project-level overview and short links into the canonical
  result record

Use this directory as the first stop when revisiting the project after a long
gap.

## Docs

- [training_methodology.md](training_methodology.md)
  Formal record of the locked training contract, the exact learner that was
  used, chosen parameters, and why those choices were made.
- [non_gnn_baseline.md](non_gnn_baseline.md)
  Canonical benchmark record for the baseline phase, including why each
  benchmark was needed and which result is the official headline baseline.
- [ratt_gbdt_official_full.md](ratt_gbdt_official_full.md)
  Official-full note for the first retrieval-augmented hybrid comparison,
  including the AP win over `engineered_full` and the remaining caution points.
- [feature_diagnosis.md](feature_diagnosis.md)
  Post-training interpretation of the winning engineered model: which features
  dominate split gain, which paths look like synthetic shortcuts, and which
  signals look behaviorally meaningful.
- [benchmark_table.csv](benchmark_table.csv)
  Flat machine-readable comparison table for the canonical benchmark runs.

## Reporting Policy

Effective from the current `ratt_gbdt` optimization step onward:

- external / official reporting uses the current declared official canonical
  line
- strong post-hoc-selected branches may still be documented, but they are not
  treated as official winners unless the project explicitly adopts a promotion
  path for them
- this policy is forward-looking for future iterations; it is not meant to
  rewrite every earlier optimization decision retroactively

For the current `ratt_gbdt` family that means:

- official canonical line:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated`
- validation-selected Pareto branch:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w065_calibrated`
- diagnosed non-canonical ranking branch:
  `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_frozen_zscore_w050_calibrated`

The detailed rule lives in:

- [ratt_gbdt_official_full.md](ratt_gbdt_official_full.md)
- [../plan/ratt_gbdt/optimization_phase.md](../plan/ratt_gbdt/optimization_phase.md)
- [../plan/ratt_gbdt/exploratory_phase.md](../plan/ratt_gbdt/exploratory_phase.md)

From the isolated exploratory phase onward, exploratory runs are documented
under the planning docs with exploratory-only labels. This `results/`
directory remains the place for official or otherwise explicitly designated
benchmark lines.

Current exploratory shortlist, for orientation only and not as official
benchmark labeling:

- current exploratory frontier:
  - X3 anchor-gate `core_history_set_gate_x3_current`
- strongest AP-oriented Pareto branch:
  - X5 `scores_with_gaps`
- strongest explicit-router approximation:
  - X8 `dual_signed_gap`
- strongest recency-aware gate branch:
  - X9 `core_history_set_gate_x9_recency_stats`
- strongest narrow X2-informed gate branch:
  - X10 `core_history_set_gate_x10_x2_support_gap_router`
- strongest pair-active-oriented supporting branch:
  - X11 `core_history_recent_old_set_gate_x3`

The owner record for exploratory standings remains:

- `../plan/ratt_gbdt/exploratory_phase.md`

## Artifact Dirs

- `data/7_modeling/gbdt_transaction_category_ablation/01_engineered_full`
  Official headline baseline artifact.
- `data/7_modeling/gbdt_transaction_category_ablation/02_engineered_no_transaction_categories`
  Stricter companion benchmark that removes the transaction-category shortcut
  features.
- `data/7_modeling/gbdt_ablation_suite_depth2/03_extracted_table_comparison`
  Extracted-table comparison used to justify the engineered representation.
- `data/7_modeling/gbdt_feature_diagnosis/engineered_depth2_full`
  Diagnosis outputs for the engineered full depth-2 model.
- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated`
  Current official canonical `ratt_gbdt` hybrid artifact.
- `data/7_modeling/ratt_gbdt_opt_v1_official_full_score_blend_probability_w090_calibrated_diagnosis`
  Current official-full diagnosis outputs for the official canonical
  `ratt_gbdt` run.
- `data/7_modeling/ratt_gbdt_ablation_suite_v1_official_full_iter1_pair_source_only/01_canonical_stacker`
  Historical `v1` official-full canonical hybrid artifact kept as a reference
  line, not the current official canonical artifact.

## Current Standing

The repository now has both a strong baseline benchmark record and a credible
official-full retrieval-augmented hybrid line. The official claims are:

- the repository has a strong, reproducible non-GNN baseline on AMLworld
  `HI-Small`
- the repository has a retrieval-augmented hybrid official canonical line that
  beats the headline baseline on official-full AP, ROC-AUC, top `0.1%`
  precision, and `F1@0.5`
- the repository also has stronger diagnosed non-canonical `ratt_gbdt`
  branches, but those are not official winners under the current reporting
  policy

The claim it does **not** support is:

- the repository has a proven realistic production AML detector

That distinction matters because the dataset is synthetic and some model signal
is still partly generator-specific.
