# Fraud detection playground


- This repository contains an exploratory fraud-detection pipeline built on the IBM AML synthetic dataset (see PROJECT_GUIDE.md).
- All exploratory steps are kept for idea generation, even if they didn't improve the results.
- Scripts are organized chronologically, this way the research path is easier to reproduce. 
- This is my first attempt using Codex for fast experimentation, to evaluate and fine-tune custom models.

## Summary

Research steps:
- RDF/OWL/SPARQL exploration over AML dataset to model entities, relations and fraud patterns. (Later steps don't rely on this)
- Time-safe tabular feature extraction and feature engineering
- Baseline `GBDT`: custom, dependency-free implementation of a standard shallow `GBDT`.
- GNN exploration: Aiming for graph specific insights, mostly negative results compared to the baseline
- Hybrid experimental `GBDT` with retrieval-augmented relational/history scoring

The working name of the bespoke hybrid model was `RATT` (`Retrieval-Augmented Tabular Trees`), this needs to change due to naming collision with other models. 
Quick summary of how it works:
- Retrieval-augmented tabular fraud model
- Pair-conditioned transaction scoring
- Same-pair history as core nonlocal signal
- Context-aware tree-based fusion and routing

Planning and exploration related documentation:
- Planning related documents focus on possible choices, tradeoffs and recording decisions for future discussion.
- Exploration related documents focus on hypothesis idea generation based on previously recorded learnings and observations in results.


## Evaluation

- Chronologically locked benchmarking
- Strict leakage control through time-safe features
- Validation-first selection with frozen test reporting, reducing benchmark chasing
- Multi-view evaluation using headline ranking metrics, top-slice precision, thresholded classification, and targeted failure-mode analysis

## Results

- The strongest exploratory hybrid `GBDT` variant's result clearly beat the engineered baseline, improving `AP / PR-AUC` from `0.4379` to `0.5427`, top `0.1%` precision from `0.4623` to `0.5713`, and `F1@0.5` from `0.3117` to `0.5641`. 
- These results look promising relative to published models on this dataset, but a clean rewrite is needed with more focus on benchmark alignment.
- In its current form this repository was meant for exploration, not for publishing.

## Where to Read Next

- Deep project overview and reproduction guide: `PROJECT_GUIDE.md`
- RDF/ontology and URI decisions: `rdf/README.md`
- SPARQL query workflow: `queries/README.md`
- Feature export and engineering details: `docs/feature_export_engineering.md`
- Baseline GBDT details and locked training contract: `docs/baseline_gbdt.md`
- Canonical benchmark records: `results/README.md`
- Planning references: `plan/`

## Repository Layout

- `scripts/` pipeline and training scripts
- `data/` generated artifacts
- `rdf/` ontology and RDF modeling documentation
- `queries/` SPARQL query packs
- `results/` canonical benchmark writeups
- `plan/` planning and phase contracts
