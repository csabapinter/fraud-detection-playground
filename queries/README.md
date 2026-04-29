# SPARQL Query Set

This folder holds the query layer on top of the generated RDF bundle.

The query collection now has two tiers:

- root-level queries: small inspection and smoke-test queries
- subfolder query packs: more fraud-oriented queries grouped by analytical role

Current fraud-oriented packs:

- `motifs/`
- `connectivity/`
- `context/`

The default workflow targets `data/3_rdf_subset/` rather than the full
`data/3_rdf/` bundle. That is intentional. `rdflib` is fine for learning and
small-scale iteration, but loading the full transaction graph into one
in-memory graph is much heavier than loading the subset bundle.

Typical usage:

```zsh
source .venv/bin/activate
python scripts/3_run_sparql.py --query queries/01_smoke_test_counts.rq
```

Write a CSV copy of the results into `data/4_query_results/`:

```zsh
source .venv/bin/activate
python scripts/3_run_sparql.py --query queries/02_pattern_type_counts.rq --save-csv
```

Run a fraud-oriented query:

```zsh
source .venv/bin/activate
python scripts/3_run_sparql.py --query queries/motifs/12_fan_out_candidates.rq
```

Run a parameterized context query:

```zsh
source .venv/bin/activate
python scripts/3_run_sparql.py \
  --query queries/context/31_transaction_context.rq \
  --param tx_id=HI-Small-1
```

Run against the full RDF bundle instead of the subset:

```zsh
source .venv/bin/activate
python scripts/3_run_sparql.py --bundle data/3_rdf --query queries/03_laundering_by_payment_format.rq
```

Parameter support:

- repeated `--param name=value` flags become pre-bound SPARQL variables
- string values are bound as literals by default
- integers, decimals, booleans, and simple `fd:` / `aml:` IRIs are also
  recognized

Included root-level inspection queries:

- `01_smoke_test_counts.rq`
- `02_pattern_type_counts.rq`
- `03_laundering_by_payment_format.rq`
- `04_cross_bank_vs_same_bank.rq`
- `05_first_attempt_steps.rq`
- `06_currency_or_amount_mismatch_examples.rq`
