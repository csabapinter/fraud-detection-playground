# RDF Model Freeze

This folder holds the frozen schema decisions that come before any RDF export
script. The goal is to make the exporter boring: once the vocabulary and URI
rules are fixed, the exporter should just read preprocessed CSV rows and emit
triples.

## Namespaces

- Ontology namespace: `tag:fd,2026:aml#`
- Data namespace: `tag:fd,2026:`

Recommended Turtle prefixes:

- `@prefix aml: <tag:fd,2026:aml#> .`
- `@prefix fd: <tag:fd,2026:> .`

These are identifiers, not deployment requirements. Nothing here assumes a live
server. The exporter will use them to mint stable IRIs in the RDF files.

## URI patterns

The exporter should mint data IRIs with these patterns:

- Bank: `fd:bank/{bank_id}`
- Account: `fd:account/{bank_id}/{account_number}`
- Entity: `fd:entity/{entity_id}`
- Transaction: `fd:transaction/{tx_id}`
- Laundering attempt: `fd:attempt/{attempt_id}`
- Attempt step: `fd:attempt-step/{attempt_id}/{position_in_attempt}`
- Currency: `fd:currency/{slug(label)}`
- Payment format: `fd:payment-format/{slug(label)}`
- Pattern type: `fd:pattern-type/{slug(label)}`

Recommended slug rule for labels:

- lowercase
- trim surrounding whitespace
- replace spaces and `/` with `-`
- drop characters outside `[a-z0-9-]`
- collapse repeated `-`

Examples:

- `US Dollar` -> `us-dollar`
- `Credit Card` -> `credit-card`
- `GATHER-SCATTER` -> `gather-scatter`

## Why `AttemptStep` exists

The preprocessed `attempt_transactions.csv` table contains:

- `attempt_id`
- `tx_id`
- `position_in_attempt`

That means the relation between an attempt and a transaction has its own data.
If the RDF model used only a direct triple like:

- `attempt hasTransaction transaction`

then `position_in_attempt` would be lost.

To preserve that information, the model uses an intermediate resource:

- `Attempt -> hasStep -> AttemptStep`
- `AttemptStep -> stepTransaction -> Transaction`
- `AttemptStep -> positionInAttempt -> integer`

This is the only place where the model deliberately uses an intermediate node
because the relationship itself carries data.

## Column-to-RDF mapping

### `accounts.csv`

Each row creates or enriches three resources:

- one `aml:Bank`
- one `aml:Account`
- one `aml:Entity`

Mapping:

- `bank_id`:
  - bank IRI suffix
  - `aml:bankCode`
- `bank_name`:
  - `rdfs:label` on bank
- `account_number`:
  - account IRI suffix
  - `aml:accountNumber`
- `entity_id`:
  - entity IRI suffix
  - `aml:entityId`
- `entity_name`:
  - `rdfs:label` on entity
- `entity_type`:
  - `rdf:type` on entity, using both `aml:Entity` and one of:
    - `aml:Corporation`
    - `aml:Partnership`
    - `aml:SoleProprietorship`
    - `aml:Individual`
    - `aml:Country`
    - `aml:Direct`

Always emit:

- `account aml:heldAtBank bank`
- `account aml:ownedBy entity`

### `transactions.csv`

Each row creates one `aml:Transaction`.

Mapping:

- `tx_id`:
  - transaction IRI suffix
  - `aml:transactionId`
- `dataset_split`:
  - `aml:datasetSplit`
- `row_number`:
  - `aml:rowNumber`
- `timestamp`:
  - `aml:timestamp`
- `from_bank_id`:
  - bank IRI target for `aml:fromBank`
- `from_account_number`:
  - account IRI target for `aml:fromAccount`
- `to_bank_id`:
  - bank IRI target for `aml:toBank`
- `to_account_number`:
  - account IRI target for `aml:toAccount`
- `amount_paid`:
  - `aml:amountPaid`
- `payment_currency`:
  - currency IRI target for `aml:paymentCurrency`
  - `rdfs:label` on currency resource
- `amount_received`:
  - `aml:amountReceived`
- `receiving_currency`:
  - currency IRI target for `aml:receivingCurrency`
  - `rdfs:label` on currency resource
- `payment_format`:
  - payment-format IRI target for `aml:paymentFormat`
  - `rdfs:label` on payment-format resource
- `is_laundering`:
  - `aml:isLaundering`

Important choice:

- The exporter should emit both `fromAccount/toAccount` and `fromBank/toBank`
  even though the bank links are derivable through the accounts.
  This is intentional redundancy for easier SPARQL.

### `attempts.csv`

Each row creates one `aml:LaunderingAttempt`.

Mapping:

- `attempt_id`:
  - attempt IRI suffix
  - `aml:attemptId`
- `dataset_split`:
  - `aml:datasetSplit`
- `pattern_type`:
  - pattern-type IRI target for `aml:patternType`
  - `rdfs:label` on pattern-type resource
- `pattern_note`:
  - `aml:patternNote`
- `attempt_order`:
  - `aml:attemptOrder`

### `attempt_transactions.csv`

Each row creates one `aml:AttemptStep`.

Mapping:

- `attempt_id`:
  - attempt IRI target
- `tx_id`:
  - transaction IRI target
- `position_in_attempt`:
  - attempt-step IRI suffix
  - `aml:positionInAttempt`

Always emit:

- `attempt aml:hasStep attemptStep`
- `attemptStep aml:stepTransaction transaction`

## First exporter outputs

The frozen ontology lives in this folder as the source definition:

- `rdf/ontology.ttl`

The exporter then copies that ontology into an RDF bundle under
`data/3_rdf/` by default and writes the instance data alongside it:

- `data/3_rdf/ontology.ttl`
- `data/3_rdf/reference.ttl`
- `data/3_rdf/accounts.ttl`
- `data/3_rdf/patterns.ttl`
- `data/3_rdf/transactions.nt.gz`

For a first implementation run, it is better to test on a subset before writing
the full transactions file. The ontology and URI rules above are already frozen
enough to implement the exporter.

## Additional RDF Notes (Extracted from former root README)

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
