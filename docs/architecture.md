# Architecture & design trade-offs

This page presents the structural decisions behind the storage model. It
describes the architecture of the current implementation.

The design choices are organized around **two independent axes**:

- The **logical axis** concerns result-set granularity. It determines whether
  new data becomes new columns, new rows or a new schema altogether.
- The **physical axis** concerns catalog layout. It determines how many DuckLake
  catalogs and schemas hold the result sets.

A project can have one catalog per result set, or consolidate several result
sets as schemas of a single catalog. This choice does not depend on how each
result set's granularity was decided. Each axis therefore gets its own section.

As a reminder, the storage model (see the [package description](index.md)) is
made of exactly three tables per result set. The
[Schema and data model](schema.md) page describes them in detail.

- The `fact_table` holds the observations. Its categorical columns carry their
  original labels directly.
- The `metadata` table describes each column (label, type, categorical status,
  primary key, hierarchy, UI fields).
- The `dataset_metadata` table describes the result set itself.

---

## 1. Result-set granularity

A *result set* is defined by its **key**, that is the combination of columns
that identifies one observation (for instance `(date, region, product)`). This
key usually corresponds to the primary keys of the fact table. This section
explains when a new DataFrame becomes new rows of an existing `fact_table`, new
columns of it or an altogether different schema.

**A DataFrame sharing the fact table's exact key belongs to the same result
set.** New observations, for existing or new key combinations, go through an
`update_database` (upsert). New value columns keyed by the same primary keys go
through an `add_columns`, which performs an outer merge on the keys. A value
carried by a *partial* key is never silently broadcast over a fuller one,
because it would form a different, denormalized result set. The
[Explicit broadcast of a partial-key column](maintenance.md#explicit-broadcast-of-a-partial-key-column)
section shows how to do it deliberately.

**A DataFrame carrying a different key forms a different result set.** It goes
into **its own schema**, never into extra columns of an unrelated fact table.
For example, predictions keyed by `(date, region, product)` and Shapley values
keyed by `(date, region, product, feature)` form two schemas, `predictions` and
`shapley`. They still come from the same model run and share several column
*names*. Forcing them into one fact table would mean padding every prediction
row with `NULL` Shapley columns (or the reverse). The primary key of the
combined table would also become ambiguous.

**Cross-result-set analysis joins on shared columns, not on ids.** A query
correlating `predictions` and `shapley` joins them directly on their shared
columns (`region`, `product`, …). It uses the **code** when the column has one,
because a code is more stable than a label. A nomenclature revision can indeed
rename a label through [`update_value_labels`](schema.md#changing-a-label).
Otherwise, it uses the label.

### Multi-catalog reads

A single connection can `ATTACH` several DuckLake catalogs and join across them
freely for reads, as measurements confirmed. Writes are more constrained,
because **a single DuckDB transaction can only write to one attached
database**. Three rules follow:

- Cross-catalog access is for **reads only**.
- A secondary catalog attached for reading only uses
  `DuckLakeConnector(..., read_only=True)`. When the primary catalog's schema
  must stay active, it also uses `attach(activate_schema=False)`. Attaching the
  second catalog then does not take over the connection's current schema.
- No operation in the package ever writes to two catalogs in the same
  transaction. Application code combining several catalogs should keep the same
  discipline.

---

## 2. Schema organization within a catalog

A DuckLake catalog can hold several schemas, and both layouts are supported (see
[`DuckLakeConnector`](api/connection/DuckLakeConnector.md)). Every schema-aware
class accepts a `schema` argument (`main` by default) and qualifies its table
references accordingly. Several result sets can therefore live as separate
schemas of one catalog. The remaining choice is between one schema per catalog
and several result sets consolidated in a single catalog.

This axis is **orthogonal to [section 1](#1-result-set-granularity)**. Whether
result sets live in separate catalogs or as schemas of one catalog, each keeps
its own `fact_table` / `metadata` / `dataset_metadata` triplet. Neither layout
has a dimension table to share or duplicate.

### Option A: one schema per catalog (`main`)

Each catalog contains exactly one schema, holding one fact table and its
companion tables. This is the default layout.

**Advantages**

- **Snapshots are isolated.** DuckLake snapshots are per catalog, so each result
  set has an independent time-travel history. Updating one result set does not
  advance the snapshot version seen by the readers of another.
- **Writes are isolated.** With the file-based DuckDB backend, the catalog file
  is locked at the process level. Separate catalogs let several result sets be
  written in parallel.
- **Routing stays simple.** A connection targets a single schema
  (`USE db.main`), with no schema-selection logic.

**Disadvantages (complexity)**

- **Catalogs multiply.** Each result set is a separate catalog to attach and
  administer.
- **Cross-result-set joins** require attaching several catalogs on the same
  connection.

### Option B: several schemas within a single catalog

Result sets are stored as separate schemas of one catalog (for instance
`predictions.fact_table` and `shapley.fact_table`) and share its backend. A
single shared connection drives all schemas. Each builder or manager qualifies
its tables by its `schema`, and `DuckLakeConnector` creates the schema on first
use.

**Advantages**

- **A single catalog** needs attaching and administering. Cross-schema joins are
  first-class on a single connection. They need no id-resolution step, since
  fact tables carry labels directly.
- **Transactions stay coherent** across schemas.
- **A server-based catalog** (PostgreSQL) pairs naturally with this layout,
  because it supports concurrent readers and writers.

**Disadvantages (complexity)**

- **Snapshots cover the whole catalog**, not the schema. Time travel to a
  specific result set becomes ambiguous, because updating one schema advances
  the catalog version for all of them.
- **With the file-based backend, a single catalog file serializes the writes**
  of all schemas (process-level lock).
- **Schema routing** becomes necessary in the connection and management layer.

#### Nested schemas

Since DuckLake 1.1, a schema can live inside another
(`CREATE SCHEMA db.sales.europe`). A nested schema is passed to the `schema`
argument as its levels joined with a dot (`schema="sales.europe"`). The GraphQL
API developed to serve these datasets follows the same convention. The tables of
a nested schema are qualified level by level
(`"db"."sales"."europe"."fact_table"`). Several consequences follow:

- The dot is reserved as the level separator. A flat schema whose own name
  contains a dot cannot be targeted, and a path with an empty level (`"a..b"`)
  is rejected.
- A nested schema needs an attached catalog. Without it, the first level would
  be read as a catalog name.
- `DuckLakeConnector` and `DuckLakeTablesBuilder` create the missing parent
  levels. The connector does **not** `USE` a nested schema, because DuckDB's
  `USE` only accepts `catalog.schema`. The package qualifies every reference, so
  only unqualified user queries are affected.
- `information_schema`, `duckdb_schemas()` and the internal `ducklake_schema`
  table report only the **last** level of a nested schema (`europe` for both
  `sales.europe` and `hr.europe`). Schemas are therefore resolved by walking
  their parents (`parent_schema_oid` / `parent_schema_id`), never by the name of
  their last level.

### Summary

| Option | Key advantage | Main complexity cost | Status |
| --- | --- | --- | --- |
| A, one schema per catalog | Per-result-set snapshots and locking, simple routing | Catalog proliferation, multi-catalog attach for cross joins | ✅ default |
| B, several schemas per catalog | Single catalog, first-class cross-schema joins, fits a server backend | Catalog-level snapshots, serialized writes on the file backend, schema routing | ✅ supported |

---

## 3. Transactions and recovery

**Every public write operation is one DuckDB transaction.** `update_database`,
`add_columns`, `delete_rows` and `delete_columns` each open a single `BEGIN` /
`COMMIT` block (`BaseSchemaManager._transaction`). They run a `ROLLBACK` on any
exception. A failure mid-operation therefore leaves the schema exactly as it
was. This holds for the fact table, the `metadata` rows and the added columns
alike, because DuckDB rolls DDL back along with DML. The package adds no
application-level transaction machinery. There are no registered operations, no
savepoints and no compensating `rollback_func`.

`use_transaction=False` keeps the same ordered steps but runs them in
autocommit mode. Execution is faster, but a failure then leaves whatever was
already written in place.

**Every write audits its own result, cheaply.** Right before its commit, each
write runs the `BASIC` structural audit of `DatabaseAuditor`. This audit checks
that the three tables exist and that `metadata` describes exactly the fact
table's columns with consistent types. It also checks that the `parent_name`
links form a forest and that the `label_for` declarations are valid. It reads
only the catalog and the small metadata tables, never the fact table. A critical
issue rolls the write back. The `COMPREHENSIVE` level adds the checks that scan
the fact table (primary key uniqueness, code → label dependency, null shares).
It is meant to be run on demand. `audit_level` selects the level run by the
writes, or disables the audit.

**Input errors raise, execution errors roll back.** An invalid request raises
`ValueError`, before or after an automatic rollback. This is the case for a
missing or null primary key, an unknown column, a duplicated key in a batch, a
violated code/label dependency or a malformed filter. An execution failure
(database error) is rolled back too, and `update_database` then returns `False`.

**Post-write maintenance runs after the commit, never inside it.**
`merge_adjacent_files` and `rewrite_data_files` are called once the transaction
has closed. They are optimizations, and a compaction failure must never undo a
successful write.

**Time travel is the recovery mechanism.** No backup file is written, because
DuckLake already persists the full snapshot history. To recover from a bad write
that was itself committed:

```python
recovery = DatabaseRecoveryManager(conn)
print(recovery.list_ducklake_snapshots())  # pick a snapshot_id (author = run_id)
recovery.restore_snapshot(17, run_id="rollback-run-42")
```

`restore_snapshot` copies the result set's tables, as they were at the snapshot
(`SELECT * FROM <table> AT (VERSION => 17)`), into temporary tables. It then
empties and refills the live tables in a single transaction. The restoration is
itself a new snapshot. The states in between remain readable, and the
restoration can be undone the same way. Only rows are restored. A table whose
columns changed since the snapshot is refused, since re-creating it would lose
its DuckLake identity.

The package offers no in-place "repair" strategy. An automatic fix of a
corrupted base destroys data or history without the caller deciding it. This is
the case when rows with nulls are deleted or when the fact table is re-created
to deduplicate it. Time travel, on the other hand, never destroys anything.
Snapshot expiry (`expire_snapshots`) is planned maintenance with an explicit
retention. It is never a side effect of a write, because it is what destroys the
ability to recover.
