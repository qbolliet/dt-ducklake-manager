# Table helpers for pipelines

`dt_ducklake_manager.tables` gathers the few functions every result-producing
step of a pipeline needs around the schema managers: write a result set without
caring whether it already exists, and read what changed in it since the last
run.

Every helper takes an **already-open** DuckDB connection, owned by the caller,
with the DuckLake catalog attached under `catalog_alias`. None of them moves the
connection's current catalog or schema. A schema is named by its path, nested
levels joined with a dot (`schema="sales.europe"`), as everywhere else in the
package.

## Writing a result set: create, then upsert

[`write_dataframe`][dt_ducklake_manager.tables.write_dataframe] builds the
schema on the first call — [`DuckLakeTablesBuilder`][dt_ducklake_manager.schema.DuckLakeTablesBuilder]
writes the `fact_table`, `metadata` and `dataset_metadata` tables — and returns
`True`. On the following calls it upserts by primary key with
[`DatabaseUpdater`][dt_ducklake_manager.operations.DatabaseUpdater] and returns
`False`: rows that are not supplied are left untouched. The choice is made on
the sole existence of the fact table
([`fact_table_exists`][dt_ducklake_manager.tables.fact_table_exists]), so the
same call serves the first run and every incremental one.

```python
import pandas as pd
from dt_ducklake_manager.connection import DuckLakeConnector
from dt_ducklake_manager.tables import write_dataframe

conn = DuckLakeConnector("outputs/catalog.ducklake", "outputs/data/").connect()

batch = pd.DataFrame(
    {"date": ["2026-01-01", "2026-01-01"], "region": ["A", "B"], "score": [0.9, 0.7]}
)
write_dataframe(
    conn,
    batch,
    ["date", "region"],
    catalog_alias="db",
    schema="predictions",
    run_id="run-2026-01-01",
    commit_message="daily predictions",
)  # True: the schema was created

write_dataframe(
    conn,
    batch.assign(score=[0.9, 0.8]),
    ["date", "region"],
    catalog_alias="db",
    schema="predictions",
)  # False: upserted, only region B rewritten
```

Options:

- `categorical_threshold` — maximum number of distinct non-null values for a
  column to be flagged categorical in `metadata` when it is created. Defaults
  to `None` (no column flagged), unlike the schema managers' own default.
- `build_options` / `update_options` — extra keyword arguments forwarded to
  `build_schema` (creation path) or `update_database` (upsert path), e.g.
  `{"cluster_by": ["date"]}` or `{"allow_new_columns": True}`. Pass
  `update_options={"compact_after_update": False}` when writes are batched and
  compaction is better left to an end-of-run or planned
  [maintenance](maintenance.md) pass.
- `run_id` / `commit_message` — recorded on the resulting DuckLake snapshot
  (`author` and `commit_message` of `ducklake_snapshots()`), on both paths;
  they take precedence over the same keys in the option mappings.
- `label` — prefix of the log lines and error messages (a dataset name, a
  vintage…).

Each call is one DuckLake transaction, hence at least one snapshot and one
Parquet file. Batching rows into fewer, larger calls keeps the catalog small. A
failed update raises `ValueError` and leaves the schema as it was (see
[Transactions and recovery](architecture.md#3-transactions-and-recovery)).

### Telling an effective write from a no-op

An upsert only rewrites the rows whose values actually change, but it still
commits a snapshot.
[`write_dataframe_with_report`][dt_ducklake_manager.tables.write_dataframe_with_report]
performs the same write and returns a
[`WriteResult`][dt_ducklake_manager.tables.WriteResult] carrying the
[`OperationReport`][dt_ducklake_manager.reporting.OperationReport] of the
operation; `rows_changed` (`rows_inserted + rows_updated`) is `0` for an upsert
of unchanged values.

```python
from dt_ducklake_manager.tables import write_dataframe_with_report

result = write_dataframe_with_report(
    conn, batch, ["date", "region"], catalog_alias="db", schema="predictions"
)
result.created, result.rows_changed  # (False, 0)
result.report.snapshot_before, result.report.snapshot_after
```

## Recomputing only what changed

A downstream step (an aggregation, a serving table…) can skip its work when its
input did not change, or recompute only the touched part.
[`changes_since`][dt_ducklake_manager.tables.changes_since] reads DuckLake's
change feed (`ducklake_table_changes`) between a **watermark** — the last
snapshot the step processed, which the step stores itself — and the current
snapshot, and returns a [`TableChanges`][dt_ducklake_manager.tables.TableChanges]:

| Field | Meaning |
| --- | --- |
| `rows_inserted`, `rows_updated`, `rows_deleted` | row counts by change type; `modified` is `True` when any is positive |
| `min_time_period` | smallest value of `time_column` among the touched rows (before and after an update, and deleted rows), `None` when no `time_column` is given |
| `changed_keys` | distinct tuples of `key_columns` among the touched rows, `None` when no key column is given |
| `current_snapshot` | the upper bound read: the step's next watermark |

```python
from dt_ducklake_manager.tables import changes_since, current_snapshot

pinned = current_snapshot(conn, "db")
changes = changes_since(
    conn,
    "db",
    "predictions",
    watermark,
    time_column="date",
    key_columns=["region"],
    until_snapshot=pinned,
)
if changes.modified:
    recompute(since=changes.min_time_period, regions=changes.changed_keys)
    save_watermark(changes.current_snapshot)
```

Rules worth knowing:

- **First run.** `since_snapshot=None` counts every row present at the upper
  bound as inserted; with `key_columns`, every distinct tuple of the table is
  returned, so choose coarse columns (a vintage, a period), never the primary
  key of a large table.
- **Pinned reads.** Read [`current_snapshot`][dt_ducklake_manager.tables.current_snapshot]
  once at the start of the step, read the inputs `AT (VERSION => pinned)` and
  pass `until_snapshot=pinned`: the step computes on, and records as its
  watermark, exactly the same state while another process keeps writing.
- **Metadata-only snapshots** (an upsert whose rows were all unchanged) count
  as no change.
- **Columns** given in `time_column` and `key_columns` are matched
  case-insensitively and reported in the table's own spelling. A missing key
  column raises `ValueError`; a missing time column yields `min_time_period =
  None`.
- **A missing table** yields no change (and an empty `changed_keys` when key
  columns were requested).
- **Expired snapshots.** Once `ducklake_expire_snapshots` has removed the
  snapshots following the watermark, the changes can no longer be known:
  `changes_since` raises `ValueError`, and the step must recompute everything,
  then restart from `changes_since(..., None)`. A watermark ahead of the
  catalog raises `ValueError` too. Snapshot expiry is therefore planned
  maintenance whose retention must exceed the longest interval between two
  runs of any downstream step (see [Storage lifecycle and
  maintenance](maintenance.md)).
