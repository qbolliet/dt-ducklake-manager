# Table helpers for pipelines

`dt_ducklake_manager.tables` gathers the few functions that every
result-producing pipeline step needs on top of the schema managers. They let you
write a result set without caring whether it already exists, and read what
changed in it since the last run.

Every helper takes an **already-open** DuckDB connection, owned by the caller,
with the DuckLake catalog attached under `catalog_alias`. None of them changes
the connection's current catalog or schema. A schema is named by its path, whose
nested levels are joined with a dot (`schema="sales.europe"`), as everywhere
else in the package.

## Writing a result set

[`write_dataframe`][dt_ducklake_manager.tables.write_dataframe] builds the
schema on the first call and returns `True`.
[`DuckLakeTablesBuilder`][dt_ducklake_manager.schema.DuckLakeTablesBuilder] then
writes the `fact_table`, `metadata` and `dataset_metadata` tables. On the
following calls, the function upserts by primary key with
[`DatabaseUpdater`][dt_ducklake_manager.operations.DatabaseUpdater] and returns
`False`. Rows missing from the batch are left untouched. The choice depends only
on the existence of the fact table
([`fact_table_exists`][dt_ducklake_manager.tables.fact_table_exists]). The same
call therefore serves the first run as well as every incremental one.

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

The function accepts the following options:

- `categorical_threshold` sets the maximum number of distinct non-null values
  for a column to be flagged categorical in `metadata` when it is created. It
  defaults to `None` (no column flagged), unlike the schema managers' own
  default.
- `build_options` and `update_options` forward extra keyword arguments to
  `build_schema` (creation) or to `update_database` (upsert), for instance
  `{"cluster_by": ["date"]}` or `{"allow_new_columns": True}`. The upsert does
  not compact files by default. Pass
  `update_options={"compact_after_update": True}` to compact after every write.
  When writes are batched, compaction is better left to a single
  [maintenance](maintenance.md) pass, at the end of the run or during planned maintenance.
- `run_id` and `commit_message` are recorded on the resulting DuckLake snapshot
  (`author` and `commit_message` of `ducklake_snapshots()`), on creation as well
  as on upsert. They take precedence over the same keys in the option mappings.
- `label` prefixes the log lines and error messages. It lets you give a dataset
  name, a vintage…

Each call is one DuckLake transaction, and thus creates at least one snapshot
and one Parquet file. Batching operations into fewer, larger calls keeps the catalog small. A
failed update raises `ValueError` and leaves the schema unchanged (see
[Transactions and recovery](architecture.md#3-transactions-and-recovery)).

### Telling an effective write from a no-op

An upsert only rewrites the rows whose values actually change, but it still
creates a snapshot.
[`write_dataframe_with_report`][dt_ducklake_manager.tables.write_dataframe_with_report]
performs the same write and returns a
[`WriteResult`][dt_ducklake_manager.tables.WriteResult]. This result carries the
[`OperationReport`][dt_ducklake_manager.reporting.OperationReport] of the
operation. `rows_changed` (`rows_inserted + rows_updated`) is `0` for an upsert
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

A step downstream of the database (an aggregation, a serving table…) can skip
its work when its input did not change, or recompute only the touched part.
[`changes_since`][dt_ducklake_manager.tables.changes_since] reads DuckLake's
change feed (`ducklake_table_changes`) between a **watermark** and the current
snapshot. The watermark is the last snapshot the step processed, which the step
stores itself. The function returns a
[`TableChanges`][dt_ducklake_manager.tables.TableChanges]:

| Field | Meaning |
| --- | --- |
| `rows_inserted`, `rows_updated`, `rows_deleted` | Row counts by change type. `modified` is `True` as soon as one of them is positive. |
| `min_time_period` | Smallest value of `time_column` among the touched rows (before and after an update, as well as deleted rows). It is `None` when no `time_column` is given. |
| `changed_keys` | Distinct tuples of `key_columns` among the touched rows. It is `None` when no key column is given. |
| `current_snapshot` | Upper bound read, which becomes the step's next watermark |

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

A few rules are worth knowing:

- **On the first run**, `since_snapshot=None` counts every row present at the
  upper bound as inserted. With `key_columns`, every distinct tuple of the table
  is returned. Choose coarse columns (a vintage, a period), never the primary
  key of a large table.
- **To pin the read**, read
  [`current_snapshot`][dt_ducklake_manager.tables.current_snapshot] once at the
  start of the step. Then read the inputs `AT (VERSION => pinned)` and pass
  `until_snapshot=pinned`. The step thus computes on the exact state it records
  as its watermark, even while another process keeps writing.
- **Snapshots that only touch metadata** (an upsert whose rows were all
  unchanged) count as no change.
- **The columns** given in `time_column` and `key_columns` are matched
  case-insensitively and reported in the table's own spelling. A missing key
  column raises `ValueError`. A missing time column yields
  `min_time_period = None`.
- **A missing table** yields no change, and an empty `changed_keys` when key
  columns are requested.
- **Once snapshots have expired**, the changes can no longer be known. As soon
  as `ducklake_expire_snapshots` has removed the snapshots following the
  watermark, `changes_since` raises `ValueError`. The step must then recompute
  everything and restart from `changes_since(..., None)`. A watermark ahead of
  the catalog raises `ValueError` too. Snapshot expiry is therefore planned
  maintenance. Its retention must exceed the longest interval between two runs
  of any downstream step (see
  [Storage lifecycle and maintenance](maintenance.md)).
