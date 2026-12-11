# Storage lifecycle and maintenance

DuckLake's Parquet files are immutable. Every `UPDATE`, `DELETE` or schema change
produces new files rather than rewriting the existing ones. Old files stay
referenced by prior snapshots (time travel). Left alone, small files and delete
markers accumulate and degrade read performance. This page explains the physical
model and the operations available. It tells when to run each of them and how
to read what an operation actually did.

## Copy-on-write and delete files

An `UPDATE` of 5,000 rows on a 20,000-row file leaves three files on disk:

- a new 5,000-row data file, carrying the internal id of each row
- a `…-delete.parquet` delete file, naming 5,000 positions in the *old* file
- the old file, intact, which the snapshot preceding the update still references

A raw listing of the data directory (`read_parquet('**/*.parquet')`) then shows
30,000 rows across three files from different snapshots. **This artifact comes
from reading the directory directly** and signals no data problem. The
DuckLake-aware logical view (`SELECT * FROM catalog.schema.table`) is correct at
every instant.

A `DELETE` that removes *every* row of a file behaves differently. It creates no
delete file at all and simply drops the file from the current snapshot
(`delete_file_count = 0` after a `DELETE FROM t` with no `WHERE` clause).

## Data inlining

Data inlining is active by default. A small `INSERT` produces **no** Parquet
file, because the rows are stored in the catalog itself
(`{inlined_insert=[1]}` in the resulting snapshot). The `ATTACH` option
`DATA_INLINING_ROW_LIMIT` controls this behaviour. The value `0` disables it
entirely, which is useful for tests that inspect files directly. You can also
set the limit later with `set_option('data_inlining_row_limit', n)`.
[`DuckLakeMaintenance.flush_inlined_data`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.flush_inlined_data]
writes inlined rows out to Parquet files and reports
`(schema, table, rows_flushed)` for each table.

The following policy is recommended:

- `0` for the initial build, so that every row lands in Parquet immediately
- a few thousand rows during incremental updates
- a flush during planned maintenance, before any process reads the data files
  directly

## Available operations

| Operation | Effect | When | Risk |
|---|---|---|---|
| [`rewrite_data_files(delete_threshold)`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.rewrite_data_files] | Rewrites the files whose deleted-row share exceeds the threshold. **Without an explicit threshold, the operation does nothing**, even at 25% deletions. | After every update or delete (`delete_threshold` between 0.1 and 0.3) | None, since old files stay readable through time travel |
| [`merge_files(max_file_size)`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.merge_files] | Merges adjacent files into files of at most `max_file_size` bytes (the catalog's `target_file_size` by default), **sorted by the table's `SORTED BY` key**. Files carrying deletions are skipped and must be rewritten first. `min_file_size` is a **lower** bound. Files *smaller* than it are left out of the merge, so it is not set by default. `newer_than` and `older_than` restrict the merge to the files of a snapshot time window (incremental compaction). | After a write or a series of writes (through `compact`), and after `recluster` | None |
| [`flush_inlined_data`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.flush_inlined_data] | Writes inlined catalog rows out to Parquet | During planned maintenance, or before reading files directly | None |
| [`set_sorted_by` / `reset_sorted_by`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.set_sorted_by] | Sets or removes the DuckLake sort key. Prefer `update_cluster_by`, which keeps `dataset_metadata.cluster_by` in sync. | To change the physical sort order | None, since only future writes and merges are affected |
| [`recluster()`][dt_ducklake_manager.maintenance.policy.DuckLakeMaintenance.recluster] | Rewrites the whole table sorted by `cluster_by`, realigning `SORTED BY` on it if needed | When file-range overlap degrades pruning (see [Recluster and the overlap indicator](#recluster-and-the-overlap-indicator)), typically after N updates | Full rewrite. Storage doubles until cleanup. |
| [`set_partitioned_by` / `repartition`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.repartition] | Changes the partition keys, for future writes only or with a rewrite | When the filter strategy changes on a very-low-cardinality column (see [Partitioning](#partitioning)) | `repartition` rewrites the whole table, like `recluster` |
| [`expire_snapshots(older_than_days)`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.expire_snapshots] | Makes snapshots older than the cutoff unreachable | **Planned maintenance only**, with an explicit retention | **Destroys time travel** beyond the retention |
| [`cleanup_files`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.cleanup_files] | Deletes the files no live snapshot references | After `expire_snapshots`. It is the only step that actually frees disk space. | Irreversible |
| [`delete_orphaned_files`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.delete_orphaned_files] | Deletes the files under `data_path` that the catalog does not know | After an incident (interrupted transaction, manual file copy). Always run a `dry_run` first. | Irreversible |

## The rewrite → merge → expire → cleanup cycle

*Rewriting* (rewrite, merge, flush) can follow every write and is always safe,
because old files stay reachable through time travel. *Expiry* and *cleanup*
only happen in planned maintenance, because they are what actually destroys
recoverability and frees space.

The write operations (`DatabaseUpdater.update_database`,
`DatabaseUpdater.add_columns`, `DatabaseUpdater.update_value_labels`,
`DatabaseDeleter.delete_rows`) can run the safe half of this cycle right after
their own commit, through
[`DuckLakeMaintenance.compact`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.compact].
This method runs `rewrite_data_files`, then `merge_files` up to the catalog's
`target_file_size`. The order matters, because the merge skips files carrying
deletions. The compaction only runs with `compact_after_update=True`. The
default is `False`, so that a burst of writes does not pay one compaction per
call. Compacting once at the end is then the better choice. On a connection with
no DuckLake catalog attached (in-memory tests), the compaction does not run.

The write operations never call `expire_snapshots`, `cleanup_files` or
`delete_orphaned_files`. Only a deliberate, policy-driven call to `maintain`
triggers them.

### Incremental compaction

On a large table, a manager built with `compaction_window=timedelta(days=7)`
(`DatabaseUpdater`, `DatabaseDeleter`) bounds the post-write merge to the files
written by the snapshots of the last seven days (`merge_files(newer_than=…)`).
Older files are left to planned maintenance.
`MaintenancePolicy(max_compacted_files=…)` bounds the number of operations run
by each rewrite and each merge of a maintenance run. Each operation produces one
file, so this bound caps the memory used.

## Recluster and the overlap indicator

DuckLake prunes files using per-file min/max statistics on the `cluster_by`
columns (`ducklake_file_column_stats`, surfaced as `Total Files Read` in
`EXPLAIN ANALYZE`). It then relies on Parquet row-group statistics inside each
file. Both only help when the data is physically grouped by those columns.
`cluster_by` is the table's `SORTED BY` key, so DuckLake sorts every `INSERT`
and every merge by it. Each batch is however only sorted *within itself*, not
into the table's global order. The rows rewritten by an `UPDATE` are only sorted
at the next merge. File ranges therefore progressively overlap.

[`storage_report()`][dt_ducklake_manager.maintenance.policy.DuckLakeMaintenance.storage_report]
measures `overlap_ratio`. This indicator gives the share of active, non-empty
files whose `[min, max]` range on the first `cluster_by` column overlaps another
file's range. The inequalities are strict. Two files that merely share a
boundary value do not overlap, whereas two identical ranges do. This indicator
decides whether
[`recluster`][dt_ducklake_manager.maintenance.policy.DuckLakeMaintenance.recluster]
is worth its cost. The recluster rewrites the whole table in a single
transaction (`CREATE TEMP TABLE … AS SELECT *`, `DELETE FROM table`, then
`INSERT … SELECT` sorted by DuckLake on `SORTED BY`). The insert runs with
`threads = 1` so that the files come out disjoint and monotone rather than
interleaved. Storage temporarily doubles, until `expire_snapshots` then
`cleanup_files` release the previous files.

**Recluster only matters beyond a few million rows.** File-level pruning only
starts once the table spans several files, that is beyond roughly 5.5 million
rows. Even with the target forced down to 2 MB (25 files after 10 updates),
dashboard queries stayed between 13 and 36 ms, whether they read 1 file or 25.
Below a few million rows, leave `recluster=False` and let
`storage_report().overlap_ratio` grow, as it is harmless.

## Partitioning

Partitioning complements the physical sort on `cluster_by` without replacing
it. DuckLake writes one directory per partition value. Partitioning therefore
only pays off on a column of **very low cardinality** that nearly every query
filters on (a model version or a year, for instance). On any other column, it
multiplies small files. The build accepts `partition_by`. On an existing table,
use the following methods:

```python
maintenance.set_partitioned_by("fact_table", partition_by=["model_version"])
maintenance.reset_partitioned_by("fact_table")  # future writes only
maintenance.repartition("fact_table", partition_by=["year(date)"])  # + rewrite
```

`set_partitioned_by` and `reset_partitioned_by` only affect the files written
afterwards. `repartition` resets the keys and applies the new ones. It then
rewrites and merges the existing files so that they adopt the new layout, unless
`run_maintenance=False`. This full rewrite has the same storage cost as
`recluster`. Partition expressions are passed as is (`'country'`, `'year(ts)'`,
`'month(ts)'`, `'bucket(8, user_id)'`).

## `MaintenancePolicy` and `maintain`

[`MaintenancePolicy`][dt_ducklake_manager.maintenance.policy.MaintenancePolicy]
groups every threshold that decides which maintenance steps are worth running.
Every destructive or costly behaviour must be explicitly opted into. By default,
nothing expires, nothing is deleted and the table is never reclustered.

| Field | Default | Meaning |
|---|---|---|
| `delete_threshold` | `0.1` | Threshold passed to `rewrite_data_files` |
| `min_file_size_bytes` | `100_000_000` | Size below which a data file counts as "small". It only decides whether the merge step runs. The merge itself goes up to the catalog's `target_file_size`. |
| `max_small_files` | `10` | `merge_files` runs when the number of small files exceeds this value |
| `flush_inlined` | `True` | Flushes inlined rows when some exist |
| `max_overlap_ratio` | `0.5` | `recluster` runs when `overlap_ratio` exceeds this value (and `recluster=True`) |
| `recluster` | `False` | Allows the recluster step, which rewrites the whole table |
| `retention_days` | `None` | Snapshot retention for expiry and cleanup. With `None`, nothing ever expires. |
| `delete_orphaned` | `False` | Allows `delete_orphaned_files` |
| `dry_run` | `False` | Logs what would run without changing anything |

[`DuckLakeMaintenance.maintain(policy)`][dt_ducklake_manager.maintenance.policy.DuckLakeMaintenance.maintain]
reads a fresh `storage_report()`, then considers each step in order (flush →
rewrite → merge → recluster → expire → cleanup → delete_orphaned). It only runs
a step when its own indicator justifies it under the policy:

| Step | Runs when |
|---|---|
| flush | `flush_inlined` is true and inlined rows remain to be written |
| rewrite | at least one delete file exists (DuckLake applies `delete_threshold` per file) |
| merge | `small_file_count > max_small_files` |
| recluster | `recluster=True` and `overlap_ratio > max_overlap_ratio` |
| expire, then cleanup | `retention_days is not None` |
| delete_orphaned | `delete_orphaned=True` |

A skipped step is logged explicitly with its reason (for instance
`"recluster skipped — overlap 0.12 <= max_overlap_ratio 0.5"`). It is also
flagged `<step>_skipped` in the resulting `OperationReport.maintenance`. Under
`dry_run=True`, the modifying steps (flush, rewrite, merge, recluster) are only
logged as "would run". Expire, cleanup and delete_orphaned are called with their
own `dry_run=True`, which only lists candidates. No step is fatal. A failure is
logged and added to `report.warnings`, and the remaining steps still run.

There is no `full_maintenance` shortcut. Planned maintenance always goes through
an explicit policy:

```python
maintenance.maintain(MaintenancePolicy(retention_days=30))
```

## Scenarios

### After a large update

If the write ran with `compact_after_update=True`, it already ran `compact()`
(rewrite, then merge) right after its commit. Otherwise, run
`maintenance.compact()` once the series of writes is over. `storage_report()`
then tells you whether it is worth going further:

```python
report = maintenance.storage_report()
print(report.summary())
```

### After a massive deletion

Call `delete_rows(..., compact_after_update=True)` to rewrite and merge the
files right after the deletion, or run `compact` afterwards. If the deletion
also emptied every value of some columns, `delete_rows` drops them automatically
(`perform_cleanup`, which follows `auto_cleanup` by default). Then check
`report.columns_dropped`.

### After N updates

File ranges end up overlapping. A recluster realigns them when the overlap gets
too high:

```python
report = maintenance.storage_report()
if report.overlap_ratio is not None and report.overlap_ratio > 0.5:
    maintenance.maintain(MaintenancePolicy(recluster=True))
```

### Freeing disk space

Only `cleanup_files` actually frees space, and it only makes sense after
`expire_snapshots`. Both belong to planned maintenance only, with an explicit
retention:

```python
maintenance.maintain(MaintenancePolicy(retention_days=30))
```

### After an interrupted transaction

Review the candidates before deleting anything:

```python
candidates = maintenance.delete_orphaned_files(dry_run=True)
# review the candidates, then:
maintenance.delete_orphaned_files(dry_run=False)
```

### Finding the run behind a given state

```python
recovery = DatabaseRecoveryManager(conn)
print(
    recovery.list_ducklake_snapshots()
)  # snapshot_id, author (run_id), commit_message, commit_extra_info, ...
```

The [Traceability of runs](schema.md#traceability-of-runs) section explains how
`run_id` and `commit_message` land on a snapshot.

### Reading or restoring a past state

DuckLake time travel lets you read a past state or return to it:

```python
# Read a past state on the connection already open
at = DuckLakeConnector(catalog_path, data_path, snapshot_version=17).at_clause()
conn.execute(f"SELECT * FROM fact_table {at}")

# Restore the result set to that state (a new, authored snapshot)
DatabaseRecoveryManager(conn).restore_snapshot(17, run_id="rollback-run-42")
```

With the file-based DuckDB backend, a snapshot connection
(`DuckLakeConnector(..., snapshot_version=17).connect()`) cannot coexist with an
already-open connection to the same catalog, because the catalog file is locked
at the process level. On an open connection, use the `AT (VERSION => n)` clause
built by `DuckLakeConnector.at_clause`. `restore_snapshot` copies the rows of
each table, as they were at the snapshot, into temporary tables. It then empties
and refills the live tables in one transaction. A table whose columns changed
since the snapshot is refused. Read it with the `AT` clause instead.

### Explicit broadcast of a partial-key column

`add_columns` never spreads a value carried by a partial key (for instance
`(region, product)`) over a fact table keyed by a fuller key (for instance
`(date, region, product)`). The [Result-set granularity](architecture.md#1-result-set-granularity)
section explains why. To broadcast a value deliberately, join it to the existing
key combinations:

```python
keys = updater.get_key_combinations(["region", "product"])
df_partial = keys.to_polars().join(df_score, on=["region", "product"])
updater.add_columns(df_partial)
```

## Reading an `OperationReport`

Every write (`build_schema`, `update_database`, `add_columns`, `delete_rows`,
`delete_columns`) and every maintenance call (`recluster`, `maintain`) returns
or exposes an [`OperationReport`][dt_ducklake_manager.reporting.OperationReport].
This report is built from DuckLake's own introspection functions
(`ducklake_table_info`, `ducklake_snapshots`, `ducklake_table_changes`) and is
never estimated in Python. The underlying counters show zeros explicitly rather
than omitting them. The one-line `summary()` only shows non-trivial deltas:

```python
report = updater.last_report
print(report.summary())
# update main [run-42]: +1240 rows, ~380 updated, +2 columns (score, rank),
# 3 -> 2 files (48.2 -> 31.7 MB), snapshot 17 -> 18, 4.1s
```

The main fields are the following:

- `rows_inserted`, `rows_updated` and `rows_deleted`, from
  `ducklake_table_changes`
- `columns_added` and `columns_dropped`
- `snapshot_before` and `snapshot_after`, `files_before` and `files_after`,
  `bytes_before` and `bytes_after`
- `maintenance`, which holds the counters of the post-write compaction or of
  `maintain`'s steps
- `warnings`, which lists the non-fatal issues met during the operation

`to_dict()` gives a JSON-serializable form of it for logging pipelines.

## Reading a `StorageReport`

[`StorageReport`][dt_ducklake_manager.maintenance.policy.StorageReport],
returned by `storage_report()`, provides the measurements `maintain` bases its
decisions on. It holds `file_count`, `total_bytes`, `delete_file_count`,
`delete_ratio`, `small_file_count`, `inlined_rows` and `has_inlined_data`,
`snapshot_count` and `oldest_snapshot_age_days`, as well as `overlap_ratio` and
`cluster_column`. When a field cannot be measured (no real DuckLake catalog
attached, unknown table), it takes its "nothing to do" value rather than
raising.

```python
report = maintenance.storage_report()
print(report.summary())
# storage main.fact_table: 3 files (2.4 MB), 0 delete files (0.0%),
# 3 small files, 0 inlined rows, 12 snapshots (oldest 4.2 days), overlap 0.67 on date
```
