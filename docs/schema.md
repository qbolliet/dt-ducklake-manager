# Schema and data model

Each result set lives in one DuckLake **schema** made of
exactly three tables. A catalog can hold several such schemas. The
[Architecture & trade-offs](architecture.md) page explains how they relate to
each other and to the catalog. This page describes what a schema contains and
how to read each of its parts.

![Scheme for table storage](assets/schema_bdd.png)

## The three tables

### `fact_table`

The fact table holds the observations, with one column per variable at its
natural SQL width (see [Types](#types)). The schema contains no dimension table
and no synthetic code. A categorical column stores its label directly
(`"Île-de-France"`, not an integer id). Parquet dictionary-encoding already
absorbs the storage cost of the repeated labels, so an id would bring nothing.

The table has three properties:

- It is deduplicated on the primary keys at build time.
- DuckLake **sorts** it on `dataset_metadata.cluster_by`, declared as its
  `SORTED BY` key (see
  [`cluster_by` and physical sort order](#cluster_by-and-physical-sort-order)).
- It can be Hive-partitioned on very-low-cardinality columns that queries
  systematically filter on (year, country). This partitioning must never
  produce files under about 100 MB.

### `metadata`

The `metadata` table holds one row per `fact_table` column.

| Column | Type | Nullable | Role |
|---|---|---|---|
| `name` | VARCHAR | no | Technical column name |
| `label` | VARCHAR | no | Display label (defaults to `name`) |
| `sql_type` | VARCHAR | no | **Physical** DuckDB type of the stored column, parameters included (`BIGINT`, `DOUBLE`, `DECIMAL(10,2)`, …). It drives the front end's choice of chart by type (see [Types](#types)). |
| `is_primary_key` | BOOLEAN | no | Tells whether the column is part of the logical key (deduplication, upsert) |
| `is_categorical` | BOOLEAN | no | **Pure UI metadata.** It tells that the column is filtered through a select menu and can be a `groupBy`. It never drives a storage decision. |
| `parent_name` | VARCHAR | yes | Parent column in a column hierarchy (see below) |
| `label_for` | VARCHAR | yes | Set on a **label column**. It names the code column whose labels it carries (see [Codes and value labels](#codes-and-value-labels)). |
| `unit` | VARCHAR | yes | Axis and tooltip suffix (`"€"`, `"%"`, `"MW"`) |
| `display_format` | VARCHAR | yes | d3-format string (`",.2f"`, `".0%"`) |
| `family` | VARCHAR | yes | Thematic grouping of variables in menus |
| `description` | VARCHAR | yes | Contextual help text |
| `default_aggregation` | VARCHAR | yes | One of `SUM`, `AVG`, `MIN`, `MAX`, `COUNT`, `MEDIAN` and `MODE`, validated on write |

The five columns marked "no" (`name`, `label`, `sql_type`, `is_categorical`,
`is_primary_key`) are declared `NOT NULL` in the `CREATE TABLE`, and DuckLake
enforces this constraint. `is_categorical` and `is_primary_key` default to
`FALSE`. The label is mandatory, so `update_column_metadata(column, label=None)`
raises `ValueError` if no label is given. The other UI fields remain clearable
with `None`.

`metadata` forms **the contract between the database and the interface**.
Everything the interface needs to query and represent the data lives here (label, type,
categorical status, hierarchy, unit, format, family, default aggregation). None
of it is deduced from the data at query time.

`label` and `label_for` do not overlap. `label` is the label **of the column
itself**, displayed for instance as a header ("NC8 code"). `label_for` names the
column whose **per-value** labels this column carries (code `"01012100"` is
labelled "Chevaux reproducteurs de race pure"). It thus links a code column to
its label column (see [Codes and value labels](#codes-and-value-labels)).

A later batch can conflict with the table on a type, for instance an update
carrying `Int32` where `BIGINT` is stored. The conflict is resolved on the SQL
type ranking `BOOLEAN < TINYINT < SMALLINT < INTEGER < BIGINT < FLOAT < DOUBLE <
VARCHAR`, keeping the greater width. A batch of `Int32` therefore never narrows
a stored `BIGINT` (`resolve_sql_type_conflict`). When a column is widened,
`sql_type` is rewritten with the type read back from the table after the
`ALTER`, like everywhere else (see [Types](#types)). Types outside this ranking
(`DECIMAL`, temporal types, `BLOB`) are never widened and the stored type is
kept.

### `dataset_metadata`

The `dataset_metadata` table holds one row per schema.

| Column | Type | Role |
|---|---|---|
| `label` | VARCHAR | Title of the result set |
| `description` | VARCHAR | Subtitle or description |
| `source` | VARCHAR | Provenance (model, pipeline) |
| `updated_at` | TIMESTAMP | Date of the last successful write (build, update, column add or drop), **in UTC** |
| `schema_version` | INTEGER | Always `1` for now and reserved for a future migration |
| `cluster_by` | VARCHAR | JSON list of the physical sort columns (see below) |

`updated_at` and `schema_version` are always populated. The other fields come
from optional builder arguments (`dataset_label`, `dataset_description`,
`dataset_source`).

`updated_at` is **in UTC**. The column is a `TIMESTAMP` with no time zone, so
the value is stored as a naive UTC datetime, with no `tzinfo`. A consumer that
serializes it must mark it as UTC (suffix `Z`) and must not treat it as local
time.

## Categorical status

`is_categorical` picks the filter widget. A categorical column is filtered
through a select menu, the other columns through a search field. The interface
reads the modalities of a categorical column with a plain `SELECT DISTINCT` on
the fact table, with search and a limit. This query is cheap on a
dictionary-encoded column. The label of a modality equals its value
(`label = value`), **except** for a code column that has a label column of its
own (see [Codes and value labels](#codes-and-value-labels)). There, `value` is
the code and `label` is its label.

The flag is **inferred exactly once**, when the column is created:

- At `build_schema` time, it depends on the number of non-null distinct values
  of a textual column, compared with `categorical_threshold`.
  `categorical_overrides` forces it column by column.
- For a column added later, through `allow_new_columns=True` on
  `update_database` or through `add_columns`, it depends on the updater's own
  `categorical_threshold`.

No later write **recomputes** it. An update or a deletion that changes the
number of modalities does not touch it. This choice is deliberate. The boolean
only chooses a UI widget, and a status that flipped with every batch would make
the interface unstable for no benefit. To correct it explicitly, for instance to
replace a column's search field with a select menu, use:

```python
manager.update_column_metadata("region", is_categorical=True)
```

A column that belongs to a hierarchy is always categorical, and
`is_categorical=False` is refused for it. Declaring a hierarchy link forces
`is_categorical=True` on both ends of the link, with a warning, if either was
not already categorical.

The UI fields (`label`, `parent_name`, `unit`, `display_format`, `family`,
`description`, `default_aggregation`) and `is_categorical` belong to the
metadata producer. A data update never overwrites them. They are corrected on an
existing column with `update_column_metadata(column, **fields)`.

## Column hierarchies and the `NULL` convention

A hierarchy (which can be used in a group-options menu, a selection tree, etc.) is **a chain of
`fact_table` columns**, declared through `metadata.parent_name`. For example,
the parent of `commune` is `departement`, whose own parent is `region`. There is
no depth limit. The hierarchy of *values* is already in the fact table, and
`SELECT DISTINCT region, departement, commune` gives the full tree.

Declare a hierarchy at build time:

```python
builder = DuckLakeTablesBuilder(
    df,
    primary_keys=["date", "commune"],
    hierarchies={"commune": "departement", "departement": "region"},
    connection=connection,
)
```

You can also declare it per column with
`column_metadata={"commune": {"parent_name": "departement"}}`. Both sources must
agree where they overlap. On an existing schema,
`update_column_metadata("commune", parent_name="departement")` adds or corrects
a link.

Three invariants are validated at write time:

1. The parent column exists.
2. The graph of `parent_name` pointers is a forest, with no cycle and at most
   one parent per column. `validate_hierarchy_forest` checks it.
3. Every column of a hierarchy is categorical.

In an **irregular tree**, whose leaves sit at different depths, the missing
levels are `NULL`. The tree builder stops at the first `NULL` level, and the API
ignores `NULL` in the `DISTINCT`. The value of the level above is never repeated
to fill a hole.

`get_column_hierarchies(conn, schema)` is the reference implementation for API
layers. It returns the reconstructed root-to-leaf chains (one list per leaf
column) rather than the raw per-column `parent_name` pointers.

## Codes and value labels

Some columns carry a **business code** that must be returned verbatim (a
tariff-nomenclature code, an INSEE code, an ISO country code) and that should
also display a human-readable **label**. The code and the label are **two
`fact_table` columns**. The link is declared in `metadata.label_for`. The label
column carries it and points at the code column. The following example shows an
`nc6` → `nc8` customs-nomenclature hierarchy, with `nc8` labelled in French and
English.

| `name` | `parent_name` | `label_for` |
|---|---|---|
| `nc6` | `NULL` | `NULL` |
| `nc8` | `nc6` | `NULL` |
| `nc8_libelle_fr` | `NULL` | `nc8` |
| `nc8_libelle_en` | `NULL` | `nc8` |

The pointer sits on the label column rather than the code column, for two
reasons. First, it has the same shape as `parent_name`, since the child points
at its target, which allows the same validation and the same cascade on
deletion. Second, one code can have **several** label columns (in several
languages, with a short or long form, etc.) without any schema change. Each level of a code hierarchy carries
its own labels, and the hierarchy relates the codes to one another.

Declare a code/label pair at build time:

```python
builder = DuckLakeTablesBuilder(
    df,
    primary_keys=["date", "nc8"],
    hierarchies={"nc8": "nc6"},
    value_labels={"nc8_libelle_fr": "nc8", "nc8_libelle_en": "nc8"},
    connection=connection,
)
builder.build_schema(
    column_metadata={"nc8_libelle_fr": {"label": "Libellé NC8 (FR)"}},
)
```

You can also declare it per column with
`column_metadata={"nc8_libelle_fr": {"label_for": "nc8"}}`. As with
`hierarchies`, both sources must agree where they overlap. On an existing
schema, `update_column_metadata("nc8_libelle_fr", label_for="nc8")` adds or
corrects a link.

### Invariants and when they are checked

Four invariants are validated on write. Any violation raises `ValueError` and
rolls the transaction back (`ROLLBACK`).

1. The target code column exists in the fact table and differs from the label
   column.
2. Links do not chain. The target is not itself a label column.
3. The label column is a `VARCHAR`, is not part of the primary key and belongs
   to no hierarchy. It has no `parent_name` and is the parent of no other
   column.
4. The label depends functionally on the code (**functional dependency
   code → label**). For every non-`NULL` value of the code, the label column
   carries a **single** value across the whole table, `NULL` included. A code
   with some labelled and some unlabelled rows is therefore invalid. A row whose
   code is `NULL` must have a `NULL` label.

Invariants 1 to 3 are structural (`validate_value_labels`). They are checked
whenever a `label_for` link is declared or changed, that is at `build_schema`
and on `update_column_metadata(column, label_for=...)` against an existing
schema. Invariant 4 (`check_value_label_dependency`) is a data check. It runs in
the following cases:

- at build time, on the deduplicated DataFrame
- on every `update_database`, after the upsert and **inside the transaction**,
  on the codes present in the batch only
- on every `add_columns` call that writes a code or a label column
- on the whole table, when a link is declared on an existing base
  (`update_column_metadata(col, label_for=...)`)
- after `update_value_labels`

The error message lists at most ten faulty codes with their competing labels.

Here are the two queries that check invariant 4:

```sql
SELECT code FROM fact_table WHERE code IS NOT NULL GROUP BY code
HAVING COUNT(DISTINCT libelle) > 1 OR (COUNT(libelle) > 0 AND COUNT(libelle) < COUNT(*));

SELECT COUNT(*) FROM fact_table WHERE code IS NULL AND libelle IS NOT NULL;
```

No constraint applies to `is_categorical`. A code with 10,000 modalities can
stay non-categorical and be filtered through a search field, whose autocomplete
searches both the code and the label. The label column's own categorical status
has no effect on the interface, which hides label columns from variable lists.

### Changing a label

A nomenclature revision that renames a code violates the consistency constraint
between codes and labels if it arrives through an upsert. In that case, the rows
already written indeed keep the old label, while
the rows of the new batch carry the new one. This is exactly what invariant 4
refuses. `update_database` then raises an error that points to
`DatabaseUpdater.update_value_labels(label_column, labels)`, where `labels` is a
`(code, label)` DataFrame. This operation runs a single `UPDATE … FROM` over
every row of the codes given, inside one transaction. It rewrites those rows
copy-on-write, then compacts them, and produces an `OperationReport`
(`operation = 'update_value_labels'`). The displayed label is therefore always
the **current** one. Earlier labels stay readable through DuckLake time travel.
A code that changes *meaning* from one vintage to the next is not a label
change. The producer then folds the vintage into the code, or keeps an ordinary
column with no `label_for`.

### Reading

`SELECT DISTINCT code, label` gives the correspondence table. An aggregate
grouped by code recovers the label with `ANY_VALUE(label)`, which is valid
precisely because of the functional dependency. Filters and joins between result
sets are made on the code, not the label (see
[Architecture & trade-offs](architecture.md#1-result-set-granularity)).
[`get_value_label_columns(conn, schema)`](api/utils/get_value_label_columns.md)
returns, for each code, the sorted list of its label columns. It is the
reference implementation for API layers. It is the counterpart of
`get_column_hierarchies`.

### Storage

Storing a label costs little. It is indeed dictionary-encoded and perfectly
correlated with the code.

## Types

DataFrame (narwhals) types map to SQL types of the same width:

| DataFrame (narwhals) | SQL |
|---|---|
| `Boolean` | `BOOLEAN` |
| `Int8` / `Int16` / `Int32` / `Int64` | `TINYINT` / `SMALLINT` / `INTEGER` / `BIGINT` |
| `UInt8` / `UInt16` / `UInt32` / `UInt64` | `UTINYINT` / `USMALLINT` / `UINTEGER` / `UBIGINT` |
| `Float32` / `Float64` | `FLOAT` / `DOUBLE` |
| `String` / `Categorical` / `Enum` | `VARCHAR` |
| `Decimal` | `DECIMAL(p,s)` |
| `Date` / `Datetime` | `DATE` / `TIMESTAMP` |
| `List` / `Array` / `Struct` | **refused** (see below) |

The package never silently narrows a width. It is up to the producer to supply a
`Float32` (or a narrower integer) when 32 bits are enough for values destined
for charts.

### `sql_type` is the physical type

The table above gives the type **inferred** from the DataFrame, used to declare
the columns. `metadata.sql_type` records the **physical** type instead, read back
from the table (`DESCRIBE`) once the column exists. This read-back happens after
`build_schema`, after `add_columns` or an `update_database` that adds a column,
and after a type widening. The two types differ as soon as a type carries
parameters. A `Decimal(10, 2)` column is recorded as `DECIMAL(10,2)`, not
`DECIMAL`. A consumer can therefore rely on `sql_type` to filter, type and
serialize the column exactly as the table stores it.

### Composite types are refused

`List`, `Array` and `Struct` columns raise a `ValueError` naming the column in
`build_schema`, `add_columns` and `update_database`. The refusal applies to a
new column as well as to a batch targeting an existing one. The error occurs
before anything is written, or with the transaction rolled back if the write has
already started. A nested type has no flat SQL type for `sql_type` to describe,
and a silent fallback to `VARCHAR` would misdescribe the column. The producer
converts the column explicitly before writing it, typically to a JSON string
(`.struct.json_encode()` for a struct, `.list.join(",")` for a list of strings),
or drops it.

### Column names

Any column name is accepted, since identifiers are always quoted. A name outside
`^[a-z_][a-z0-9_]*$` (accents, spaces, capitals, symbols, a leading digit) still
triggers a `WARNING` at creation (`build_schema`, `add_columns`,
`update_database` with a new column). It is not an error, but such names remain
awkward for SQL clients, which must quote them, and for URLs. Prefer
`snake_case` ASCII names and put the display text in `label`.

## Order of modalities

The database stores **no business order** for the modalities of a column. The
interface lists them with a `SELECT DISTINCT`, which sorts them alphabetically.
For an ordinal variable (`Low` < `Medium` < `High`, months, age brackets,
quantiles), that order is wrong. `metadata` has no field to fix it, because the
[`label_for`](#codes-and-value-labels) mechanism already does.

In this case, declare a **sortable code** column whose natural order (numeric,
or zero-padded text) is the business order, declare a **label column** carrying
the text to display, and link the two with `label_for`.

| `severity_rank` (code) | `severity` (label, `label_for = severity_rank`) |
|---|---|
| `1` | `Low` |
| `2` | `Medium` |
| `3` | `High` |

```python
builder = DuckLakeTablesBuilder(
    df,
    primary_keys=["date", "severity_rank"],
    value_labels={"severity": "severity_rank"},
    connection=connection,
)
```

The interface sorts on the code column and displays the label column, so the
menu reads `Low`, `Medium`, `High`. Prefer an integer code. A text code must be
zero-padded (`"01"`, `"02"`, …, `"10"`), since `"10"` sorts before `"2"`. The
functional dependency code → label is checked on every write. A rank can
therefore neither get two labels, nor a label two ranks. To relabel a modality,
use `update_value_labels`. The order lives in the code, so use a sparse code (`10`,
`20`, `30`) from the start to leave room for a later modality.

## `cluster_by` and physical sort order

DuckLake has no index. File pruning relies entirely on per-file column
statistics (`min`/`max`, exposed by `ducklake_file_column_stats`) and on Parquet
row-group statistics. Both only help when the data is physically grouped.
`cluster_by` (`dataset_metadata.cluster_by`, a JSON list) names the columns the
fact table is sorted by. By default, these are the primary keys in their
declared order (most selective first).

`cluster_by` is declared to DuckLake as the table's sort key
(`CREATE TABLE … SORTED BY`, then `ALTER TABLE … SET SORTED BY` through
`update_cluster_by`). DuckLake applies it itself to the build, to every later
`INSERT` and to every merge of the post-write compaction. `update_cluster_by`
changes both `dataset_metadata.cluster_by` and the `SORTED BY` key, in one
transaction. Dropping a sort column (`delete_columns`) first removes it from the
sort key, since DuckLake refuses to drop a column of the sort key. A plain DuckDB
connection (in-memory tests) has no `SORTED BY`, and `cluster_by` is only
recorded there.

Successive updates degrade this ordering. Each batch is sorted *within itself*,
but not into the table's global order. The rows rewritten by an `UPDATE` are
only sorted at the next merge. File ranges therefore progressively overlap.
`DuckLakeMaintenance.recluster()` restores the order by rewriting the whole
table in sort order. The [Storage lifecycle and maintenance](maintenance.md)
page explains when and how to run it. It also presents the `overlap_ratio`
indicator, which tells you when it becomes necessary.

## Traceability of runs

Every write operation (`build_schema`, `update_database`, `add_columns`,
`delete_rows`, `delete_columns`, `DuckLakeMaintenance.maintain`) accepts
`run_id: str | None` and `commit_message: str | None`. These values are recorded
on the resulting DuckLake snapshot through
`ducklake_set_commit_message(catalog, author := run_id, message, extra_info := <JSON>)`,
**inside** the write's transaction. `extra_info` carries at least `operation`
and `schema`, plus any free-form fields passed through `commit_info` (for
instance `{"model_version": "1.3"}`).

No technical column is ever added to the fact table to tell which run produced
a given state. Reading the snapshots answers that question:

```python
conn.execute(
    "SELECT snapshot_id, author, commit_message, commit_extra_info FROM ducklake_snapshots('db')"
).fetchall()
# or, through the package:
DatabaseRecoveryManager(conn).list_ducklake_snapshots()
```

On a connection with no real DuckLake catalog attached (in-memory test
connections), `run_id` and `commit_message` are silently skipped, with a DEBUG
log line. The operation still runs and returns a full
[`OperationReport`](api/reporting/OperationReport.md).
