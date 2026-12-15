# dt-ducklake-manager

`dt-ducklake-manager` builds and manages a DuckLake database from a tabular
dataset. It is designed for dashboards and machine learning prediction
pipelines.

## Objectives

The package covers the whole lifecycle of a DuckLake database. It lets you:

- **build** a structured schema from any tabular dataset;
- **update** the database with new or modified observations (upsert);
- **delete** rows based on filter conditions;
- **audit and validate** database integrity at several levels of control;
- **maintain** physical storage (file compaction, snapshot expiry);
- **feed pipelines** with idempotent writes (create, then upsert) and change
  feeds (what changed since a snapshot)

Each result set relies on exactly three tables:

- The `fact_table` holds the observations. Categorical columns store their
  **original labels** directly. Parquet dictionary-encoding absorbs the storage
  cost, so no synthetic code is needed.
- The `metadata` table describes each column of the fact table, with one row per
  column. It forms the contract between the database and the interface. It
  carries the label, the SQL type, the primary-key and categorical flags, the
  column hierarchy (`parent_name`), the link between a code and its label
  (`label_for`) and the UI fields `unit`, `display_format`, `family`,
  `description` and `default_aggregation`.
- The `dataset_metadata` table describes the result set itself. It carries its
  title, description, source, last update, schema version and `cluster_by`, the
  physical sort key.

The [Schema and data model](schema.md) page describes this model in detail. The
[Storage lifecycle and maintenance](maintenance.md) page explains how the
physical storage stays efficient over time.

![Scheme for table storage](assets/schema_bdd.png)

The package reads input dataframes through
[narwhals](https://narwhals-dev.github.io/narwhals/). It therefore accepts
pandas, polars and any other backend narwhals supports.

## Installation

```bash
git clone https://github.com/qbolliet/dt-ducklake-manager.git
uv sync
```

### Documentation

```bash
uv sync --group docs
mkdocs serve --port 5000
```

## Usage

```python
import pandas as pd
from dt_ducklake_manager.connection import DuckLakeConnector
from dt_ducklake_manager.schema import DuckLakeTablesBuilder
from dt_ducklake_manager.operations import DatabaseUpdater, DatabaseDeleter
from dt_ducklake_manager.maintenance import (
    DatabaseAuditor,
    DuckLakeMaintenance,
    MaintenancePolicy,
    ValidationLevel,
)

# 0. Open a connection attached to the DuckLake catalog
connection = DuckLakeConnector(
    catalog_path="outputs/catalog.ducklake",
    data_path="outputs/data/",
).connect()

# 1. Build the schema from an initial dataset, with a column hierarchy
# (commune -> region) and UI metadata
df = pd.DataFrame(
    {
        "date": ["2026-01-01", "2026-01-01", "2026-01-02"],
        "region": ["Île-de-France", "Bretagne", "Île-de-France"],
        "commune": ["Paris", "Rennes", "Boulogne"],
        "score": [0.9, 0.7, 0.5],
    }
)
builder = DuckLakeTablesBuilder(
    df,
    categorical_threshold=200,
    primary_keys=["date", "region", "commune"],
    hierarchies={"commune": "region"},
    connection=connection,
    dataset_label="City scores",
)
builder.build_schema(
    column_metadata={"score": {"unit": "%", "default_aggregation": "AVG"}},
    cluster_by=["date", "region"],
    run_id="build-2026-01-01",
)

# 2. Update the database with new observations (upsert) and add a new column
# on the fly
df_new = pd.DataFrame(
    {
        "date": ["2026-01-02"],
        "region": ["Bretagne"],
        "commune": ["Rennes"],
        "score": [0.8],
        "rank": [1],
    }
)
updater = DatabaseUpdater(connection=connection)
updater.update_database(
    update_df=df_new,
    allow_new_columns=True,
    column_metadata={"rank": {"label": "Rank", "default_aggregation": "MIN"}},
    run_id="update-2026-01-02",
)

# 3. Delete the rows matching a condition
deleter = DatabaseDeleter(connection=connection)
deleter.delete_rows(filters=[("score", "<", 0.6)])

# 4. Audit database integrity on demand. Every write already runs the cheap
# BASIC audit. COMPREHENSIVE also scans the fact table.
auditor = DatabaseAuditor(connection=connection)
report = auditor.validate_database(ValidationLevel.COMPREHENSIVE)
print(report.recommendations)

# 5. Run maintenance driven by measured storage indicators. It is never
# destructive unless explicitly opted into.
maintenance = DuckLakeMaintenance(connection)
maintenance.maintain(MaintenancePolicy(retention_days=30))
```

A code column can also carry its own label columns, for instance a nomenclature
code labelled in French and English. The builder's `value_labels` argument
declares this link (see [Codes and value labels](schema.md#codes-and-value-labels)).

Pipeline steps can rely on the functions of `dt_ducklake_manager.tables`.
`write_dataframe` builds a result set on its first write, then upserts it using
its primary key. `changes_since` and `current_snapshot` tell a downstream step what
changed since the last snapshot it processed (see
[Table helpers for pipelines](tables.md)).

The `notebooks/` folder holds more detailed examples and walkthroughs of the
parameters.

## License

MIT
