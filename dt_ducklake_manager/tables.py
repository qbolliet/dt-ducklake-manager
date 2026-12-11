"""
Table helpers for the pipelines that write and read DuckLake result sets.

Gathers the logic every result-producing step of a pipeline would otherwise
duplicate around the schema managers of this package:

- :func:`write_dataframe` / :func:`write_dataframe_with_report` build a result
  set on its first write and upsert it by primary key afterwards, so the caller
  never branches on whether the schema already exists;
- :func:`fact_table_exists` tells whether a schema already holds its fact table;
- :func:`current_snapshot` and :func:`changes_since` read DuckLake's snapshots
  and change feed, so that a downstream step recomputes only what changed since
  its previous run (the caller keeps the snapshot it last processed as its own
  watermark).

Every helper takes an **already-open** DuckDB connection, owned by the caller,
with the DuckLake catalog attached under ``catalog_alias``; none of them moves
the connection's current catalog or schema (no ``USE``).

A schema is named by its path, nested levels joined with a dot
(``"sales.europe"``), as everywhere else in this package.
"""

# Importation des modules
from __future__ import annotations

# Modules de base
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# DuckDB
import duckdb

# Modules du package
from .operations import DatabaseUpdater
from .reporting import OperationReport
from .schema import DuckLakeTablesBuilder
from .utils.sql import qualify_table, quote_ident, quote_literal, resolve_schema_oid

__all__ = [
    "FACT_TABLE",
    "WriteResult",
    "TableChanges",
    "fact_table_exists",
    "write_dataframe",
    "write_dataframe_with_report",
    "current_snapshot",
    "changes_since",
]

# Initialisation du logger
logger = logging.getLogger(__name__)

# Nom de la table des observations d'un schéma (contrat de données du package)
FACT_TABLE: str = "fact_table"
"""Name of the table holding the observations of every result set (schema)."""


# Fonction auxiliaire : oid du schéma d'une table existante
def _table_schema_oid(
    conn: duckdb.DuckDBPyConnection, catalog_alias: str, schema: str, table: str
) -> int | None:
    """Return the ``oid`` of ``schema`` when it holds ``table``, else ``None``.

    The schema is resolved from its full path (``resolve_schema_oid``): the
    catalog views only store the last level of a nested schema, so filtering
    them on the schema name would confuse ``sales.europe`` with ``hr.europe``.

    Args:
        conn: Open DuckDB connection.
        catalog_alias: Alias under which the catalog is attached.
        schema: Schema path (``"main"``, ``"sales.europe"``).
        table: Bare table name.

    Returns:
        The schema ``oid`` if the table exists in that schema, ``None`` otherwise.

    Raises:
        ValueError: If the schema path is malformed (empty level).
    """
    # Résolution du schéma par son chemin complet
    schema_oid = resolve_schema_oid(conn, schema, catalog_alias)
    if schema_oid is None:
        return None
    # Lecture intégrale (fetchall) : depuis DuckDB 2.0, un fetchone() laisse le
    # résultat ouvert et le register() ou sql() suivant lève ResourceInUseException
    rows = conn.execute(
        "SELECT count(*) FROM duckdb_tables() "
        "WHERE database_name = ? AND schema_oid = ? AND table_name = ?",
        [catalog_alias, schema_oid, table],
    ).fetchall()
    return schema_oid if rows and rows[0][0] > 0 else None


# Fonction de détection de l'existence de la table de faits d'un schéma
def fact_table_exists(
    conn: duckdb.DuckDBPyConnection,
    catalog_alias: str,
    schema: str,
    *,
    table: str = FACT_TABLE,
) -> bool:
    """Return whether ``table`` exists in ``schema`` of the attached catalog.

    Args:
        conn: Open DuckDB connection.
        catalog_alias: Alias under which the catalog is attached.
        schema: Schema path (``"main"``, ``"predictions"``, ``"sales.europe"``).
        table: Table name to look for (keyword-only). Defaults to the fact
            table, ``"fact_table"``.

    Returns:
        ``True`` if the table exists in that schema, ``False`` otherwise
        (including when the catalog or the schema does not exist).

    Raises:
        ValueError: If the schema path is malformed (empty level, e.g.
            ``"a..b"``).

    Examples:
        >>> import duckdb
        >>> conn = duckdb.connect(":memory:")
        >>> fact_table_exists(conn, "memory", "main")
        False
        >>> _ = conn.execute("CREATE TABLE fact_table (id INTEGER)")
        >>> fact_table_exists(conn, "memory", "main")
        True
        >>> fact_table_exists(conn, "db", "main")
        False
    """
    return _table_schema_oid(conn, catalog_alias, schema, table) is not None


# Fonction auxiliaire : options de commit DuckLake renseignées
def _commit_options(run_id: str | None, commit_message: str | None) -> dict[str, str]:
    """Keep the commit options that were actually provided.

    Args:
        run_id: Run identifier, or ``None``.
        commit_message: Commit message, or ``None``.

    Returns:
        Keyword arguments for ``update_database`` / ``build_schema``, without
        the ``None`` values (so the library defaults apply).

    Examples:
        >>> _commit_options("run-1", None)
        {'run_id': 'run-1'}
    """
    # Instanciation des options
    options = {"run_id": run_id, "commit_message": commit_message}
    return {name: value for name, value in options.items() if value is not None}


# Résultat d'une écriture DuckLake
@dataclass(frozen=True)
class WriteResult:
    """Outcome of :func:`write_dataframe_with_report`.

    Attributes:
        created: ``True`` if the schema was created, ``False`` if it was
            upserted.
        report: :class:`~dt_ducklake_manager.reporting.OperationReport`
            describing what the write actually did (``rows_inserted``,
            ``rows_updated``, ``snapshot_before``, ``snapshot_after``…), or
            ``None`` when the schema manager did not provide one.

    Examples:
        >>> WriteResult(created=True, report=None).rows_changed is None
        True
    """

    created: bool
    report: OperationReport | None

    # Nombre de lignes réellement insérées ou modifiées
    @property
    def rows_changed(self) -> int | None:
        """Rows inserted or updated by the write, ``None`` if unknown.

        Returns:
            ``report.rows_inserted + report.rows_updated``, or ``None`` when no
            report is available.
        """
        if self.report is None:
            return None
        return int(self.report.rows_inserted) + int(self.report.rows_updated)


# Fonction d'écriture d'un jeu de données dans un schéma DuckLake (création ou upsert)
def write_dataframe(
    conn: duckdb.DuckDBPyConnection,
    data: Any,
    primary_keys: Sequence[str],
    *,
    catalog_alias: str,
    schema: str,
    categorical_threshold: int | None = None,
    label: str | None = None,
    update_options: Mapping[str, Any] | None = None,
    build_options: Mapping[str, Any] | None = None,
    run_id: str | None = None,
    commit_message: str | None = None,
) -> bool:
    """Create the schema on first encounter, upsert by primary key afterwards.

    The distinction is made on the sole existence of the fact table
    (:func:`fact_table_exists`), so the same call initialises a brand-new
    schema with :class:`~dt_ducklake_manager.schema.DuckLakeTablesBuilder` and
    incrementally updates an existing one with
    :class:`~dt_ducklake_manager.operations.DatabaseUpdater` — no caller ever
    has to branch on it. The upsert only touches the rows supplied: the rest of
    the table is preserved.

    Each call is one DuckLake transaction, hence at least one snapshot and one
    Parquet file: batching rows into fewer, larger calls is what keeps the
    catalog small.

    Args:
        conn: Open DuckDB connection, owned by the caller, with the catalog
            attached under ``catalog_alias``.
        data: Dataset to persist: any ``IntoDataFrame`` accepted by the schema
            managers (pandas, polars or narwhals frame), passed through without
            conversion.
        primary_keys: Primary-key columns, used both to build the schema and to
            upsert onto it.
        catalog_alias: Alias under which the catalog is attached.
        schema: Target schema path in the catalog.
        categorical_threshold: Maximum number of distinct non-null values for a
            column to be flagged categorical in ``metadata`` when it is created.
            ``None`` (default) flags no column as categorical.
        label: Optional prefix identifying the dataset in the log lines and
            error messages (a dataflow, a vintage…).
        update_options: Extra keyword arguments forwarded to
            ``DatabaseUpdater.update_database`` (upsert path only), e.g.
            ``{"allow_new_columns": True}``. The post-commit compaction follows
            the library default (``compact_after_update=False``); pass
            ``{"compact_after_update": True}`` to compact after every upsert.
            When writes are batched, compaction is better left to a single
            end-of-run or planned maintenance pass.
        build_options: Extra keyword arguments forwarded to
            ``DuckLakeTablesBuilder.build_schema`` (creation path only), e.g.
            ``{"cluster_by": ["date"]}``.
        run_id: Run identifier recorded on the resulting DuckLake snapshot
            (``ducklake_set_commit_message``), on both paths. Takes precedence
            over the same key in ``update_options`` / ``build_options``.
        commit_message: Commit message recorded alongside ``run_id``; same
            precedence.

    Returns:
        ``True`` if the schema was created, ``False`` if it was upserted.

    Raises:
        ValueError: If the update reports failure, or if the schema path is
            malformed.

    Examples:
        >>> import pandas as pd
        >>> batch = pd.DataFrame({"id": [1, 2], "value": [0.5, 0.7]})
        >>> write_dataframe(
        ...     conn, batch, ["id"], catalog_alias="db", schema="predictions"
        ... )  # doctest: +SKIP
        True
        >>> write_dataframe(
        ...     conn, batch, ["id"], catalog_alias="db", schema="predictions"
        ... )  # doctest: +SKIP
        False
    """
    # Écriture déléguée, rapport d'opération ignoré
    return write_dataframe_with_report(
        conn,
        data,
        primary_keys,
        catalog_alias=catalog_alias,
        schema=schema,
        categorical_threshold=categorical_threshold,
        label=label,
        update_options=update_options,
        build_options=build_options,
        run_id=run_id,
        commit_message=commit_message,
    ).created


# Fonction d'écriture d'un jeu de données, avec le rapport de l'opération
def write_dataframe_with_report(
    conn: duckdb.DuckDBPyConnection,
    data: Any,
    primary_keys: Sequence[str],
    *,
    catalog_alias: str,
    schema: str,
    categorical_threshold: int | None = None,
    label: str | None = None,
    update_options: Mapping[str, Any] | None = None,
    build_options: Mapping[str, Any] | None = None,
    run_id: str | None = None,
    commit_message: str | None = None,
) -> WriteResult:
    """Same as :func:`write_dataframe`, also returning the operation report.

    An upsert only rewrites the rows whose values actually change, so the
    report tells an effective write (``rows_inserted + rows_updated > 0``) from
    a no-op one, even though both commit a DuckLake snapshot.

    Args:
        conn: Open DuckDB connection, owned by the caller.
        data: Dataset to persist (see :func:`write_dataframe`).
        primary_keys: Primary-key columns.
        catalog_alias: Alias under which the catalog is attached.
        schema: Target schema path in the catalog.
        categorical_threshold: See :func:`write_dataframe`.
        label: See :func:`write_dataframe`.
        update_options: See :func:`write_dataframe`.
        build_options: See :func:`write_dataframe`.
        run_id: See :func:`write_dataframe`.
        commit_message: See :func:`write_dataframe`.

    Returns:
        A :class:`WriteResult`.

    Raises:
        ValueError: If the update reports failure, or if the schema path is
            malformed.

    Examples:
        >>> result = write_dataframe_with_report(
        ...     conn, batch, ["id"], catalog_alias="db", schema="predictions"
        ... )  # doctest: +SKIP
        >>> result.rows_changed  # doctest: +SKIP
        0
    """
    # Préfixe de journalisation : identifie le jeu de données écrit
    prefix = f"{label}: " if label else ""

    # Mise à jour de la table si elle existe déjà
    if fact_table_exists(conn, catalog_alias, schema):
        # Mise à jour incrémentale (upsert par clé primaire) : ne touche que
        # les lignes fournies, le reste de la table est préservé.
        updater = DatabaseUpdater(
            connection=conn,
            categorical_threshold=categorical_threshold,
            catalog_alias=catalog_alias,
            schema=schema,
        )
        # Options transmises surchargeables ; les options de commit priment
        options: dict[str, Any] = dict(update_options or {})
        options.update(_commit_options(run_id, commit_message))
        success = updater.update_database(data, use_transaction=True, **options)

        # Vérification de la bonne réalisation de la mise à jour
        if not success:
            raise ValueError(
                f"{prefix}DatabaseUpdater reported failure for schema '{schema}'"
            )

        # Logging
        logger.info(f"{prefix}Upserted {len(data)} rows into '{schema}'")
        return WriteResult(created=False, report=getattr(updater, "last_report", None))

    # Première construction : métadonnées et table de faits
    builder = DuckLakeTablesBuilder(
        data,
        categorical_threshold=categorical_threshold,
        primary_keys=list(primary_keys),
        connection=conn,
        schema=schema,
        catalog_alias=catalog_alias,
    )
    build_report = builder.build_schema(
        **{**(build_options or {}), **_commit_options(run_id, commit_message)}
    )

    # Logging
    logger.info(
        f"{prefix}Created schema '{schema}' with {len(data)} rows "
        f"(primary keys: {list(primary_keys)})"
    )
    return WriteResult(created=True, report=build_report)


# ──────────────────────────────────────────────────────────────────────
# Flux de changements DuckLake (conditionnement des étapes aval)
# ──────────────────────────────────────────────────────────────────────


# Changements d'une table entre deux snapshots
@dataclass(frozen=True)
class TableChanges:
    """Row changes of a DuckLake table between two snapshots.

    Attributes:
        since_snapshot: Snapshot the changes are counted from (exclusive), as
            passed to :func:`changes_since`; ``None`` for "since the
            beginning".
        current_snapshot: Snapshot the changes are counted up to (inclusive):
            the ``until_snapshot`` passed to :func:`changes_since`, else the
            latest snapshot of the catalog when the changes were read. Store it
            as the downstream step's new watermark once its recomputation
            succeeds.
        rows_inserted: Rows inserted.
        rows_updated: Rows updated (post-images).
        rows_deleted: Rows deleted.
        min_time_period: Smallest value of the ``time_column`` passed to
            :func:`changes_since` among the inserted, updated (before and after
            the update) and deleted rows — the earliest period a downstream
            step has to recompute from. ``None`` when nothing changed, when no
            ``time_column`` was requested, or when the table has no such
            column.
        key_columns: Columns whose distinct values were collected (the
            ``key_columns`` argument, in the table's spelling); empty when
            none was requested.
        changed_keys: Distinct tuples of ``key_columns`` values among the
            inserted, updated (before and after the update) and deleted rows;
            ``None`` when no key column was requested. Lets a downstream step
            recompute only the slices (vintage x period, region x product…)
            actually touched.

    Examples:
        >>> TableChanges(since_snapshot=3, current_snapshot=3).modified
        False
        >>> TableChanges(since_snapshot=3, current_snapshot=4, rows_deleted=1).modified
        True
    """

    since_snapshot: int | None
    current_snapshot: int | None
    rows_inserted: int = 0
    rows_updated: int = 0
    rows_deleted: int = 0
    min_time_period: Any = None
    key_columns: tuple[str, ...] = ()
    changed_keys: frozenset[tuple[Any, ...]] | None = None

    # Indicateur de modification effective
    @property
    def modified(self) -> bool:
        """Whether at least one row was inserted, updated or deleted.

        Returns:
            ``True`` if any of the three row counters is positive.
        """
        return (self.rows_inserted + self.rows_updated + self.rows_deleted) > 0


# Fonction de lecture du snapshot courant d'un catalogue
def current_snapshot(conn: duckdb.DuckDBPyConnection, catalog_alias: str) -> int | None:
    """Return the latest snapshot id of an attached DuckLake catalog.

    Read it once at the start of a downstream step to pin every read of the
    step at that snapshot (``... AT (VERSION => snapshot)``) and pass it as
    ``until_snapshot`` to :func:`changes_since`: the step then computes on,
    and records as its watermark, exactly the same state, even while another
    process keeps writing.

    Args:
        conn: Open DuckDB connection.
        catalog_alias: Alias under which the DuckLake catalog is attached.

    Returns:
        The snapshot id, or ``None`` when the catalog has none.

    Raises:
        duckdb.Error: If no DuckLake catalog is attached under
            ``catalog_alias``.

    Examples:
        >>> pinned = current_snapshot(conn, "db")  # doctest: +SKIP
        >>> changes = changes_since(conn, "db", "predictions", watermark,
        ...                         until_snapshot=pinned)  # doctest: +SKIP
    """
    # Requête SQL, lue intégralement pour libérer le résultat (cf. _table_schema_oid)
    rows = conn.execute(
        f"SELECT * FROM ducklake_current_snapshot({quote_literal(catalog_alias)})"
    ).fetchall()
    return int(rows[0][0]) if rows and rows[0][0] is not None else None


# Fonction de résolution insensible à la casse de colonnes demandées
def _resolve_columns(
    columns: Sequence[str], requested: Sequence[str], qualified: str
) -> tuple[str, ...]:
    """Map requested column names to the table's spelling (case-insensitive).

    Args:
        columns: Columns of the table.
        requested: Requested column names.
        qualified: Qualified table name, for the error message.

    Returns:
        The table's spelling of each requested column, in request order.

    Raises:
        ValueError: If a requested column is absent from the table.

    Examples:
        >>> _resolve_columns(["geo", "TIME_PERIOD"], ["time_period"], "t")
        ('TIME_PERIOD',)
    """
    # Correspondance insensible à la casse : DuckDB résout les identifiants ainsi
    by_lower = {column.lower(): column for column in columns}
    # Identification des colonnes manquantes
    missing = [name for name in requested if name.lower() not in by_lower]
    if missing:
        raise ValueError(f"Key column(s) {missing} not found in {qualified}")
    return tuple(by_lower[name.lower()] for name in requested)


# Fonction de lecture des changements d'une table depuis un snapshot
def changes_since(
    conn: duckdb.DuckDBPyConnection,
    catalog_alias: str,
    schema: str,
    since_snapshot: int | None,
    *,
    table: str = FACT_TABLE,
    time_column: str | None = None,
    key_columns: Sequence[str] | None = None,
    until_snapshot: int | None = None,
) -> TableChanges:
    """Summarise the row changes of a DuckLake table since a snapshot.

    Meant for the downstream steps of a pipeline: each step keeps its own
    watermark (the ``current_snapshot`` returned by its previous successful
    call), skips its computation when nothing changed, and otherwise
    recomputes from ``min_time_period`` only — or, with ``key_columns``, only
    the slices listed in ``changed_keys``. Since the watermark belongs to the
    consumer, a skipped or failed run loses nothing: the next call covers every
    snapshot since.

    Changes are read from ``ducklake_table_changes``, so a snapshot that only
    stamped metadata (an upsert whose rows were all unchanged) counts as no
    change.

    Args:
        conn: Open DuckDB connection.
        catalog_alias: Alias under which the DuckLake catalog is attached.
        schema: Schema path of the table.
        since_snapshot: Watermark: changes committed *after* this snapshot are
            counted. ``None`` counts every row of the table (as of the upper
            bound) as inserted (first run).
        table: Table to inspect. Defaults to the fact table.
        time_column: Column whose minimum over the changed rows is reported in
            ``min_time_period``, matched case-insensitively (e.g. a period or
            a date column). ``None`` (default) skips it; a column absent from
            the table yields ``None`` as well.
        key_columns: Columns whose distinct value tuples among the changed
            rows are returned in ``changed_keys``, matched case-insensitively.
            ``None`` (default) skips that query. With ``since_snapshot=None``
            every distinct tuple of the table is returned: choose coarse
            columns (a vintage, a period), not the primary key of a large
            table.
        until_snapshot: Upper bound of the changes (inclusive), typically the
            snapshot the step pinned its reads at (:func:`current_snapshot`).
            ``None`` uses the latest snapshot of the catalog.

    Returns:
        A :class:`TableChanges`. A missing table yields no change (and an
        empty ``changed_keys`` when key columns were requested).

    Raises:
        ValueError: If ``since_snapshot`` is ahead of the upper bound, if
            ``until_snapshot`` is ahead of the catalog, if a key column is
            missing, if the schema path is malformed, or if the snapshots
            following ``since_snapshot`` have been expired
            (``ducklake_expire_snapshots``): the changes can no longer be known
            and the caller must recompute everything (then restart from
            ``changes_since(..., None)``).
        duckdb.Error: If no DuckLake catalog is attached under
            ``catalog_alias``.

    Examples:
        >>> changes = changes_since(
        ...     conn, "db", "predictions", watermark, time_column="date"
        ... )  # doctest: +SKIP
        >>> if changes.modified:  # doctest: +SKIP
        ...     recompute(start=changes.min_time_period)
        ...     save_watermark(changes.current_snapshot)
        >>> changes = changes_since(
        ...     conn, "db", "indicators", watermark,
        ...     key_columns=["classification", "year"],
        ... )  # doctest: +SKIP
        >>> sorted(changes.changed_keys)  # doctest: +SKIP
        [('HS2022', 2023), ('HS2022', 2024)]
    """
    # Borne supérieure : snapshot épinglé par l'appelant, sinon snapshot courant
    latest = current_snapshot(conn, catalog_alias)
    if until_snapshot is not None and (latest is None or until_snapshot > latest):
        raise ValueError(
            f"until_snapshot {until_snapshot} is ahead of the current snapshot "
            f"{latest} of catalog '{catalog_alias}'"
        )
    current = until_snapshot if until_snapshot is not None else latest
    requested_keys = tuple(key_columns) if key_columns is not None else None
    # Ensemble vide de clés si des clés sont demandées, None sinon
    no_keys: frozenset[tuple[Any, ...]] | None = (
        frozenset() if requested_keys is not None else None
    )

    # Table absente : aucun changement observable
    schema_oid = (
        _table_schema_oid(conn, catalog_alias, schema, table)
        if current is not None
        else None
    )
    if current is None or schema_oid is None:
        return TableChanges(
            since_snapshot=since_snapshot,
            current_snapshot=current,
            key_columns=requested_keys or (),
            changed_keys=no_keys,
        )

    # Résolution insensible à la casse de la colonne temporelle et des clés
    qualified = qualify_table(table, schema, catalog_alias)
    columns = [
        str(name)
        for (name,) in conn.execute(
            "SELECT column_name FROM duckdb_columns() "
            "WHERE database_name = ? AND schema_oid = ? AND table_name = ?",
            [catalog_alias, schema_oid, table],
        ).fetchall()
    ]
    time_actual = (
        next((c for c in columns if c.lower() == time_column.lower()), None)
        if time_column is not None
        else None
    )
    min_expr = f"min({quote_ident(time_actual)})" if time_actual else "NULL"
    keys = (
        _resolve_columns(columns, requested_keys, qualified)
        if requested_keys is not None
        else ()
    )
    keys_sql = ", ".join(quote_ident(k) for k in keys)

    # Premier passage : toutes les lignes présentes à la borne comptent comme insérées
    if since_snapshot is None:
        source = f"{qualified} AT (VERSION => {current})"
        # Lecture intégrale pour libérer le résultat (cf. _table_schema_oid)
        rows = conn.execute(f"SELECT count(*), {min_expr} FROM {source}").fetchall()
        count, minimum = rows[0] if rows else (0, None)
        changed_keys = (
            frozenset(
                conn.execute(f"SELECT DISTINCT {keys_sql} FROM {source}").fetchall()
            )
            if keys
            else no_keys
        )
        return TableChanges(
            since_snapshot=None,
            current_snapshot=current,
            rows_inserted=int(count),
            min_time_period=minimum if count else None,
            key_columns=keys,
            changed_keys=changed_keys,
        )

    # Point de reprise à jour (ou en avance, signe d'une incohérence)
    if since_snapshot > current:
        raise ValueError(
            f"since_snapshot {since_snapshot} is ahead of the current snapshot "
            f"{current} of catalog '{catalog_alias}'"
        )
    if since_snapshot == current:
        return TableChanges(
            since_snapshot=since_snapshot,
            current_snapshot=current,
            key_columns=keys,
            changed_keys=no_keys,
        )

    # Lecture du flux de changements : comptages par type et clés distinctes
    feed = (
        f"ducklake_table_changes({quote_literal(catalog_alias)}, "
        f"{quote_literal(schema)}, {quote_literal(table)}, "
        f"{since_snapshot + 1}, {current})"
    )
    try:
        rows = conn.execute(
            f"SELECT change_type, count(*), {min_expr} FROM {feed} GROUP BY change_type"
        ).fetchall()
        changed_keys = (
            frozenset(
                conn.execute(f"SELECT DISTINCT {keys_sql} FROM {feed}").fetchall()
            )
            if keys
            else no_keys
        )
    except duckdb.Error as exc:
        raise ValueError(
            f"Changes of '{schema}.{table}' since snapshot {since_snapshot} are "
            f"no longer available (expired snapshots?): recompute everything "
            f"and restart from changes_since(..., None). Cause: {exc}"
        ) from exc

    # Comptages par type et minimum de la période sur toutes les lignes touchées
    counts = {change_type: int(count) for change_type, count, _ in rows}
    minima = [minimum for _, _, minimum in rows if minimum is not None]
    return TableChanges(
        since_snapshot=since_snapshot,
        current_snapshot=current,
        rows_inserted=counts.get("insert", 0),
        rows_updated=counts.get("update_postimage", 0),
        rows_deleted=counts.get("delete", 0),
        min_time_period=min(minima) if minima else None,
        key_columns=keys,
        changed_keys=changed_keys,
    )
