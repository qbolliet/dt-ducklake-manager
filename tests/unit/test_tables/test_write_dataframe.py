"""Tests of :func:`dt_ducklake_manager.tables.write_dataframe` with mocked managers.

``DatabaseUpdater`` and ``DuckLakeTablesBuilder`` are replaced by ``autospec``
mocks in :mod:`dt_ducklake_manager.tables`: every call is checked against the
**real signatures**, so renaming or removing a forwarded parameter fails here
without any DuckLake catalog. The behaviour on a real catalog is covered by
``test_write_dataframe_lake.py``.
"""

# Importation des modules
# Modules de base
import inspect
from collections.abc import Iterator
from unittest import mock

import duckdb
import pandas as pd

# Module de tests
import pytest

# Modules du package
from dt_ducklake_manager import tables
from dt_ducklake_manager.operations import DatabaseUpdater
from dt_ducklake_manager.reporting import OperationReport
from dt_ducklake_manager.schema import DuckLakeTablesBuilder
from dt_ducklake_manager.tables import (
    WriteResult,
    write_dataframe,
    write_dataframe_with_report,
)

# Alias et schéma cibles des tests
ALIAS = "lake"
SCHEMA = "s1"


# Jeu de données minimal
@pytest.fixture
def data() -> pd.DataFrame:
    """Provide a three-row dataset keyed by ``id``."""
    return pd.DataFrame({"id": [1, 2, 3], "val": [10, 20, 30]})


# Connexion en mémoire, avec ou sans table de faits selon le test
@pytest.fixture
def conn() -> Iterator[duckdb.DuckDBPyConnection]:
    """Provide a fresh in-memory connection, closed after the test."""
    connection = duckdb.connect(":memory:")
    yield connection
    connection.close()


# Fonction de création d'une table de faits visible de fact_table_exists
def _make_fact_table_visible(
    conn: duckdb.DuckDBPyConnection, alias: str = ALIAS, schema: str = SCHEMA
) -> None:
    """Make ``{alias}.{schema}.fact_table`` exist on an attached in-memory database."""
    conn.execute(f"ATTACH ':memory:' AS {alias}")
    conn.execute(f"CREATE SCHEMA {alias}.{schema}")
    conn.execute(f"CREATE TABLE {alias}.{schema}.fact_table (id INTEGER)")


# Gestionnaire de mise à jour simulé, signature réelle, mise à jour réussie
@pytest.fixture
def updater_cls() -> Iterator[mock.MagicMock]:
    """Mock ``DatabaseUpdater`` in the tables module; the update succeeds."""
    with mock.patch.object(tables, "DatabaseUpdater", autospec=True) as cls:
        cls.return_value.update_database.return_value = True
        yield cls


# Constructeur de schéma simulé, signature réelle
@pytest.fixture
def builder_cls() -> Iterator[mock.MagicMock]:
    """Mock ``DuckLakeTablesBuilder`` in the tables module."""
    with mock.patch.object(tables, "DuckLakeTablesBuilder", autospec=True) as cls:
        yield cls


# Fonction de construction d'un rapport d'opération fictif
def _report(inserted: int, updated: int) -> OperationReport:
    """Build an operation report with the given row counters."""
    from datetime import datetime

    return OperationReport(
        operation="update",
        schema=SCHEMA,
        run_id=None,
        started_at=datetime(2026, 1, 1),
        duration_seconds=0.0,
        rows_inserted=inserted,
        rows_updated=updated,
    )


# ──────────────────────────────────────────────────────────────────────
# Chemin d'upsert (la table de faits existe)
# ──────────────────────────────────────────────────────────────────────


def test_upsert_passes_catalog_alias_and_schema_to_updater(
    conn: duckdb.DuckDBPyConnection, data: pd.DataFrame, updater_cls: mock.MagicMock
) -> None:
    _make_fact_table_visible(conn)

    created = write_dataframe(
        conn, data, ["id"], catalog_alias=ALIAS, schema=SCHEMA, categorical_threshold=7
    )

    assert created is False
    updater_cls.assert_called_once_with(
        connection=conn, categorical_threshold=7, catalog_alias=ALIAS, schema=SCHEMA
    )
    updater_cls.return_value.update_database.assert_called_once_with(
        data, use_transaction=True
    )


def test_upsert_default_threshold_is_none(
    conn: duckdb.DuckDBPyConnection, data: pd.DataFrame, updater_cls: mock.MagicMock
) -> None:
    # Défaut explicite : aucune colonne marquée catégorielle par l'écriture
    _make_fact_table_visible(conn)

    write_dataframe(conn, data, ["id"], catalog_alias=ALIAS, schema=SCHEMA)

    assert updater_cls.call_args.kwargs["categorical_threshold"] is None


def test_upsert_failure_raises_value_error_with_label(
    conn: duckdb.DuckDBPyConnection, data: pd.DataFrame, updater_cls: mock.MagicMock
) -> None:
    _make_fact_table_visible(conn)
    updater_cls.return_value.update_database.return_value = False

    with pytest.raises(ValueError, match=rf"run-42: .*'{SCHEMA}'"):
        write_dataframe(
            conn, data, ["id"], catalog_alias=ALIAS, schema=SCHEMA, label="run-42"
        )


def test_upsert_failure_without_label_has_no_prefix(
    conn: duckdb.DuckDBPyConnection, data: pd.DataFrame, updater_cls: mock.MagicMock
) -> None:
    _make_fact_table_visible(conn)
    updater_cls.return_value.update_database.return_value = False

    with pytest.raises(ValueError, match=r"^DatabaseUpdater reported failure"):
        write_dataframe(conn, data, ["id"], catalog_alias=ALIAS, schema=SCHEMA)


def test_upsert_does_not_build_schema(
    conn: duckdb.DuckDBPyConnection,
    data: pd.DataFrame,
    updater_cls: mock.MagicMock,
    builder_cls: mock.MagicMock,
) -> None:
    _make_fact_table_visible(conn)

    write_dataframe(conn, data, ["id"], catalog_alias=ALIAS, schema=SCHEMA)

    builder_cls.assert_not_called()


def test_upsert_report_is_the_updater_last_report(
    conn: duckdb.DuckDBPyConnection, data: pd.DataFrame, updater_cls: mock.MagicMock
) -> None:
    _make_fact_table_visible(conn)
    report = _report(inserted=2, updated=1)
    updater_cls.return_value.last_report = report

    result = write_dataframe_with_report(
        conn, data, ["id"], catalog_alias=ALIAS, schema=SCHEMA
    )

    assert result == WriteResult(created=False, report=report)
    assert result.rows_changed == 3


def test_upsert_logs_with_label(
    conn: duckdb.DuckDBPyConnection,
    data: pd.DataFrame,
    updater_cls: mock.MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _make_fact_table_visible(conn)

    write_dataframe(conn, data, ["id"], catalog_alias=ALIAS, schema=SCHEMA, label="L")

    assert "L: Upserted 3 rows into 's1'" in caplog.text


# ──────────────────────────────────────────────────────────────────────
# Chemin de création (la table de faits n'existe pas)
# ──────────────────────────────────────────────────────────────────────


def test_create_passes_catalog_alias_and_schema_to_builder(
    conn: duckdb.DuckDBPyConnection, data: pd.DataFrame, builder_cls: mock.MagicMock
) -> None:
    created = write_dataframe(
        conn, data, ("id",), catalog_alias=ALIAS, schema=SCHEMA, categorical_threshold=7
    )

    assert created is True
    # Clés primaires converties en liste ; alias propagé, faute de quoi le builder
    # retomberait silencieusement sur son alias par défaut
    builder_cls.assert_called_once_with(
        data,
        categorical_threshold=7,
        primary_keys=["id"],
        connection=conn,
        schema=SCHEMA,
        catalog_alias=ALIAS,
    )
    builder_cls.return_value.build_schema.assert_called_once_with()


def test_create_does_not_update(
    conn: duckdb.DuckDBPyConnection,
    data: pd.DataFrame,
    updater_cls: mock.MagicMock,
    builder_cls: mock.MagicMock,
) -> None:
    write_dataframe(conn, data, ["id"], catalog_alias=ALIAS, schema=SCHEMA)

    updater_cls.assert_not_called()


def test_create_report_is_the_build_report(
    conn: duckdb.DuckDBPyConnection, data: pd.DataFrame, builder_cls: mock.MagicMock
) -> None:
    report = _report(inserted=3, updated=0)
    builder_cls.return_value.build_schema.return_value = report

    result = write_dataframe_with_report(
        conn, data, ["id"], catalog_alias=ALIAS, schema=SCHEMA
    )

    assert result == WriteResult(created=True, report=report)
    assert result.rows_changed == 3


def test_create_on_missing_schema_of_existing_catalog(
    conn: duckdb.DuckDBPyConnection, data: pd.DataFrame, builder_cls: mock.MagicMock
) -> None:
    # Table de faits présente dans un autre schéma : création dans le schéma visé
    _make_fact_table_visible(conn, schema="other")

    assert write_dataframe(conn, data, ["id"], catalog_alias=ALIAS, schema=SCHEMA)
    builder_cls.assert_called_once()


def test_malformed_schema_path_raises_before_any_write(
    conn: duckdb.DuckDBPyConnection,
    data: pd.DataFrame,
    updater_cls: mock.MagicMock,
    builder_cls: mock.MagicMock,
) -> None:
    with pytest.raises(ValueError, match="Invalid schema path"):
        write_dataframe(conn, data, ["id"], catalog_alias=ALIAS, schema="a..b")

    updater_cls.assert_not_called()
    builder_cls.assert_not_called()


# ──────────────────────────────────────────────────────────────────────
# Options transmises aux gestionnaires (compaction, colonnes, commit)
# ──────────────────────────────────────────────────────────────────────


def test_upsert_forwards_explicit_options(
    conn: duckdb.DuckDBPyConnection, data: pd.DataFrame, updater_cls: mock.MagicMock
) -> None:
    _make_fact_table_visible(conn)

    write_dataframe(
        conn,
        data,
        ["id"],
        catalog_alias=ALIAS,
        schema=SCHEMA,
        update_options={"allow_new_columns": True, "compact_after_update": True},
        run_id="run-1",
        commit_message="msg",
    )

    updater_cls.return_value.update_database.assert_called_once_with(
        data,
        use_transaction=True,
        compact_after_update=True,
        allow_new_columns=True,
        run_id="run-1",
        commit_message="msg",
    )


def test_upsert_commit_options_override_update_options(
    conn: duckdb.DuckDBPyConnection, data: pd.DataFrame, updater_cls: mock.MagicMock
) -> None:
    _make_fact_table_visible(conn)

    write_dataframe(
        conn,
        data,
        ["id"],
        catalog_alias=ALIAS,
        schema=SCHEMA,
        update_options={"run_id": "ignored", "commit_message": "kept"},
        run_id="run-1",
    )

    # run_id explicite prioritaire ; commit_message absent : celui des options reste
    updater_cls.return_value.update_database.assert_called_once_with(
        data, use_transaction=True, run_id="run-1", commit_message="kept"
    )


def test_create_forwards_commit_options_to_build_schema(
    conn: duckdb.DuckDBPyConnection, data: pd.DataFrame, builder_cls: mock.MagicMock
) -> None:
    write_dataframe(
        conn,
        data,
        ["id"],
        catalog_alias=ALIAS,
        schema=SCHEMA,
        run_id="run-1",
        commit_message="msg",
    )

    builder_cls.return_value.build_schema.assert_called_once_with(
        run_id="run-1", commit_message="msg"
    )


def test_create_forwards_build_options(
    conn: duckdb.DuckDBPyConnection, data: pd.DataFrame, builder_cls: mock.MagicMock
) -> None:
    write_dataframe(
        conn,
        data,
        ["id"],
        catalog_alias=ALIAS,
        schema=SCHEMA,
        build_options={"partition_by": ["id"], "run_id": "ignored"},
        run_id="run-1",
    )

    # Les options de commit explicites priment sur celles du dictionnaire
    builder_cls.return_value.build_schema.assert_called_once_with(
        partition_by=["id"], run_id="run-1"
    )


def test_options_mappings_are_not_mutated(
    conn: duckdb.DuckDBPyConnection, data: pd.DataFrame, updater_cls: mock.MagicMock
) -> None:
    _make_fact_table_visible(conn)
    update_options = {"allow_new_columns": True}

    write_dataframe(
        conn,
        data,
        ["id"],
        catalog_alias=ALIAS,
        schema=SCHEMA,
        update_options=update_options,
        run_id="run-1",
    )

    assert update_options == {"allow_new_columns": True}


# ──────────────────────────────────────────────────────────────────────
# Contrat avec les gestionnaires et isolation de la session
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("cls", [DatabaseUpdater, DuckLakeTablesBuilder])
def test_managers_accept_catalog_alias_and_schema(cls: type) -> None:
    params = inspect.signature(cls).parameters

    assert "catalog_alias" in params
    assert "schema" in params
    assert "categorical_threshold" in params


@pytest.mark.parametrize(
    "param", ["compact_after_update", "allow_new_columns", "run_id", "commit_message"]
)
def test_update_database_accepts_forwarded_options(param: str) -> None:
    params = inspect.signature(DatabaseUpdater.update_database).parameters

    assert param in params


@pytest.mark.parametrize("param", ["run_id", "commit_message"])
def test_build_schema_accepts_commit_options(param: str) -> None:
    params = inspect.signature(DuckLakeTablesBuilder.build_schema).parameters

    assert param in params


def test_write_leaves_session_position_untouched(
    conn: duckdb.DuckDBPyConnection, data: pd.DataFrame, builder_cls: mock.MagicMock
) -> None:
    conn.execute("ATTACH ':memory:' AS other")
    conn.execute("USE other")

    write_dataframe(conn, data, ["id"], catalog_alias=ALIAS, schema=SCHEMA)

    assert conn.execute("SELECT current_database()").fetchall() == [("other",)]


def test_write_result_without_report_has_unknown_row_count() -> None:
    assert WriteResult(created=False, report=None).rows_changed is None
