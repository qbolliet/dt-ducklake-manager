"""Tests of :func:`dt_ducklake_manager.tables.fact_table_exists`.

Existence detection on in-memory DuckDB connections (catalog, schema and table
must all match, nested schemas resolved by their full path) and release of the
DuckDB result.
"""

# Importation des modules
# Modules de base
from collections.abc import Iterator

import duckdb
import pandas as pd

# Module de tests
import pytest

# Modules du package
from dt_ducklake_manager.tables import FACT_TABLE, fact_table_exists


# Connexion en mémoire isolée par test
@pytest.fixture
def conn() -> Iterator[duckdb.DuckDBPyConnection]:
    """Provide a fresh in-memory connection, closed after the test."""
    connection = duckdb.connect(":memory:")
    yield connection
    connection.close()


def test_fact_table_name_is_the_contract_name() -> None:
    assert FACT_TABLE == "fact_table"


def test_absent_then_present_table(conn: duckdb.DuckDBPyConnection) -> None:
    # Table absente : False, y compris pour la table de faits par défaut
    assert fact_table_exists(conn, "memory", "main", table="t") is False
    assert fact_table_exists(conn, "memory", "main") is False

    conn.execute("CREATE TABLE t (a INTEGER)")

    # Table présente : True ; mauvais catalogue, schéma ou table : False
    assert fact_table_exists(conn, "memory", "main", table="t") is True
    assert fact_table_exists(conn, "autre", "main", table="t") is False
    assert fact_table_exists(conn, "memory", "autre", table="t") is False
    assert fact_table_exists(conn, "memory", "main") is False


def test_default_table_is_the_fact_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(f"CREATE TABLE {FACT_TABLE} (a INTEGER)")

    assert fact_table_exists(conn, "memory", "main") is True


def test_table_argument_is_keyword_only(conn: duckdb.DuckDBPyConnection) -> None:
    with pytest.raises(TypeError):
        fact_table_exists(conn, "memory", "main", "t")  # type: ignore[misc]


def test_attached_catalog_is_targeted_by_alias(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    # Table créée dans un catalogue attaché, connexion restée sur « memory »
    conn.execute("ATTACH ':memory:' AS lake")
    conn.execute("CREATE SCHEMA lake.s1")
    conn.execute("CREATE TABLE lake.s1.fact_table (id INTEGER)")

    assert fact_table_exists(conn, "lake", "s1") is True
    assert fact_table_exists(conn, "memory", "s1") is False
    assert conn.execute("SELECT current_database()").fetchall() == [("memory",)]


def test_nested_schema_is_resolved_by_its_full_path(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    # Deux schémas imbriqués de même feuille : seul le chemin complet les distingue
    conn.execute("ATTACH ':memory:' AS lake")
    conn.execute("CREATE SCHEMA lake.sales")
    conn.execute("CREATE SCHEMA lake.sales.europe")
    conn.execute("CREATE SCHEMA lake.hr")
    conn.execute("CREATE SCHEMA lake.hr.europe")
    conn.execute("CREATE TABLE lake.sales.europe.fact_table (id INTEGER)")

    assert fact_table_exists(conn, "lake", "sales.europe") is True
    assert fact_table_exists(conn, "lake", "hr.europe") is False
    # Feuille seule : schéma de premier niveau inexistant
    assert fact_table_exists(conn, "lake", "europe") is False


@pytest.mark.parametrize("schema", ["", "a..b", ".a", "a."])
def test_malformed_schema_path_raises(
    conn: duckdb.DuckDBPyConnection, schema: str
) -> None:
    with pytest.raises(ValueError, match="Invalid schema path"):
        fact_table_exists(conn, "memory", schema)


def test_result_is_released(conn: duckdb.DuckDBPyConnection) -> None:
    fact_table_exists(conn, "memory", "main", table="t")
    # DuckDB 2.0 : un résultat laissé ouvert ferait lever ResourceInUseException
    conn.register("v", pd.DataFrame({"a": [1]}))
