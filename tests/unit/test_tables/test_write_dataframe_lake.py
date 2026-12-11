"""Tests of :func:`dt_ducklake_manager.tables.write_dataframe` on a DuckLake catalog.

Creation of the fact table on the first call, upsert by primary key on the
following ones (rows not supplied preserved), non-default alias with the
connection positioned on another catalog, labels that look like missing values
or carry leading zeros written verbatim, and idempotence of an identical
rewrite (snapshot committed, no row changed).
"""

# Importation des modules
# Modules de base
from pathlib import Path

import duckdb
import pandas as pd

# Modules du package
from dt_ducklake_manager.tables import (
    FACT_TABLE,
    fact_table_exists,
    write_dataframe,
    write_dataframe_with_report,
)

# Utilitaires de tests
from tests.utils.ducklake import file_backed_catalog, requires_ducklake

# Catalogue DuckLake réel requis par tout le module
pytestmark = requires_ducklake


def test_create_then_upsert(lake_conn: tuple[duckdb.DuckDBPyConnection, str]) -> None:
    conn, alias = lake_conn
    batch1 = pd.DataFrame({"id": [1, 2, 3], "val": [10, 20, 30]})
    batch2 = pd.DataFrame({"id": [2, 4], "val": [999, 40]})

    # Premier appel : la table de faits n'existe pas → création → True
    assert write_dataframe(conn, batch1, ["id"], catalog_alias=alias, schema="s1")
    assert fact_table_exists(conn, alias, "s1") is True

    # Second appel : la table existe → upsert → False
    assert (
        write_dataframe(conn, batch2, ["id"], catalog_alias=alias, schema="s1") is False
    )

    # Lignes préservées : id 1 et 3 intacts, id 2 mis à jour, id 4 inséré
    rows = conn.execute(
        f"SELECT id, val FROM {alias}.s1.{FACT_TABLE} ORDER BY id"
    ).fetchall()
    assert rows == [(1, 10), (2, 999), (3, 30), (4, 40)]


def test_non_default_alias_with_connection_on_another_catalog(tmp_path: Path) -> None:
    # Alias différent du défaut des gestionnaires et connexion hors du catalogue
    # cible : l'alias doit être propagé, sans repli silencieux sur « db »
    with file_backed_catalog(tmp_path, alias="lake") as (conn, alias):
        conn.execute("USE memory")
        batch1 = pd.DataFrame({"id": [1, 2], "val": [10, 20]})
        batch2 = pd.DataFrame({"id": [2, 3], "val": [200, 30]})

        assert write_dataframe(conn, batch1, ["id"], catalog_alias=alias, schema="s1")
        assert fact_table_exists(conn, alias, "s1") is True
        assert not write_dataframe(
            conn, batch2, ["id"], catalog_alias=alias, schema="s1"
        )

        # Données écrites dans le catalogue cible, upsert appliqué
        rows = conn.execute(
            f"SELECT id, val FROM {alias}.s1.{FACT_TABLE} ORDER BY id"
        ).fetchall()
        assert rows == [(1, 10), (2, 200), (3, 30)]

        # Rien n'a fui dans le catalogue courant, position de la session intacte
        assert fact_table_exists(conn, "memory", "s1") is False
        assert conn.execute("SELECT current_database()").fetchall() == [("memory",)]


def test_ambiguous_labels_round_trip_and_rewrite_is_idempotent(
    lake_conn: tuple[duckdb.DuckDBPyConnection, str],
) -> None:
    conn, alias = lake_conn
    # Libellé « NA » (pays) jamais lu comme manquant, codes à zéros de tête
    # conservés, valeur manquante légitime sur une ligne
    data = pd.DataFrame(
        {
            "partner": ["NA", "NA", "NO", "NL"],
            "product": ["01012100"] * 4,
            "flow": ["1", "2", "1", "1"],
            "value": [7.0, None, 8.0, 9.0],
        }
    )
    keys = ["partner", "product", "flow"]

    created = write_dataframe_with_report(
        conn, data, keys, catalog_alias=alias, schema="s1"
    )
    assert created.created is True

    rows = conn.execute(
        f"SELECT partner, product, flow, value FROM {alias}.s1.{FACT_TABLE} "
        "ORDER BY partner, flow"
    ).fetchall()
    assert rows == [
        ("NA", "01012100", "1", 7.0),
        ("NA", "01012100", "2", None),
        ("NL", "01012100", "1", 9.0),
        ("NO", "01012100", "1", 8.0),
    ]

    # Second passage identique : snapshot créé, aucune ligne insérée ni modifiée
    rewritten = write_dataframe_with_report(
        conn, data, keys, catalog_alias=alias, schema="s1"
    )
    assert rewritten.created is False
    assert rewritten.rows_changed == 0
    assert rewritten.report is not None
    assert rewritten.report.snapshot_after is not None
    assert rewritten.report.snapshot_before is not None
    assert rewritten.report.snapshot_after > rewritten.report.snapshot_before


def test_commit_options_are_recorded_on_the_snapshot(
    lake_conn: tuple[duckdb.DuckDBPyConnection, str],
) -> None:
    conn, alias = lake_conn
    data = pd.DataFrame({"id": [1], "val": [1.0]})

    write_dataframe(
        conn,
        data,
        ["id"],
        catalog_alias=alias,
        schema="s1",
        run_id="run-1",
        commit_message="first write",
    )
    write_dataframe(
        conn,
        data.assign(val=2.0),
        ["id"],
        catalog_alias=alias,
        schema="s1",
        run_id="run-2",
        commit_message="second write",
    )

    # Auteur et message de chaque écriture sur son snapshot
    snapshots = conn.execute(
        f"SELECT author, commit_message FROM ducklake_snapshots('{alias}') "
        "WHERE author IS NOT NULL ORDER BY snapshot_id"
    ).fetchall()
    assert snapshots[-2:] == [("run-1", "first write"), ("run-2", "second write")]


def test_nested_schema_is_created_then_upserted(
    lake_conn: tuple[duckdb.DuckDBPyConnection, str],
) -> None:
    conn, alias = lake_conn
    batch1 = pd.DataFrame({"id": [1, 2], "val": [10, 20]})
    batch2 = pd.DataFrame({"id": [2], "val": [200]})

    assert write_dataframe(
        conn, batch1, ["id"], catalog_alias=alias, schema="sales.europe"
    )
    # Schéma imbriqué reconnu par son chemin complet : upsert, pas de reconstruction
    assert not write_dataframe(
        conn, batch2, ["id"], catalog_alias=alias, schema="sales.europe"
    )
    assert fact_table_exists(conn, alias, "europe") is False

    rows = conn.execute(
        f'SELECT id, val FROM "{alias}"."sales"."europe".{FACT_TABLE} ORDER BY id'
    ).fetchall()
    assert rows == [(1, 10), (2, 200)]
