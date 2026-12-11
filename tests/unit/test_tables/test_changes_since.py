"""Tests of :func:`dt_ducklake_manager.tables.changes_since` and ``current_snapshot``.

On a real DuckLake catalog: the operation report of a write tells an effective
write from an upsert of unchanged values (which still commits a snapshot);
``changes_since`` counts the inserted, updated and deleted rows since a
watermark snapshot, reports the smallest value of the requested time column,
ignores metadata-only snapshots, collects the touched keys on request, honours
a pinned upper bound, and fails explicitly on a watermark ahead of the catalog
or whose snapshots were expired.
"""

# Importation des modules
# Modules de base
from typing import Any

import duckdb
import pandas as pd

# Module de tests
import pytest

# Modules du package
from dt_ducklake_manager.tables import (
    FACT_TABLE,
    TableChanges,
    WriteResult,
    changes_since,
    current_snapshot,
    write_dataframe_with_report,
)

# Utilitaires de tests
from tests.utils.ducklake import requires_ducklake

# Catalogue DuckLake réel requis par tout le module
pytestmark = requires_ducklake

# Clé primaire et colonne temporelle des données de test
PRIMARY_KEYS = ["geo", "period"]
TIME = "period"
# Observations initiales (geo, period) → valeur
BASE = {("FR", "2020"): 1.0, ("FR", "2021"): 2.0, ("DE", "2022"): 3.0}

Lake = tuple[duckdb.DuckDBPyConnection, str]


# Fonction de construction d'un jeu d'observations
def _frame(values: dict[tuple[str, str], float]) -> pd.DataFrame:
    """Build observations ``(geo, period) → value``."""
    return pd.DataFrame(
        [
            {"geo": geo, "period": period, "value": value}
            for (geo, period), value in values.items()
        ]
    )


# Fonction d'écriture dans le schéma de test
def _write(
    conn: duckdb.DuckDBPyConnection, alias: str, values: dict[tuple[str, str], float]
) -> WriteResult:
    """Write ``values`` into schema ``s1`` (creation, then upsert)."""
    return write_dataframe_with_report(
        conn, _frame(values), PRIMARY_KEYS, catalog_alias=alias, schema="s1"
    )


# Fonction de lecture directe du snapshot courant
def _current(conn: duckdb.DuckDBPyConnection, alias: str) -> int:
    """Read the current snapshot id without going through the helper under test."""
    rows: list[Any] = conn.execute(
        f"SELECT * FROM ducklake_current_snapshot('{alias}')"
    ).fetchall()
    return int(rows[0][0])


def test_report_tells_effective_writes_from_unchanged_ones(lake_conn: Lake) -> None:
    conn, alias = lake_conn

    created = _write(conn, alias, BASE)
    unchanged = _write(conn, alias, BASE)
    revised = _write(conn, alias, {**BASE, ("FR", "2021"): 2.5})

    assert created.created is True
    assert created.rows_changed == 3
    # Upsert de valeurs identiques : snapshot créé, aucune ligne écrite
    assert unchanged.created is False
    assert unchanged.rows_changed == 0
    assert unchanged.report is not None
    assert unchanged.report.snapshot_after is not None
    assert unchanged.report.snapshot_before is not None
    assert unchanged.report.snapshot_after > unchanged.report.snapshot_before
    assert revised.rows_changed == 1


def test_current_snapshot_matches_the_catalog(lake_conn: Lake) -> None:
    conn, alias = lake_conn
    before = current_snapshot(conn, alias)

    _write(conn, alias, BASE)

    assert before is not None
    assert current_snapshot(conn, alias) == _current(conn, alias) > before


def test_current_snapshot_requires_a_ducklake_catalog() -> None:
    with pytest.raises(duckdb.Error):
        current_snapshot(duckdb.connect(":memory:"), "memory")


def test_counts_rows_and_earliest_period(lake_conn: Lake) -> None:
    conn, alias = lake_conn
    _write(conn, alias, BASE)
    watermark = _current(conn, alias)

    # Upsert inchangé (snapshot de simple horodatage) : aucun changement
    _write(conn, alias, BASE)
    assert not changes_since(conn, alias, "s1", watermark, time_column=TIME).modified

    # Révision de 2021, ajout de 2023, suppression de DE 2022
    _write(conn, alias, {**BASE, ("FR", "2021"): 2.5, ("FR", "2023"): 4.0})
    conn.execute(f"DELETE FROM {alias}.s1.{FACT_TABLE} WHERE geo = 'DE'")
    changes = changes_since(conn, alias, "s1", watermark, time_column=TIME)

    assert changes.since_snapshot == watermark
    assert changes.current_snapshot == _current(conn, alias)
    assert (changes.rows_inserted, changes.rows_updated, changes.rows_deleted) == (
        1,
        1,
        1,
    )
    assert changes.min_time_period == "2021"
    # Point de reprise à jour : plus rien à recalculer
    up_to_date = changes_since(conn, alias, "s1", changes.current_snapshot)
    assert up_to_date == TableChanges(
        since_snapshot=changes.current_snapshot,
        current_snapshot=changes.current_snapshot,
    )


def test_time_column_is_optional_and_case_insensitive(lake_conn: Lake) -> None:
    conn, alias = lake_conn
    _write(conn, alias, BASE)
    watermark = _current(conn, alias)
    _write(conn, alias, {**BASE, ("FR", "2021"): 2.5})

    # Sans colonne temporelle : comptages seuls
    no_time = changes_since(conn, alias, "s1", watermark)
    assert no_time.rows_updated == 1
    assert no_time.min_time_period is None
    # Casse indifférente ; colonne absente : minimum inconnu, sans erreur
    assert (
        changes_since(
            conn, alias, "s1", watermark, time_column="PERIOD"
        ).min_time_period
        == "2021"
    )
    assert (
        changes_since(
            conn, alias, "s1", watermark, time_column="missing"
        ).min_time_period
        is None
    )
    # Premier passage : même règle
    assert changes_since(conn, alias, "s1", None).min_time_period is None
    assert (
        changes_since(conn, alias, "s1", None, time_column=TIME).min_time_period
        == "2020"
    )


def test_none_watermark_counts_current_rows(lake_conn: Lake) -> None:
    conn, alias = lake_conn

    # Table absente : aucun changement
    absent = changes_since(conn, alias, "s1", None, time_column=TIME)
    assert not absent.modified
    assert absent.min_time_period is None
    assert absent.changed_keys is None

    _write(conn, alias, BASE)
    changes = changes_since(conn, alias, "s1", None, time_column=TIME)

    assert changes.rows_inserted == 3
    assert changes.min_time_period == "2020"
    assert changes.current_snapshot == _current(conn, alias)


def test_missing_schema_yields_no_change(lake_conn: Lake) -> None:
    conn, alias = lake_conn
    _write(conn, alias, BASE)

    changes = changes_since(conn, alias, "absent", None, key_columns=["geo"])

    assert not changes.modified
    assert changes.current_snapshot == _current(conn, alias)
    assert changes.key_columns == ("geo",)
    assert changes.changed_keys == frozenset()


def test_rejects_unknown_watermarks(lake_conn: Lake) -> None:
    conn, alias = lake_conn
    _write(conn, alias, BASE)
    old = _current(conn, alias) - 1
    _write(conn, alias, {**BASE, ("FR", "2020"): 9.0})
    _write(conn, alias, {**BASE, ("FR", "2020"): 8.0})
    current = _current(conn, alias)

    # Point de reprise en avance sur le catalogue
    with pytest.raises(ValueError, match="ahead"):
        changes_since(conn, alias, "s1", current + 1)

    # Snapshots expirés : changements inconnus, recalcul complet requis
    conn.execute(
        f"CALL ducklake_expire_snapshots('{alias}', versions => [{old + 1}, {old + 2}])"
    )
    with pytest.raises(ValueError, match="no longer available"):
        changes_since(conn, alias, "s1", old)


def test_reports_touched_keys(lake_conn: Lake) -> None:
    conn, alias = lake_conn
    _write(conn, alias, BASE)
    watermark = _current(conn, alias)

    # Sans clés demandées : aucune clé collectée
    assert changes_since(conn, alias, "s1", watermark).changed_keys is None
    # Aucune modification : ensemble vide (et non None) quand des clés sont demandées
    _write(conn, alias, BASE)
    assert (
        changes_since(conn, alias, "s1", watermark, key_columns=["geo"]).changed_keys
        == frozenset()
    )

    # Révision de FR 2021, suppression de DE 2022 (pré-images et suppressions comprises)
    _write(conn, alias, {**BASE, ("FR", "2021"): 2.5})
    conn.execute(f"DELETE FROM {alias}.s1.{FACT_TABLE} WHERE geo = 'DE'")
    changes = changes_since(conn, alias, "s1", watermark, key_columns=["GEO", "Period"])

    # Orthographe de la table conservée, clés de toutes les lignes touchées
    assert changes.key_columns == ("geo", "period")
    assert changes.changed_keys == frozenset({("FR", "2021"), ("DE", "2022")})


def test_first_run_returns_every_key(lake_conn: Lake) -> None:
    conn, alias = lake_conn

    # Table absente : ensemble vide
    assert (
        changes_since(conn, alias, "s1", None, key_columns=["geo"]).changed_keys
        == frozenset()
    )

    _write(conn, alias, BASE)
    changes = changes_since(conn, alias, "s1", None, key_columns=["geo"])

    assert changes.changed_keys == frozenset({("FR",), ("DE",)})


def test_until_snapshot_pins_the_upper_bound(lake_conn: Lake) -> None:
    conn, alias = lake_conn
    _write(conn, alias, BASE)
    watermark = _current(conn, alias)
    _write(conn, alias, {**BASE, ("FR", "2020"): 9.0})
    pinned = current_snapshot(conn, alias)

    # Écriture concurrente postérieure à l'épinglage : ignorée jusqu'au run suivant
    _write(conn, alias, {**BASE, ("FR", "2020"): 9.0, ("DE", "2022"): 7.0})
    changes = changes_since(
        conn, alias, "s1", watermark, key_columns=["geo"], until_snapshot=pinned
    )
    following = changes_since(
        conn, alias, "s1", changes.current_snapshot, key_columns=["geo"]
    )

    assert changes.current_snapshot == pinned
    assert changes.changed_keys == frozenset({("FR",)})
    assert following.changed_keys == frozenset({("DE",)})
    # Premier passage épinglé : état de la table au snapshot borne
    first = changes_since(conn, alias, "s1", None, until_snapshot=watermark)
    assert (first.rows_inserted, first.current_snapshot) == (3, watermark)


def test_rejects_bad_bounds_and_columns(lake_conn: Lake) -> None:
    conn, alias = lake_conn
    _write(conn, alias, BASE)
    current = _current(conn, alias)

    with pytest.raises(ValueError, match="until_snapshot"):
        changes_since(conn, alias, "s1", None, until_snapshot=current + 1)
    with pytest.raises(ValueError, match="ahead"):
        changes_since(conn, alias, "s1", current, until_snapshot=current - 1)
    with pytest.raises(ValueError, match="not found"):
        changes_since(conn, alias, "s1", current - 1, key_columns=["missing"])
    with pytest.raises(ValueError, match="Invalid schema path"):
        changes_since(conn, alias, "a..b", None)


def test_nested_schema_changes(lake_conn: Lake) -> None:
    conn, alias = lake_conn
    write_dataframe_with_report(
        conn, _frame(BASE), PRIMARY_KEYS, catalog_alias=alias, schema="sales.europe"
    )

    # Premier passage sur un schéma imbriqué, résolu par son chemin complet
    changes = changes_since(conn, alias, "sales.europe", None, time_column=TIME)

    assert changes.rows_inserted == 3
    assert changes.min_time_period == "2020"


def test_snapshot_readers_release_their_result(lake_conn: Lake) -> None:
    conn, alias = lake_conn
    _write(conn, alias, BASE)

    # DuckDB 2.0 : un résultat laissé ouvert ferait lever ResourceInUseException
    # au register() suivant sur la connexion
    current_snapshot(conn, alias)
    conn.register("after_current_snapshot", _frame(BASE))
    # Premier passage sans clés : la requête d'agrégat est la dernière exécutée
    changes_since(conn, alias, "s1", None)
    conn.register("after_changes_since", _frame(BASE))
