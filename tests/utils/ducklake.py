# Importation des modules
# Modules de base
import contextlib
from collections.abc import Iterator
from functools import cache
from pathlib import Path

import duckdb

# Module de tests
import pytest


# Détection, une seule fois par session, de la disponibilité de l'extension
@cache
def ducklake_available() -> bool:
    """Check whether the DuckLake extension can be loaded in this environment.

    The result is cached for the whole test session: installing and loading the
    extension is attempted once, whatever the number of modules asking.

    Returns:
        bool: True if ``INSTALL ducklake; LOAD ducklake;`` succeeds.

    Examples:
        >>> isinstance(ducklake_available(), bool)
        True
    """
    try:
        conn = duckdb.connect(":memory:")
        conn.execute("INSTALL ducklake; LOAD ducklake;")
        conn.close()
        return True
    except Exception:
        return False


# Marqueur des tests exigeant un vrai catalogue DuckLake
requires_ducklake = pytest.mark.skipif(
    not ducklake_available(),
    reason="DuckLake extension unavailable in this environment",
)


# Montage d'un catalogue DuckLake sur fichier temporaire, sans connecteur
@contextlib.contextmanager
def file_backed_catalog(
    tmp_path: Path, *, alias: str = "db", schema: str = "s1"
) -> Iterator[tuple[duckdb.DuckDBPyConnection, str]]:
    """Open a file-based DuckLake catalog the way a consuming pipeline mounts it.

    Reproduces a bare mounting (``duckdb.connect(":memory:")``, ``INSTALL`` /
    ``LOAD ducklake``, ``ATTACH 'ducklake:...'``) rather than going through
    ``DuckLakeConnector``, so the table helpers are exercised on a connection
    they did not configure themselves.

    Args:
        tmp_path: Temporary folder of the test.
        alias: Alias under which the catalog is attached.
        schema: Schema created up front in the catalog.

    Yields:
        Tuple ``(conn, alias)``, the connection positioned on ``{alias}.main``.

    Examples:
        >>> with file_backed_catalog(tmp_path) as (conn, alias):  # doctest: +SKIP
        ...     conn.execute(f"SELECT 1 FROM {alias}.s1.fact_table")
    """
    # Extension indisponible (hors ligne) : test ignoré plutôt qu'en échec
    if not ducklake_available():
        pytest.skip("DuckLake extension unavailable in this environment")

    # Chemins du catalogue et des fichiers de données
    catalog_path = tmp_path / "catalog.ducklake"
    data_path = tmp_path / "data"
    data_path.mkdir(exist_ok=True)

    # Montage brut du catalogue
    conn = duckdb.connect(":memory:")
    conn.execute("INSTALL ducklake")
    conn.execute("LOAD ducklake")
    conn.execute(
        f"ATTACH 'ducklake:{catalog_path.as_posix()}' AS {alias} "
        f"(DATA_PATH '{data_path.as_posix()}')"
    )
    conn.execute(f"CREATE SCHEMA IF NOT EXISTS {alias}.{schema}")
    conn.execute(f"USE {alias}.main")

    try:
        yield conn, alias
    finally:
        # Fermeture silencieuse : un test en échec ne doit pas masquer sa cause
        with contextlib.suppress(Exception):
            conn.close()
