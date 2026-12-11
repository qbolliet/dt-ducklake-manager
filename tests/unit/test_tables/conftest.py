# Importation des modules
# Modules de base
from collections.abc import Iterator
from pathlib import Path

import duckdb

# Module de tests
import pytest

# Utilitaires de tests
from tests.utils.ducklake import file_backed_catalog


# Fixture fournissant un catalogue DuckLake sur fichier, monté sans connecteur
@pytest.fixture
def lake_conn(tmp_path: Path) -> Iterator[tuple[duckdb.DuckDBPyConnection, str]]:
    """Provide a file-based DuckLake catalog attached as ``db``, schema ``s1`` created.

    Skips the test when the DuckLake extension cannot be loaded (offline).

    Args:
        tmp_path: pytest temporary directory.

    Yields:
        tuple[duckdb.DuckDBPyConnection, str]: ``(conn, catalog_alias)``, the
        connection positioned on ``db.main``.
    """
    with file_backed_catalog(tmp_path) as (conn, alias):
        yield conn, alias
