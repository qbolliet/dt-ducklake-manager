# dt-ducklake-manager

`dt-ducklake-manager` construit et gère une base de données DuckLake à partir d'un jeu de
données tabulaire. Il est conçu pour les tableaux de bord et les pipelines de
prédiction par apprentissage automatique.

## Objectifs

Le package couvre tout le cycle de vie d'une base de données DuckLake. Il permet de :

- **construire** un schéma structuré à partir de n'importe quel jeu de données tabulaire ;
- **mettre à jour** la base avec des observations nouvelles ou modifiées (upsert) ;
- **supprimer** des lignes selon des conditions de filtrage ;
- **auditer et valider** l'intégrité de la base à plusieurs niveaux de contrôle ;
- **entretenir** le stockage physique (compaction des fichiers, expiration des snapshots) ;
- **alimenter les pipelines** avec des écritures idempotentes (création puis
  upsert) et des flux de changements (ce qui a changé depuis un snapshot)

Chaque jeu de données résultat repose sur exactement trois tables :

- La `fact_table` contient les observations. Les colonnes catégorielles y
  stockent directement leurs **libellés d'origine**. L'encodage par
  dictionnaire de Parquet absorbe le coût de stockage, si bien qu'aucun code
  synthétique n'est nécessaire.
- La table `metadata` décrit chaque colonne de la table de faits, à raison d'une
  ligne par colonne. Elle forme le contrat entre la base et l'interface. Elle
  porte le libellé, le type SQL, les indicateurs de clé primaire et de variable
  catégorielle, la hiérarchie des colonnes (`parent_name`), le lien entre un
  code et son libellé (`label_for`) et les champs d'interface `unit`,
  `display_format`, `family`, `description` et `default_aggregation`.
- La table `dataset_metadata` décrit le jeu de données résultat lui-même. Elle porte
  son titre, sa description, sa source, sa date de dernière mise à jour, sa
  version de schéma et `cluster_by`, la clé de tri physique.

La page [Schéma et modèle de données](schema.md) décrit ce modèle en détail. La
page [Cycle de vie du stockage et maintenance](maintenance.md) explique comment
le stockage physique reste efficace dans la durée.

![Schéma du stockage des tables](assets/schema_bdd.png)

Le package lit les DataFrames d'entrée via
[narwhals](https://narwhals-dev.github.io/narwhals/). Il accepte donc pandas,
polars et tout autre backend pris en charge par narwhals.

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

## Utilisation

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

# 0. Ouvrir une connexion attachée au catalogue DuckLake
connection = DuckLakeConnector(
    catalog_path="outputs/catalog.ducklake",
    data_path="outputs/data/",
).connect()

# 1. Construire le schéma à partir d'un jeu de données initial, avec une
# hiérarchie de colonnes (commune -> region) et des métadonnées d'interface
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
    dataset_label="Scores par commune",
)
builder.build_schema(
    column_metadata={"score": {"unit": "%", "default_aggregation": "AVG"}},
    cluster_by=["date", "region"],
    run_id="build-2026-01-01",
)

# 2. Mettre à jour la base avec de nouvelles observations (upsert) et ajouter
# une nouvelle colonne au passage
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
    column_metadata={"rank": {"label": "Rang", "default_aggregation": "MIN"}},
    run_id="update-2026-01-02",
)

# 3. Supprimer les lignes qui vérifient une condition
deleter = DatabaseDeleter(connection=connection)
deleter.delete_rows(filters=[("score", "<", 0.6)])

# 4. Auditer l'intégrité de la base à la demande. Chaque écriture lance déjà
# l'audit BASIC, peu coûteux. COMPREHENSIVE parcourt aussi la table de faits.
auditor = DatabaseAuditor(connection=connection)
report = auditor.validate_database(ValidationLevel.COMPREHENSIVE)
print(report.recommendations)

# 5. Lancer la maintenance selon des indicateurs de stockage mesurés. Elle
# n'est jamais destructrice sans activation explicite.
maintenance = DuckLakeMaintenance(connection)
maintenance.maintain(MaintenancePolicy(retention_days=30))
```

Une colonne de code peut aussi porter ses propres colonnes de libellés, par
exemple un code de nomenclature libellé en français et en anglais. L'argument
`value_labels` du builder déclare ce lien (voir
[Codes et libellés](schema.md#codes-et-libelles)).

Les étapes d'un pipeline peuvent s'appuyer sur les fonctions de
`dt_ducklake_manager.tables`. `write_dataframe` construit un jeu de données résultat
lors de sa première écriture, puis le met à jour grâce à sa clé primaire.
`changes_since` et `current_snapshot` indiquent à une étape en aval ce qui a
changé depuis le dernier snapshot qu'elle a traité (voir
[Fonctions de table pour les pipelines](tables.md)).

Le dossier `notebooks/` contient des exemples plus détaillés et des
démonstrations du paramétrage.

## Licence

MIT
