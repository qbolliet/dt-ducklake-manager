# Fonctions de table pour les pipelines

`dt_ducklake_manager.tables` regroupe les quelques fonctions dont toute étape de
pipeline qui produit des résultats a besoin en plus des managers de schéma. Elles
permettent d'écrire un jeu de données résultat sans se soucier de son existence
préalable, et de lire ce qui y a changé depuis la dernière exécution.

Chaque fonction reçoit une connexion DuckDB **déjà ouverte**, détenue par
l'appelant, sur laquelle le catalogue DuckLake est attaché sous `catalog_alias`.
Aucune d'elles ne modifie le catalogue ni le schéma courants de la connexion. Un
schéma se désigne par son chemin, dont les niveaux imbriqués sont joints par un
point (`schema="sales.europe"`), comme partout ailleurs dans le package.

## Écrire un jeu de données résultat

[`write_dataframe`][dt_ducklake_manager.tables.write_dataframe] construit le
schéma au premier appel et renvoie `True`.
[`DuckLakeTablesBuilder`][dt_ducklake_manager.schema.DuckLakeTablesBuilder]
écrit alors les tables `fact_table`, `metadata` et `dataset_metadata`. Aux appels
suivants, la fonction fait un upsert par clé primaire avec
[`DatabaseUpdater`][dt_ducklake_manager.operations.DatabaseUpdater] et renvoie
`False`. Les lignes absentes du lot restent intactes. Le choix dépend uniquement
de l'existence de la table de faits
([`fact_table_exists`][dt_ducklake_manager.tables.fact_table_exists]). Le même
appel sert donc à la première exécution comme à toutes les exécutions
incrémentales.

```python
import pandas as pd
from dt_ducklake_manager.connection import DuckLakeConnector
from dt_ducklake_manager.tables import write_dataframe

conn = DuckLakeConnector("outputs/catalog.ducklake", "outputs/data/").connect()

batch = pd.DataFrame(
    {"date": ["2026-01-01", "2026-01-01"], "region": ["A", "B"], "score": [0.9, 0.7]}
)
write_dataframe(
    conn,
    batch,
    ["date", "region"],
    catalog_alias="db",
    schema="predictions",
    run_id="run-2026-01-01",
    commit_message="prédictions quotidiennes",
)  # True : le schéma a été créé

write_dataframe(
    conn,
    batch.assign(score=[0.9, 0.8]),
    ["date", "region"],
    catalog_alias="db",
    schema="predictions",
)  # False : upsert, seule la région B est réécrite
```

La fonction accepte les options suivantes :

- `categorical_threshold` fixe le nombre maximal de valeurs distinctes non nulles
  pour qu'une colonne soit marquée catégorielle dans `metadata` à sa création.
  Sa valeur par défaut est `None` (aucune colonne marquée), contrairement à celle
  des managers de schéma.
- `build_options` et `update_options` transmettent des arguments nommés
  supplémentaires à `build_schema` (création) ou à `update_database` (upsert),
  par exemple `{"cluster_by": ["date"]}` ou `{"allow_new_columns": True}`.
  L'upsert ne compacte pas les fichiers par défaut. Passez
  `update_options={"compact_after_update": True}` pour compacter après chaque
  écriture. Quand les écritures sont groupées, mieux vaut laisser la compaction
  à une passe unique de [maintenance](maintenance.md), en fin d'exécution ou lors d'une maintenance
  planifiée.
- `run_id` et `commit_message` sont enregistrés sur le snapshot DuckLake
  résultant (`author` et `commit_message` de `ducklake_snapshots()`), à la
  création comme à l'upsert. Ils priment sur les mêmes clés des dictionnaires
  d'options.
- `label` sert de préfixe aux lignes de log et aux messages d'erreur. Ils permettent de renseigner un nom de jeu de données, un millésime…

Chaque appel forme une transaction DuckLake, et crée ainsi au moins un snapshot et un
fichier Parquet. Regrouper les opérations en appels moins nombreux et plus gros garde
le catalogue léger. Une mise à jour en échec lève une `ValueError` et laisse le
schéma inchangé (voir
[Transactions et récupération](architecture.md#3-transactions-et-recuperation)).

### Distinguer une écriture effective d'une écriture sans effet

Un upsert ne réécrit que les lignes dont les valeurs changent réellement, mais il
crée quand même un snapshot.
[`write_dataframe_with_report`][dt_ducklake_manager.tables.write_dataframe_with_report]
effectue la même écriture et renvoie un
[`WriteResult`][dt_ducklake_manager.tables.WriteResult]. Ce résultat porte
l'[`OperationReport`][dt_ducklake_manager.reporting.OperationReport] de
l'opération. `rows_changed` (`rows_inserted + rows_updated`) vaut `0` pour un
upsert de valeurs inchangées.

```python
from dt_ducklake_manager.tables import write_dataframe_with_report

result = write_dataframe_with_report(
    conn, batch, ["date", "region"], catalog_alias="db", schema="predictions"
)
result.created, result.rows_changed  # (False, 0)
result.report.snapshot_before, result.report.snapshot_after
```

## Ne recalculer que ce qui a changé

Une étape en aval de la base de données (une agrégation, une table de service…) peut sauter son
travail quand son entrée n'a pas changé, ou ne recalculer que la partie touchée.
[`changes_since`][dt_ducklake_manager.tables.changes_since] lit le flux de
changements de DuckLake (`ducklake_table_changes`) entre un **watermark** et le
snapshot courant. Le watermark est le dernier snapshot traité par l'étape, que
l'étape stocke elle-même. La fonction renvoie un
[`TableChanges`][dt_ducklake_manager.tables.TableChanges] :

| Champ | Signification |
| --- | --- |
| `rows_inserted`, `rows_updated`, `rows_deleted` | Nombre de lignes par type de changement. `modified` vaut `True` dès que l'un d'eux est positif. |
| `min_time_period` | Plus petite valeur de `time_column` parmi les lignes touchées (avant et après une mise à jour, ainsi que les lignes supprimées). Vaut `None` quand aucune `time_column` n'est fournie. |
| `changed_keys` | Tuples distincts de `key_columns` parmi les lignes touchées. Vaut `None` quand aucune colonne de clé n'est fournie. |
| `current_snapshot` | Borne supérieure lue, qui devient le prochain watermark de l'étape |

```python
from dt_ducklake_manager.tables import changes_since, current_snapshot

pinned = current_snapshot(conn, "db")
changes = changes_since(
    conn,
    "db",
    "predictions",
    watermark,
    time_column="date",
    key_columns=["region"],
    until_snapshot=pinned,
)
if changes.modified:
    recompute(since=changes.min_time_period, regions=changes.changed_keys)
    save_watermark(changes.current_snapshot)
```

Quelques règles méritent d'être connues :

- **Au premier appel**, `since_snapshot=None` compte toutes les lignes présentes
  à la borne supérieure comme insérées. Avec `key_columns`, chaque tuple
  distinct de la table est renvoyé. Il est ainsi préférable de choisir des colonnes grossières (un
  millésime, une période) et jamais la clé primaire d'une grande table.
- **Pour figer la lecture**, il faut lire
  [`current_snapshot`][dt_ducklake_manager.tables.current_snapshot] une seule
  fois au début de l'étape puis lire les entrées avec
  `AT (VERSION => pinned)` et passer `until_snapshot=pinned`. L'étape calcule
  ainsi sur l'état exact qu'elle enregistre comme watermark, même si un autre
  processus continue d'écrire.
- **Les snapshots qui ne touchent que les métadonnées** (un upsert dont toutes
  les lignes sont inchangées) ne comptent pas comme un changement.
- **Les colonnes** passées dans `time_column` et `key_columns` sont reconnues
  sans tenir compte de la casse et restituées avec l'orthographe de la table.
  Une colonne de clé absente lève une `ValueError`. Une colonne de temps absente
  donne `min_time_period = None`.
- **Une table absente** ne produit aucun changement, et un `changed_keys` vide
  quand des colonnes de clé sont demandées.
- **Une fois les snapshots expirés**, les changements ne sont plus connus. Dès
  que `ducklake_expire_snapshots` a supprimé les snapshots qui suivent le
  watermark, `changes_since` lève une `ValueError`. L'étape doit alors tout
  recalculer, puis repartir de `changes_since(..., None)`. Un watermark en
  avance sur le catalogue lève aussi une `ValueError`. L'expiration des
  snapshots relève donc de la maintenance planifiée. Sa rétention doit dépasser
  le plus long intervalle entre deux exécutions de n'importe quelle étape en
  aval (voir [Cycle de vie du stockage et maintenance](maintenance.md)).
