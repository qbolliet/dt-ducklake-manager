# Cycle de vie du stockage et maintenance

Les fichiers Parquet de DuckLake sont immuables. Chaque `UPDATE`, `DELETE` ou
changement de schéma produit de nouveaux fichiers au lieu de réécrire les
fichiers existants. Les anciens fichiers restent référencés par les snapshots
précédents (time travel). Sans entretien, les petits fichiers et les marqueurs de
suppression s'accumulent et dégradent les performances de lecture. Cette page
explique le modèle physique des données et les opérations disponibles. Elle indique quand
lancer chacune d'elles et comment lire ce qu'une opération a réellement fait.

## Copie sur écriture et fichiers de suppression

Un `UPDATE` de 5 000 lignes sur un fichier de 20 000 lignes laisse trois
fichiers enregistrés sur le disque :

- un nouveau fichier de données de 5 000 lignes, qui porte l'identifiant interne
  de chaque ligne
- un fichier de suppression `…-delete.parquet`, qui désigne 5 000 positions dans
  l'*ancien* fichier
- l'ancien fichier, intact, que le snapshot antérieur à la mise à jour référence
  toujours

Une lecture brute du répertoire de données (`read_parquet('**/*.parquet')`)
montre alors 30 000 lignes réparties sur trois fichiers issus de snapshots
différents. **Cet artefact vient de la lecture directe du répertoire** et ne
signale aucun problème de données. La vue logique de DuckLake
(`SELECT * FROM catalog.schema.table`) reste correcte à tout instant.

Un `DELETE` qui supprime *toutes* les lignes d'un fichier se comporte autrement.
Il ne crée aucun fichier de suppression et retire simplement le fichier du
snapshot courant (`delete_file_count = 0` après un `DELETE FROM t` sans clause
`WHERE`).

## Inlining des données

L'inlining des données (data inlining) est actif par défaut. Un petit `INSERT`
ne produit **aucun** fichier Parquet, car les lignes sont stockées dans le
catalogue lui-même (`{inlined_insert=[1]}` dans le snapshot résultant). L'option
`DATA_INLINING_ROW_LIMIT` de l'`ATTACH` contrôle ce comportement. La valeur `0`
le désactive complètement, ce qui est utile pour les tests qui inspectent
directement les fichiers. On peut aussi régler la limite plus tard avec
`set_option('data_inlining_row_limit', n)`.
[`DuckLakeMaintenance.flush_inlined_data`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.flush_inlined_data]
écrit les lignes inlinées dans des fichiers Parquet et renvoie
`(schema, table, rows_flushed)` pour chaque table.

La politique suivante est conseillée :

- `0` pour la construction initiale, afin que chaque ligne arrive immédiatement
  dans Parquet
- quelques milliers de lignes pendant les mises à jour incrémentales
- un flush lors de la maintenance planifiée, avant tout processus qui lit
  directement les fichiers de données

## Opérations disponibles

| Opération | Effet | Quand | Risque |
|---|---|---|---|
| [`rewrite_data_files(delete_threshold)`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.rewrite_data_files] | Réécrit les fichiers dont la part de lignes supprimées dépasse le seuil. **Sans seuil explicite, l'opération ne fait rien**, même avec 25 % de suppressions. | Après chaque mise à jour ou suppression (`delete_threshold` entre 0,1 et 0,3) | Aucun, car les anciens fichiers restent lisibles par time travel |
| [`merge_files(max_file_size)`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.merge_files] | Fusionne des fichiers adjacents en fichiers d'au plus `max_file_size` octets (par défaut la `target_file_size` du catalogue), **triés selon la clé `SORTED BY` de la table**. Les fichiers qui portent des suppressions sont ignorés et doivent d'abord être réécrits. `min_file_size` est une borne **inférieure**. Les fichiers *plus petits* qu'elle sont exclus de la fusion, si bien qu'elle n'est pas fixée par défaut. `newer_than` et `older_than` limitent la fusion aux fichiers d'une fenêtre temporelle de snapshots (compaction incrémentale). | Après une écriture ou une série d'écritures (via `compact`), et après `recluster` | Aucun |
| [`flush_inlined_data`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.flush_inlined_data] | Écrit dans Parquet les lignes inlinées du catalogue | Lors de la maintenance planifiée, ou avant une lecture directe des fichiers | Aucun |
| [`set_sorted_by` / `reset_sorted_by`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.set_sorted_by] | Définit ou supprime la clé de tri DuckLake. Préférez `update_cluster_by`, qui garde `dataset_metadata.cluster_by` synchronisé. | Pour changer l'ordre de tri physique | Aucun, car seules les écritures et fusions futures sont concernées |
| [`recluster()`][dt_ducklake_manager.maintenance.policy.DuckLakeMaintenance.recluster] | Réécrit toute la table triée selon `cluster_by`, en réalignant `SORTED BY` dessus si besoin | Quand le chevauchement des plages de fichiers dégrade l'élagage (voir [Recluster et indicateur de chevauchement](#recluster-et-indicateur-de-chevauchement)), typiquement après N mises à jour | Réécriture complète. Le stockage double jusqu'au nettoyage. |
| [`set_partitioned_by` / `repartition`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.repartition] | Change les clés de partitionnement, pour les écritures futures seulement ou avec réécriture | Quand la stratégie de filtrage change sur une colonne de très faible cardinalité (voir [Partitionnement](#partitionnement)) | `repartition` réécrit toute la table, comme `recluster` |
| [`expire_snapshots(older_than_days)`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.expire_snapshots] | Rend inaccessibles les snapshots antérieurs à la date limite | **Uniquement en maintenance planifiée**, avec une rétention explicite | **Détruit le time travel** au-delà de la rétention |
| [`cleanup_files`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.cleanup_files] | Supprime les fichiers qu'aucun snapshot actif ne référence | Après `expire_snapshots`. C'est la seule étape qui libère réellement de l'espace disque. | Irréversible |
| [`delete_orphaned_files`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.delete_orphaned_files] | Supprime les fichiers de `data_path` que le catalogue ne connaît pas | Après un incident (transaction interrompue, copie manuelle de fichiers). Lancez toujours d'abord un `dry_run`. | Irréversible |

## Le cycle réécriture → fusion → expiration → nettoyage

La *réécriture* (rewrite, merge, flush) peut suivre chaque écriture et reste
toujours sûre, car les anciens fichiers restent accessibles par time travel.
L'*expiration* et le *nettoyage* n'ont cependant lieu qu'en maintenance planifiée, car ce
sont eux qui détruisent réellement la capacité de récupération et libèrent
l'espace.

Les opérations d'écriture (`DatabaseUpdater.update_database`,
`DatabaseUpdater.add_columns`, `DatabaseUpdater.update_value_labels`,
`DatabaseDeleter.delete_rows`) peuvent lancer la moitié sûre de ce cycle juste
après leur propre commit, via
[`DuckLakeMaintenance.compact`][dt_ducklake_manager.maintenance.procedures.DuckLakeProcedures.compact].
Cette méthode exécute `rewrite_data_files`, puis `merge_files` jusqu'à la
`target_file_size` du catalogue. L'ordre compte, car la fusion ignore les
fichiers qui portent des suppressions. La compaction ne se déclenche qu'avec
`compact_after_update=True`. La valeur par défaut est `False`, pour qu'une
rafale d'écritures n'exécute pas une compaction à chaque appel. Il est préférable dans ce cas de
compacter une seule fois à la fin des procédures d'écriture. Sur une connexion sans catalogue DuckLake
(tests en mémoire), la compaction n'a pas lieu.

Les opérations d'écriture n'appellent jamais `expire_snapshots`,
`cleanup_files` ni `delete_orphaned_files`. Seul un appel délibéré à `maintain` les déclenche.

### Compaction incrémentale

Sur une grande base de données, un manager du catalogue Ducklake (`DatabaseUpdater`, `DatabaseDeleter`) construit avec
`compaction_window=timedelta(days=7)`
limite la fusion qui suit l'écriture aux fichiers écrits par les snapshots des
sept derniers jours (`merge_files(newer_than=…)`). Les fichiers plus anciens sont
laissés à la maintenance planifiée. `MaintenancePolicy(max_compacted_files=…)`
limite le nombre d'opérations lancées par chaque réécriture et chaque fusion
d'une maintenance. Chaque opération produit un fichier, et cette limite plafonne
donc la mémoire consommée.

## Recluster et indicateur de chevauchement

DuckLake élague les fichiers grâce aux statistiques min/max de chaque fichier
sur les colonnes de `cluster_by` (`ducklake_file_column_stats`, visibles sous
`Total Files Read` dans `EXPLAIN ANALYZE`). Il s'appuie ensuite sur les
statistiques des row groups Parquet à l'intérieur de chaque fichier. Ces deux
mécanismes ne servent que si les données sont physiquement regroupées selon ces
colonnes. `cluster_by` est la clé `SORTED BY` de la table, si bien que DuckLake
trie chaque `INSERT` et chaque fusion selon cette clé. Chaque lot n'est
cependant trié qu'*en lui-même*, et non dans l'ordre global de la table. Les
lignes réécrites par un `UPDATE` ne sont triées qu'à la fusion suivante. Les
plages des fichiers se chevauchent donc progressivement.

[`storage_report()`][dt_ducklake_manager.maintenance.policy.DuckLakeMaintenance.storage_report]
mesure `overlap_ratio`. Cet indicateur donne la part des fichiers actifs et non
vides dont la plage `[min, max]` sur la première colonne de `cluster_by`
chevauche la plage d'un autre fichier. Les inégalités sont strictes. Deux
fichiers qui partagent seulement une valeur à l'extrémité de l'intervalle qu'elles couvrent ne se chevauchent pas, alors
que deux plages identiques se chevauchent. Cette indicateur permet décider si
[`recluster`][dt_ducklake_manager.maintenance.policy.DuckLakeMaintenance.recluster]
vaut le coût de réécriture des fichiers. Le recluster réécrit toute la table dans une seule transaction
(`CREATE TEMP TABLE … AS SELECT *`, `DELETE FROM table`, puis
`INSERT … SELECT` trié par DuckLake selon `SORTED BY`). L'insertion s'exécute
avec `threads = 1` pour que les fichiers produits soient disjoints et monotones
plutôt qu'entrelacés. Le stockage double temporairement, jusqu'à ce que
`expire_snapshots` puis `cleanup_files` libèrent les anciens fichiers.

**Le recluster n'a d'intérêt qu'au-delà de quelques millions de lignes.** En
dessous de quelques millions de lignes, il est préférable de paramétrer `recluster=False` et laisser
`storage_report().overlap_ratio` augmenter, car c'est sans conséquence.

## Partitionnement

Le partitionnement complète le tri physique sur `cluster_by`.
DuckLake écrit un répertoire par valeur de partition. Le partitionnement n'est
donc rentable que sur une colonne de **très faible cardinalité** que presque
toutes les requêtes filtrent (une version de modèle ou une année, par exemple).
Sur toute autre colonne, il multiplie les petits fichiers. La classe de construction
des bases de données accepte `partition_by`. Sur une table existante, on utilise les méthodes
suivantes :

```python
maintenance.set_partitioned_by("fact_table", partition_by=["model_version"])
maintenance.reset_partitioned_by("fact_table")  # écritures futures seulement
maintenance.repartition("fact_table", partition_by=["year(date)"])  # + réécriture
```

`set_partitioned_by` et `reset_partitioned_by` n'affectent que les fichiers
écrits ensuite. `repartition` réinitialise les clés et applique les nouvelles.
Il réécrit et fusionne ensuite les fichiers existants pour qu'ils adoptent la
nouvelle organisation, sauf avec `run_maintenance=False`. Cette réécriture
complète a le même coût de stockage que `recluster`. Les expressions de
partition sont passées telles quelles (`'country'`, `'year(ts)'`, `'month(ts)'`,
`'bucket(8, user_id)'`).

## `MaintenancePolicy` et `maintain`

[`MaintenancePolicy`][dt_ducklake_manager.maintenance.policy.MaintenancePolicy]
regroupe tous les seuils qui décident quelles étapes de maintenance valent la
peine d'être lancées. Tout comportement destructeur ou coûteux doit être activé
explicitement. Par défaut, rien n'expire, rien n'est supprimé et la table n'est
jamais re-triée.

| Champ | Défaut | Signification |
|---|---|---|
| `delete_threshold` | `0.1` | Seuil transmis à `rewrite_data_files` |
| `min_file_size_bytes` | `100_000_000` | Taille en dessous de laquelle un fichier de données compte comme « petit ». Elle décide seulement si l'étape de fusion s'exécute. La fusion elle-même va jusqu'à la `target_file_size` du catalogue. |
| `max_small_files` | `10` | `merge_files` s'exécute quand le nombre de petits fichiers dépasse cette valeur |
| `flush_inlined` | `True` | Écrit les lignes inlinées quand il en existe |
| `max_overlap_ratio` | `0.5` | `recluster` s'exécute quand `overlap_ratio` dépasse cette valeur (et que `recluster=True`) |
| `recluster` | `False` | Autorise l'étape de recluster, qui réécrit toute la table |
| `retention_days` | `None` | Rétention des snapshots pour l'expiration et le nettoyage. Avec `None`, rien n'expire jamais. |
| `delete_orphaned` | `False` | Autorise `delete_orphaned_files` |
| `dry_run` | `False` | Journalise ce qui s'exécuterait sans rien modifier |

[`DuckLakeMaintenance.maintain(policy)`][dt_ducklake_manager.maintenance.policy.DuckLakeMaintenance.maintain]
lit un `storage_report()` récent, puis examine chaque étape dans l'ordre (flush →
rewrite → merge → recluster → expire → cleanup → delete_orphaned). Il ne lance
une étape que si son propre indicateur la justifie au regard de la politique :

| Étape | S'exécute quand |
|---|---|
| flush | `flush_inlined` est vrai et des lignes inlinées restent à écrire |
| rewrite | au moins un fichier de suppression existe (DuckLake applique `delete_threshold` fichier par fichier) |
| merge | `small_file_count > max_small_files` |
| recluster | `recluster=True` et `overlap_ratio > max_overlap_ratio` |
| expire, puis cleanup | `retention_days is not None` |
| delete_orphaned | `delete_orphaned=True` |

Une étape ignorée est journalisée explicitement avec sa raison (par exemple
`"recluster skipped — overlap 0.12 <= max_overlap_ratio 0.5"`). Elle est aussi
marquée `<step>_skipped` dans le `OperationReport.maintenance` produit. Avec
`dry_run=True`, les étapes qui modifient la base (flush, rewrite, merge,
recluster) sont seulement journalisées comme « would run ». Expire, cleanup et
delete_orphaned sont appelées avec leur propre `dry_run=True`, qui se contente
de lister les candidats. Aucune étape n'est fatale. Un échec est journalisé et
ajouté à `report.warnings`, et les étapes suivantes s'exécutent quand même.

Il n'existe pas de raccourci permettant d'exécuter une maintenance de manière automatique. Une maintenance planifiée passe
toujours par une politique explicite :

```python
maintenance.maintain(MaintenancePolicy(retention_days=30))
```

## Scénarios

### Après une mise à jour volumineuse

Si l'écriture a été lancée avec `compact_after_update=True`, elle a déjà exécuté
`compact()` (réécriture puis fusion) juste après son commit. Sinon, lancez
`maintenance.compact()` une fois la série d'écritures terminée.
`storage_report()` indique ensuite si cela vaut la peine d'aller plus loin :

```python
report = maintenance.storage_report()
print(report.summary())
```

### Après une suppression massive

Il faut appeler `delete_rows(..., compact_after_update=True)` pour réécrire et fusionner
les fichiers juste après la suppression, ou lancez `compact` ensuite. Si la
suppression a aussi vidé toutes les valeurs de certaines colonnes, `delete_rows`
les supprime automatiquement (`perform_cleanup`, qui suit `auto_cleanup` par
défaut). Il faut alors vérifier le champ `report.columns_dropped` dans le rapport de l'opération de suppression.

### Après N mises à jour

Les plages des fichiers finissent par se chevaucher. Un recluster les réaligne
quand le chevauchement devient trop fort :

```python
report = maintenance.storage_report()
if report.overlap_ratio is not None and report.overlap_ratio > 0.5:
    maintenance.maintain(MaintenancePolicy(recluster=True))
```

### Libérer de l'espace disque

Seul `cleanup_files` libère réellement de l'espace, et il n'a de sens qu'après
`expire_snapshots`. Les deux relèvent exclusivement de la maintenance planifiée,
avec une période de rétention explicite :

```python
maintenance.maintain(MaintenancePolicy(retention_days=30))
```

### Après une transaction interrompue

Il est préférable d'examiner les candidats à la suppression après l'échec d'une transaction avant de supprimer quoi que ce soit :

```python
candidates = maintenance.delete_orphaned_files(dry_run=True)
# examiner les candidats, puis :
maintenance.delete_orphaned_files(dry_run=False)
```

### Retrouver l'exécution à l'origine d'un état

```python
recovery = DatabaseRecoveryManager(conn)
print(
    recovery.list_ducklake_snapshots()
)  # snapshot_id, author (run_id), commit_message, commit_extra_info, ...
```

La section [Traçabilité des exécutions](schema.md#tracabilite-des-executions)
explique comment `run_id` et `commit_message` arrivent sur un snapshot.

### Lire ou restaurer un état passé

Le time travel de DuckLake permet de lire un état passé ou d'y revenir :

```python
# Lire un état passé sur la connexion déjà ouverte
at = DuckLakeConnector(catalog_path, data_path, snapshot_version=17).at_clause()
conn.execute(f"SELECT * FROM fact_table {at}")

# Restaurer le jeu de résultats dans cet état (nouveau snapshot, avec auteur)
DatabaseRecoveryManager(conn).restore_snapshot(17, run_id="rollback-run-42")
```

Avec le backend DuckDB fichier, une connexion sur un snapshot
(`DuckLakeConnector(..., snapshot_version=17).connect()`) ne peut pas coexister
avec une connexion déjà ouverte sur le même catalogue, car le fichier du
catalogue est verrouillé au niveau du processus. Sur une connexion déjà ouverte,
il faut ajouter la clause `AT (VERSION => n)` construite par
`DuckLakeConnector.at_clause`. `restore_snapshot` copie les lignes de chaque
table, telles qu'elles étaient au snapshot, dans des tables temporaires. Il vide
et remplit ensuite les tables actives dans une seule transaction. Une table dont
les colonnes ont changé depuis le snapshot est refusée.

### Diffuser explicitement une colonne à clé partielle

`add_columns` ne diffuse jamais une valeur portée par une clé partielle (par
exemple `(region, product)`) sur une table de faits indexée par une clé plus
complète (par exemple `(date, region, product)`). La section
[Granularité d'un jeu de résultats](architecture.md#1-granularite-dun-jeu-de-donnees-resultat)
explique pourquoi. Pour diffuser une valeur délibérément, il faut la joindre aux
combinaisons de clés existantes avant d'implémenter les modifications en base de données :

```python
keys = updater.get_key_combinations(["region", "product"])
df_partial = keys.to_polars().join(df_score, on=["region", "product"])
updater.add_columns(df_partial)
```

## Lire un `OperationReport`

Toute écriture (`build_schema`, `update_database`, `add_columns`, `delete_rows`,
`delete_columns`) et tout appel de maintenance (`recluster`, `maintain`) renvoie
ou expose un [`OperationReport`][dt_ducklake_manager.reporting.OperationReport].
Ce rapport est construit à partir des fonctions d'introspection de DuckLake
(`ducklake_table_info`, `ducklake_snapshots`, `ducklake_table_changes`). Les compteurs sous-jacents affichent les zéros
explicitement au lieu de les omettre. Le résumé sur une ligne de `summary()` ne
met en avant que les variations non triviales :

```python
report = updater.last_report
print(report.summary())
# update main [run-42]: +1240 rows, ~380 updated, +2 columns (score, rank),
# 3 -> 2 files (48.2 -> 31.7 MB), snapshot 17 -> 18, 4.1s
```

Les principaux champs sont les suivants :

- `rows_inserted`, `rows_updated` et `rows_deleted`, issus de
  `ducklake_table_changes`
- `columns_added` et `columns_dropped`
- `snapshot_before` et `snapshot_after`, `files_before` et `files_after`,
  `bytes_before` et `bytes_after`
- `maintenance`, qui contient les compteurs de la compaction post-écriture ou
  des étapes de `maintain`
- `warnings`, qui recense les problèmes non fatals rencontrés pendant
  l'opération

`to_dict()` en donne une forme sérialisable en JSON pour les pipelines de
journalisation.

## Lire un `StorageReport`

[`StorageReport`][dt_ducklake_manager.maintenance.policy.StorageReport], renvoyé
par `storage_report()`, fournit les mesures sur lesquelles `maintain` fonde ses
décisions. Il contient `file_count`, `total_bytes`, `delete_file_count`,
`delete_ratio`, `small_file_count`, `inlined_rows` et `has_inlined_data`,
`snapshot_count` et `oldest_snapshot_age_days`, ainsi que `overlap_ratio` et
`cluster_column`. Quand un champ ne peut pas être mesuré (aucun catalogue
DuckLake réel attaché, table inconnue), il prend une valeur « rien à faire » au
lieu de lever une erreur.

```python
report = maintenance.storage_report()
print(report.summary())
# storage main.fact_table: 3 files (2.4 MB), 0 delete files (0.0%),
# 3 small files, 0 inlined rows, 12 snapshots (oldest 4.2 days), overlap 0.67 on date
```
