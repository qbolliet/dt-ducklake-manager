# Schéma et modèle de données

Chaque jeu de données résultat occupe un **schéma** DuckLake
composé d'exactement trois tables. Un catalogue peut contenir plusieurs de ces
schémas. La page [Architecture et arbitrages](architecture.md) explique comment
ils s'articulent entre eux et avec le catalogue. Cette page décrit le contenu
d'un schéma et la façon de lire chacune de ses parties.

![Schéma du stockage des tables](assets/schema_bdd.png)

## Les trois tables

### `fact_table`

La table de faits contient les observations, avec une colonne par variable à sa
largeur SQL naturelle (voir [Types](#types)). Le schéma ne contient aucune table
de dimension ni aucun code synthétique. Une colonne catégorielle stocke
directement son libellé (`"Île-de-France"` et non un identifiant entier).
L'encodage par dictionnaire de Parquet absorbe déjà le coût de stockage des
libellés répétés, et passer par un identifiant n'apporterait donc rien.

La table présente trois propriétés :

- Elle est dédoublonnée sur les clés primaires lors de la construction.
- DuckLake la **trie** selon `dataset_metadata.cluster_by`, déclarée comme sa
  clé `SORTED BY` (voir
  [`cluster_by` et ordre de tri physique](#cluster_by-et-ordre-de-tri-physique)).
- Elle peut être partitionnée à la manière de Hive sur des colonnes de très
  faible cardinalité que les requêtes filtrent systématiquement (année, pays).
  Ce partitionnement ne doit jamais produire de fichiers de moins de 100 Mo
  environ.

### `metadata`

La table `metadata` contient une ligne par colonne de la `fact_table`.

| Colonne | Type | Nullable | Rôle |
|---|---|---|---|
| `name` | VARCHAR | non | Nom technique de la colonne |
| `label` | VARCHAR | non | Libellé affiché (vaut `name` par défaut) |
| `sql_type` | VARCHAR | non | Type DuckDB **physique** de la colonne stockée, paramètres compris (`BIGINT`, `DOUBLE`, `DECIMAL(10,2)`, …). Il pilote le choix du graphique selon le type côté interface (voir [Types](#types)). |
| `is_primary_key` | BOOLEAN | non | Indique si la colonne fait partie de la clé logique (dédoublonnage, upsert) |
| `is_categorical` | BOOLEAN | non | **Métadonnée purement d'interface.** Elle indique que la colonne se filtre par un menu de sélection et peut servir de `groupBy`. Elle ne pilote jamais aucune décision de stockage. |
| `parent_name` | VARCHAR | oui | Colonne parente dans une hiérarchie de colonnes (voir plus bas) |
| `label_for` | VARCHAR | oui | Renseigné sur une **colonne de libellé**. Il nomme la colonne de code dont elle porte les libellés (voir [Codes et libellés](#codes-et-libelles)). |
| `unit` | VARCHAR | oui | Suffixe des axes et des infobulles (`"€"`, `"%"`, `"MW"`) |
| `display_format` | VARCHAR | oui | Chaîne de format d3 (`",.2f"`, `".0%"`) |
| `family` | VARCHAR | oui | Regroupement thématique des variables dans les menus |
| `description` | VARCHAR | oui | Texte d'aide contextuelle |
| `default_aggregation` | VARCHAR | oui | Une valeur parmi `SUM`, `AVG`, `MIN`, `MAX`, `COUNT`, `MEDIAN` et `MODE`, validée à l'écriture |

Les cinq colonnes marquées « non » (`name`, `label`, `sql_type`,
`is_categorical`, `is_primary_key`) sont déclarées `NOT NULL` dans le
`CREATE TABLE`, et DuckLake fait respecter cette contrainte. `is_categorical` et
`is_primary_key` valent `FALSE` par défaut. Le libellé est obligatoire, si bien
que `update_column_metadata(column, label=None)` lève une `ValueError` s'il n'est pas renseigné. Les autres champs d'interface restent effaçables avec `None`.

`metadata` forme **le contrat entre la base de données et l'interface**. Tout ce dont
l'interface a besoin pour requêter et représenter les données y figure (libellé, type, statut
catégoriel, hiérarchie, unité, format, famille, agrégation par défaut). Rien de
tout cela n'est déduit des données au moment de la requête.

`label` et `label_for` ne se recouvrent pas. `label` est le libellé **de la
colonne elle-même**, affiché par exemple en en-tête (« Code NC8 »). `label_for`
nomme la colonne dont cette colonne porte les libellés **valeur par valeur**
(le code `"01012100"` a pour libellé « Chevaux reproducteurs de race pure »). Il
relie ainsi une colonne de code à sa colonne de libellé (voir
[Codes et libellés](#codes-et-libelles)).

Un lot ultérieur peut entrer en conflit de type avec la table, par exemple une
mise à jour qui apporte un `Int32` là où un `BIGINT` est stocké. Le conflit se
résout selon l'ordre des types SQL `BOOLEAN < TINYINT < SMALLINT < INTEGER <
BIGINT < FLOAT < DOUBLE < VARCHAR`, en conservant la largeur la plus grande. Un
lot d'`Int32` ne réduit donc jamais un `BIGINT` stocké
(`resolve_sql_type_conflict`). Quand une colonne est élargie, `sql_type` est
réécrit avec le type relu dans la table après l'`ALTER`, comme partout ailleurs
(voir [Types](#types)). Les types absents de cet ordre (`DECIMAL`, types
temporels, `BLOB`) ne sont jamais élargis et le type stocké est conservé.

### `dataset_metadata`

La table `dataset_metadata` contient une ligne par schéma.

| Colonne | Type | Rôle |
|---|---|---|
| `label` | VARCHAR | Titre du jeu de données résultat |
| `description` | VARCHAR | Sous-titre ou description |
| `source` | VARCHAR | Provenance (modèle, pipeline) |
| `updated_at` | TIMESTAMP | Date de la dernière écriture réussie (construction, mise à jour, ajout ou suppression de colonne), **en UTC** |
| `schema_version` | INTEGER | Vaut toujours `1` pour l'instant et reste réservé à une future migration |
| `cluster_by` | VARCHAR | Liste JSON des colonnes de tri physique (voir plus bas) |

`updated_at` et `schema_version` sont toujours renseignés. Les autres champs
proviennent d'arguments optionnels du builder (`dataset_label`,
`dataset_description`, `dataset_source`).

`updated_at` est exprimé **en UTC**. La colonne est un `TIMESTAMP` sans fuseau
horaire, et la valeur est donc stockée comme une date UTC naïve, sans `tzinfo`.
Un consommateur qui la sérialise doit la marquer comme UTC (suffixe `Z`) et ne
doit pas la traiter comme une heure locale.

## Statut catégoriel

`is_categorical` détermine le widget de filtre. Une colonne catégorielle se
filtre par un menu de sélection, les autres par un champ de recherche.
L'interface lit les modalités d'une colonne catégorielle avec un simple
`SELECT DISTINCT` sur la table de faits, avec recherche et limite. Cette requête
coûte peu sur une colonne encodée par dictionnaire. Le libellé d'une modalité
est égal à sa valeur (`label = value`), **sauf** pour une colonne de code qui
possède sa propre colonne de libellé (voir
[Codes et libellés](#codes-et-libelles)). Dans ce cas, `value` est le code et
`label` son libellé.

L'indicateur est **inféré une seule fois**, à la création de la colonne :

- Lors de `build_schema`, il dépend du nombre de valeurs distinctes non nulles
  d'une colonne textuelle, comparé à `categorical_threshold`.
  `categorical_overrides` permet de le forcer colonne par colonne.
- Pour une colonne ajoutée plus tard, avec `allow_new_columns=True` sur
  `update_database` ou avec `add_columns`, il dépend du `categorical_threshold`
  propre à l'updater.

Aucune écriture ultérieure ne le **recalcule**. Une mise à jour ou une
suppression qui change le nombre de modalités ne le modifie pas. Ce choix est
délibéré. Le booléen ne fait que choisir un widget d'interface, et un statut qui
basculerait à chaque lot rendrait l'interface instable sans aucun bénéfice. Pour
le corriger explicitement, par exemple pour remplacer le champ de recherche
d'une colonne par un menu de sélection, il faut utiliser :

```python
manager.update_column_metadata("region", is_categorical=True)
```

Une colonne qui appartient à une hiérarchie est toujours catégorielle, et
`is_categorical=False` est refusé pour elle. Déclarer un lien hiérarchique force
`is_categorical=True` aux deux extrémités du lien, avec un avertissement, si
l'une d'elles n'était pas encore catégorielle.

Les champs d'interface (`label`, `parent_name`, `unit`, `display_format`,
`family`, `description`, `default_aggregation`) et `is_categorical` appartiennent
au producteur des métadonnées. Une mise à jour des données ne les écrase jamais.
On les corrige sur une colonne existante avec
`update_column_metadata(column, **fields)`.

## Hiérarchies de colonnes et convention `NULL`

Une hiérarchie (qui peut être utilisée dans un menu d'options groupées, un arbre de sélection etc ...) est **une
chaîne de colonnes de la `fact_table`**, déclarée par `metadata.parent_name`. Par
exemple, `commune` a pour parent `departement`, qui a lui-même pour parent
`region`. La profondeur n'est pas limitée. La hiérarchie des *valeurs* figure
déjà dans la table de faits, et `SELECT DISTINCT region, departement, commune`
donne l'arbre complet.

Une hiérarchie se déclare à la construction :

```python
builder = DuckLakeTablesBuilder(
    df,
    primary_keys=["date", "commune"],
    hierarchies={"commune": "departement", "departement": "region"},
    connection=connection,
)
```

On peut aussi la déclarer colonne par colonne avec
`column_metadata={"commune": {"parent_name": "departement"}}`. Les deux sources
doivent concorder là où elles se recouvrent. Sur un schéma existant,
`update_column_metadata("commune", parent_name="departement")` ajoute ou corrige
un lien.

Trois invariants sont validés à l'écriture :

1. La colonne parente existe.
2. Le graphe des pointeurs `parent_name` forme une forêt, sans cycle et avec au
   plus un parent par colonne. `validate_hierarchy_forest` le vérifie.
3. Toutes les colonnes d'une hiérarchie sont catégorielles.

Dans un **arbre irrégulier**, dont les feuilles se situent à des profondeurs
différentes, les niveaux manquants valent `NULL`. Le constructeur de l'arbre
s'arrête au premier niveau `NULL`, et l'API ignore `NULL` dans le `DISTINCT`. La
valeur du niveau supérieur n'est jamais répétée pour combler un trou.

`get_column_hierarchies(conn, schema)` est l'implémentation de référence pour
les couches d'API. Elle renvoie les chaînes reconstituées de la racine à la
feuille (une liste par colonne feuille) plutôt que les pointeurs `parent_name`
bruts de chaque colonne.

## Codes et libellés

Certaines colonnes portent un **code métier** qu'il faut restituer tel quel (un
code de nomenclature tarifaire, un code INSEE, un code pays ISO) et qui doit
aussi afficher un **libellé** lisible. Le code et le libellé sont **deux
colonnes de la `fact_table`**. Le lien se déclare dans `metadata.label_for`. Il
est porté par la colonne de libellé et pointe vers la colonne de code. L'exemple
suivant montre une hiérarchie de nomenclature douanière `nc6` → `nc8`, où `nc8`
est libellé en français et en anglais.

| `name` | `parent_name` | `label_for` |
|---|---|---|
| `nc6` | `NULL` | `NULL` |
| `nc8` | `nc6` | `NULL` |
| `nc8_libelle_fr` | `NULL` | `nc8` |
| `nc8_libelle_en` | `NULL` | `nc8` |

Le pointeur se trouve sur la colonne de libellé plutôt que sur la colonne de
code, pour deux raisons. Il a d'abord la même forme que `parent_name`, puisque
l'enfant pointe vers sa cible, ce qui permet la même validation et la même
cascade à la suppression. Un code peut ensuite avoir **plusieurs** colonnes de
libellé (dans plusieurs langues, avec forme courte ou longue etc ...) sans aucun changement de schéma. Chaque
niveau d'une hiérarchie de codes porte ses propres libellés, et la hiérarchie
relie les codes entre eux.

Un couple code/libellé se déclare à la construction :

```python
builder = DuckLakeTablesBuilder(
    df,
    primary_keys=["date", "nc8"],
    hierarchies={"nc8": "nc6"},
    value_labels={"nc8_libelle_fr": "nc8", "nc8_libelle_en": "nc8"},
    connection=connection,
)
builder.build_schema(
    column_metadata={"nc8_libelle_fr": {"label": "Libellé NC8 (FR)"}},
)
```

On peut aussi le déclarer colonne par colonne avec
`column_metadata={"nc8_libelle_fr": {"label_for": "nc8"}}`. Comme pour
`hierarchies`, les deux sources doivent concorder là où elles se recouvrent. Sur
un schéma existant, `update_column_metadata("nc8_libelle_fr", label_for="nc8")`
ajoute ou corrige un lien.

### Invariants et moment de leur vérification

Quatre invariants sont validés à l'écriture. Toute violation lève une
`ValueError` et annule la transaction (`ROLLBACK`).

1. La colonne de code cible existe dans la table de faits et diffère de la
   colonne de libellé.
2. Les liens ne s'enchaînent pas. La cible n'est pas elle-même une colonne de
   libellé.
3. La colonne de libellé est de type `VARCHAR`, elle ne fait pas partie de la clé
   primaire et n'appartient à aucune hiérarchie. Elle n'a pas de `parent_name`
   et n'est le parent d'aucune autre colonne.
4. Le libellé dépend fonctionnellement du code (**dépendance fonctionnelle
   code → libellé**). Pour chaque valeur non `NULL` du code, la colonne de
   libellé porte une **seule** valeur sur toute la table, `NULL` compris. Un
   code dont certaines lignes ont un libellé et d'autres non est donc invalide.
   Une ligne dont le code vaut `NULL` doit avoir un libellé `NULL`.

Les invariants 1 à 3 sont structurels (`validate_value_labels`). Ils sont
vérifiés à chaque déclaration ou modification d'un lien `label_for`, c'est-à-dire
lors de `build_schema` et lors de `update_column_metadata(column, label_for=...)`
sur un schéma existant. L'invariant 4 (`check_value_label_dependency`) porte sur
les données. Il est vérifié dans les cas suivants :

- à la construction, sur le DataFrame dédoublonné
- à chaque `update_database`, après l'upsert et **dans la transaction**, sur les
  seuls codes présents dans le lot
- à chaque appel d'`add_columns` qui écrit une colonne de code ou de libellé
- sur toute la table, quand un lien est déclaré sur une base existante
  (`update_column_metadata(col, label_for=...)`)
- après `update_value_labels`

Le message d'erreur liste au plus dix codes fautifs avec leurs libellés
concurrents.

Voici les deux requêtes qui vérifient l'invariant 4 :

```sql
SELECT code FROM fact_table WHERE code IS NOT NULL GROUP BY code
HAVING COUNT(DISTINCT libelle) > 1 OR (COUNT(libelle) > 0 AND COUNT(libelle) < COUNT(*));

SELECT COUNT(*) FROM fact_table WHERE code IS NULL AND libelle IS NOT NULL;
```

Aucune contrainte ne porte sur `is_categorical`. Un code à 10 000 modalités peut
rester non catégoriel et se filtrer par un champ de recherche, dont
l'autocomplétion cherche à la fois dans le code et dans le libellé. Le statut
catégoriel de la colonne de libellé n'a aucun effet sur l'interface, qui masque
les colonnes de libellé dans les listes de variables.

### Changer un libellé

Une révision de nomenclature qui renomme un code viole la contrainte de cohérence entre codes et libellés si elle
arrive par un upsert. Dans ce cas les lignes déjà écrites gardent en effet l'ancien libellé, alors
que celles du nouveau lot portent le nouveau. C'est exactement ce que
l'invariant 4 refuse. `update_database` lève alors une erreur qui oriente vers
`DatabaseUpdater.update_value_labels(label_column, labels)`, où `labels` est un
DataFrame `(code, libellé)`. Cette opération exécute un seul `UPDATE … FROM` sur
toutes les lignes des codes fournis, dans une seule transaction. Elle réécrit
ces lignes en copie sur écriture, puis les compacte, et produit un
`OperationReport` (`operation = 'update_value_labels'`). Le libellé affiché est
donc toujours le libellé **courant**. Les libellés précédents restent lisibles
grâce au time travel de DuckLake. Un code qui change de *sens* d'un millésime à
l'autre ne relève pas d'un changement de libellé. Le producteur intègre alors le
millésime dans le code, ou garde une colonne ordinaire sans `label_for`.

### Lecture

`SELECT DISTINCT code, label` donne la table de correspondance. Un agrégat
groupé par code retrouve le libellé avec `ANY_VALUE(label)`, ce qui est valide
précisément grâce à la dépendance fonctionnelle. Les filtres et les jointures
entre jeux de résultats portent sur le code et non sur le libellé (voir
[Architecture et arbitrages](architecture.md#1-granularite-dun-jeu-de-donnees-resultat)).
[`get_value_label_columns(conn, schema)`](api/utils/get_value_label_columns.md)
renvoie, pour chaque code, la liste triée de ses colonnes de libellé. C'est
l'implémentation de référence pour les couches d'API. Elle est le symétrique de
`get_column_hierarchies`.

### Stockage

Le stockage d'un libellé coûte peu. Il est en effet encodé par dictionnaire et
parfaitement corrélé au code.

## Types

Les types du DataFrame (narwhals) se traduisent en types SQL de même largeur :

| DataFrame (narwhals) | SQL |
|---|---|
| `Boolean` | `BOOLEAN` |
| `Int8` / `Int16` / `Int32` / `Int64` | `TINYINT` / `SMALLINT` / `INTEGER` / `BIGINT` |
| `UInt8` / `UInt16` / `UInt32` / `UInt64` | `UTINYINT` / `USMALLINT` / `UINTEGER` / `UBIGINT` |
| `Float32` / `Float64` | `FLOAT` / `DOUBLE` |
| `String` / `Categorical` / `Enum` | `VARCHAR` |
| `Decimal` | `DECIMAL(p,s)` |
| `Date` / `Datetime` | `DATE` / `TIMESTAMP` |
| `List` / `Array` / `Struct` | **refusés** (voir plus bas) |

Le package ne réduit jamais une largeur en silence. Il revient au producteur de
fournir un `Float32` (ou un entier plus étroit) quand 32 bits suffisent pour des
valeurs destinées à des graphiques.

### `sql_type` est le type physique

Le tableau ci-dessus donne le type **inféré** à partir du DataFrame, qui sert à
déclarer les colonnes. `metadata.sql_type` enregistre quant à lui le type
**physique**, relu dans la table (`DESCRIBE`) une fois la colonne créée. Cette
relecture a lieu après `build_schema`, après `add_columns` ou un
`update_database` qui ajoute une colonne, et après un élargissement de type. Les
deux types diffèrent dès qu'un type porte des paramètres. Une colonne
`Decimal(10, 2)` est enregistrée comme `DECIMAL(10,2)` et non comme `DECIMAL`.
Un consommateur peut donc s'appuyer sur `sql_type` pour filtrer, typer et
sérialiser la colonne exactement comme la table la stocke.

### Les types composites sont refusés

Les colonnes `List`, `Array` et `Struct` lèvent une `ValueError` qui nomme la
colonne dans `build_schema`, `add_columns` et `update_database`. Le refus vaut
pour une nouvelle colonne comme pour un lot qui cible une colonne existante.
L'erreur survient avant toute écriture, ou avec annulation de la transaction si
l'écriture a déjà commencé. Un type imbriqué n'a pas de type SQL plat que
`sql_type` pourrait décrire, et un repli silencieux sur `VARCHAR` décrirait mal
la colonne. Le producteur convertit la colonne explicitement avant de l'écrire,
le plus souvent en chaîne JSON (`.struct.json_encode()` pour une structure,
`.list.join(",")` pour une liste de chaînes), ou bien la supprime.

### Noms de colonnes

Tout nom de colonne est accepté, car les identifiants sont toujours mis entre
guillemets. Un nom qui ne respecte pas `^[a-z_][a-z0-9_]*$` (accents, espaces,
majuscules, symboles, chiffre initial) déclenche toutefois un `WARNING` à sa
création (`build_schema`, `add_columns`, `update_database` avec une nouvelle
colonne). Ce n'est pas une erreur, mais ces noms restent peu commodes pour les
clients SQL, qui doivent les mettre entre guillemets, et pour les URL. Il est préférable d'utiliser
des noms ASCII en `snake_case` et de placer le texte affiché dans `label`.

## Ordre des modalités

La base ne stocke **aucun ordre métier** pour les modalités d'une colonne.
L'interface les liste avec un `SELECT DISTINCT`, qui les trie par ordre
alphabétique. Pour une variable ordinale (`Low` < `Medium` < `High`, mois,
tranches d'âge, quantiles), cet ordre est faux. `metadata` n'a aucun champ pour
le corriger, car le mécanisme [`label_for`](#codes-et-libelles) le permet déjà.

Il faut dans ce cas déclarer une colonne de **code triable**, dont l'ordre naturel (numérique, ou
textuel complété par des zéros) correspond à l'ordre métier, déclarer une
**colonne de libellé** qui porte le texte à afficher, et relier les deux par
`label_for`.

| `severity_rank` (code) | `severity` (libellé, `label_for = severity_rank`) |
|---|---|
| `1` | `Low` |
| `2` | `Medium` |
| `3` | `High` |

```python
builder = DuckLakeTablesBuilder(
    df,
    primary_keys=["date", "severity_rank"],
    value_labels={"severity": "severity_rank"},
    connection=connection,
)
```

L'interface trie sur la colonne de code et affiche la colonne de libellé. Le
menu affiche donc `Low`, `Medium`, `High`. Il est préférable d'utiliser un code entier. Un code
textuel doit être complété par des zéros (`"01"`, `"02"`, …, `"10"`), car `"10"`
se trie avant `"2"`. La dépendance fonctionnelle code → libellé est vérifiée à
chaque écriture. Un rang ne peut donc pas recevoir deux libellés, ni un libellé
deux rangs. Pour renommer une modalité, il faut utiliser `update_value_labels`. L'ordre
réside dans le code, il est ainsi préférable d'utiliser dès le départ un code espacé (`10`, `20`,
`30`) pour pouvoir insérer une modalité plus tard.

## `cluster_by` et ordre de tri physique

DuckLake n'a pas d'index. L'élagage des fichiers (pruning) repose entièrement
sur les statistiques de colonnes de chaque fichier (`min`/`max`, exposées par
`ducklake_file_column_stats`) et sur les statistiques des row groups Parquet.
Ces deux mécanismes ne servent que si les données sont physiquement regroupées.
`cluster_by` (`dataset_metadata.cluster_by`, une liste JSON) nomme les colonnes
selon lesquelles la table de faits est triée. Par défaut, ce sont les clés
primaires, dans leur ordre de déclaration (la plus sélective en premier).

`cluster_by` est déclaré à DuckLake comme clé de tri de la table
(`CREATE TABLE … SORTED BY`, puis `ALTER TABLE … SET SORTED BY` via
`update_cluster_by`). DuckLake l'applique lui-même à la construction, à chaque
`INSERT` ultérieur et à chaque fusion de la compaction qui suit une écriture.
`update_cluster_by` modifie à la fois `dataset_metadata.cluster_by` et la clé
`SORTED BY`, dans une seule transaction. La suppression d'une colonne de tri
(`delete_columns`) la retire d'abord de la clé de tri, car DuckLake refuse de supprimer
une colonne de la clé de tri. Une connexion DuckDB simple (tests en mémoire) ne
connaît pas `SORTED BY`, et `cluster_by` y est seulement enregistré.

Les mises à jour successives dégradent cet ordre. Chaque lot est trié *en
lui-même*, mais pas dans l'ordre global de la table. Les lignes réécrites par un
`UPDATE` ne sont triées qu'à la fusion suivante. Les plages couvertes par les
fichiers se chevauchent donc progressivement. `DuckLakeMaintenance.recluster()`
rétablit l'ordre en réécrivant toute la table dans l'ordre de tri. La page
[Cycle de vie du stockage et maintenance](maintenance.md) explique quand et
comment le lancer. Elle présente aussi l'indicateur `overlap_ratio`, qui signale
quand il devient nécessaire.

## Traçabilité des exécutions

Toute opération d'écriture (`build_schema`, `update_database`, `add_columns`,
`delete_rows`, `delete_columns`, `DuckLakeMaintenance.maintain`) accepte
`run_id: str | None` et `commit_message: str | None`. Ces valeurs sont
enregistrées sur le snapshot DuckLake résultant via
`ducklake_set_commit_message(catalog, author := run_id, message, extra_info := <JSON>)`,
**dans** la transaction de l'écriture. `extra_info` contient au moins
`operation` et `schema`, ainsi que les champs libres passés par `commit_info`
(par exemple `{"model_version": "1.3"}`).

Aucune colonne technique n'est jamais ajoutée à la table de faits pour savoir
quelle exécution a produit un état donné. La lecture des snapshots répond à
cette question :

```python
conn.execute(
    "SELECT snapshot_id, author, commit_message, commit_extra_info FROM ducklake_snapshots('db')"
).fetchall()
# ou bien, via le package :
DatabaseRecoveryManager(conn).list_ducklake_snapshots()
```

Sur une connexion sans véritable catalogue DuckLake (connexions de test en
mémoire), `run_id` et `commit_message` sont ignorés sans erreur, avec une ligne
de log DEBUG. L'opération s'exécute quand même et renvoie un
[`OperationReport`](api/reporting/OperationReport.md) complet.
