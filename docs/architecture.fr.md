# Architecture et arbitrages de conception

Cette page présente les décisions sous-jacentes au modèle de
stockage des données. Elle décrit l'architecture de l'implémentation actuelle.

Les choix de conception s'organisent selon **deux axes indépendants** :

- L'**axe logique** concerne la granularité d'un jeu de données résultat. Il détermine
  si de nouvelles données deviennent de nouvelles colonnes ou de nouvelles lignes
  d'un schéma existant ou un tout nouveau schéma.
- L'**axe physique** concerne l'organisation des catalogues. Il détermine
  combien de catalogues et de schémas DuckLake sont utilisés pour stocker les jeux de
  résultats.

Un projet peut avoir un catalogue par jeu de données résultat, ou regrouper plusieurs
jeux de données résultats comme schéma d'un seul catalogue. Ce choix ne dépend pas de
la définition de la granularité de chaque jeu de données résultat.

Pour rappel, le modèle de stockage (voir la [présentation du package](index.md))
compte exactement trois tables par jeu de données résultat. La page
[Schéma et modèle de données](schema.md) les décrit en détail.

- La `fact_table` contient les observations.
- La table `metadata` décrit chaque colonne (libellé, type, statut catégoriel,
  clé primaire, hiérarchie, champs d'interface).
- La table `dataset_metadata` décrit le jeu de données résultat lui-même.

---

## 1. Granularité d'un jeu de données résultat

Un *jeu de données résultat* se définit par sa **clé**, c'est-à-dire la combinaison de
colonnes qui identifie une observation (par exemple `(date, region, product)`).
Cette clé correspond en général aux clés primaires de la table de faits. Cette
section explique quand un nouveau DataFrame devient de nouvelles lignes d'une
`fact_table` existante, de nouvelles colonnes de celle-ci ou un autre
schéma.

**Un DataFrame qui partage exactement la clé de la table de faits appartient au
même jeu de données résultat.** De nouvelles observations, pour des combinaisons de
clés existantes ou nouvelles, passent par un `update_database` (upsert) et engendre la mise à jour ou l'ajout de nouvelles lignes dans le jeu de données. De
nouvelles colonnes de valeurs indexées par les mêmes clés primaires passent par
un `add_columns`, qui fait une jointure externe sur les clés. Une valeur portée
par une clé *partielle* n'est jamais diffusée en silence sur une clé plus
complète, car elle formerait un autre jeu de données résultat, dénormalisé. La section
[Diffuser explicitement une colonne à clé partielle](maintenance.md#diffuser-explicitement-une-colonne-a-cle-partielle)
montre comment le faire délibérément.

**Un DataFrame qui porte une clé différente forme un autre jeu de données résultat.**
Il va dans **son propre schéma**, jamais dans des colonnes supplémentaires d'une
table de faits sans rapport. Par exemple, des prédictions indexées par
`(date, region, product)` et des valeurs de Shapley indexées par
`(date, region, product, feature)` forment deux schémas, `predictions` et
`shapley`. Elles proviennent pourtant de la même exécution du modèle et
partagent plusieurs *noms* de colonnes. Les forcer dans une seule table de faits
obligerait à compléter chaque ligne de prédiction par des colonnes de Shapley à
`NULL` (ou l'inverse). La clé primaire de la table combinée deviendrait en outre
ambiguë.

**L'analyse croisée entre ces jeux de données résultat se fait par jointure sur les
colonnes partagées, et non sur des identifiants.** Une requête qui croise
`predictions` et `shapley` les joint directement sur leurs colonnes communes
(`region`, `product`, …). Elle utilise le **code** quand la colonne en possède
un, car un code est souvent plus stable qu'un libellé. Une révision de nomenclature peut
en effet renommer un libellé via
[`update_value_labels`](schema.md#changer-un-libelle). A défaut de code, elle utilise le
libellé.

### Lectures sur plusieurs catalogues

Une même connexion peut attacher (`ATTACH`) plusieurs catalogues DuckLake et les
joindre librement en lecture. Les écritures
sont plus contraintes, car **une transaction DuckDB ne peut écrire que dans une
seule base attachée**. Il en découle trois règles :

- L'accès à plusieurs catalogues sert **uniquement à la lecture**.
- Un catalogue secondaire attaché pour la seule lecture utilise
  `DuckLakeConnector(..., read_only=True)`. Quand le schéma du catalogue
  principal doit rester actif, il utilise aussi `attach(activate_schema=False)`.
  L'attachement du second catalogue ne prend ainsi pas le schéma courant de la
  connexion.
- Aucune opération du package n'écrit dans deux catalogues au sein d'une même
  transaction. Un code réutilisant `dt-ducklake-manager` qui combine plusieurs catalogues doit suivre la même discipline.

---

## 2. Organisation des schémas dans un catalogue

Un catalogue DuckLake peut contenir plusieurs schémas, et les deux organisations
sont prises en charge (voir
[`DuckLakeConnector`](api/connection/DuckLakeConnector.md)). Chaque classe qui
gère un schéma accepte un argument `schema` (`main` par défaut) et qualifie ses
références de table en conséquence. Plusieurs jeux de données résultat peuvent donc
coexister comme schémas distincts d'un même catalogue. Il reste à choisir entre
un schéma par catalogue et plusieurs jeux de données résultat regroupés dans un seul
catalogue.

Cet axe est **orthogonal à la [section 1](#1-granularite-dun-jeu-de-donnees-resultat)**.
Que les jeux de données résultat vivent dans des catalogues séparés ou comme schémas
d'un même catalogue, chacun garde son propre triplet `fact_table` / `metadata` /
`dataset_metadata`.

### Option A : un schéma par catalogue (`main`)

Chaque catalogue contient exactement un schéma, qui accueille une table de faits
et ses tables associées. C'est l'organisation par défaut.

**Avantages**

- **Les snapshots sont isolés.** Les snapshots DuckLake sont propres à chaque
  catalogue, et chaque jeu de données résultat a donc un historique de time travel
  indépendant. Mettre à jour un jeu de données résultat ne fait pas avancer la version
  de snapshot que voient les lecteurs d'un autre.
- **Les écritures sont isolées.** Avec le backend DuckDB fichier, le fichier du
  catalogue est verrouillé au niveau du processus. Des catalogues séparés
  permettent d'écrire plusieurs jeux de données résultat en parallèle.
- **Le routage reste simple.** Une connexion cible un seul schéma
  (`USE db.main`), sans logique de sélection de schéma.

**Inconvénients (complexité)**

- **Les catalogues se multiplient.** Chaque jeu de données résultat est un catalogue
  distinct à attacher et à administrer.
- **Les jointures entre jeux de données résultat** exigent d'attacher plusieurs
  catalogues sur la même connexion.

### Option B : plusieurs schémas dans un même catalogue

Les jeux de données résultat sont stockés comme schémas distincts d'un même catalogue
(par exemple `predictions.fact_table` et `shapley.fact_table`) et partagent son
backend. Une seule connexion partagée pilote tous les schémas. Chaque builder ou
manager qualifie ses tables par son `schema`, et `DuckLakeConnector` crée le
schéma à sa première utilisation.

**Avantages**

- **Un seul catalogue** est à attacher et à administrer. Les jointures entre
  schémas fonctionnent pleinement sur une seule connexion. Elles ne demandent
  aucune résolution d'identifiants, puisque les tables de faits portent
  directement les libellés.
- **Les transactions restent cohérentes** entre schémas.
- **Un catalogue sur serveur** (PostgreSQL) s'accorde naturellement avec cette
  organisation, car il accepte des lecteurs et des écrivains concurrents.

**Inconvénients (complexité)**

- **Les snapshots portent sur le catalogue entier**, et non sur le schéma. Le
  time travel vers un jeu de données résultat précis devient plus difficile, car mettre à jour
  un schéma fait avancer la version du catalogue pour tous.
- **Avec le backend fichier, un seul fichier de catalogue sérialise les
  écritures** de tous les schémas (verrou au niveau du processus).
- **Le routage des schémas** devient nécessaire dans la couche de connexion et
  de gestion.

#### Schémas imbriqués

Depuis DuckLake 1.1, un schéma peut se trouver dans un autre
(`CREATE SCHEMA db.sales.europe`). Un schéma imbriqué se passe à l'argument
`schema` sous la forme de ses niveaux joints par un point
(`schema="sales.europe"`). L'API GraphQL développée pour exposer ces jeux de
données suit la même convention. Les tables d'un schéma imbriqué sont qualifiées
niveau par niveau (`"db"."sales"."europe"."fact_table"`). Il en découle plusieurs
conséquences :

- Le point est réservé comme séparateur de niveaux. Un schéma plat dont le nom
  contient un point ne peut pas être ciblé, et un chemin avec un niveau vide
  (`"a..b"`) est rejeté.
- Un schéma imbriqué exige un catalogue attaché. Sans lui, le premier niveau
  serait lu comme un nom de catalogue.
- `DuckLakeConnector` et `DuckLakeTablesBuilder` créent les niveaux parents
  manquants. Le connecteur ne fait **pas** de `USE` sur un schéma imbriqué, car
  le `USE` de DuckDB n'accepte que `catalog.schema`. Le package qualifie toutes
  ses références, et seules les requêtes utilisateur non qualifiées sont
  concernées.
- `information_schema`, `duckdb_schemas()` et la table interne
  `ducklake_schema` ne donnent que le **dernier** niveau d'un schéma imbriqué
  (`europe` pour `sales.europe` comme pour `hr.europe`). Les schémas se
  résolvent donc en remontant leurs parents (`parent_schema_oid` /
  `parent_schema_id`), jamais par le nom de leur dernier niveau.

### Synthèse

| Option | Principal avantage | Principal coût en complexité | Statut |
| --- | --- | --- | --- |
| A, un schéma par catalogue | Snapshots et verrous propres à chaque jeu de données résultat, routage simple | Multiplication des catalogues, attachement de plusieurs catalogues pour les jointures croisées | ✅ par défaut |
| B, plusieurs schémas par catalogue | Un seul catalogue, jointures natives entre schémas, adapté à un backend serveur | Snapshots au niveau du catalogue, écritures sérialisées avec le backend fichier, routage des schémas | ✅ pris en charge |

---

## 3. Transactions et récupération

**Chaque opération d'écriture forme une transaction DuckDB.**
`update_database`, `add_columns`, `delete_rows` et `delete_columns` ouvrent
chacune un seul bloc `BEGIN` / `COMMIT` (`BaseSchemaManager._transaction`). Elles
font un `ROLLBACK` sur toute exception. Un échec en cours d'opération laisse donc
le schéma exactement dans son état initial. Cela vaut pour la table de faits, les
lignes de `metadata` et les colonnes ajoutées, car DuckDB annule le DDL avec le
DML. Le package n'ajoute aucune mécanique transactionnelle. Il n'y a
ni opérations enregistrées, ni points de sauvegarde, ni `rollback_func`
compensatoire.

`use_transaction=False` conserve les mêmes étapes dans le même ordre, mais les
exécute en mode autocommit. L'exécution est plus rapide, mais un échec laisse
alors en place tout ce qui a déjà été écrit.

**Chaque écriture audite son propre résultat, à faible coût.** Juste avant son
commit, chaque écriture lance l'audit structurel `BASIC` de `DatabaseAuditor`.
Cet audit vérifie que les trois tables existent et que `metadata` décrit
exactement les colonnes de la table de faits avec des types cohérents. Il
vérifie aussi que les liens `parent_name` forment une forêt et que les
déclarations `label_for` sont valides. Il ne lit que le catalogue et les petites
tables de métadonnées, jamais la table de faits. Un problème critique annule
l'écriture. Le niveau `COMPREHENSIVE` ajoute des contrôles qui parcourent la
table de faits (unicité de la clé primaire, dépendance code → libellé, part de
valeurs nulles). Il est conçu pour être lancé à la demande. `audit_level`
choisit le niveau lancé par les écritures, ou désactive l'audit.

**Les erreurs d'entrée lèvent une exception, les erreurs d'exécution annulent
la transaction.** Une requête invalide lève une `ValueError`, avant ou après une
annulation automatique. C'est le cas d'une clé primaire absente ou nulle, d'une
colonne inconnue, d'une clé dupliquée dans un lot, d'une dépendance code/libellé
violée ou d'un filtre mal formé. Un échec d'exécution (erreur de la base) est lui
aussi annulé, et `update_database` renvoie alors `False`.

**La maintenance post-écriture s'exécute après le commit, jamais pendant.**
`merge_adjacent_files` et `rewrite_data_files` sont appelées une fois la
transaction d'écriture sur la base de données fermée. Ce sont des optimisations, et un échec de compaction ne doit
jamais défaire une écriture réussie.

**Le time travel sert de mécanisme de récupération.** Aucun fichier de
sauvegarde n'est écrit, car DuckLake conserve déjà tout l'historique des
snapshots. Pour revenir sur une mauvaise écriture déjà validée :

```python
recovery = DatabaseRecoveryManager(conn)
print(recovery.list_ducklake_snapshots())  # choisir un snapshot_id (author = run_id)
recovery.restore_snapshot(17, run_id="rollback-run-42")
```

`restore_snapshot` copie les tables du jeu de données résultat, telles qu'elles étaient
au snapshot (`SELECT * FROM <table> AT (VERSION => 17)`), dans des tables
temporaires. Il vide et remplit ensuite les tables actives dans une seule
transaction. La restauration forme elle-même un nouveau snapshot. Les états
intermédiaires restent lisibles, et la restauration peut être annulée de la même
façon. Seules les lignes sont restaurées. Une table dont les colonnes ont changé
depuis le snapshot est refusée, car la recréer lui ferait perdre son identité
DuckLake.

Le package ne propose aucune stratégie de « réparation » sur place. Une
correction automatique d'une base corrompue détruit des données ou de
l'historique sans que l'appelant l'ait décidé. C'est le cas quand on supprime
les lignes qui contiennent des valeurs nulles ou qu'on recrée la table de faits
pour la dédoublonner. Le time travel, lui, ne détruit jamais rien.
L'expiration des snapshots (`expire_snapshots`) relève de la maintenance
planifiée, avec une rétention explicite. Elle n'est jamais un effet de bord
d'une écriture, car c'est elle qui détruit la capacité de récupération.
