# Connecteur `sql_database`

Chaque ligne d'une requête SQL devient un document markdown (FAQ, catalogues, référentiels). SQLAlchemy (extra `sql`) ; moteur synchrone exécuté dans `asyncio.to_thread`, ou asynchrone si l'URL utilise un driver async (`postgresql+asyncpg://`, `sqlite+aiosqlite://`). `source_system = "sql_database"`, `emits_deletes = False`.

```yaml
connectors:
  - name: faq
    type: sql_database
    options:
      url: ${DATABASE_URL}
      query: "SELECT id, question, answer, groups, updated_at FROM faq WHERE updated_at >= :since"
      id_column: id
      title_column: question
      content_columns: [question, answer]
      render: fields               # fields | text
      updated_at_column: updated_at
      acl_column: groups           # "group:a, group:b" ou tableau
      metadata_columns: [category]
      url_template: "https://crm/{id}"   # toute colonne sélectionnée est utilisable
      mime_type: text/markdown
      since_as: auto               # auto | datetime | iso | epoch
```

- `query` doit être un `SELECT`/`WITH` (lecture seule) ; les noms de colonnes sont validés (identifiants simples).
- Rendu `fields` : `# Titre` puis un paragraphe `Champ: valeur` par colonne non vide. Rendu `text` : valeurs brutes séparées par une ligne vide (colonne unique de texte/markdown).
- `source_id` = valeur de `id_column` ; `version` = hash du contenu ; titre par défaut `<connecteur> <id>`.
- Une ligne qui échoue est loguée et ignorée ; le curseur n'avance alors pas.

## Modes de synchronisation

1. **Incrémental** (la requête contient `:since` + `updated_at_column`) : les lignes modifiées viennent de `query`. Pour la réconciliation des suppressions, la liste complète `id, updated_at` est lue via `SELECT id, updated_at FROM (<query>) ` avec `since` = epoch ; les lignes non modifiées donnent SEEN. Utiliser `>= :since` pour ne pas manquer des lignes partageant le dernier horodatage (la ligne frontière est retraitée, sans effet grâce au hash).
2. **Listage complet + SEEN** (`updated_at_column` sans `:since`) : lignes avec `updated_at <= cursor` -> SEEN.
3. **Sans `updated_at_column`** : tout est UPSERT (le pipeline dédoublonne via la version/hash).

Curseur = plus grand `updated_at` listé (ISO ou nombre) — l'horloge de la base fait foi. Sur SQLite `:since` est passé en chaîne ISO (`YYYY-MM-DD HH:MM:SS`), ailleurs en `datetime` (configurable via `since_as`).

Toutes les lignes sont chargées en mémoire par requête : adapté aux catalogues/FAQ, pas aux tables de millions de lignes.
