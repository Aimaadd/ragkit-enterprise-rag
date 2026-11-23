# Connecteur `github`

Documentation de dépôts GitHub / GitHub Enterprise (fichiers `*.md`, `*.mdx`, `*.rst`, `docs/**`),
issues (avec commentaires) et discussions (GraphQL). REST via `httpx`, sans SDK.

```yaml
connectors:
  - name: github-docs
    type: github
    options:
      token: ${GITHUB_TOKEN}                      # PAT ou token d'App
      repos: [acme/platform, acme/handbook]
      branch: main                                # défaut : branche par défaut du dépôt
      paths: ["**/*.md", "docs/**"]
      exclude_paths: ["**/node_modules/**"]
      include_issues: true
      repo_acl: { acme/handbook: [group:all-staff] }
      # GitHub Enterprise Server : base_url: https://ghe.corp/api/v3
```

| Option | Défaut | Rôle |
|---|---|---|
| `token`, `repos` | requis | `repos` au format `org/repo` |
| `base_url` | `https://api.github.com` | GHES : `https://<hôte>/api/v3` (GraphQL dérivé : `/api/graphql`) |
| `branch`, `paths`, `exclude_paths`, `max_file_bytes` | voir ci-dessus, 1 Mo | sélection des fichiers (`**` traverse les dossiers) |
| `include_issues`, `issues_state`, `closed_issues_status`, `max_comments` | `false`, `all`, `active`, `50` | issues (PR exclues) ; `closed_issues_status: obsolete` pour écarter les tickets fermés |
| `include_discussions` | `false` | discussions + réponse acceptée + commentaires |
| `include_wiki` | `false` | non supporté (wiki = dépôt git séparé), ignoré avec un avertissement |
| `repo_acl` | `{}` | `org/repo` → principals |
| `public_repos_are_public` | `false` | dépôt public → principal `public` seulement si `true` |
| `cursor_max_files` | `5000` | taille max de la table `chemin → sha` du curseur, par dépôt |

## Comportement
- **Fichiers** : un appel `git/trees?recursive=1` par dépôt ; version = SHA du blob. Le curseur garde
  `{repo: {branch, tree, files: {chemin: sha[:12]}}}` : un blob au SHA inchangé → SEEN sans téléchargement.
  Au-delà de `cursor_max_files`, seul le SHA de l'arbre est conservé : arbre inchangé → tout en SEEN,
  arbre modifié → tout est ré-émis (le pipeline ignore ce qui a le même hash). Arbre tronqué par l'API : avertissement.
- **Issues / discussions** : parcourues en entier à chaque synchro (une seule passe ; l'API ne permet pas
  de ne lister que les ids). Celles dont `updated_at` ≤ curseur → SEEN (commentaires non re-téléchargés).
  État (`open`/`closed`), `state_reason`, labels, assignés dans les métadonnées.
- **ACL** : `repo_acl` > dépôt public (`public` si opt-in, sinon `default_acl`) > dépôt privé/interne →
  principal restreint `github:<org/repo>`.
- **Erreur** : un fichier/issue en échec est journalisé et émis en SEEN (jamais supprimé), curseur non avancé
  pour lui ; une erreur d'API sur le dépôt (401/404) interrompt la synchro (`ConnectorError`).
- Permissions du token : `Contents: read`, `Metadata: read`, `Issues: read`, `Discussions: read` selon les options.
- Limitation : pas de gestion dédiée des limites secondaires (utiliser `rate_limit_per_sec`).
