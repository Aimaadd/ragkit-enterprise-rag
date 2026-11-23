# Connecteur `gitlab`

Fichiers de documentation d'un dépôt GitLab (SaaS ou self-managed) et, en option, issues + notes.
Même modèle que le connecteur [`github`](github.md).

```yaml
connectors:
  - name: gitlab-docs
    type: gitlab
    options:
      base_url: https://gitlab.corp                # défaut https://gitlab.com
      token: ${GITLAB_TOKEN}                       # en-tête PRIVATE-TOKEN (auth: bearer pour OAuth)
      projects: [acme/platform, 1234]              # chemins ou ids numériques
      include_issues: true
      project_acl: { acme/platform: [group:eng] }
```

| Option | Défaut | Rôle |
|---|---|---|
| `token`, `projects` | requis | `projects` : `groupe/projet` (encodé en URL) ou id |
| `auth` | `private-token` | `bearer` pour un jeton OAuth |
| `ref`, `paths`, `exclude_paths`, `max_file_bytes` | branche par défaut, `**/*.md`, `**/*.mdx`, `**/*.rst`, `docs/**`, 1 Mo | sélection |
| `include_issues`, `issues_state`, `closed_issues_status`, `max_comments` | `false`, `all`, `active`, `50` | issues + notes (notes système et internes exclues) |
| `include_confidential_issues`, `confidential_acl` | `false`, `{}` | issues confidentielles ignorées par défaut ; si activées → `confidential_acl[projet]` ou `gitlab-confidential:<projet>` |
| `project_acl`, `public_projects_are_public` | `{}`, `false` | chemin ou id → principals ; projet public → `public` seulement en opt-in |
| `cursor_max_files` | `5000` | taille max de la table `chemin → sha` par projet |

## Comportement
- Arbre via `repository/tree?recursive=true` (pagination `Link` / `X-Next-Page`), contenu via
  `repository/blobs/<sha>/raw`, version = SHA du blob. Curseur `{projets: {chemin: {ref, head, files}}}` :
  blob au SHA connu → SEEN sans téléchargement ; `head` = SHA du dernier commit (si inchangé et table plafonnée → tout en SEEN).
- Issues : une passe triée par `updated_at`; ≤ curseur → SEEN. Fermées : `state: closed` en métadonnée.
- ACL : `project_acl` > projet public (`default_acl` sauf opt-in) > privé/interne → `gitlab:<chemin>`.
- Erreurs : fichier/issue en échec → SEEN + journal, curseur non avancé ; erreur projet (401/404) → `ConnectorError`.
- Droits du token : `read_api` (ou `read_repository` si issues désactivées).
