# Connecteur `jira`

Tickets Jira (Cloud ou Data Center) → un document markdown par ticket : `# KEY-123 Résumé`, tableau
de métadonnées, `## Description`, `## Commentaires`. REST v3 (Cloud, ADF converti en markdown) ou v2
(Data Center, texte wiki conservé, titres `hN.` et blocs `{code}` convertis).

```yaml
connectors:
  - name: jira-support
    type: jira
    schedule: 15m
    default_acl: [group:support]
    options:
      base_url: https://acme.atlassian.net      # DC: https://jira.corp.local
      email: bot@acme.com                       # Cloud
      api_token: ${JIRA_API_TOKEN}              # DC: pat: ${JIRA_PAT}
      projects: [SUP, OPS]                      # ou jql: 'project = SUP AND labels = kb'
      project_acl: { SUP: [group:support], OPS: [group:ops] }
      security_level_acl: { "Confidentiel RH": [group:hr] }
      timezone: Europe/Paris                    # fuseau du profil du compte API
```

| Option | Défaut | Rôle |
|---|---|---|
| `base_url` | requis | URL Jira. `deployment: auto` = Cloud si `*.atlassian.net`, sinon Data Center |
| `email` + `api_token` / `pat` | requis | Basic (Cloud) ou Bearer PAT (DC) |
| `projects` / `jql` | un des deux | `jql` par défaut = `project in (...)`; le `ORDER BY` éventuel est retiré |
| `include_comments`, `max_comments` | `true`, `50` | N derniers commentaires |
| `include_restricted_comments` | `false` | commentaires à `visibility` / notes internes JSM : exclus par défaut |
| `fields` | `[]` | champs supplémentaires (liste d'ids ou `{id: libellé}`) rendus dans le tableau |
| `include_attachments` | `false` | pièces jointes = documents séparés `KEY#attachment-<id>` (`max_attachment_bytes`) |
| `project_acl`, `security_level_acl` | `{}` | clé projet / niveau de sécurité (id ou nom) → principals |
| `status_map`, `obsolete_resolutions` | voir code | statut Jira → `active/obsolete/draft`; résolutions (`Duplicate`, `Won't Do`, …) → `obsolete` |
| `timezone`, `lookback_minutes` | `UTC`, `5` | formatage du JQL incrémental et recouvrement |
| `rate_limit_per_sec`, `page_size`, `verify_ssl` | — | réglages HTTP |

## Comportement
- **Incrémental** : `updated >= "yyyy/MM/dd HH:mm"` (curseur `{"since": ISO}` moins `lookback_minutes`).
  Le JQL est interprété dans le fuseau du compte API : renseignez `timezone` en conséquence.
- **Suppressions** : `emits_deletes=False`. À chaque synchro incrémentale, un listing `fields=updated`
  (+ `attachment` si activé) émet SEEN pour tout ticket inchangé ; un ticket supprimé ou sorti du JQL
  disparaît donc de l'index via le pipeline.
- **Erreur sur un ticket** : journalisée, SEEN émis (aucune suppression), le curseur ne dépasse pas ce ticket.
- **ACL** : niveau de sécurité > `project_acl` > `default_acl`. Un niveau de sécurité sans mapping devient
  le principal `jira-security:<id>` (que personne ne possède) — jamais public.
- **Métadonnées** : `key`, `project`, `issue_type`, `status`, `status_category`, `resolution`, `priority`,
  `labels`, `components`, `fix_versions`, `security_level`, `parent` + `config.metadata`.
- Permissions requises : *Browse projects*, *View issues* (+ *View … security level* si utilisé).
