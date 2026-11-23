# Connecteur `servicenow`

Base de connaissances (`kb_knowledge`) et, en option, résolutions d'incidents / problèmes ou toute autre
table, via la Table API (`/api/now/table/<table>`, `sysparm_display_value=all`).

```yaml
connectors:
  - name: servicenow-kb
    type: servicenow
    options:
      instance_url: https://acme.service-now.com
      username: svc_ragkit
      password: ${SERVICENOW_PASSWORD}           # ou access_token / client_id + client_secret (OAuth)
      tables: [kb_knowledge, incident]
      table_queries: { kb_knowledge: "kb_knowledge_base=<sys_id>^workflow_state=published" }
      user_criteria_acl: { "<criteria sys_id>": [group:it] }
      knowledge_base_acl: { "Base RH": [group:hr] }
      table_acl: { incident: [group:support] }
```

| Option | Défaut | Rôle |
|---|---|---|
| `instance_url` | requis | URL de l'instance |
| `username`+`password` / `access_token` / `client_id`+`client_secret` | un des trois | Basic, Bearer statique, OAuth (grant `password` si user/password fournis, sinon `client_credentials`; jeton mis en cache) |
| `tables` | `[kb_knowledge]` | `kb_knowledge`, `incident`, `problem` ont un rendu dédié; autres tables : numéro, description, état |
| `query`, `table_queries` | — | encoded query globale / par table (les `ORDERBY` sont retirés) |
| `fields` | `[]` | champs supplémentaires copiés dans les métadonnées |
| `workflow_state_map` | voir ci-dessous | surcharge du mapping d'état |
| `user_criteria_acl` | `{}` | sys_id d'un *user criteria* → principals |
| `knowledge_base_acl`, `table_acl` | `{}` | ACL de repli par base de connaissances (nom ou sys_id) / par table non-KB |
| `kb_url_template` | `…/kb_view.do?sysparm_article={number}` | URL de citation (`{instance}`, `{number}`, `{sys_id}`) |
| `page_size`, `lookback_minutes` | `100`, `5` | pagination `sysparm_limit/offset`, recouvrement du curseur |

## Comportement
- **Statut KB** (`workflow_state`) : `published`/`pending_retirement` → `active`; `retired`/`outdated` →
  `obsolete`; `draft`/`review`/`pending_publish` et inconnus → `draft`. `active=false` → `obsolete`.
  `valid_to` → `SourceDocument.valid_to`. Incident/problème annulé → `obsolete`.
- **Contenu** : champ HTML `text` (ou `wiki`) → markdown (titres décalés sous le `#` du titre) ;
  incidents : `## Description`, `## Notes de résolution` ; problèmes : cause / contournement / résolution.
  Métadonnées : `table`, `number`, `sys_id`, `knowledge_base`, `category`, `workflow_state`.
- **Incrémental** par `sys_updated_on` (curseur JSON `{table: "YYYY-MM-DD HH:MM:SS"}`), tri stable
  `ORDERBYsys_updated_on^ORDERBYsys_id`. Le compte API doit être en UTC (ou recouvrez avec
  `lookback_minutes`). Réconciliation : listing `sys_id,sys_updated_on` → SEEN (coûteux sur de très grosses tables).
- **ACL KB** : `can_read_user_criteria` → principals via `user_criteria_acl`; critère non mappé →
  `servicenow-criteria:<id>` (jamais public). Sans critère : `knowledge_base_acl` puis `default_acl`.
  Les `cannot_read_user_criteria` (refus) ne sont pas représentables et sont ignorés.
- **Erreur sur un enregistrement** : journalisée, SEEN, curseur plafonné avant cet enregistrement.
