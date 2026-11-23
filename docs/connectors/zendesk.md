# Connecteur `zendesk`

Articles du Help Center Zendesk → documents markdown (`# Titre`, tableau avec fil d'Ariane
*Catégorie > Section*, corps HTML converti, titres décalés d'un niveau).

```yaml
connectors:
  - name: zendesk-help
    type: zendesk
    options:
      subdomain: acme                              # https://acme.zendesk.com
      email: bot@acme.com
      api_token: ${ZENDESK_API_TOKEN}              # ou oauth_token
      locales: [fr, en-us]                         # vide = toutes, langue source
      user_segment_acl: { "360001234": [group:partners] }
```

| Option | Défaut | Rôle |
|---|---|---|
| `subdomain` (ou `base_url`) | requis | |
| `email`+`api_token` / `oauth_token` | un des deux | Basic `email/token:api_token` ou Bearer |
| `locales` | `[]` | `/help_center/<locale>/articles.json` par langue ; vide : `/help_center/articles.json` |
| `outdated_labels` | `[outdated, obsolete]` | libellés (insensibles à la casse) → `obsolete` |
| `user_segment_acl` | `{}` | id de segment → principals |
| `page_size`, `rate_limit_per_sec`, `verify_ssl` | `100`, —, `true` | |

## Comportement
- Id source `<article_id>:<locale>` (un document par langue). Titre, URL (`html_url`), `language`, `version`
  (`edited_at`/`updated_at`), métadonnées `category`, `section`, `breadcrumb`, `labels`, `locale`, ids.
- **Statut** : `draft` → `draft` ; `outdated` ou libellé dans `outdated_labels` → `obsolete` ; sinon `active`.
- **ACL** : pas de segment (`user_segment_id` null / `user_segment_ids` vide) = public ; sinon union des
  principals de `user_segment_acl` ; segment non mappé → `zendesk-segment:<id>` (jamais public).
- **Incrémental** : listing complet paginé (curseur `links.next` / `meta.has_more`, `next_page` historique
  supporté) ; `max(updated_at, edited_at)` > curseur `{"since": ISO}` → UPSERT, sinon SEEN. Les articles
  supprimés ne sont plus listés → supprimés par le pipeline (`emits_deletes=False`).
- Fil d'Ariane : sections/catégories chargées une fois par langue et par synchro ; en cas d'échec, document
  indexé sans fil d'Ariane (avertissement).
- Erreur sur un article : SEEN + journal, curseur plafonné avant lui ; 401/403 sur le listing → fatal.
