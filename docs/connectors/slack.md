# Connecteur `slack`

Fils de discussion (ou digests quotidiens) de canaux Slack → documents markdown.

```yaml
connectors:
  - name: slack-support
    type: slack
    options:
      token: ${SLACK_BOT_TOKEN}                    # xoxb-…
      channels: ["#support", "#incidents", "G0123456789"]
      group_by: thread                             # ou day
      since_days: 90
      min_thread_replies: 1                        # ignorer les messages isolés
      public_channel_principal: group:all-staff    # défaut: public
      channel_acl: { incidents: [group:sre] }      # id ou nom → principals
```

Scopes du bot : `channels:read`, `channels:history`, `users:read` (+ `groups:read`, `groups:history`
pour les canaux privés auxquels le bot a été invité). Les messages privés (IM) ne sont jamais indexés.

| Option | Défaut | Rôle |
|---|---|---|
| `token`, `channels` | requis | ids (`C…`/`G…`) ou noms (`#nom`, résolus via `conversations.list`) |
| `group_by` | `thread` | `thread` : un document par message de premier niveau (avec ses réponses) ; `day` : digest canal-jour |
| `include_threads` | `true` | récupérer les réponses (`conversations.replies`) |
| `since_days` | `90` | fenêtre glissante |
| `min_thread_replies` | `0` | (mode `thread`) nombre minimal de réponses pour indexer |
| `public_channel_principal` | `public` | ACL des canaux publics |
| `channel_acl` | `{}` | surcharge par id ou nom ; canal privé sans mapping → `slack-channel:<id>` |
| `workspace_url` | `auth.test` | base des permaliens de citation |
| `timezone` | `UTC` | limites des jours (mode `day`) |
| `skip_subtypes`, `include_bots`, `max_replies`, `page_size` | voir code | filtrage / volumétrie |
| `base_url`, `rate_limit_per_sec` | `https://slack.com/api`, aucun | `Retry-After` (HTTP 429) est respecté par le client |

## Comportement et limites
- Ids : `<canal>:<ts racine>` (thread) ou `<canal>:<YYYY-MM-DD>` (day). Titre `#canal — première ligne`.
  Mentions `<@U…>` résolues en noms (`users.info` mis en cache), liens et `<#C…>` convertis, fichiers listés.
- Curseur JSON `{sig, channels: {id: dernier ts d'activité}}`. À chaque synchro, l'historique de la fenêtre
  est listé (messages de premier niveau seulement) ; l'activité d'un fil = max(`ts`, `latest_reply`, `edited`).
  Activité > curseur → UPSERT (réponses re-téléchargées pour ce fil uniquement), sinon SEEN. `emits_deletes=False` :
  le pipeline supprime ce qui n'est plus vu.
- **Limites** : un document disparaît quand son fil sort de la fenêtre `since_days` (rétention glissante) ou
  que son message racine est supprimé ; une réponse/un message supprimé *dans* un fil inchangé n'est détecté
  qu'à la synchro complète (curseur ignoré). Changer `group_by`, `since_days`, `min_thread_replies`,
  `include_threads` ou `timezone` invalide le curseur (synchro complète). Les apps non Marketplace ont des
  quotas très bas sur `conversations.history` : réduire `since_days` / espacer la planification.
- Erreurs : échec sur un fil → SEEN + journal, curseur plafonné ; canal inaccessible (`not_in_channel`…) →
  ignoré avec un message (si aucun canal accessible : `ConnectorError`) ; `invalid_auth`/scopes → fatal.
