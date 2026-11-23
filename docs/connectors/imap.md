# Connecteur `imap`

Boîte mail via `imaplib` (stdlib, appels bloquants dans `asyncio.to_thread`), accès en **lecture seule** (`select(readonly=True)`, `BODY.PEEK`). `source_system = "imap"`, `emits_deletes = False`.

```yaml
connectors:
  - name: support-mailbox
    type: imap
    options:
      host: imap.example.com
      port: 993
      ssl: true
      username: support@example.com
      password: ${IMAP_PASSWORD}
      folders: [INBOX, Archives]
      since_days: 365
      include_attachments: true
      acl: ["group:support"]       # défaut : ["user:<username>"] ; [] -> config.default_acl
      max_message_mb: 25
```

## Documents

- Message : `mime_type = message/rfc822` (octets bruts), `source_id = <dossier>/<UID>`, `title` = sujet, `owner` = adresse de l'expéditeur, `source_updated_at` = en-tête `Date`, `url = imap://host/<dossier>;UIDVALIDITY=..;UID=..`, `filename = <UID>.eml`. `metadata` : `folder`, `uid`, `uidvalidity`, `message_id`, `from`, `to`, `cc`, `subject`, `attachments`.
- Pièces jointes : documents séparés `source_id = <dossier>/<UID>#att-<N>` (N à partir de 1, ordre d'apparition), `mime_type` de la pièce, `metadata.parent` = `source_id` du message. Messages `message/rfc822` attachés inclus.
- ACL : celle de l'option `acl` (boîte personnelle par défaut), identique pour message et pièces jointes.

## Curseur et suppressions

Curseur JSON : par dossier `{uidvalidity, last_uid, att: {uid: nb_pièces_jointes}}`. À chaque synchro, les UID de la fenêtre `since_days` sont listés (SEARCH `SINCE`, peu coûteux) ; les UID `<= last_uid` donnent SEEN (message et pièces jointes, d'après `att`), seuls les nouveaux sont téléchargés. Les messages supprimés ou sortis de la fenêtre `since_days` ne sont plus rapportés, donc supprimés par le pipeline. Si `UIDVALIDITY` change, le dossier est entièrement retraité.

Un message qui échoue au téléchargement est loggué et réessayé (`last_uid` reste avant lui). Dossier introuvable ou échec d'authentification -> `ConnectorError` (pas de réconciliation partielle). Noms de dossiers : ASCII (pas d'encodage UTF-7 modifié).
