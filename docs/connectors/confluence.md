# Confluence connector

Type: `confluence` (Cloud and Data Center / Server).

```yaml
connectors:
  - name: wiki
    type: confluence
    default_acl: [group:staff]
    options:
      deployment: cloud                 # cloud | datacenter
      base_url: https://acme.atlassian.net   # '/wiki' added automatically for Cloud
      email: bot@acme.com               # Cloud: basic auth email + API token
      api_token: "${CONFLUENCE_TOKEN}"
      # datacenter: pat: "${CONFLUENCE_PAT}"  (Bearer)
      spaces: [HR, ENG]                 # empty = all visible spaces
      cql_extra: 'label != "draft"'
      include_attachments: false
      include_archived: false
      labels_as_metadata: true
      obsolete_labels: [obsolete, archived, deprecated]
      space_acl: { HR: ["group:hr"], ENG: ["group:engineering"] }
      body_format: export_view          # or storage
      fetch_restrictions: true
      overlap_minutes: 5                # re-read window absorbing clock/timezone skew
      cql_utc_offset_minutes: 0         # timezone of the API user (CQL is local time)
      max_file_mb: 50
```

## Permissions needed

The API user (or PAT owner) must be able to view the spaces and pages to index and — to read
restrictions — view them (space admins see all restrictions; others only those they can access).
Cloud: `read:confluence-content.all`, `read:confluence-space.summary`,
`read:confluence-props` for granular tokens. Content invisible to the user is simply not indexed.

## Sync model

`emits_deletes = False`. Each sync:

1. lists every in-scope page id (`CQL type = page [AND space in (...)]`, minimal expand);
2. fetches changed pages with `lastmodified >= "yyyy-MM-dd HH:mm"` (cursor = previous start
   time minus `overlap_minutes`) with `body.export_view`, `version`, `ancestors`, `space`,
   `history`, labels in one request;
3. yields `UPSERT` for changed pages and `SEEN` for the others, so the pipeline reconciles
   deletions. A failure listing ids aborts the sync (never a partial, delete-prone listing).

Cursor: JSON `{"since": <iso>, "retry": {...}}`. A page that fails to convert is reported `SEEN`
and retried at the next sync (max 5). Attachments (`include_attachments`) follow the same
two-step logic with `type = attachment`; their ACL and breadcrumb come from the parent page.

Document: HTML (`text/html`) with the title as `<h1>`, `url` = web UI link, `version` = version
number, metadata `space_key`, `space`, `breadcrumb` (ancestor titles), `labels`, `page_id`.
Pages with an obsolete label, archived pages or pages of archived spaces
(`include_archived: true`) get status `obsolete`; archived spaces are otherwise not listed, so
their pages disappear from the index.

## ACL mapping

Read restrictions are fetched for the page and each ancestor
(`/content/{id}/restriction/byOperation/read`, cached per sync).

- No restriction anywhere -> `space_acl[space_key]`, else empty (= `default_acl`).
- One restricted level -> its users (`user:<email>`, falling back to account id/username) and
  groups (`group:<name>`); `principal_mapping` overrides.
- Several restricted levels -> intersection of principals; when empty (not comparable, e.g. user
  vs group) the **smallest** set is used (fail closed).
- Restriction API errors -> warning, ACL left empty (= `default_acl`).

## Limits

- CQL `lastmodified` uses the API user's timezone; tune `cql_utc_offset_minutes`/`overlap_minutes`.
- Cloud often hides user emails: then `user:<accountId>` is produced; map them or align the
  OIDC `user_id_claim`.
- Restrictions inherited from the space are not exposed per page: use `space_acl`.
