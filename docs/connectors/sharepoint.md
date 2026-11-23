# SharePoint Online & OneDrive connector

Types: `sharepoint`, `onedrive` (same code path, personal drives). Microsoft Graph, app-only
(client credentials) through MSAL, tokens cached and refreshed automatically.

```yaml
connectors:
  - name: sharepoint-hr
    type: sharepoint
    default_acl: [group:hr]            # used when permissions cannot be read
    options:
      tenant_id: "${AZURE_TENANT_ID}"
      client_id: "${AZURE_CLIENT_ID}"
      client_secret: "${AZURE_CLIENT_SECRET}"   # or certificate_path + certificate_thumbprint
      site_urls: ["https://contoso.sharepoint.com/sites/hr"]   # and/or site_ids: [...]
      drive_names: [Documents]          # default: every document library
      include_folders: ["/Policies"]    # path prefixes inside the drive
      include_extensions: [pdf, docx, pptx, xlsx, md, txt]
      max_file_mb: 50
      include_pages: false              # SharePoint site pages (/pages API)
      pages_acl: ["group:staff"]        # principals for site pages
      fetch_permissions: true
      principal_mapping: { "5f1e...-group-guid": "group:hr-team" }
      principal_format: { user: "user:{id}", group: "group:{id}" }
      org_wide_principal: public
      anonymous_principal: public
  - name: onedrive
    type: onedrive
    options: { tenant_id: ..., client_id: ..., client_secret: ..., users: ["alice@contoso.com"] }
```

Other options: `authority` / `graph_base_url` (sovereign clouds), `certificate_passphrase`,
`max_retries`, `timeout`, `rate_limit_per_sec`. `sharepoint` accepts `users` too.
Unknown options are rejected (typos fail fast).

## Azure AD app permissions (application, admin consent)

| Need | Permission |
|---|---|
| Files, sites, permissions | `Sites.Read.All` (or `Sites.Selected` + per-site grant with *read*; reading sharing permissions needs `Sites.FullControl.All` or `Files.Read.All` on some tenants) |
| Site pages | `Sites.Read.All` |
| OneDrive (`users`) | `Files.Read.All` (and `User.Read.All` is not required when UPNs are given) |

## Sync model

- One **delta query per drive** (`/drives/{id}/root/delta`); the `deltaLink` of each drive is kept in
  the JSON cursor. `emits_deletes = True`: a `deleted` facet becomes `DELETE`.
- `@odata.nextLink` paging is followed; on **HTTP 410** the drive's delta is reset and the drive is
  re-enumerated (events are UPSERTs, so the pipeline's hash comparison absorbs it).
- Delta responses omit `parentReference.path`: the folder path is rebuilt (and cached) from the
  parent chain for `include_folders` and the `path` metadata.
- Items that leave the scope (moved out of `include_folders`, extension changed, grew above
  `max_file_mb`) are emitted as `DELETE` during incremental syncs.
- A failing item (download error...) does not abort the sync; its id is kept in `cursor.retry` and
  retried at the next run (max 5 attempts).
- Site pages have no delta feed: the listing is compared with the `lastModifiedDateTime` stored in
  the cursor (unchanged -> `SEEN`, missing -> `DELETE`).

## ACL mapping

`/items/{id}/permissions` is read for each upserted item (sharing changes surface in delta as an
item change, so the next UPSERT carries the new ACL).

| Graph | Principal |
|---|---|
| `grantedToV2.user` / `grantedToIdentitiesV2[].user` | `user:<email>` (UPN/id fallback) |
| `...group` | `group:<group id>` |
| `siteGroup` | `group:<display name>` (map explicitly with `principal_mapping`) |
| `siteUser` | `user:<email or login>`; "Everyone (except external users)" -> `org_wide_principal` |
| sharing link scope `organization` | `org_wide_principal` |
| sharing link scope `anonymous` | `anonymous_principal` |

`principal_mapping` (case-insensitive, matched on id, email or login) overrides the format. If
permissions cannot be read, or yield nothing mappable, the ACL is left empty (= `default_acl`) and a
warning is logged. Site pages use `pages_acl`, else `default_acl`.

## Limits

- Descendants of a deleted *folder* are not reported by Graph delta: files deleted that way are
  only removed through their own tombstones (usually reported) or by a full resync.
- A full resync (410, lost cursor) cannot detect deletions that happened meanwhile, because
  `emits_deletes` is true; run a periodic full sync with reconciliation if that matters.
- Graph throttling (429) is honoured via `Retry-After`; lower `rate_limit_per_sec` if needed.
- Downloads use `/content` (302 to a pre-authenticated URL); files > `max_file_mb` are skipped.
