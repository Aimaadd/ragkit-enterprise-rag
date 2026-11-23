# Google Drive connector

Type: `google_drive`. Drive v3 REST with a service account (`google-auth`, token refresh in a
thread) and `httpx`.

```yaml
connectors:
  - name: gdrive-eng
    type: google_drive
    default_acl: [group:eng]
    options:
      credentials_file: /secrets/sa.json        # or credentials_json: "${GOOGLE_SA_JSON}"
      subject: admin@corp.com                   # optional: domain-wide delegation
      drive_ids: ["0AAbc..."]                   # shared drives
      folder_ids: ["1xYz..."]                   # and/or folders (recursive)
      include_mime_types: []                    # original types; empty = all supported
      export_formats: { document: html, spreadsheet: csv, presentation: txt }
      max_file_mb: 50
      fetch_permissions: true
      principal_mapping: { "eng@corp.com": "group:engineering", "domain:corp.com": "public" }
      org_wide_principal: public
      anonymous_principal: public
```

With neither `drive_ids` nor `folder_ids`, everything visible to the identity is indexed (files
shared with the service account, or the delegated user's corpus).

## Required access

- Scope: `https://www.googleapis.com/auth/drive.readonly`.
- Share the shared drives/folders with the service account (Viewer), **or** enable domain-wide
  delegation for the client id in the Admin console and set `subject`.
- Reading permissions requires the identity to be able to list them (organizer/manager on shared
  drives, owner/editor on files); otherwise the ACL falls back to `default_acl` with a warning.

## Export formats

`export_formats` keys are `document`, `spreadsheet`, `presentation` (or full Google MIME types),
values `html|txt|csv|pdf|docx|xlsx|pptx` (or a MIME type). Defaults: Docs -> `text/html`,
Sheets -> `text/csv`, Slides -> `text/plain`. Drawings, Forms, Sites and shortcuts are skipped.

## Sync model

- First sync: the `startPageToken` is read **before** listing, then all files are listed
  (`files.list`, paged); the token is stored per scope (`drive:<id>`, `folders`, `user`).
- Next syncs replay the **changes** feed (`includeRemoved`): removed or trashed files -> `DELETE`
  (`emits_deletes = True`). Files that left the configured folders/MIME filter/size limit are
  deleted too. A rejected token (400/404/410) triggers a full resync.
- Folder scopes use the user-corpus changes feed and check ancestry (cached) per changed file.
- A failing file does not abort the sync; it is kept in `cursor.retry` and retried (max 5).
  A scope that fails (e.g. unreachable drive) is skipped; the sync fails only if all scopes fail.

## ACL mapping

| Drive permission | Principal |
|---|---|
| `user` | `user:<email>` |
| `group` | `group:<email>` |
| `domain` | `org_wide_principal` (or `principal_mapping["domain:<domain>"]`) |
| `anyone` | `anonymous_principal` (default `public`) |

Deleted permissions are ignored.

## Limits

- Sheets export to CSV contains only the **first sheet**; use `xlsx` for all sheets.
- Drive exports are capped at 10 MB by Google; such files fail and are retried then dropped.
- `version` changes on metadata edits too, so unchanged content may be re-sent (hash dedupes).
