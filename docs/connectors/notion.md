# Notion connector

Type: `notion` (internal integration token).

```yaml
connectors:
  - name: notion-wiki
    type: notion
    default_acl: [group:staff]          # Notion exposes no per-page permissions
    options:
      token: "${NOTION_TOKEN}"
      root_page_ids: ["1a2b3c..."]      # page subtrees (empty + no database_ids = everything shared)
      database_ids: ["9f8e7d..."]
      notion_version: "2022-06-28"
      include_properties: true          # database properties rendered under the title
      max_block_depth: 8
      rate_limit_per_sec: 3             # Notion's average limit
```

Create an integration at notion.so/profile/integrations (read content capability only) and
**share each root page/database with it** (Connections menu); the integration only sees what
is shared.

## Sync model

`emits_deletes = False`.

- Pages are discovered with `POST /search` (100 per page, paginated). With `root_page_ids` /
  `database_ids`, a page is in scope if its parent chain (`page_id`, `database_id`, `block_id`
  parents; resolved from the search listing, plus cached API calls) reaches a root.
- `last_edited_time` incremental: the cursor stores the newest edit time seen. Pages edited
  earlier are reported `SEEN` (blocks not re-read); others are converted and `UPSERT`ed.
  Notion timestamps have minute resolution, so pages edited at the cursor's exact time are
  re-read (harmless, hash-deduplicated).
- Archived / trashed pages -> `DELETE`; pages that disappear from the listing are reconciled by
  the pipeline. A failing search listing aborts the sync (no partial reconciliation).
- A page that fails (blocks 404, ...) is reported `SEEN` (stale copy kept) and retried via
  `cursor.retry` (max 5 attempts).

## Markdown conversion

Headings, paragraphs (bold/italic/strike/code/links/equations), bulleted/numbered lists with
nesting, to-dos, toggles (children inlined), quotes, callouts (emoji kept), code (language
fence), dividers, tables (first row header when set), column layouts, synced blocks, images /
files / bookmarks as links, equations. Child pages become links (they are separate documents);
unsupported blocks are skipped. Document: `text/markdown`, `# <title>` first, `url` = page URL,
`version` = `last_edited_time`, metadata `breadcrumb` (ancestors known from the listing),
`parent_id`, `created_by_id`.

## ACL

Notion's API has **no page-level permission data**. Every document gets an empty ACL, i.e. the
connector's `default_acl`. Use one connector instance per audience (separate integrations /
roots) and set `default_acl` accordingly.

## Limits

- Search is eventually consistent: very recent pages may appear one sync later.
- File/image URLs in Notion expire after an hour; only links are kept, not the files.
- Rate limit ~3 req/s: large workspaces take a while on first sync (blocks fetched per page).
