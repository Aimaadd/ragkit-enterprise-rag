# Connecteur `web`

Crawler poli (robots.txt, sitemaps, requêtes conditionnelles, limitation de débit) basé sur `HttpClient` (retries, backoff, `Retry-After`) et BeautifulSoup. `source_system = "web"`, `emits_deletes = False`.

```yaml
connectors:
  - name: docs-publiques
    type: web
    options:
      start_urls: [https://docs.example.com/]
      sitemap_urls: [https://docs.example.com/sitemap.xml]
      allowed_domains: [docs.example.com]   # défaut : domaines des start_urls ; sous-domaines acceptés
      include: ['/docs/']                   # regex (re.search) sur l'URL ; start_urls exemptées
      exclude: ['/login', '\?print=1']
      max_pages: 500
      max_depth: 3
      respect_robots: true
      user_agent: ragkit-bot/1.0
      concurrency: 4
      rate_limit_per_sec: 2
      timeout: 30
      max_retries: 3
      max_file_mb: 50
```

- Au moins un de `start_urls` / `sitemap_urls` est requis (index de sitemaps et `.gz` gérés ; le XML est lu par regex car non fiable).
- Parcours en largeur ; les URLs de sitemap sont à profondeur 0.
- Document = octets bruts de la réponse. HTML -> `text/html` (titre = `<title>` sinon `<h1>`, `language` = `<html lang>`). PDF/DOCX/PPTX/XLSX/TXT/MD/CSV liés sont aussi indexés. Images, CSS, JS, JSON, archives sont ignorés.
- `<meta name="robots">` : `noindex` -> page non émise mais liens suivis ; `nofollow` -> liens ignorés. `rel="nofollow"` respecté.
- `source_id` = URL normalisée (sans fragment) ; `url` = URL finale après redirections (hors domaines autorisés -> ignorée) ; `version` = ETag sinon hash du contenu ; `source_updated_at` = `Last-Modified`.
- `robots.txt` : 401/403 => tout interdit ; autre échec => tout autorisé.
- ACL : vide (`config.default_acl`).

## Curseur

JSON `{"v":1,"pages":{url:{etag,last_modified,hash,links}}}`. Les pages connues sont redemandées avec `If-None-Match` / `If-Modified-Since` : `304` -> **SEEN** (les liens mémorisés permettent de continuer le crawl). Sans validateurs serveur, un hash de contenu identique donne aussi SEEN. Une erreur transitoire (5xx, réseau) sur une page connue donne SEEN (pas de suppression erronée).

**Suppression** : les pages non atteintes (404/410, hors `max_pages`/`max_depth`, bloquées par robots) ne sont pas rapportées, donc supprimées par le pipeline. Choisir `max_pages`/`max_depth` suffisamment grands.
