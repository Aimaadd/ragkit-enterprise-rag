# Configuration reference

All behaviour is driven by one YAML file validated by `ragkit.core.config.Settings`. Unknown keys are rejected at startup
(`ragkit config validate` / `ragkit config show` print the resolved result). Profiles shipped in `config/`:

| File | Use |
|---|---|
| `ragkit.demo.yaml` | zero infrastructure: in-memory stores, hash embeddings, extractive LLM, `samples/` as corpus |
| `ragkit.example.yaml` | commented tour of every section |
| `ragkit.production.example.yaml` | reference production profile: Postgres + OpenSearch + S3 + Kafka, TEI embeddings and reranker, Anthropic with fallback, OIDC, Langfuse, 7 connectors |

## Resolution order

1. File: `--config/-c`, else `$RAGKIT_CONFIG`, else `config/ragkit.yaml`, else `ragkit.yaml`, else built-in defaults.
2. `${VAR}` and `${VAR:-default}` are interpolated **in every string** from the process environment. An unset variable without default becomes the empty string,
   which components then report as "missing credential": secrets are never written in the file.
3. `RAGKIT__SECTION__KEY=value` overrides any key (path lower-cased, `__` separates levels, value parsed as YAML):
   `RAGKIT__RETRIEVAL__TOP_K=8`, `RAGKIT__API__PORT=9000`, `RAGKIT__AUTH__MODE=oidc`, `RAGKIT__OBSERVABILITY__LOG_JSON=true`.
   Lists cannot be addressed by index: override the whole list as a YAML/JSON string.
   A dict override only touches the listed keys **if the dict exists in the file**; if the dict is absent, the override creates it from scratch (so the defaults are lost):
   `RAGKIT__EVALUATION__THRESHOLDS__RECALL_AT_K=0.9` alone leaves one single gate.

Variables read outside the YAML: `RAGKIT_CONFIG`, `RAGKIT_MODEL_PRICES` (JSON, `{"model": [usd_per_1m_in, usd_per_1m_out]}`
for cost metrics), `RAGKIT_EVAL_JUDGE_LLM` (JSON, judge model, see [evaluation.md](evaluation.md)). The Langfuse and OTel tracers also fall back to the standard `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY`/`LANGFUSE_HOST` and `OTEL_EXPORTER_OTLP_ENDPOINT`/`OTEL_EXPORTER_OTLP_HEADERS` variables.

## Top-level keys

| Key | Default | Notes |
|---|---|---|
| `profile` | `demo` | free label, shown by `/v1/config` and in metrics/log context |
| `data_dir` | `./data` | local state of dev/demo backends (`memory` persistence, `local` object store). Unused with Postgres/S3 |

## Components (`type` + `options`)

Every pluggable family is `{type: <name>, options: {...}}`. `type` is a registry name (see `ragkit components [kind]`, ★ = configured) or
`package.module:ClassName` for an external plugin. Options are the constructor arguments of the implementation; secrets are best passed as `${ENV}`.

### `metadata_store` (documents, ACL, chunks, conversations, audit)
| type | options |
|---|---|
| `memory` | `persist_path`, `debounce_ms=250`, `pseudonymize_audit=true` |
| `postgres` | `dsn`, `min_size=1`, `max_size=10`, `statement_timeout_ms=30000`, `connect_timeout=30`, `pseudonymize_audit=true`. Migrations (`ragkit migrate`) create pgvector/pg_trgm/pgcrypto extensions |

### `object_store` (raw files, the source of truth for reindexing)
| type | options |
|---|---|
| `local` | `path=./data/objects` |
| `memory` | none |
| `s3` | `bucket`, `prefix`, `endpoint_url` (MinIO, Scaleway), `region`, `access_key`/`secret_key` (leave empty to use the IAM role/IRSA), `server_side_encryption` (`AES256`/`aws:kms`), `kms_key_id`, `create_bucket_if_missing` |

### `queue` (ingestion events, retry, DLQ)
`memory` · `redis_streams` (`url`, `stream_prefix`, `claim_idle_ms`, `maxlen`, `consumer`, `block_ms`, `batch_size`) · `kafka` (`bootstrap_servers`, `topic_prefix`).
Without a durable queue (`memory`) workers and API must share one process.

### `parser`
`auto` (`prefer_docling=false`, `ocr=none|tesseract`) dispatches by MIME type to `markdown` (`detect_faq`), `html`, `csv`/`xlsx` (`rows_per_table`, `max_rows`), `docx`, `pptx` (`include_notes`),
`pdf` (`ocr`, `min_page_chars`, `ocr_lang`, `ocr_dpi`), `email`, `ocr` (`lang`, `dpi`) and `docling`. Use `auto` unless you need to pin a parser.

### `chunker`
`structured` (heading-aware, tables kept whole): `target_tokens=500`, `min_tokens=80`, `max_tokens=800`, `overlap_tokens=60`, `prefix_with_title=true`, `keep_tables_whole=true`, `summary_min_tokens=3000`.
`fixed`: `target_tokens`, `overlap_tokens`, `prefix_with_title`.
Changing the chunker requires `ragkit reindex` and a new evaluation.

### `embedder`
| type | options |
|---|---|
| `hash` | `dimension=384`, `language=fr`, `char_ngrams`, `bigrams`. Offline, deterministic; **demo/CI only** |
| `openai_compatible` | `model`, `base_url`, `api_key`, `dimension`, `batch_size=64`, `query_prefix`/`document_prefix`, `send_dimensions`, `normalize`, `timeout`, `max_retries`, `extra_headers`, `api_version`+`deployment` (Azure), `extra_body`. Works with OpenAI, Azure, vLLM, Ollama, **TEI** (`base_url: http://tei-embedder:80/v1`) |
| `sentence_transformers` | `model=BAAI/bge-m3`, `device`, `batch_size`, `normalize`, prefixes, `trust_remote_code` (extra `local-models`) |
| `cohere` | `model=embed-multilingual-v3.0`, `api_key`, `dimension`, `batch_size`, `truncate`, `output_dimension` |

The embedding **model name and dimension select the index/table** (`ragkit_<model>_<dim>`): changing them creates a new index next to the old one (see the blue/green runbook in [operations.md](operations.md)).

### `vector_index`
| type | options |
|---|---|
| `memory` | `persist_path`, `save_debounce`, `reload_on_change` |
| `pgvector` | `dsn`, `ef_search`, `m`, `ef_construction`, `iterative_scan=relaxed_order` (keeps filtered queries accurate), `max_scan_tuples` |
| `opensearch` | `url`, `index_name` (explicit: shared with the lexical index) or `index_prefix`, `engine=lucene`, `m`, `ef_construction`, `ef_search`, `shards`, `replicas`, `username`/`password`, `verify_certs`, `ca_certs`, `refresh`, `batch_size` |
| `qdrant` | `url`, `api_key`, `location` (`:memory:`), `prefix`/`collection`, HNSW params, `quantization`, `on_disk`, `prefer_grpc` |

### `lexical_index` (BM25 / full text)
`memory` (`persist_path`, `language`, `synonyms`, `k1`, `b`) · `pg_fts` (`dsn`, `text_search_config=french`, `unaccent`, `trigram_fallback`, `synonyms`) · `opensearch` (`url`, `index_name`, `synonyms`, `shards`, `replicas`, auth/TLS options).
`synonyms` is a list of equivalence rules ("ndf, note de frais"). Index and ACL filters are applied inside the engine, never after.

### `reranker`
`none` · `tei` (`batch_size`, `truncate`, plus the shared HTTP options `base_url` (default `http://localhost:8081`), `api_key`/`TEI_API_KEY`, `timeout`, `max_retries`) · `cross_encoder` (`model=BAAI/bge-reranker-v2-m3`, `device`, `batch_size`, `max_length`) · `cohere` / `jina` / `voyage` (`api_key`, `model`, `base_url`, `timeout`, `max_retries`) · `llm` (`llm`, `max_candidates=15`).
Scores of a given reranker are not comparable to another's: **re-tune `retrieval.min_rerank_score` whenever you swap it**.

### `llm` and `rewrite_llm`
| type | options |
|---|---|
| `extractive` | `max_sentences=3`, `min_overlap_ratio`, `no_answer_message`: no model, answers by extracting sentences (demo/CI) |
| `openai_compatible` | `base_url`, `model`, `api_key`, `api_version`, `azure_deployment`, `max_tokens_param`, `stream_usage`: OpenAI, Azure, vLLM, Ollama, Mistral, Scaleway Generative APIs |
| `anthropic` | `model`, `api_key`, `base_url`, `max_tokens`, `anthropic_version` |
| `gemini` | `model`, `api_key`, `base_url` |
| `litellm` | `model`, `api_key`, `api_base`, `timeout`, `max_retries` (extra `litellm`) |
| `fallback` | `providers: [{type, options}, ...]`, `timeout`, `failure_threshold=3`, `cooldown=30`, `max_tokens_cap`: ordered failover with a circuit breaker per provider |
| `cached` | `llm: {type, options}`, `ttl`, `max_entries`, `redis_url`, `cache_stream`: response cache (only for deterministic, non-personalised calls such as query rewriting) |

`rewrite_llm` (optional) is a cheaper model used for query rewriting, routing and the judge fallback; it defaults to `llm`.

### `guardrails` (list, applied in order)
`prompt_injection` (`strict`, `extra_patterns`, `context_action=drop|neutralize`, `check_context_enabled`) · `pii_regex` (`entities` among `iban nir credit_card email phone`, `redact_input`, `redact_output`) · `presidio` (`language`, `entities`, `score_threshold`; extra `pii`) ·
`scope` (`allowed_topics`, `blocked_topics`, `use_llm`, `min_words`, `fail_open`) · `max_length` (`max_chars`, `truncate`).

### `connectors` (list)
```yaml
connectors:
  - name: sharepoint-policies    # unique instance name, used by `ragkit ingest --connector`
    type: sharepoint             # filesystem, s3, sharepoint, onedrive, google_drive, confluence, jira, servicenow, notion,
                                 # github, gitlab, slack, imap, zendesk, web, sql_database
    enabled: true
    schedule: "15m"              # interval or cron; read by `ragkit schedule`
    default_acl: ["group:rag-employees"]   # fallback when the source exposes no permission; never "public" for sensitive data
    metadata: {department: "legal"}        # merged into every document of this connector
    options: {...}               # connector-specific, see docs/connectors/
```

## Pipeline sections

### `ingestion`
`keep_versions=true` (a new version marks the previous one `obsolete` instead of replacing it) · `embed_batch_size=64` · `max_attempts=3` (then dead-letter, visible in `/v1/admin/failures`) · `concurrency=4` · `dedupe_near_duplicates=true`.

### `enrichment` (LLM-assisted, costs tokens at ingestion time)
`contextual_retrieval` (context sentence prepended to each chunk before embedding) · `hypothetical_questions=N` · `document_summary` · `extract_entities` · `glossary_path` (acronym → expansion, e.g. `samples/.glossary.yaml`) · `detect_pii` / `mask_pii`.

### `retrieval`
| key | default | meaning |
|---|---|---|
| `dense_k`, `lexical_k` | 50, 50 | candidates per retriever |
| `rrf_k` | 60 | Reciprocal Rank Fusion constant |
| `candidates` | 50 | passed to the reranker |
| `top_k` | 6 | final context size |
| `min_rerank_score` | 0.25 | below it the system answers "I don't know" (`null` disables, not recommended) |
| `query_rewrite`, `multi_query`, `hyde` | true, 0, false | query transformations (use `rewrite_llm`) |
| `parent_document` | false | return the parent section of matched chunks |
| `lost_in_the_middle` | true | reorder context so the best excerpts sit at both ends |
| `ef_search` | 100 | ANN recall/latency trade-off |
| `statuses` | `[active]` | document statuses searched. Keeping `obsolete` out is what stops stale answers |
| `context_tokens` | 6000 | token budget of excerpts in the prompt |

### `generation`
`company_name`, `contact`, `language=fr`, `temperature=0.1`, `max_tokens=1024`, `system_prompt_path`, `restricted_advice` (domains answered with a disclaimer), `no_answer_message`,
`verify_faithfulness` (second LLM pass; adds latency and cost) with `on_unfaithful: warn|no_answer`, `on_missing_citations: no_answer|append_sources`, `timeout_seconds=120`.

### `auth`
`mode: dev|oidc`. In `oidc` mode: `issuer`, `audience`, `jwks_url` are required, `groups_claim=groups`, `user_id_claim=sub`, `group_mapping` (IdP group → ragkit principal),
`admin_groups`. In `dev` mode identity comes from `x-dev-user` / `x-dev-groups` headers: **never expose a `dev` instance** (production checklist).

### `api`
`host`, `port`, `cors_origins` (explicit list, no `*`), `rate_limit_per_minute=30` (per user), `max_question_chars=4000`, `conversation_retention_days=90` (**not applied automatically**: run `ragkit purge-conversations` or `POST /v1/admin/purge-conversations` on a schedule; the Helm chart ships the `retention` CronJob), `ui_enabled`.

### `observability`
| key | default | meaning |
|---|---|---|
| `tracer` | `metrics` | `langfuse`, `otel`, `logging`, `metrics` (no export, Prometheus only), `composite` (`tracers: [{type, options}]`), `noop`. **`noop` records nothing: stage, guardrail, LLM-error and ingestion metrics need any other type** |
| `log_level` | `INFO` | |
| `log_json` | false | one JSON object per line with `request_id`, secrets redacted (`true` in production) |
| `metrics_enabled` | true | exposes `GET /metrics` (Prometheus text format) |

Tracer options: `langfuse` (`public_key`, `secret_key`, `host`, `sample_rate`, `release`, `environment`, `flush_at`, `flush_interval`, `timeout`, `enabled`) ·
`otel` (`endpoint`, `protocol=grpc|http`, `headers`, `insecure`, `service_name`, `service_version`, `environment`, `sample_rate`, `console`) ·
`logging` (`level`, `logger`, `max_attr_chars`, `include_attributes`, `sample_rate`). Exporters never raise into the request path.
Metric names and the Grafana/Prometheus assets are described in [operations.md](operations.md#monitoring).

### `evaluation`
`dataset_path` (default `evaluation/datasets/reference.jsonl`), `thresholds` (metric → bound) and `judge_llm` (optional `{type, options}` LLM-as-judge; defaults to `rewrite_llm`, env `RAGKIT_EVAL_JUDGE_LLM` as fallback; judging is skipped for `extractive`). See [evaluation.md](evaluation.md).

## Minimal examples

Local development with real models:

```yaml
profile: local
embedder: {type: openai_compatible, options: {model: bge-m3, base_url: "http://localhost:11434/v1", api_key: ollama}}
llm: {type: openai_compatible, options: {model: mistral-small, base_url: "http://localhost:11434/v1", api_key: ollama}}
```

Production override from the environment only:

```bash
RAGKIT_CONFIG=/etc/ragkit/ragkit.yaml
RAGKIT__AUTH__MODE=oidc
RAGKIT__OBSERVABILITY__LOG_JSON=true
RAGKIT__API__CORS_ORIGINS='["https://assistant.acme.example"]'
```
