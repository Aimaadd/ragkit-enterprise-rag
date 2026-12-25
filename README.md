# ragkit — adaptable enterprise RAG

Production-oriented Retrieval-Augmented Generation platform following
[`docs/guide-rag-entreprise.md`](docs/guide-rag-entreprise.md): pluggable connectors,
structure-aware ingestion, hybrid retrieval (dense + BM25 + RRF + reranker) with ACL
filtering inside the query, cited answers that say "I don't know", evaluation and
observability built in.

Every brick is selected in YAML and can be swapped without code changes. Three ready profiles:

| Profile | Config | Needs |
|---|---|---|
| Demo (zero infra) | `config/ragkit.demo.yaml` | nothing: in-process stores, hash embeddings, extractive answers |
| Local | `config/ragkit.local.yaml` | `docker compose up -d` (Postgres/pgvector, Redis, MinIO, Ollama) |
| Production | `config/ragkit.production.example.yaml` | OIDC, Postgres, S3, Kafka/Redis, OpenSearch or pgvector, LLM gateway, Kubernetes |

## Quick start (no Docker)

```bash
make install
export RAGKIT_CONFIG=config/ragkit.demo.yaml
uv run ragkit ingest                                   # indexes ./samples
uv run ragkit ask "Quel est le plafond de remboursement d'un repas ?"
uv run ragkit ask "Grille des salaires des cadres ?" --groups rh   # ACL-restricted content
uv run ragkit eval                                     # reference dataset, fails under thresholds
uv run ragkit serve                                    # web UI + API on http://localhost:8000
```

## Local with real models

```bash
docker compose up -d
docker compose exec ollama ollama pull bge-m3
docker compose exec ollama ollama pull qwen2.5:7b
export RAGKIT_CONFIG=config/ragkit.local.yaml
uv run ragkit ingest && uv run ragkit serve
```

Optional backends: `docker compose --profile opensearch --profile qdrant --profile kafka --profile langfuse up -d`.
Any setting can be overridden by env: `RAGKIT__RETRIEVAL__TOP_K=8`, `RAGKIT__LLM='{type: anthropic, options: {model: claude-sonnet-4-5}}'`.

## Components

`uv run ragkit components` lists everything available. Highlights:

| Kind | Implementations |
|---|---|
| Connectors | filesystem, s3, web, sql_database, imap, sharepoint, onedrive, google_drive, confluence, notion, jira, servicenow, github, gitlab, slack, zendesk |
| Parsers | auto → markdown, html, pdf, docx, pptx, xlsx, csv, email, docling, ocr |
| Embedders | hash, openai_compatible (OpenAI, Azure, Mistral, Ollama, vLLM, TEI), sentence_transformers, cohere |
| Vector index | memory, pgvector, qdrant, opensearch |
| Lexical index | memory (BM25), pg_fts, opensearch |
| Rerankers | none, cross_encoder, tei, cohere, jina, voyage, llm |
| LLMs | extractive (offline), openai_compatible, anthropic, gemini, litellm, fallback (gateway + circuit breaker), cached |
| Guardrails | prompt_injection, pii_regex, presidio, scope, max_length |
| Metadata / objects / queue | memory, postgres / local, s3, memory / memory, redis_streams, kafka |
| Tracers | metrics (default), langfuse, otel, logging, composite, noop |

Connector setup (permissions, scopes, ACL mapping): [`docs/connectors/`](docs/connectors/).
All settings: [`docs/configuration.md`](docs/configuration.md). Operations and runbooks:
[`docs/operations.md`](docs/operations.md). Security model: [`docs/security.md`](docs/security.md).
Go-live checklist: [`docs/production-checklist.md`](docs/production-checklist.md).

## Layout

```
src/ragkit/
  core/          models, interfaces, config, plugin registry (the contracts)
  app/           service container (wiring from config)
  connectors/    one module per source system
  ingestion/     parsers, cleaning, chunkers, enrichment, glossary, pipeline, worker, scheduler
  storage/       metadata stores, object stores, queues, SQL migrations
  indexing/      embedders, vector indexes, lexical indexes
  retrieval/     query processing, hybrid search, RRF, rerankers
  generation/    prompts, LLM clients/gateway, guardrails, citations, RAG service
  api/           FastAPI app, auth (dev/OIDC), endpoints, web UI, Slack/Teams
  cli/           `ragkit` command
  evaluation/    dataset, metrics, LLM judge, runners
  observability/ tracers, Prometheus metrics, logging
config/ evaluation/ infra/ (helm, terraform, grafana, prometheus) docs/ samples/ tests/
```

## Extending

Implement an interface from `ragkit.core.interfaces`, register it, reference it in YAML:

```python
from ragkit.core.interfaces import Connector
from ragkit.core.registry import register

@register("connector", "my_source")
class MySourceConnector(Connector):
    source_system = "my_source"
    async def sync(self, cursor=None): ...
```

Put it in `ragkit/connectors/my_source.py` (auto-discovered) or in your own package and use
`type: "my_package.module:MySourceConnector"`.

## Development

```bash
make test               # unit tests, no network
make up && make test-integration   # against docker compose services
make lint
```

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
