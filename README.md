# ragkit — adaptable enterprise RAG

Production-oriented Retrieval-Augmented Generation platform following
[`docs/guide-rag-entreprise.md`](docs/guide-rag-entreprise.md): pluggable connectors,
structure-aware ingestion, hybrid retrieval (dense + BM25 + RRF + reranker) with ACL
filtering inside the query, cited answers that say "I don't know", evaluation and
observability built in.

Every brick is selected in YAML and can be swapped without code changes. It runs:

- **fully in-process** (`config/ragkit.demo.yaml`): no Docker, no network, no GPU;
- **locally with real backends** (`config/ragkit.local.yaml`): Postgres/pgvector + Ollama via `docker compose`;
- **in production** (`config/ragkit.production.example.yaml`): OpenSearch/Qdrant, S3, Kafka, OIDC, LiteLLM, Kubernetes.

## Quick start

```bash
make install                                   # uv sync with the lightweight extras
uv run ragkit --config config/ragkit.demo.yaml ingest
uv run ragkit --config config/ragkit.demo.yaml ask "Quelle est la procédure de remboursement ?"
uv run ragkit --config config/ragkit.demo.yaml serve   # http://localhost:8000
```

## Layout

```
src/ragkit/
  core/          models, interfaces, config, plugin registry (the contracts)
  app/           service container (wiring from config)
  connectors/    one module per source system
  ingestion/     parsers, cleaning, chunkers, enrichment, pipeline, scheduler
  storage/       metadata stores, object stores, queues, SQL migrations
  indexing/      embedders, vector indexes, lexical indexes
  retrieval/     query processing, hybrid search, RRF, rerankers
  generation/    prompts, LLM clients/gateway, guardrails, citations, RAG service
  api/           FastAPI app, auth, endpoints, web UI
  cli/           `ragkit` command
  evaluation/    datasets, metrics, runners
  observability/ tracers, metrics, logging
config/  evaluation/  infra/  docs/  samples/  tests/
```

## Extending

Implement the interface from `ragkit.core.interfaces`, register it, reference it in YAML:

```python
from ragkit.core.interfaces import Connector
from ragkit.core.registry import register

@register("connector", "my_source")
class MySourceConnector(Connector):
    source_system = "my_source"
    async def sync(self, cursor=None): ...
```

Put it in `ragkit/connectors/my_source.py` (auto-discovered) or anywhere and use
`type: "my_package.module:MySourceConnector"`.
