# Architecture

ragkit is a modular monolith: one Python package, thirteen pluggable component families behind small interfaces
(`ragkit.core.interfaces`), assembled by a `Services` container from one YAML file. The same code runs the zero-infrastructure demo
(in-memory stores) and the production profile (Postgres, OpenSearch, S3, Kafka, TEI, hosted LLMs): only the configuration changes.

## Components

```mermaid
flowchart LR
  subgraph Sources
    SP[SharePoint / OneDrive] ~~~ CF[Confluence / Jira / ServiceNow]
    GD[Google Drive / S3 / files] ~~~ WB[Web / Slack / IMAP / SQL]
  end

  subgraph Ingestion["Ingestion (ragkit ingest | schedule | worker)"]
    SCH[Scheduler<br/>1 replica] -->|sync per schedule| PIPE
    CON[Connectors<br/>list_changes / fetch / permissions] --> PIPE
    Q[(Queue<br/>memory / redis / kafka)] <--> WRK[Workers xN]
    WRK --> PIPE
    PIPE[Pipeline<br/>dedupe → parse → clean → chunk → enrich → embed → index]
  end
  Sources --> CON

  subgraph Storage
    PG[(Metadata store<br/>Postgres<br/>documents, ACL, chunks,<br/>conversations, audit)]
    OBJ[(Object store<br/>S3 / local<br/>raw files)]
    VEC[(Vector index<br/>pgvector / OpenSearch / Qdrant)]
    LEX[(Lexical index<br/>pg_fts / OpenSearch)]
  end
  PIPE --> PG & OBJ & VEC & LEX

  subgraph Serving["Serving (ragkit serve)"]
    API[FastAPI<br/>auth OIDC · rate limit · SSE · admin]
    RAG[RAGService]
    RET[Hybrid retrieval<br/>ACL + status filters<br/>RRF fusion]
    RR[Reranker<br/>TEI / Cohere / cross-encoder]
    GEN[Generation<br/>prompt · citations · guardrails]
    LLM[LLM<br/>Anthropic / OpenAI-compatible / fallback]
  end
  API --> RAG --> RET --> VEC & LEX
  RET --> RR --> GEN --> LLM
  RAG --> PG
  UI[Web UI / Teams / Slack] --> API

  subgraph Obs["Observability and quality"]
    TR[Tracer<br/>Langfuse / OTel / logs]
    MET[Prometheus /metrics<br/>Grafana · alerts]
    EV[Evaluation<br/>dataset · metrics · judge]
  end
  API -.-> TR & MET
  PIPE -.-> TR & MET
  EV -->|replays questions as user eval| RAG
```

| Layer | Package | Responsibility |
|---|---|---|
| Core | `ragkit.core` | models (`Document`, `Chunk`, `User`, `Citation`...), interfaces, `Settings`, plugin registry, errors, `Services` contract |
| Connectors | `ragkit.connectors` | `list_changes` (incremental, with cursor) / `fetch` / `permissions` per source system |
| Ingestion | `ragkit.ingestion` | parsers, structured chunker, enrichment (contextual retrieval, glossary, PII), pipeline, scheduler, queue worker |
| Indexing | `ragkit.indexing` | embedders, vector and lexical indexes (ACL stored with each entry) |
| Storage | `ragkit.storage` | metadata store (SQL migrations), object store, queues, retention |
| Retrieval | `ragkit.retrieval` | query rewriting, dense + lexical retrieval, RRF, reranking, thresholds |
| Generation | `ragkit.generation` | prompts, context packing, LLM clients, citation checks, guardrails |
| API / CLI | `ragkit.api`, `ragkit.cli` | HTTP + SSE + UI, Teams/Slack bots, `ragkit` command |
| Observability | `ragkit.observability` | tracers, Prometheus metrics, JSON logs with request id and secret redaction |
| Evaluation | `ragkit.evaluation` | dataset, retrieval/generation/ACL metrics, LLM judge, report, A/B diff |

## Request flow (`POST /v1/chat`)

```mermaid
sequenceDiagram
  autonumber
  participant U as User
  participant A as API
  participant G as Guardrails
  participant R as Retrieval
  participant I as Vector + Lexical index
  participant K as Reranker
  participant L as LLM
  participant S as Metadata store

  U->>A: question (Bearer JWT)
  A->>A: validate JWT, map IdP groups to principals, rate limit
  A->>G: check_input (length, injection, scope, PII)
  A->>R: rewrite with history, glossary expansion
  par dense and lexical
    R->>I: kNN (filter: ACL ∩ principals, status = active)
    R->>I: BM25 (same filter)
  end
  R->>R: RRF fusion (rrf_k)
  R->>K: rerank top candidates
  K-->>R: scores
  alt best score < min_rerank_score
    R-->>A: no relevant context
    A-->>U: "Je n'ai pas trouvé..." (no LLM call)
  else context found
    R->>G: check_context (drop injected passages)
    R->>L: system prompt + numbered excerpts + question (stream)
    L-->>A: tokens
    A->>A: validate [n] citations, optional faithfulness pass
    A->>G: check_output (PII redaction)
    A-->>U: answer + citations (SSE)
  end
  A->>S: store messages, audit event (pseudonymised)
```

Invariants worth remembering when changing this path:

* **The ACL filter is part of the index query**, never a post-filter, and is applied by both retrievers. The set of principals comes only from the validated token.
* Documents are searched by `statuses` (default `active`): obsolete versions stay in the store for history but are never retrieved.
* No relevant context means no LLM call: the "I don't know" path is deterministic and cheap.
* Every stage runs inside a tracer span (`rag.request` → `guardrails.input`, `retrieval` → `rewrite` / `dense` / `lexical` / `fusion` / `rerank`, `generation`, `guardrails.output`). The ragkit tracers turn these spans into Prometheus metrics (`ragkit_stage_duration_seconds`, guardrail and LLM-error counters, ingestion counters), so a tracer other than `noop` is required for dashboards and alerts (`type: metrics` if no tracing backend is wanted).

## Ingestion flow

```mermaid
flowchart TD
  T[Trigger<br/>schedule · webhook · CLI · upload] --> LC[connector.list_changes<br/>since cursor]
  LC -->|UPSERT| F[fetch + permissions]
  LC -->|ACL_UPDATE| ACL[update ACL in metadata,<br/>vector and lexical indexes<br/>no re-embedding]
  LC -->|DELETE| DEL[mark deleted<br/>remove chunks and vectors]
  F --> H{content hash<br/>changed?}
  H -->|no| SKIP[skip]
  H -->|yes| OBJ[store raw object]
  OBJ --> P[parse → clean → chunk]
  P --> E[enrich<br/>context, summary,<br/>questions, glossary, PII]
  E --> EM[embed in batches]
  EM --> IDX[write chunks, vectors,<br/>lexical entries, ACL]
  IDX --> VER[previous version → obsolete]
  P -.->|exception after N attempts| DLQ[ingestion_failures + DLQ]
```

A change of ACL in the source is an **independent event** (cheap, no re-embedding), which is what makes revocation fast. The raw object is the source of truth: chunker,
enrichment or embedding changes are applied with `ragkit reindex` without calling the source systems.

## Plugin registry

Each family `K` maps to a package (`KIND_PACKAGES`, e.g. `embedder` → `ragkit.indexing.embedders`). A module `foo.py` in that package decorates its class with
`@register("embedder", "foo")` and exposes `from_options(**options)`; the file is imported lazily, so optional dependencies are only required for what the configuration uses
(`MissingDependencyError` otherwise, with the extra to install). `ragkit components [kind]` lists what is available.

```python
@register("reranker", "my_reranker")
class MyReranker(Reranker):
    @classmethod
    def from_options(cls, **options): ...
    async def rerank(self, query, candidates, top_k): ...
```

Out-of-tree plugins use `type: "my_package.module:MyReranker"` in the YAML. Ingestion connectors follow the same pattern with `ConnectorConfig` (see `docs/connectors/`).

## Deployment views

| Profile | Processes | Stores |
|---|---|---|
| Demo / laptop | `ragkit serve` (all in one process) | in-memory + `./data`, hash embeddings, extractive LLM |
| Compose | `api`, `worker`, `scheduler` + Postgres/pgvector, Redis, optional OpenSearch | see `docker-compose.yml` |
| Kubernetes | Helm chart `infra/helm/ragkit`: API (HPA, PDB), N workers, 1 scheduler, TEI embedder/reranker (GPU), CronJobs (retention, evaluation) | managed Postgres, S3, Kafka/Redis, OpenSearch, secrets from the cloud secret manager |
| Cloud | `infra/terraform` modules (AWS RDS + S3/KMS + ElastiCache + Secrets Manager + IRSA; Scaleway examples) | |

Stateless services (API, workers) scale horizontally; the scheduler is deliberately a **single replica** (no leader election). Everything stateful lives in the stores, so any pod can be killed at any time.
Operational detail: [operations.md](operations.md); hardening: [security.md](security.md); go-live gates: [production-checklist.md](production-checklist.md).

## Quality loop

1. A change (chunking, model, prompt, threshold) is made on a branch.
2. `ragkit eval` replays `evaluation/datasets/reference.jsonl` and compares to the baseline (`report.compare`).
3. CI blocks on thresholds; ACL leakage is an unconditional blocker.
4. In production, traces (Langfuse), metrics (Prometheus) and user feedback surface the failures that become new dataset items.
