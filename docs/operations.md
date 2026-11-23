# Exploitation / Operations

Runbooks for the people who run ragkit in production. Commands assume the Helm release `ragkit` in namespace `rag` and the CLI available in the image
(`kubectl -n rag exec deploy/ragkit-api -- ragkit ...`). Locally, replace this with `ragkit -c config/<profile>.yaml ...`.

## Processes

| Process | Command | Scale | Notes |
|---|---|---|---|
| API | `ragkit serve` | horizontal (HPA on CPU), PDB `minAvailable: 1` | stateless; `/healthz` (liveness), `/readyz` (readiness: checks every backend), `/metrics` |
| Workers | `ragkit worker [--topic documents]` | horizontal, by queue lag | consume ingestion events; need a durable queue (`redis_streams` or `kafka`) |
| Scheduler | `ragkit schedule` | **exactly 1** | triggers each connector at its `schedule`; two replicas would double every sync |
| CronJobs | `ragkit purge-conversations`, `ragkit eval` | one-shot | `cronjobs.retention` (daily) and `cronjobs.evaluation` (off by default) in the Helm values |

Useful commands: `ragkit config validate`, `ragkit migrate`, `ragkit connectors list|check`, `ragkit ingest [--connector X] [--full] [--via-queue]`, `ragkit reindex`,
`ragkit search "..." --user u --groups g1,g2`, `ragkit ask`, `ragkit eval`, `ragkit forget-user <id>`, `ragkit purge-conversations`.
Admin API (members of `auth.admin_groups`): `POST /v1/admin/sync`, `POST /v1/admin/reindex` (both return a job id, poll `GET /v1/admin/jobs/{id}`), `GET /v1/admin/connectors`,
`GET /v1/admin/failures`, `POST /v1/admin/purge-conversations`.

## Monitoring

Assets: `infra/prometheus/alerts.yml` (rules), `infra/prometheus/prometheus.yml` (scrape example), `infra/grafana/ragkit-dashboard.json`
(import in Grafana, datasource variable `DS_PROMETHEUS`), `ServiceMonitor` in the Helm chart (`metrics.serviceMonitor.enabled`, needs the Prometheus Operator CRDs).

| Metric | Type | Labels | Source |
|---|---|---|---|
| `ragkit_http_requests_total`, `ragkit_http_request_duration_seconds` | counter, histogram | `route` (template), `status` | API middleware |
| `ragkit_chat_requests_total`, `ragkit_chat_duration_seconds` | counter, histogram | `answered` | chat route |
| `ragkit_llm_tokens_total`, `ragkit_llm_cost_usd_total` | counter | `model`, `direction` / `model` | chat route (cost from `RAGKIT_MODEL_PRICES`) |
| `ragkit_stage_duration_seconds` | histogram | `stage` (`retrieve`, `rewrite`, `dense`, `lexical`, `fusion`, `rerank`, `generate`, `guardrails_*`, `parse`, `chunk`, `enrich`, `embed`, `index`) | tracer spans |
| `ragkit_guardrail_events_total` | counter | `guardrail`, `action` | tracer spans |
| `ragkit_llm_errors_total` | counter | `model`, `kind` | tracer spans (failed `generation` span) |
| `ragkit_ingestion_documents_total` | counter | `connector`, `outcome` (`upserted`, `unchanged`, `deleted`, `acl_updated`, `failed`) | tracer spans (`ingestion.sync`) |
| `ragkit_index_last_sync_timestamp_seconds` | gauge | `connector` | tracer spans |
| `ragkit_feedback_total` | counter | `score`, `kind` | feedback route (needs the call to `observe_feedback`, see integration notes) |
| `ragkit_eval_metric` | gauge | `metric` | `run_evaluation` |

**Stage, guardrail, LLM-error and ingestion metrics come from the tracer**: configure any tracer except `noop` (`metrics`, `logging`, `langfuse`, `otel`, `composite`).
With `noop` only the HTTP, chat and evaluation series exist and half of the alerts below can never fire.

Alerts and first reaction:

| Alert | Meaning | First steps |
|---|---|---|
| `RagkitApiDown` / `RagkitApiHighErrorRate` | readiness failing / 5xx > 5% | `kubectl logs`, `GET /readyz` shows the failing backend (`checks`), see *Degraded mode* |
| `RagkitChatLatencyP95High`, `RagkitRetrievalLatencyHigh`, `RagkitGenerationLatencyHigh` | slow end to end / retrieval / LLM | Grafana stage panel: reranker GPU saturated, OpenSearch heap, provider incident (switch order in `fallback`) |
| `RagkitLlmErrorRateHigh` | provider failing | check `fallback` circuit breaker logs (`failure_threshold`, `cooldown`); users get the degraded "sources only" answer |
| `RagkitLlmBudgetDailyExceeded` / `...BurnRate` | spend over budget | find the model/user via Langfuse; lower `generation.max_tokens`, `retrieval.top_k`, disable `verify_faithfulness`, enable the LLM cache for rewriting |
| `RagkitIngestionFailures` / `...FailureRatioHigh` | documents failing at a stage | `ragkit connectors check`, `GET /v1/admin/failures` (stage + error), fix the cause then `ragkit ingest --connector X` |
| `RagkitIndexStale` | no successful sync for 6 h | scheduler down? connector credentials expired? `kubectl logs deploy/ragkit-scheduler` |
| `RagkitNoAnswerRateHigh` / `...Drift` | too many "I don't know" | index empty or stale, embedding model changed without reindex, threshold too high after a reranker swap |
| `RagkitNegativeFeedbackHigh`, `RagkitObsoleteSourceReports` | quality problem reported by users | review traces, document statuses, add questions to the evaluation set |
| `RagkitEvalQualityDrift` | offline evaluation regressed | run `ragkit eval`, compare with the last report |
| `RagkitAclLeakDetected` | **security incident** | see [security.md](security.md#acl-design); disable the affected connector, do not wait |
| `RagkitGuardrailBlocksSpike` | injection attempt or false-positive wave | inspect `guardrails.*` spans in traces |

**Traces**: `observability.tracer` `langfuse` (self-hosted: `docker-compose.yml` ships it) or `otel` to Tempo/Jaeger/Datadog. Each request is one trace
(`rag.request` → guardrails, retrieval stages, generation with model and tokens); the `X-Request-ID` header (generated when absent) appears on every JSON log line and in the response, so a user report maps to a trace.
Sampling (`sample_rate`) affects traces only, never metrics. **Logs**: JSON on stdout (`observability.log_json: true`), secrets and credentials redacted by key name and value pattern.

## Runbook: full reindex

When: new chunker/enrichment settings, parser fix, glossary change, index corruption. The raw files in the object store are the source; source systems are not called.

1. Announce a freeze of config changes. Optional: `kubectl scale deploy/ragkit-scheduler --replicas=0` so syncs do not compete.
2. Dry check on a few documents: `ragkit reindex --document-id <uuid> [--document-id ...]` (or `POST /v1/admin/reindex {"document_ids": [...]}`), then `ragkit eval`.
3. `ragkit reindex` (CLI) or `POST /v1/admin/reindex` (job). It re-chunks, re-embeds and rewrites every non-deleted document; failures are recorded in `ingestion_failures` (stage `embed`) and skipped.
4. Watch `ragkit_stage_duration_seconds{stage="embed"}` and the job status. Search keeps working on existing entries during the run.
5. `ragkit eval --report evaluation/reports/after-reindex.json`, compare with the previous report (`compare`). Roll back the config if a gate regresses and reindex again.
6. Scale the scheduler back to 1.

Cost estimate: documents x chunks x tokens x embedding price (zero with self-hosted TEI, but GPU hours). Enrichment (`contextual_retrieval`, `hypothetical_questions`) multiplies LLM cost: estimate first.

## Runbook: switch the embedding model (blue/green)

The vector index/table name contains the model name and dimension (OpenSearch `ragkit_<model>_<dim>`, Qdrant the same collection name, pgvector table `chunk_embeddings_<model>_<dim>`), so the old and the new index coexist: a model switch never overwrites anything.

1. **Green stack**: install a second release (`helm install ragkit-green infra/helm/ragkit -f values.yaml -f values-green.yaml`, where the second file overrides `config.embedder`) with the new `embedder` and the **same** metadata store and object store. Scheduler disabled, ingestion paused on blue.
2. `ragkit reindex` on green: it creates the new index and fills it from the raw objects. Expect hours for a large corpus; size workers accordingly.
3. Re-tune `retrieval.min_rerank_score` and `top_k` if the model family changed (scores are not comparable), then `ragkit eval --report evaluation/reports/green.json` and compare to blue. Promote only when no gate regresses (recall, citations, no-answer, **ACL leak = 0**).
4. **Freeze window**: run a last `ragkit reindex` (or `ragkit ingest`) on green to catch documents changed during step 2, and make sure no ACL change is pending on blue: an ACL update is written only to the index of the stack that processed it.
5. Cut over: switch the Ingress/Service selector to green, move the scheduler and workers to green, delete the blue scheduler/workers. Keep the blue API (scaled to 0) for one week for rollback.
6. After the rollback period delete the old index/table (`DROP TABLE chunk_embeddings_<old>_<dim>` or OpenSearch `DELETE /ragkit_<old>_<dim>`) and the blue release.

Rolling back before step 5 costs nothing: delete green. After step 5, scale blue back up and move the Ingress; any document ingested on green since then needs `ragkit reindex` on blue.

## Runbook: ACL revocation and propagation

Goal: a user who loses access to a document stops getting it in answers within the SLA (default target: **15 minutes**, bounded by the connector `schedule`).

How it works: each connector reports permission changes as `ACL_UPDATE` events; the pipeline rewrites `document_acl` and the ACL fields of the vector and lexical entries **without re-embedding**. Group membership changes in the IdP take effect at the next token (token lifetime = propagation delay, keep it short).

Emergency revocation (leak, departing employee, wrong sharing), fastest first:
1. Remove the user from the IdP group or revoke their sessions (immediate for new tokens; tokens already issued live until expiry).
2. Document-level: fix the permission in the source then force the sync: `ragkit ingest --connector <name>` (incremental; add `--full` if the connector cannot report permission-only changes).
3. If the source cannot be fixed quickly, mark the document `obsolete` (admin) or disable the connector (`enabled: false`, redeploy) and `ragkit reindex`.
4. Verify as the affected identity: `ragkit search "<distinctive phrase>" --user alice --groups g1` must return no excerpt of the document (the `eval` ACL tests do exactly this: `must_not_cite`).
5. Record the audit trail (`audit_events`) and treat any answer that exposed the document as a data incident ([security.md](security.md#incident-response)).

Monitoring the SLA: `ragkit_index_last_sync_timestamp_seconds` per connector and the `RagkitIndexStale` alert; per-connector `schedule` must be <= the SLA.

## Runbook: backups and restore test

What to back up: **PostgreSQL** (documents, ACL, chunks, conversations, audit; the pgvector tables live in the same database) and the **object store** (raw files). OpenSearch/Qdrant are derived data: rebuildable with `ragkit reindex`, so snapshot them only to shorten recovery time.

* Postgres: managed automated backups + PITR (Terraform module sets 14-day retention; adjust `backup_retention_days`), plus a weekly logical `pg_dump` to another account/region for ransomware protection.
* S3: versioning + KMS (enabled by the Terraform module), replication to a second region if the RPO demands it, lifecycle rule for non-current versions.
* Secrets: they are not in the backup; they live in the secret manager.

Targets (adapt): RPO 15 min (PITR), RTO 4 h.

**Restore test, at least once a quarter** and after every major migration:
1. Restore the latest backup/PITR timestamp into a new instance (`aws rds restore-db-instance-to-point-in-time ...`).
2. Start an isolated release against it with an empty vector index: `ragkit migrate`, then `ragkit reindex`.
3. `ragkit eval` must reach the production thresholds. Note the elapsed time against the RTO and record it in the operations log.
4. Delete the test environment (it contains production data: same access controls, then destroy).

## Degraded mode

| Failure | Behaviour | Action |
|---|---|---|
| LLM provider down | the `fallback` LLM tries the next provider (circuit breaker); if all fail, answer = relevant sources without generation, flagged `degraded` | check providers, `RagkitLlmErrorRateHigh`; nothing to redeploy |
| Reranker down | readiness degraded; retrieval keeps the fused (RRF) order and **the `min_rerank_score` "I don't know" gate stops applying** (no scores), so answers on weak context become more likely | restore TEI quickly; meanwhile consider lowering `retrieval.top_k` and watch faithfulness/negative feedback |
| Vector or lexical index down | `/readyz` 503, searches fail | restore the backend; the other retriever is **not** a silent substitute because ACL guarantees live in each index |
| Queue down | API unaffected; `--via-queue` ingestion and uploads fail | restore the broker; the scheduler resumes from the stored connector cursor, nothing is lost |
| Metadata store down | API unavailable | failover of the managed instance; connection pools reconnect |
| Observability backend down | none for users: tracers swallow errors (timeouts of 5 s, bounded buffers) | fix Langfuse/OTel; metrics keep working locally |
| Source system down or throttling | connector retries with backoff, `failed` outcomes, cursor not advanced | `ragkit connectors check`; next sync catches up |

## Runbook: add a connector

1. Check that a connector of the right `type` exists (`ragkit components connector`); otherwise implement one ([architecture.md](architecture.md#plugin-registry), `docs/connectors/`).
2. Create a **dedicated read-only service account** in the source and put its credentials in the secret manager (never in YAML: `${ENV_VAR}`).
3. Add the entry under `connectors:` with a `schedule`, a restrictive `default_acl` and `metadata`. Validate: `ragkit config validate` then `ragkit connectors check <name>`.
4. First pass on a staging copy: `ragkit ingest --connector <name>`; review `GET /v1/admin/failures` and the ACL of a few documents with `ragkit search ... --user ... --groups ...`.
5. Add 10-20 evaluation questions for the new corpus (including an ACL pair) and run `ragkit eval`.
6. Deploy to production, run the first sync with `--via-queue` so workers absorb the volume, then let the scheduler take over.
7. Add the connector to the access review calendar (the service account is a privileged identity).

## Routine tasks

| Frequency | Task |
|---|---|
| Daily | `retention` CronJob (GDPR) runs; look at the alerts and the ingestion failure list |
| Weekly | review negative feedback and "I don't know" answers; promote them to evaluation items; scheduled `ragkit eval` |
| Monthly | rotate API keys with provider-side expiry; Dependabot PRs; review LLM cost per model |
| Quarterly | restore test, ACL access review of connector service accounts, evaluation set review with business owners |
| Per release | CI evaluation gate on demo + staging evaluation with real models ([production-checklist.md](production-checklist.md)) |

## Capacity pointers

* API: CPU-bound on JSON/SSE handling and guardrails; HPA target `api.autoscaling.targetCPUUtilizationPercentage` 70%; the `api.rate_limit_per_minute` setting of the ragkit config (per user) protects the LLM budget.
* Workers: embedding throughput dominates. Measure chunks/s of your embedder on your own corpus first, then size workers and TEI replicas from it; `ingestion.concurrency` and `embed_batch_size` tune the pipeline.
* Postgres/pgvector: size the memory for the HNSW index (about 4 x dimension x chunks bytes plus overhead); prefer OpenSearch or Qdrant beyond a few million chunks.
* Reranker: latency grows linearly with `retrieval.candidates`; 50 candidates is a good ceiling for p95 under 2 s.
