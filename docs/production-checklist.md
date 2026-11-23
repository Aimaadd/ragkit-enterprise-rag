# Checklist de mise en production / Production checklist

Tick every line (or write down the accepted risk and its owner) before the first real user. "Evidence" is what a reviewer can look at. Reference profile: `config/ragkit.production.example.yaml`.

## 1. Identity and access

- [ ] `auth.mode: oidc` with `issuer`, `audience`, `jwks_url`; `ragkit config show` confirms; no `x-dev-user` header accepted (try it: must be ignored). *Evidence: curl log.*
- [ ] `auth.group_mapping` maps every IdP group that opens a corpus; `admin_groups` is a small dedicated group.
- [ ] Token lifetime <= 1 h (it bounds group-revocation latency).
- [ ] Every connector uses a dedicated **read-only** service account; `default_acl` of each is restrictive (never `public` for sensitive sources).
- [ ] ACL evaluation pairs exist for each restricted corpus and `acl_leak_rate = 0` on the production configuration ([evaluation.md](evaluation.md)).
- [ ] `/metrics` and `/v1/admin/*` are not reachable from the Internet (Ingress rules + NetworkPolicy).
- [ ] `api.cors_origins` lists the real origins, no `*`.

## 2. Secrets and infrastructure

- [ ] No secret in YAML, image, repository or CI logs (`${ENV}` + secret manager; `secrets.existingSecret`); `git log -p` and `gitleaks` clean.
- [ ] Postgres: managed, encrypted, TLS required, PITR enabled (`backup_retention_days >= 14`), pgvector extension available, `ragkit migrate` applied.
- [ ] Object store: private bucket, versioning, SSE-KMS, lifecycle for old versions, public access blocked.
- [ ] Durable queue (`redis_streams` with AOF or `kafka`) with persistence; DLQ visible.
- [ ] Container runs as non-root, read-only root filesystem, no token mounted (Helm defaults unchanged); image scanned by Trivy (no HIGH/CRITICAL), SBOM stored, image pinned by digest.
- [ ] TLS on the Ingress, TLS to the data stores (`verify_certs: true`, `sslmode=require`), HSTS enabled.
- [ ] Resource requests/limits set; HPA (API) and PDB active; at least 2 API replicas across zones; **exactly one** scheduler.
- [ ] Terraform state remote, encrypted and locked; plan reviewed.

## 3. Quality and safety of answers

- [ ] Evaluation set of **>= 200 real questions** reviewed by business owners (the shipped 40 are a fixture), covering each corpus, unanswerable questions, injection attempts and ACL pairs.
- [ ] Production thresholds met with the **real** models and judge: recall@k >= 0.85, hit rate >= 0.90, faithfulness >= 0.90, citation accuracy >= 0.90, no-answer accuracy >= 0.80, ACL leak = 0, p95 latency within budget. *Evidence: `evaluation/reports/<release>.md`.*
- [ ] Judge calibrated against 50-100 human labels (agreement recorded).
- [ ] `retrieval.min_rerank_score` tuned for the **production reranker** (not the demo value) using answerable vs unanswerable questions.
- [ ] `retrieval.statuses: [active]`; obsolete versions verified not to be retrievable (`must_not_cite` items pass).
- [ ] Guardrails on: `prompt_injection`, `pii_regex` (or `presidio`), `scope` if the assistant must stay on topic; `restricted_advice` set; `on_missing_citations: no_answer`.
- [ ] Prompt injection test run (documents and questions); LLM has no tools.
- [ ] The UI tells users they interact with an AI and shows citations and a feedback control.
- [ ] Reindex of the full corpus rehearsed on staging; duration and cost known.

## 4. Reliability

- [ ] LLM `fallback` with at least two providers (different vendors), `rewrite_llm` on a cheaper model; degraded mode (sources only) tested by blocking the provider.
- [ ] Load test at 2x expected peak: p95 chat latency, error rate, LLM rate limits, DB connections (pool sizes vs `max_connections`).
- [ ] Failure drills done: kill a worker mid-ingestion (resumes), stop the reranker (degrades), stop the queue (API still answers), expire a connector credential (alert fires).
- [ ] Backups restored successfully **once** into an isolated environment and `ragkit eval` passed on it; RPO/RTO written down ([operations.md](operations.md#runbook-backups-and-restore-test)).
- [ ] Rollback procedure for the Helm release and for an embedding switch (blue/green) rehearsed.

## 5. Observability

- [ ] `observability.tracer` is **not** `noop` (use `metrics` at least; `langfuse` or `otel` recommended), `log_json: true`, `metrics_enabled: true`.
- [ ] Prometheus scrapes `/metrics` (ServiceMonitor or static config); `infra/prometheus/alerts.yml` loaded; Alertmanager routes `critical` to a human 24/7 or during business hours as agreed.
- [ ] Grafana dashboard `infra/grafana/ragkit-dashboard.json` imported; stage panels show data (proves tracer metrics work).
- [ ] LLM budget alert thresholds adapted to the contract (`RagkitLlmBudgetDailyExceeded`); model prices configured (`RAGKIT_MODEL_PRICES`).
- [ ] Traces searchable by `X-Request-ID`; trace retention and access aligned with the sensitivity of prompts.
- [ ] Scheduled evaluation (`cronjobs.evaluation` or a CI nightly job) archives its report; a short-lived job does not expose `/metrics`, so forward its result to Alertmanager/Pushgateway if you want `RagkitEvalQualityDrift` / `RagkitAclLeakDetected` to fire; ACL leaks routed to security.

## 6. Data protection and compliance

- [ ] Record of processing (registre RGPD) lists the sources, models, hosting regions and subprocessors; DPA signed with every LLM/embedding/observability processor; EU region where required.
- [ ] DPIA done for HR / personal-data corpora ([security.md](security.md#rgpd--gdpr)).
- [ ] Conversation retention configured and **scheduled** (`cronjobs.retention`); erasure tested with `DELETE /v1/me/data` and `ragkit forget-user`.
- [ ] Audit trail export/retention defined; `pseudonymize_audit: true`.
- [ ] AI Act classification written down (limited risk; not used for decisions about people); AI-literacy training planned.
- [ ] Incident response contacts and the leak runbook known to the on-call team.

## 7. Operations and ownership

- [ ] Named owners: platform on-call, corpus owner per connector, security contact, DPO.
- [ ] Runbooks reviewed by the on-call: reindex, embedding switch, ACL revocation, backups, degraded mode, add a connector ([operations.md](operations.md)).
- [ ] CI is green on `main` (lint, tests, demo evaluation gate, Trivy, Helm/Terraform validation); Dependabot enabled; release procedure documented.
- [ ] Support path for users: where to report a wrong answer; weekly review slot of negative feedback and "I don't know" answers.
- [ ] Cost model agreed: embedding, LLM per question, reranker GPU, storage; per-user rate limit chosen.

## 8. Go / no-go

| Gate | Owner | Status |
|---|---|---|
| Sections 1-2 complete | security / platform | |
| Section 3 report signed by the business owner | product | |
| Restore and failure drills done | platform | |
| DPIA / registre / DPA | DPO | |
| Pilot group of 20-50 users for 2 weeks with feedback review | product | |

Start with a pilot group (restricted `auth.admin_groups` and a single non-sensitive connector), review traces and feedback weekly, then widen corpora one by one, each with its own evaluation items and ACL pairs.
