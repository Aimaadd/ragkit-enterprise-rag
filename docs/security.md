# Sécurité / Security

Security design of ragkit and what the operator must add around it. Principle 3 of the guide: **permissions are enforced at retrieval time, inside the index, from the validated identity**; an LLM is never trusted to hide
what it was given.

## Threat model

Assets: confidential documents (HR, contracts), conversations (may contain personal data), credentials of source systems and LLM providers, audit trail.

| # | Threat | Main mitigations | Residual risk / operator action |
|---|---|---|---|
| T1 | A user obtains content they cannot read in the source (ACL bypass) | ACL stored with each chunk and filtered **in the vector and lexical query**; principals only from the validated token; `acl_leak_rate = 0` evaluation gate; ACL propagation events | stale ACL until next sync (schedule <= SLA); token lifetime; review `default_acl` per connector |
| T2 | Prompt injection in a document or the question ("ignore previous instructions...") | `prompt_injection` guardrail on question **and retrieved context**, delimiters + "excerpts are data" prompt, citations required, output guardrails; answer-only (no tool use) | no filter is perfect: keep the LLM without tools, restrict what is indexed, monitor `RagkitGuardrailBlocksSpike` |
| T3 | Data exfiltration through the answer (markdown image, link) | UI renders sanitized markdown, CSP `default-src 'self'; frame-ancestors 'none'`, citations are server-built | do not add rich renderers that fetch remote URLs |
| T4 | Leak to the LLM provider | provider choice (EU hosting, no-training contract), `pii_regex`/`presidio` redaction, option of self-hosted models behind `openai_compatible` | contractual: DPA, region, retention; see AI Act and RGPD sections |
| T5 | Stolen credentials of connectors | read-only service accounts, secrets in the secret manager (IRSA / External Secrets), never in YAML or the image, redaction in logs and traces | rotate; monitor source-side audit logs |
| T6 | Identity spoofing | `auth.mode: oidc` with issuer/audience/JWKS validation; `x-dev-*` headers ignored outside `dev`; production check in the go-live list | never expose a `dev` instance |
| T7 | Abuse / cost (DoS, wallet exhaustion) | per-user rate limit, `max_question_chars`, `generation.max_tokens`, upload size limit, budget alerts | WAF / ingress rate limiting in front |
| T8 | Poisoned or stale knowledge | statuses (`obsolete` never retrieved), versioning, source ids in citations, review of uploaded documents (uploads are private to the uploader unless an admin sets an ACL) | owner process for the corpus |
| T9 | Supply chain | pinned `uv.lock`, Dependabot, Trivy image/IaC scan + SBOM in CI, non-root read-only container | review upgrades, pin image digests |
| T10 | Insider (admin) | admin actions audited (`audit_events`, pseudonymised subject), admin group from IdP | export audit to an immutable store |
| T11 | Data at rest | RDS/S3 encryption (KMS in the Terraform modules), TLS to every backend | key rotation policy |

Out of scope for the application (must be provided by the platform): network perimeter, WAF, DDoS protection, host hardening, IdP security, source system security.

## ACL design

Model: every document has a set of **principals** (`document_acl`): group names from the source or IdP mapping, `user:<id>`, or `public`. A caller's principals are
`groups ∪ {"public", "user:<id>"}` where `groups` come from the validated JWT claim mapped through `auth.group_mapping`. A chunk is a candidate only if its ACL intersects the caller's principals.

Guarantees and where they are enforced:

1. **At query time inside the engine**: the filter is a clause of the kNN query and of the BM25 query (OpenSearch `terms` filter, pgvector SQL join on `document_acl` in the same statement, Qdrant payload filter), not applied to results afterwards. A post-filter would leak through ranking, counts, and truncated top-k.
2. **Identity from the token only**: in `oidc` mode client-supplied identity headers are ignored; the `/v1/chat` body can only narrow a search (`source_systems`, `metadata_filters`), never widen it or carry a user/group.
3. **Fail closed**: a chunk without ACL is not matched by anything except `public`; `default_acl` of a connector is the fallback when the source exposes nothing, so never default sensitive sources to `public`.
4. **Single place for the filter**: indexes receive `SearchFilters(principals, statuses, ...)` (`ragkit.core.models`); any new index backend must implement it and pass the shared contract tests.
5. **Propagation**: permission changes arrive as `ACL_UPDATE` events and update metadata + both indexes without re-embedding. Delete events remove chunks and vectors.
6. **Conversation history**: stored per `user_id`; routes only list a user's own conversations. Cached answers are never shared between users (the `cached` LLM is meant for rewriting, not for answers).
7. **Verification**: the evaluation set contains ACL pairs (`must_not_cite`): the same question with and without the right group. `acl_leak_rate` is checked on retrieved **and** cited documents, is always enforced at 0, and the `RagkitAclLeakDetected` alert fires if a scheduled evaluation sees a leak. The `samples/rh-confidentiel/_acl.yaml` fixture (`principals: [rh]`) drives these tests end to end.

Typical mistakes to avoid: indexing a shared mailbox or Slack channel with a broad `default_acl`; mapping a very large IdP group to `public`; long-lived tokens; caching retrieval results across users; adding a "debug" endpoint that bypasses the filter.

## Prompt injection

Defence in depth, none sufficient alone:

* **Input** (`guardrails.input`): `prompt_injection` (heuristic patterns in French and English, `extra_patterns`), `max_length`, optional `scope` classifier.
* **Context** (`check_context`): retrieved passages that look like instructions are dropped (`context_action: drop`) or neutralized; an indexed document is untrusted content.
* **Prompt**: excerpts are numbered, delimited and declared as data; the model is told to answer only from them and to cite; low temperature.
* **Output** (`check_output`): redaction of PII, citation validation (an answer without valid `[n]` citations becomes "I don't know" with `on_missing_citations: no_answer`), optional faithfulness pass (`verify_faithfulness`).
* **Capabilities**: the LLM has no tools, no network and no write access: the worst successful injection produces a wrong or rude answer, not an action.
* **Tests**: the reference set contains injection questions (`category: injection`) and CI fails if they start being answered. Add new payloads as you meet them.

## Personal data and PII

* Indexing: `enrichment.detect_pii` flags chunks, `mask_pii` masks before embedding/storage. Choose per corpus: HR documents are access-controlled instead of masked.
* Runtime: `pii_regex` (IBAN, NIR, card number with Luhn check, email, phone) redacts the **output** by default (`redact_output: true`) and optionally the input; `presidio` adds NER-based detection (extra `pii`).
* LLM providers receive question + excerpts: pick EU endpoints and a no-retention contract; use a self-hosted model for restricted corpora.
* Logs and traces never contain secrets (keys, tokens, authorization headers are redacted by name and pattern). Prompts and answers **do** appear in traces (`input`/`output` attributes): restrict Langfuse access like the data itself, shorten its retention, or set `include_attributes: false` on the `logging` tracer.
* Audit events pseudonymise the subject (`pseudonymize_audit: true`).

## RGPD / GDPR

| Obligation | Implementation |
|---|---|
| Lawful basis, information | operator: privacy notice in the UI (`generation.contact`), record of processing (registre) listing sources, models and subprocessors |
| Minimisation | index only the needed connectors; per-connector `metadata`; PII masking option |
| Retention | conversations: `api.conversation_retention_days` (default 90) enforced by the `retention` CronJob (`ragkit purge-conversations`); **it is not automatic in the API process, schedule it**. Audit events are kept per your legal duty. Documents follow their source: a deletion in the source removes chunks and vectors at the next sync |
| Access / portability | `GET /v1/conversations`, `GET /v1/conversations/{id}/messages` for the user; export from the metadata store for an access request |
| Erasure | user: `DELETE /v1/me/data`; operator: `ragkit forget-user <id>`. Both delete conversations, messages and feedback and write a pseudonymous `gdpr_erasure` audit event. Backups age out according to the retention window (document it) |
| Document erasure (data subject appears in a document) | delete or redact at the source, run `ragkit ingest --connector X`; verify with `ragkit search` that no excerpt remains |
| Security of processing | encryption in transit and at rest, ACL, audit, access reviews (above) |
| Processors | LLM, embedding, hosting, observability SaaS: DPA, region, subprocessors list; prefer self-hosted Langfuse |
| DPIA | recommended for HR or health-related corpora; this document and the evaluation reports are inputs |

## EU AI Act (règlement 2024/1689)

An internal enterprise assistant answering from company documents is normally a **limited-risk** system (transparency obligations, Art. 50), unless it is used for a high-risk purpose listed in Annex III
(for example recruitment, evaluation of employees, access to essential services): **do not use ragkit for decisions about people without a dedicated conformity assessment**.

Measures supported by the product:
* **Transparency**: users must be told they talk to an AI (operator duty: make sure the UI or its greeting says so, in the bundled UI and in any Teams/Slack bot you deploy); AI-generated answers carry citations to the sources.
* **Human oversight and accuracy**: citations, "I don't know" threshold, feedback buttons, `restricted_advice` disclaimers (medical, legal, financial), evaluation gates documented in [evaluation.md](evaluation.md).
* **Record keeping**: traces (retention per policy), audit events, evaluation reports archived per release.
* **Data governance**: corpus ownership, `status`/`valid_to` metadata, source ACLs.
* **GPAI models**: obligations lie with the model provider; keep their documentation (model cards, data policy) with your registre, and the model version in each trace (`model` attribute).
* **AI literacy** (Art. 4): train staff using it. Review the classification each time a new use case (HR, customer decisions) is added.

## Secrets and configuration

* Secrets only through environment variables / secret manager (`${VAR}` in YAML; Helm `secrets.existingSecret` or External Secrets, Terraform creates the Secrets Manager entries). `config show` redacts keys named secret/token/password/key.
* Never bake secrets in the image (the Dockerfile copies no `.env`; `.dockerignore` excludes them) and never commit `.env`.
* Use workload identity (IRSA, Scaleway IAM) for S3 and the database instead of long-lived keys when the platform allows it.
* Rotate: LLM keys quarterly or on staff change; connector credentials per source policy; JWKS rotation is automatic.

## Hardening checklist (runtime)

* Container: non-root user, read-only root filesystem, `/tmp` emptyDir, no service account token, dropped capabilities, `seccompProfile: RuntimeDefault` (Helm defaults).
* Network: NetworkPolicy default-deny with explicit egress (DNS, Postgres, S3, queue, LLM/IdP HTTPS); ingress only from the ingress controller and Prometheus; `/metrics` and `/v1/admin/*` not exposed publicly.
* TLS terminated at the ingress with HSTS (the API adds HSTS when it sees HTTPS), TLS to Postgres/OpenSearch/Kafka (`sslmode=require`, `verify_certs: true`).
* HTTP: strict CORS list, CSP and `nosniff` headers, uploads size-limited and type-checked by the parsers.
* CI: Trivy (HIGH/CRITICAL fails), SBOM artifact, Terraform and Helm validation, Dependabot weekly.

## Incident response

1. **Detect**: `RagkitAclLeakDetected`, source-side alerts, user report, anomalous guardrail spikes.
2. **Contain** within minutes: disable the connector or the document (`status: obsolete`, `enabled: false`), revoke tokens/sessions or the affected groups, scale the API to 0 if the leak path is unknown ([operations.md](operations.md#runbook-acl-revocation-and-propagation)).
3. **Assess**: use traces (`request_id`, user, retrieved `source_id`s) and `audit_events` to list who saw what and when.
4. **Notify**: DPO immediately; CNIL within 72 hours when personal data is at risk (RGPD art. 33); affected users when high risk (art. 34).
5. **Fix and prove**: root cause, add an ACL test pair to `reference.jsonl`, `ragkit eval` green, post-mortem.

## Reporting a vulnerability

Report privately to the maintainers (security contact of the repository); do not open a public issue for security problems. Include version, configuration profile and reproduction steps.
