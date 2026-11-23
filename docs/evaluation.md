# Évaluation / Evaluation

> Spec section 11. Principle 2 of the guide: *no change (chunking, model, prompt) without a reference
> evaluation set.* Code: `src/ragkit/evaluation/`, dataset: `evaluation/datasets/reference.jsonl`,
> sample corpus: `samples/` (fictional French company "Acme Industries").

## Running it

```bash
ragkit eval                                        # dataset, thresholds and k from the config; exit 1 if a gate fails
ragkit eval --no-generation                        # retrieval only: no LLM cost, fast
ragkit eval --report evaluation/reports/run.json   # writes run.json AND run.md
ragkit eval --no-fail-under                        # report only, never fail (exploration)
```

Programmatic API (what the CLI calls):

```python
from ragkit.evaluation.runner import run_evaluation

report = await run_evaluation(services, "evaluation/datasets/reference.jsonl",
                              with_generation=True, k=None, report_path=None)
report.metrics            # dict[str, float]
report.items              # list[ItemResult]: one entry per question
report.passed(thresholds) # bool; report.failures(thresholds) -> list[str]
report.to_markdown(); report.to_json()
report.compare(previous)  # ReportDiff: metric deltas + items that flipped (A/B)
```

Extra keyword arguments: `concurrency` (default 1, keeps latencies meaningful), `judge`
(default True), `judge_llm`, `rag_service` (dependency injection).

The runner replays every question through `RAGService` as the dedicated user **`eval`** with the groups of
the dataset item (`user_groups`). Conversations created during the run are purged at the end
(`delete_user_data("eval")`), so evaluation never pollutes real users' history.

## Dataset format (JSONL, one question per line)

```json
{"id": "q001", "question": "Quel est le plafond de remboursement d'un repas en déplacement ?",
 "expected_answer": "25 € TTC par repas ...",
 "expected_sources": [{"source_id": "procedures/remboursement-frais.md", "section": "2.1 Repas"}],
 "category": "procedure", "difficulty": "easy", "answerable": true, "user_groups": ["public"],
 "must_not_cite": ["procedures/archives/remboursement-frais-v2.md"]}
```

| Field | Meaning |
|---|---|
| `source_id` | `DocumentRecord.source_id` (for the filesystem connector: the path relative to the connector root). Strings are accepted instead of objects. |
| `answerable` | `false` = the system must say "je ne sais pas". Unanswerable items have no `expected_sources`. |
| `user_groups` | Groups of the simulated user (default `["public"]`). |
| `must_not_cite` | Documents this user must never see, neither cited nor merely retrieved. Used for ACL leak tests and obsolete versions. |
| `category`, `difficulty` | Used for the per-category breakdown. |

Validation (`ragkit.evaluation.dataset.load_dataset`) rejects unknown fields, duplicate ids, answerable items without
sources and sources that are both expected and forbidden. `check_sources_exist(items, "samples")` verifies the ids against the corpus
(a unit test does it for the reference set).

### What the reference set covers (40 questions)

procedures with heading hierarchy and numbered lists, FAQ pairs, an HTML page with a table, a CSV catalogue (`PRD-1042`
code lookups), acronyms resolved through the glossary (`NDF`, `PSSI`, `RTT`), a question whose old value lives only in the
obsolete document (the answer must come from version 3.0), multi-document questions, unanswerable questions (out of corpus,
out of scope, prompt injection) and **ACL tests in pairs**: a `public` user asking about HR content must be refused with
`must_not_cite` set, the same question asked with `user_groups: ["rh"]` must be answered.

The glossary is `samples/.glossary.yaml` (hidden, hence not ingested as a document); point `enrichment.glossary_path` to it.

Grow the set towards 200-500 real questions: export negative-feedback conversations (`POST /v1/feedback`) and
"I don't know" answers, have the corpus owners write the expected answer, and add them with their `expected_sources`.

## Metrics

All retrieval metrics work on **distinct source ids** in rank order (final context first, then the remaining reranker
candidates), resolved through `services.metadata.get_document(chunk.document_id).source_id`.

| Metric | Definition |
|---|---|
| `recall_at_k` | share of expected sources found in the top-k (answerable items) |
| `hit_rate` | 1 if at least one expected source is in the top-k |
| `mrr` | mean reciprocal rank of the first expected source |
| `ndcg_at_k` | binary-relevance nDCG@k |
| `no_answer_accuracy` | unanswerable items correctly refused |
| `false_refusal_rate` | answerable items wrongly refused (**upper bound**) |
| `citation_accuracy` | answered items citing at least one expected source (so `cited ⊆ expected` scores 1) |
| `citation_precision` | share of distinct cited sources that are expected |
| `acl_leak_rate` | share of `must_not_cite` items where a forbidden document was retrieved or cited (**must be 0**) |
| `faithfulness`, `answer_relevancy`, `correctness` | LLM-as-judge, 0-1 (see below) |
| `latency_p50_ms`, `latency_p95_ms` | `ChatResponse.latency_ms` (retrieval wall time with `--no-generation`) |
| `tokens_in_avg`, `tokens_out_avg`, `tokens_total` | from `ChatResponse` |
| `error_rate` | items that raised; they also score as total misses so errors cannot hide in averages |

With `--no-generation`, "answered" is approximated by "something is above the rerank threshold" (`not below_threshold`); the
report says so. Generation and judge metrics are absent in that mode.

### Thresholds

`evaluation.thresholds` (config) maps a metric name to a bound:

* by default a bound is a **minimum**: `recall_at_k: 0.85` means value >= 0.85;
* metrics in `MAX_METRICS` are **upper bounds**: `acl_leak_rate`, `false_refusal_rate`, `error_rate`, `latency_p50_ms`,
  `latency_p95_ms`, `tokens_in_avg`, `tokens_out_avg`, `cost_usd_avg`;
* `max_<metric>` / `min_<metric>` prefixes override the direction;
* **`acl_leak_rate` is always enforced at 0**, even when absent from the config;
* a thresholded metric that was not computed (e.g. `faithfulness` with the extractive demo LLM) is skipped, unless
  `report.passed(thresholds, strict=True)`.

Override them per environment without editing YAML: `RAGKIT__EVALUATION__THRESHOLDS__RECALL_AT_K=0.9` (the first override
replaces the whole dict, list every gate you want).

## LLM-as-judge

`evaluation/judge.py` asks a model (French prompt, JSON mode, temperature 0) to score, per answered and answerable item,
**faithfulness** (claims supported by the excerpts the LLM was given), **answer relevancy** and **correctness** against `expected_answer`.
Output parsing is defensive (fences, trailing commas, `0,8`, `80%`, 0-10 scales); a parse failure is retried once and then
recorded as `judge_reasoning` without failing the run.

Judge model, in order: `settings.evaluation.judge_llm` (if the core config adds it), the env var `RAGKIT_EVAL_JUDGE_LLM`
(`{"type": "anthropic", "options": {"model": "claude-sonnet-4-5", "api_key": "..."}}`), then `services.rewrite_llm`.
The judge is **skipped when the resolved LLM is `extractive`** (demo profile). Use a model at least as capable as the
generator and, ideally, from a different vendor to limit self-preference bias.

**Calibration**: label 50-100 answers by hand, run the judge on them and check agreement (Spearman/Cohen's kappa) before using
its scores as blocking gates. Re-calibrate when you change the judge model or prompt. Human review stays weekly.

## Ragas and DeepEval (optional)

`ragas_runner.run_ragas(report, expected_answers)` and `deepeval_runner.run_deepeval(report, expected_answers)` score an existing
report (answered, answerable items with their contexts) and merge `ragas_*` / `deepeval_*` metrics into `report.metrics`.
They import `ragas` / `deepeval` lazily (`uv sync --extra eval`) and raise a `MissingDependencyError` otherwise. Both need a
judge model of their own (environment variables of the libraries, or the `llm` / `model` arguments).

```python
from ragkit.evaluation.dataset import load_dataset
from ragkit.evaluation.ragas_runner import run_ragas

expected = {i.id: i.expected_answer for i in load_dataset(path)}
await run_ragas(report, expected)
```

## Reports and A/B comparison

`report.save(path)` writes JSON (full detail, including contexts) and Markdown next to each other. In CI the Markdown is appended to
the job summary and both files are uploaded as the `evaluation-report` artifact.

```python
baseline = EvaluationReport.load("evaluation/reports/main.json")
diff = candidate.compare(baseline)       # lower-is-better metrics are handled (latency, leaks, errors)
print(diff.to_markdown(), diff.has_regression, diff.regressed_items)
```

Offline A/B workflow: change **one** thing (embedding model, chunk size, prompt, reranker threshold) on a branch, run `ragkit eval --report`,
compare with the report of `main`, and only merge when no gate regresses.

## In CI

* `ci.yml` (job `demo-e2e`): `ragkit ingest` then `ragkit eval --fail-under` (the default) on the demo profile (hash embeddings + extractive LLM). Gates
  are set through `RAGKIT__EVALUATION__THRESHOLDS__*` environment variables; the current baseline is recall 1.0, hit rate 1.0, 2 of 40 items failing.
* Before promoting a release to production: run the same command against the **staging** stack with the real models, judge enabled and the thresholds of
  `config/ragkit.production.example.yaml` (faithfulness >= 0.90, no-answer accuracy >= 0.80, p95 latency <= 8 s, ACL leak = 0).
* `run_evaluation` publishes the last scores as `ragkit_eval_metric{metric=...}` (`observe_eval`) so the Prometheus alerts `RagkitEvalQualityDrift` and
  `RagkitAclLeakDetected` can fire when an evaluation runs inside the API/worker process or a scheduled job that exposes `/metrics`.
