"""Configuration.

Settings come from a YAML file (``RAGKIT_CONFIG`` or ``config/ragkit.yaml``), with
``${VAR}`` / ``${VAR:-default}`` interpolation, then nested environment overrides
using double underscores: ``RAGKIT__RETRIEVAL__TOP_K=8``.

Every pluggable component is a ``ComponentConfig``: ``type`` selects the
implementation (see ``ragkit.core.registry``), ``options`` are passed to it.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ragkit.core.errors import ConfigError


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ComponentConfig(_Base):
    type: str
    options: dict[str, Any] = Field(default_factory=dict)


def _c(type_: str, **options: Any) -> Any:
    return Field(default_factory=lambda: ComponentConfig(type=type_, options=options))


class ConnectorConfig(_Base):
    name: str  # unique instance name, e.g. "sharepoint-rh"
    type: str  # module in ragkit.connectors, e.g. "sharepoint"
    enabled: bool = True
    options: dict[str, Any] = Field(default_factory=dict)
    default_acl: list[str] = Field(default_factory=lambda: ["public"])
    schedule: str | None = None  # interval ("15m", "1h") or cron ("*/15 * * * *")
    metadata: dict[str, Any] = Field(default_factory=dict)  # added to every document


class EnrichmentConfig(_Base):
    contextual_retrieval: bool = False  # LLM-generated context sentence per chunk
    hypothetical_questions: int = 0  # questions generated per chunk (0 = off)
    document_summary: bool = False
    extract_entities: bool = False
    glossary_path: str | None = None  # YAML/CSV of acronym -> expansion
    detect_pii: bool = False
    mask_pii: bool = False


class IngestionConfig(_Base):
    keep_versions: bool = True  # new version => previous marked obsolete instead of replaced
    embed_batch_size: int = 64
    max_attempts: int = 3
    concurrency: int = 4
    dedupe_near_duplicates: bool = True


class RetrievalConfig(_Base):
    dense_k: int = 50
    lexical_k: int = 50
    rrf_k: int = 60
    candidates: int = 50  # passed to the reranker
    top_k: int = 6  # final context size
    min_rerank_score: float | None = 0.25  # below => "I don't know" (None disables)
    query_rewrite: bool = True
    multi_query: int = 0
    hyde: bool = False
    parent_document: bool = False
    lost_in_the_middle: bool = True
    ef_search: int = 100
    statuses: list[str] = Field(default_factory=lambda: ["active"])
    context_tokens: int = 6000  # token budget for excerpts in the prompt


class GenerationConfig(_Base):
    company_name: str = "l'entreprise"
    contact: str = "l'équipe support"
    language: str = "fr"
    temperature: float = 0.1
    max_tokens: int = 1024
    system_prompt_path: str | None = None
    restricted_advice: list[str] = Field(default_factory=lambda: ["médical", "juridique", "financier"])
    no_answer_message: str = (
        "Je n'ai pas trouvé d'information fiable à ce sujet dans la documentation."
    )
    verify_faithfulness: bool = False
    on_missing_citations: Literal["no_answer", "append_sources"] = "no_answer"
    on_unfaithful: Literal["warn", "no_answer"] = "warn"
    timeout_seconds: float = 120.0


class AuthConfig(_Base):
    mode: Literal["dev", "oidc"] = "dev"
    issuer: str | None = None
    audience: str | None = None
    jwks_url: str | None = None
    groups_claim: str = "groups"
    user_id_claim: str = "sub"
    group_mapping: dict[str, str] = Field(default_factory=dict)  # IdP group -> principal
    admin_groups: list[str] = Field(default_factory=lambda: ["rag-admins"])
    dev_user: str = "dev@example.com"
    dev_groups: list[str] = Field(default_factory=lambda: ["public", "rag-admins"])


class ApiConfig(_Base):
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])
    rate_limit_per_minute: int = 30
    max_question_chars: int = 4000
    conversation_retention_days: int = 90
    ui_enabled: bool = True


class ObservabilityConfig(_Base):
    tracer: ComponentConfig = _c("metrics")  # span-derived Prometheus metrics; noop disables
    log_level: str = "INFO"
    log_json: bool = False
    metrics_enabled: bool = True


class EvaluationConfig(_Base):
    dataset_path: str = "evaluation/datasets/reference.jsonl"
    judge_llm: ComponentConfig | None = None  # LLM-as-judge; default rewrite_llm (skipped if extractive)
    thresholds: dict[str, float] = Field(
        default_factory=lambda: {"recall_at_k": 0.85, "faithfulness": 0.90}
    )


class Settings(_Base):
    profile: str = "demo"
    data_dir: str = "./data"

    metadata_store: ComponentConfig = _c("memory")
    object_store: ComponentConfig = _c("local", path="./data/objects")
    queue: ComponentConfig = _c("memory")
    parser: ComponentConfig = _c("auto")
    chunker: ComponentConfig = _c("structured", target_tokens=500, overlap_tokens=60)
    embedder: ComponentConfig = _c("hash", dimension=384)
    vector_index: ComponentConfig = _c("memory")
    lexical_index: ComponentConfig = _c("memory")
    reranker: ComponentConfig = _c("none")
    llm: ComponentConfig = _c("extractive")
    rewrite_llm: ComponentConfig | None = None  # light model for rewrite/routing; default = llm
    guardrails: list[ComponentConfig] = Field(
        default_factory=lambda: [
            ComponentConfig(type="prompt_injection"),
            ComponentConfig(type="pii_regex"),
        ]
    )
    connectors: list[ConnectorConfig] = Field(default_factory=list)

    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    enrichment: EnrichmentConfig = Field(default_factory=EnrichmentConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

    def connector(self, name: str) -> ConnectorConfig:
        for c in self.connectors:
            if c.name == name:
                return c
        raise ConfigError(f"Unknown connector '{name}'. Known: {[c.name for c in self.connectors]}")


# --------------------------------------------------------------------------- loading

_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
ENV_PREFIX = "RAGKIT__"
DEFAULT_CONFIG_PATHS = ("config/ragkit.yaml", "ragkit.yaml")


def _interpolate(value: Any, env: dict[str, str]) -> Any:
    if isinstance(value, str):
        def repl(m: re.Match[str]) -> str:
            name, default = m.group(1), m.group(2)
            if name in env:
                return env[name]
            if default is not None:
                return default
            return ""

        return _VAR_RE.sub(repl, value)
    if isinstance(value, dict):
        return {k: _interpolate(v, env) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v, env) for v in value]
    return value


def _apply_env_overrides(data: dict[str, Any], env: dict[str, str]) -> dict[str, Any]:
    for key, raw in env.items():
        if not key.startswith(ENV_PREFIX):
            continue
        path = [p.lower() for p in key[len(ENV_PREFIX):].split("__") if p]
        if not path:
            continue
        node = data
        for part in path[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ConfigError(f"Cannot override non-mapping config key via {key}")
        node[path[-1]] = yaml.safe_load(raw) if raw != "" else ""
    return data


def load_settings(
    path: str | Path | None = None, env: dict[str, str] | None = None
) -> Settings:
    env = dict(os.environ if env is None else env)
    path = path or env.get("RAGKIT_CONFIG")
    if path is None:
        path = next((p for p in DEFAULT_CONFIG_PATHS if Path(p).exists()), None)
    data: dict[str, Any] = {}
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise ConfigError(f"Config file not found: {p}")
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    data = _interpolate(data, env)
    data = _apply_env_overrides(data, env)
    try:
        return Settings.model_validate(data)
    except Exception as exc:
        raise ConfigError(f"Invalid configuration ({path or 'defaults'}): {exc}") from exc
