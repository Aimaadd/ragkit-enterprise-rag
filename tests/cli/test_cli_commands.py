from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from ragkit.cli import main as cli_main
from ragkit.cli._runtime import mask_secrets
from ragkit.core.errors import MissingDependencyError

app = cli_main.app


def invoke(runner, cfg, *args, input=None):
    return runner.invoke(app, ["-c", str(cfg), *args], input=input)


def test_help_lists_every_command(runner):
    # Rich forces colours on CI (GITHUB_ACTIONS), splitting option names with ANSI codes.
    out = re.sub(r"\x1b\[[0-9;]*m", "", runner.invoke(app, ["--help"]).output)
    for name in ("ingest", "worker", "schedule", "serve", "ask", "search", "upload", "reindex",
                 "connectors", "components", "config", "init", "migrate", "eval",
                 "purge-conversations", "forget-user"):
        assert name in out, name
    assert "--config" in out and "--log-level" in out


# ---------------------------------------------------------------- config


def test_config_show_masks_secrets(runner, cfg):
    result = invoke(runner, cfg, "config", "show")
    assert result.exit_code == 0
    assert "sk-very-secret" not in result.output and "hunter2" not in result.output
    assert "api_key: '***'" in result.output
    assert "max_tokens: 99" in result.output  # numeric *_tokens settings are not secrets
    assert "tester@corp.com" in result.output


def test_config_show_json(runner, cfg):
    data = json.loads(invoke(runner, cfg, "config", "show", "--format", "json").output)
    assert data["llm"]["options"]["api_key"] == "***"
    assert data["metadata_store"]["options"]["dsn"] == "postgresql://rag:***@db:5432/rag"


def test_mask_secrets_rules():
    masked = mask_secrets({
        "api_key": "k", "password": "p", "client_secret": "s", "access_token": "t",
        "max_tokens": 10, "empty_token": "", "url": "postgresql://u:pw@h/db",
        "nested": [{"Token": "x"}], "ok": "visible",
    })
    assert masked["api_key"] == masked["password"] == masked["client_secret"] == "***"
    assert masked["access_token"] == "***" and masked["nested"] == [{"Token": "***"}]
    assert masked["max_tokens"] == 10 and masked["empty_token"] == "" and masked["ok"] == "visible"
    assert masked["url"] == "postgresql://u:***@h/db"


def test_config_validate_ok(runner, cfg):
    result = invoke(runner, cfg, "config", "validate")
    assert result.exit_code == 0 and "Configuration valide" in result.output


def test_config_validate_reports_unknown_component(runner, cfg):
    cfg.write_text(cfg.read_text() + "embedder: { type: does_not_exist }\n")
    result = invoke(runner, cfg, "config", "validate")
    assert result.exit_code == 2
    assert "does_not_exist" in result.output


def test_missing_config_file_is_friendly(runner, tmp_path):
    result = runner.invoke(app, ["-c", str(tmp_path / "nope.yaml"), "config", "validate"])
    assert result.exit_code == 2
    assert "Configuration invalide" in result.output and "Traceback" not in result.output


def test_config_from_env_var(runner, cfg, monkeypatch):
    monkeypatch.setenv("RAGKIT_CONFIG", str(cfg))
    result = runner.invoke(app, ["connectors", "list"])
    assert result.exit_code == 0 and "wiki" in result.output


# ---------------------------------------------------------------- components, connectors


def test_components_and_kind_filter(runner, cfg):
    result = invoke(runner, cfg, "components", "embedder")
    assert result.exit_code == 0 and "hash" in result.output and "chunker" not in result.output
    assert invoke(runner, cfg, "components", "nonsense").exit_code == 2
    full = invoke(runner, cfg, "components").output
    assert "vector_index" in full and "llm" in full


def test_connectors_list(runner, cfg):
    out = invoke(runner, cfg, "connectors", "list").output
    assert "wiki" in out and "15m" in out and "disabled" in out


def test_connectors_check(runner, cfg, services_box):
    ok = invoke(runner, cfg, "connectors", "check")
    assert ok.exit_code == 0 and "OK" in ok.output and services_box.last.closed

    services_box.connector_ok = False
    failed = invoke(runner, cfg, "connectors", "check", "wiki")
    assert failed.exit_code == 1 and "ÉCHEC" in failed.output
    assert invoke(runner, cfg, "connectors", "check", "unknown").exit_code == 2


# ---------------------------------------------------------------- ingestion


def test_ingest_all(runner, cfg, services_box, fake_modules):
    result = invoke(runner, cfg, "ingest", "--full")
    assert result.exit_code == 0, result.output
    assert ("sync_all", True) in fake_modules.calls
    assert "wiki" in result.output and "5" in result.output
    assert services_box.last.closed is True


def test_ingest_connector_via_queue(runner, cfg, services_box, fake_modules):
    result = invoke(runner, cfg, "ingest", "--connector", "wiki", "--via-queue")
    assert result.exit_code == 0
    assert fake_modules.calls == [("sync_connector", ("wiki", False, True))]
    assert "boom [x]" in result.output  # report errors shown verbatim (no markup crash)
    assert "ragkit worker" in result.output


def test_ingest_via_queue_all_connectors_skips_disabled(runner, cfg, services_box, fake_modules):
    invoke(runner, cfg, "ingest", "--via-queue")
    assert fake_modules.calls == [("sync_connector", ("wiki", False, True))]


def test_ingest_unknown_connector(runner, cfg, services_box, fake_modules):
    result = invoke(runner, cfg, "ingest", "--connector", "nope")
    assert result.exit_code == 2 and "nope" in result.output
    assert services_box.last is None  # nothing built


def test_missing_dependency_message(runner, cfg, services_box, fake_modules):
    services_box.error = MissingDependencyError("psycopg", "postgres")
    result = invoke(runner, cfg, "ingest")
    assert result.exit_code == 2
    assert "uv sync --extra postgres" in result.output and "Traceback" not in result.output


def test_unavailable_sibling_module_is_friendly(runner, cfg, services_box, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "ragkit.ingestion.pipeline", None)  # import raises ImportError
    result = invoke(runner, cfg, "ingest")
    assert result.exit_code == 1 and "indisponible" in result.output


def test_worker_and_schedule(runner, cfg, services_box, fake_modules):
    assert invoke(runner, cfg, "worker", "--topic", "docs").exit_code == 0
    assert ("run_worker", "docs") in fake_modules.calls and fake_modules.worker_stop_seen
    assert services_box.last.closed
    assert invoke(runner, cfg, "schedule").exit_code == 0
    assert ("run_scheduler", None) in fake_modules.calls


def test_reindex(runner, cfg, services_box, fake_modules):
    ids = ["00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000002"]
    result = invoke(runner, cfg, "reindex", "--document-id", ids[0], "--document-id", ids[1])
    assert "12 document(s)" in result.output
    (_, passed), = [c for c in fake_modules.calls if c[0] == "reindex"]
    assert [str(i) for i in passed] == ids
    invoke(runner, cfg, "reindex")
    assert fake_modules.calls[-1] == ("reindex", None)
    assert invoke(runner, cfg, "reindex", "--document-id", "not-a-uuid").exit_code == 2


def test_upload_files_and_directories(runner, cfg, services_box, fake_modules, tmp_path: Path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.txt").write_text("alpha")
    (tmp_path / "docs" / ".hidden").write_text("no")
    (tmp_path / "b.md").write_text("beta")
    result = invoke(runner, cfg, "upload", str(tmp_path / "docs"), str(tmp_path / "b.md"),
                    "--acl", "public, finance")
    assert result.exit_code == 0, result.output
    uploads = {c[1][0]: c[1] for c in fake_modules.calls if c[0] == "ingest_bytes"}
    assert set(uploads) == {"a.txt", "b.md"}
    assert uploads["a.txt"][1] == b"alpha" and uploads["a.txt"][3] == ["public", "finance"]
    assert "indexé" in result.output


def test_upload_failure_exit_code_and_validation(runner, cfg, services_box, fake_modules, tmp_path: Path):
    good, bad = tmp_path / "good.txt", tmp_path / "bad.txt"
    good.write_text("x")
    bad.write_text("y")
    fake_modules.fail_upload.add("bad.txt")
    result = invoke(runner, cfg, "upload", str(good), str(bad))
    assert result.exit_code == 1 and "parse error" in result.output and "good.txt" in result.output
    assert invoke(runner, cfg, "upload", str(tmp_path / "missing.txt")).exit_code == 2
    assert invoke(runner, cfg, "upload", str(good), str(bad), "--title", "T").exit_code == 2


# ---------------------------------------------------------------- ask / search


def test_ask_streams_answer_and_sources(runner, cfg, services_box, fake_modules):
    result = invoke(runner, cfg, "ask", "Combien de congés ?")
    assert result.exit_code == 0, result.output
    assert "25 jours [1]" in result.output
    assert "Politique RH" in result.output and "Congés > Annuels" in result.output
    assert "https://wiki/rh" in result.output
    assert services_box.last.closed
    user = fake_modules.users[0]
    assert user.id == "tester@corp.com" and user.is_admin is True  # dev identity from config


def test_ask_custom_identity(runner, cfg, services_box, fake_modules):
    invoke(runner, cfg, "ask", "q", "--user", "bob@corp.com", "--groups", "finance, rh")
    user = fake_modules.users[0]
    assert (user.id, user.groups, user.is_admin) == ("bob@corp.com", ["finance", "rh"], False)
    invoke(runner, cfg, "ask", "q", "--user", "carol@corp.com")
    assert fake_modules.users[1].groups == ["public"]


def test_ask_json(runner, cfg, services_box, fake_modules):
    result = invoke(runner, cfg, "ask", "q", "--json")
    data = json.loads(result.stdout)
    assert data["answer"] == "25 jours [1]" and data["citations"][0]["title"] == "Politique RH"
    assert ("answer", "q") in fake_modules.calls


def test_ask_prints_corrected_final_answer(runner, cfg, services_box, fake_modules):
    from ragkit.core.models import ChatResponse, ChatStreamEvent

    final = ChatResponse(answer="Je n'ai pas trouvé d'information.", answered=False)
    fake_modules.stream_events = [
        ChatStreamEvent(event="token", data={"text": "Réponse douteuse"}),
        ChatStreamEvent(event="done", data=final.model_dump(mode="json")),
    ]
    out = invoke(runner, cfg, "ask", "q").output
    assert "Réponse douteuse" in out and "corrigée" in out and "Je n'ai pas trouvé" in out


def test_ask_error_event_exit_code(runner, cfg, services_box, fake_modules):
    from ragkit.core.models import ChatStreamEvent

    fake_modules.stream_events = [
        ChatStreamEvent(event="error", data={"message": "Accès refusé [x]", "code": "access_denied"})
    ]
    result = invoke(runner, cfg, "ask", "q")
    assert result.exit_code == 1 and "Accès refusé [x]" in result.output


def test_search_table(runner, cfg, services_box, fake_modules):
    result = invoke(runner, cfg, "search", "congés", "--user", "x@corp.com", "--groups", "rh")
    assert result.exit_code == 0, result.output
    out = result.output
    assert "question réécrite" in out and "Politique RH" in out
    assert "0.912" in out and "0.0312" in out  # rerank / fused scores
    assert fake_modules.users[0].groups == ["rh"]
    more = invoke(runner, cfg, "search", "congés", "--k", "3").output
    assert more.count("Politique RH") == 3  # k above top-k falls back to fused candidates


# ---------------------------------------------------------------- init / migrate


@pytest.fixture
def templates(tmp_path: Path, monkeypatch) -> Path:
    tpl = tmp_path / "templates"
    tpl.mkdir()
    (tpl / "ragkit.demo.yaml").write_text("profile: demo\n")
    (tpl / "ragkit.production.example.yaml").write_text("profile: production\n")
    monkeypatch.setattr(cli_main, "_project_config_dirs", lambda: [tpl])
    return tpl


def test_init_creates_config_without_overwriting(runner, tmp_path, monkeypatch, templates):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    created = runner.invoke(app, ["init", "--profile", "demo"])
    assert created.exit_code == 0 and (work / "config" / "ragkit.yaml").read_text() == "profile: demo\n"

    (work / "config" / "ragkit.yaml").write_text("edited: true\n")
    again = runner.invoke(app, ["init", "--profile", "production"])
    assert "existe déjà" in again.output
    assert (work / "config" / "ragkit.yaml").read_text() == "edited: true\n"

    forced = runner.invoke(app, ["init", "--profile", "production", "--force"])
    assert forced.exit_code == 0
    assert (work / "config" / "ragkit.yaml").read_text() == "profile: production\n"


def test_init_errors(runner, tmp_path, monkeypatch, templates):
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["init", "--profile", "weird"]).exit_code == 2
    assert runner.invoke(app, ["init", "--profile", "local"]).exit_code == 2  # no template


def test_migrate(runner, cfg, services_box):
    result = invoke(runner, cfg, "migrate")
    assert result.exit_code == 0 and "Migrations" in result.output
    assert services_box.last.metadata.migrated == 1 and services_box.last.closed


# ---------------------------------------------------------------- eval


def test_eval_passes(runner, cfg, services_box, fake_modules, tmp_path):
    dataset = tmp_path / "ds.jsonl"
    dataset.write_text("{}\n")
    report = tmp_path / "out.md"
    result = invoke(runner, cfg, "eval", "--dataset", str(dataset), "--no-generation",
                    "--report", str(report), "--k", "7")
    assert result.exit_code == 0, result.output
    assert "Tous les seuils" in result.output
    call = next(c for c in fake_modules.calls if c[0] == "run_evaluation")[1]
    assert call == (str(dataset), False, 7, report)


def test_eval_fails_under_threshold(runner, cfg, services_box, fake_modules, tmp_path):
    dataset = tmp_path / "ds.jsonl"
    dataset.write_text("{}\n")
    fake_modules.eval_metrics = {"recall_at_k": 0.5}
    failed = invoke(runner, cfg, "eval", "--dataset", str(dataset))
    assert failed.exit_code == 1 and "recall_at_k" in failed.output
    lenient = invoke(runner, cfg, "eval", "--dataset", str(dataset), "--no-fail-under")
    assert lenient.exit_code == 0 and "Seuils non atteints" in lenient.output
    assert services_box.last.closed


def test_eval_missing_dataset(runner, cfg, services_box, fake_modules):
    result = invoke(runner, cfg, "eval", "--dataset", "nope.jsonl")
    assert result.exit_code == 2 and "introuvable" in result.output


# ---------------------------------------------------------------- maintenance


def test_purge_conversations(runner, cfg, services_box):
    from datetime import timedelta

    from ragkit.core.models import utcnow

    result = invoke(runner, cfg, "purge-conversations", "--days", "30")
    assert "4 conversation(s)" in result.output
    delta = utcnow() - services_box.last.metadata.purged_before
    assert timedelta(days=29, hours=23) < delta < timedelta(days=30, minutes=1)
    assert services_box.last.metadata.audits[0].action == "admin_purge_conversations"

    invoke(runner, cfg, "purge-conversations")  # default = api.conversation_retention_days (90)
    assert "90" in invoke(runner, cfg, "purge-conversations").output


def test_forget_user(runner, cfg, services_box):
    aborted = invoke(runner, cfg, "forget-user", "alice@corp.com", input="n\n")
    assert aborted.exit_code != 0 and services_box.last is None

    done = invoke(runner, cfg, "forget-user", "alice@corp.com", "--yes")
    assert done.exit_code == 0 and "7 élément(s)" in done.output
    meta = services_box.last.metadata
    assert meta.erased == ["alice@corp.com"]
    assert "alice" not in meta.audits[0].model_dump_json()  # pseudonymised proof only


# ---------------------------------------------------------------- serve


def test_serve_launches_uvicorn_factory(runner, cfg, monkeypatch):
    import uvicorn

    captured = {}
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: captured.update(args=a, **kw))
    monkeypatch.delenv("RAGKIT_CONFIG", raising=False)
    result = invoke(runner, cfg, "serve", "--port", "9001", "--workers", "2")
    assert result.exit_code == 0, result.output
    assert captured["args"] == ("ragkit.api.app:create_app",)
    assert captured["factory"] is True and captured["port"] == 9001 and captured["workers"] == 2
    assert captured["host"] == "0.0.0.0"
    import os

    assert os.environ["RAGKIT_CONFIG"] == str(cfg)  # propagated to worker processes
    monkeypatch.delenv("RAGKIT_CONFIG")


def test_serve_reload_excludes_workers(runner, cfg):
    assert invoke(runner, cfg, "serve", "--reload", "--workers", "2").exit_code == 2
