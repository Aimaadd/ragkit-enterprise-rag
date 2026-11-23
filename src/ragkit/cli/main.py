"""``ragkit`` command line: ingestion, serving, querying, evaluation, maintenance."""

import asyncio
import json
import os
import shutil
import sys
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

import typer
import yaml
from rich.markdown import Markdown
from rich.markup import escape
from rich.syntax import Syntax
from rich.table import Table

from ragkit.cli import _runtime as rt
from ragkit.cli._runtime import console, err_console
from ragkit.core.config import Settings
from ragkit.core.models import AuditEvent, ChatRequest, SyncReport, utcnow

app = typer.Typer(
    name="ragkit",
    help="Plateforme RAG d'entreprise : ingestion, recherche, génération sourcée, évaluation.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
)
connectors_app = typer.Typer(help="Connecteurs de sources.", no_args_is_help=True)
config_app = typer.Typer(help="Configuration résolue.", no_args_is_help=True)
app.add_typer(connectors_app, name="connectors")
app.add_typer(config_app, name="config")

PROFILES = ("demo", "local", "production")
HEALTHCHECK_TIMEOUT = 10.0
Ctx = typer.Context


@app.callback()
def main(
    ctx: Ctx,
    config: Annotated[
        str | None,
        typer.Option("--config", "-c", envvar="RAGKIT_CONFIG", help="Fichier de configuration YAML."),
    ] = None,
    log_level: Annotated[
        str | None,
        typer.Option("--log-level", help="DEBUG, INFO, WARNING, ERROR (remplace la config)."),
    ] = None,
) -> None:
    ctx.obj = rt.CliState(config=config, log_level=log_level)


# --------------------------------------------------------------------------- ingestion


def _reports_table(reports: list[SyncReport]) -> Table:
    table = Table(title="Synchronisation", header_style="bold")
    table.add_column("Connecteur")
    for col in ("Ajoutés/MàJ", "Inchangés", "Supprimés", "ACL", "Échecs"):
        table.add_column(col, justify="right")
    table.add_column("Durée", justify="right")
    table.add_column("Curseur", max_width=26, no_wrap=True, overflow="ellipsis")
    for r in reports:
        seconds = f"{(r.finished_at - r.started_at).total_seconds():.1f}s" if r.finished_at else "-"
        table.add_row(
            r.connector, str(r.upserted), str(r.unchanged), str(r.deleted), str(r.acl_updated),
            f"[red]{r.failed}[/red]" if r.failed else "0", seconds, r.cursor or "-",
        )
    return table


def _as_reports(result: Any) -> list[SyncReport]:
    if isinstance(result, SyncReport):
        return [result]
    if isinstance(result, dict):
        result = result.values()
    return list(result)


@app.command()
@rt.guard
def ingest(
    ctx: Ctx,
    connector: Annotated[str | None, typer.Option("--connector", help="Nom du connecteur (défaut : tous).")] = None,
    full: Annotated[bool, typer.Option("--full", help="Resynchronisation complète (ignore le curseur).")] = False,
    via_queue: Annotated[bool, typer.Option("--via-queue", help="Publie les événements dans la file (traités par `worker`).")] = False,
) -> None:
    """Synchronise les connecteurs et indexe les documents."""
    settings = rt.settings_of(ctx)

    async def go() -> list[SyncReport]:
        pipeline_cls = rt.load_class("ragkit.ingestion.pipeline", "IngestionPipeline")
        async with rt.open_services(settings) as services:
            pipeline = pipeline_cls(services)
            if connector:
                return [await pipeline.sync_connector(connector, full=full, via_queue=via_queue)]
            if via_queue:
                names = [c.name for c in settings.connectors if c.enabled]
                return [await pipeline.sync_connector(n, full=full, via_queue=True) for n in names]
            return _as_reports(await pipeline.sync_all(full=full))

    if connector:
        settings.connector(connector)  # unknown name -> friendly ConfigError before building anything
    reports = rt.run(go())
    if not reports:
        console.print("[yellow]Aucun connecteur actif dans la configuration.[/yellow]")
        return
    console.print(_reports_table(reports))
    for r in reports:
        for error in r.errors[:10]:
            err_console.print(f"[yellow]{escape(r.connector)}[/yellow] : {escape(error)}", highlight=False)
    if via_queue:
        console.print("Événements publiés : lancez [bold]ragkit worker[/bold] pour les traiter.")


@app.command()
@rt.guard
def worker(
    ctx: Ctx,
    topic: Annotated[str, typer.Option("--topic", help="Topic de la file à consommer.")] = "documents",
) -> None:
    """Consomme la file de documents (parsing, chunking, embeddings, indexation)."""
    settings = rt.settings_of(ctx)

    async def go() -> None:
        run_worker = rt.load_class("ragkit.ingestion.worker", "run_worker")
        pipeline_cls = rt.load_class("ragkit.ingestion.pipeline", "IngestionPipeline")
        async with rt.open_services(settings) as services:
            stop = asyncio.Event()
            rt.install_signal_handlers(asyncio.get_running_loop(), stop)
            console.print(f"Worker démarré sur le topic [bold]{topic}[/bold] (Ctrl+C pour arrêter).")
            await run_worker(services, pipeline_cls(services), topic=topic, stop_event=stop)

    rt.run(go())


@app.command()
@rt.guard
def schedule(ctx: Ctx) -> None:
    """Lance le planificateur : synchronise chaque connecteur selon son `schedule`."""
    settings = rt.settings_of(ctx)

    async def go() -> None:
        run_scheduler = rt.load_class("ragkit.ingestion.scheduler", "run_scheduler")
        pipeline_cls = rt.load_class("ragkit.ingestion.pipeline", "IngestionPipeline")
        async with rt.open_services(settings) as services:
            stop = asyncio.Event()
            rt.install_signal_handlers(asyncio.get_running_loop(), stop)
            console.print("Planificateur démarré (Ctrl+C pour arrêter).")
            await run_scheduler(services, pipeline_cls(services), stop_event=stop)

    rt.run(go())


# --------------------------------------------------------------------------- serving


@app.command()
@rt.guard
def serve(
    ctx: Ctx,
    host: Annotated[str | None, typer.Option("--host", help="Interface d'écoute (défaut : api.host).")] = None,
    port: Annotated[int | None, typer.Option("--port", help="Port (défaut : api.port).")] = None,
    reload: Annotated[bool, typer.Option("--reload", help="Rechargement automatique (développement).")] = False,
    workers: Annotated[int, typer.Option("--workers", min=1, help="Nombre de processus.")] = 1,
) -> None:
    """Démarre l'API HTTP et l'interface web."""
    if reload and workers > 1:
        raise rt.fail("--reload et --workers > 1 sont incompatibles.", rt.EXIT_CONFIG)
    state = rt.state_of(ctx)
    settings = state.settings()
    rt.propagate_config(state.config)
    if state.log_level:
        os.environ["RAGKIT__OBSERVABILITY__LOG_LEVEL"] = state.log_level.upper()

    import uvicorn

    uvicorn.run(
        "ragkit.api.app:create_app",
        factory=True,
        host=host or settings.api.host,
        port=port or settings.api.port,
        reload=reload,
        workers=workers if not reload else None,
        log_level=settings.observability.log_level.lower(),
    )


# --------------------------------------------------------------------------- querying


def _citations_table(citations: list[Any]) -> Table:
    table = Table(title="Sources", header_style="bold")
    for col in ("#", "Document", "Version", "Section", "Page", "Lien"):
        table.add_column(col, overflow="fold")
    for c in citations:
        table.add_row(
            str(c.index), escape(c.title or "-"), escape(c.version or "-"),
            escape(c.section_path or "-"), str(c.page) if c.page is not None else "-", escape(c.url or "-"),
        )
    return table


def _token_text(data: Any) -> str:
    if isinstance(data, str):
        return data
    if isinstance(data, dict):
        return str(data.get("text") or data.get("delta") or data.get("token") or "")
    return ""


@app.command()
@rt.guard
def ask(
    ctx: Ctx,
    question: Annotated[str, typer.Argument(help="Question à poser.")],
    user: Annotated[str | None, typer.Option("--user", help="Identité simulée (défaut : auth.dev_user).")] = None,
    groups: Annotated[str | None, typer.Option("--groups", help="Groupes séparés par des virgules.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Sortie JSON (réponse complète, sans streaming).")] = False,
) -> None:
    """Pose une question et affiche la réponse streamée avec ses sources."""
    from ragkit.core.models import Citation

    settings = rt.settings_of(ctx)
    caller = rt.make_user(settings, user, groups)

    async def go() -> int:
        rag_cls = rt.load_class("ragkit.generation.service", "RAGService")
        async with rt.open_services(settings) as services:
            rag = rag_cls(services)
            if as_json:
                response = await rag.answer(ChatRequest(question=question, stream=False), caller)
                sys.stdout.write(response.model_dump_json(indent=2) + "\n")
                return 0
            streamed: list[str] = []
            citations: list[Citation] = []
            final: dict[str, Any] = {}
            status = 0
            async for event in rag.stream(ChatRequest(question=question, stream=True), caller):
                if event.event == "status":
                    stage = event.data.get("stage") if isinstance(event.data, dict) else event.data
                    err_console.print(f"[dim]… {stage}[/dim]", highlight=False)
                elif event.event == "token":
                    text = _token_text(event.data)
                    streamed.append(text)
                    sys.stdout.write(text)
                    sys.stdout.flush()
                elif event.event == "citations":
                    citations = [Citation.model_validate(c) for c in (event.data or [])]
                elif event.event == "done":
                    data = event.data
                    final = data if isinstance(data, dict) else data.model_dump(mode="json")
                elif event.event == "error":
                    message = event.data.get("message") if isinstance(event.data, dict) else event.data
                    err_console.print(f"\n[red]Erreur :[/red] {escape(str(message))}", highlight=False)
                    status = 1
            sys.stdout.write("\n")
            answer = final.get("answer")
            if answer and answer.strip() != "".join(streamed).strip():
                console.print("\n[dim]Réponse finale (corrigée par les garde-fous) :[/dim]")
                console.print(answer, markup=False, highlight=False)
            if citations:
                console.print(_citations_table(citations))
            return status

    code = rt.run(go())
    if code:
        raise typer.Exit(code)


@app.command()
@rt.guard
def search(
    ctx: Ctx,
    query: Annotated[str, typer.Argument(help="Requête de recherche.")],
    user: Annotated[str | None, typer.Option("--user")] = None,
    groups: Annotated[str | None, typer.Option("--groups", help="Groupes séparés par des virgules.")] = None,
    k: Annotated[int | None, typer.Option("--k", min=1, help="Nombre de résultats.")] = None,
) -> None:
    """Recherche seule (sans LLM) : scores dense / lexical / fusion / reranker."""
    settings = rt.settings_of(ctx)
    caller = rt.make_user(settings, user, groups)

    async def go() -> Any:
        rag_cls = rt.load_class("ragkit.generation.service", "RAGService")
        async with rt.open_services(settings) as services:
            return await rag_cls(services).retrieve(query, caller)

    result = rt.run(go())
    chunks = list(result.top)
    if k:
        chunks = (list(result.candidates) if k > len(chunks) and result.candidates else chunks)[:k]

    def fmt(value: float | int | None, spec: str = ".3f") -> str:
        return "-" if value is None else format(value, spec)

    table = Table(title=f"Résultats pour « {result.rewritten_question or query} »", header_style="bold")
    table.add_column("Rang", justify="right")
    for col in ("Dense (rang)", "Lexical (rang)", "Fusion", "Rerank"):
        table.add_column(col, justify="right")
    table.add_column("Titre")
    table.add_column("Section", overflow="fold")
    for i, c in enumerate(chunks, start=1):
        table.add_row(
            str(i), fmt(c.dense_rank, "d"), fmt(c.lexical_rank, "d"), fmt(c.fused_score, ".4f"),
            fmt(c.rerank_score), escape(c.title or "-"), escape(c.section_path or "-"),
        )
    console.print(table)
    if getattr(result, "below_threshold", False):
        console.print("[yellow]Score sous le seuil de confiance : la génération répondrait « je ne sais pas ».[/yellow]")
    if not chunks:
        console.print("[yellow]Aucun résultat accessible.[/yellow]")


# --------------------------------------------------------------------------- documents


def _expand_paths(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(f for f in p.rglob("*") if f.is_file() and not f.name.startswith(".")))
        elif p.is_file():
            files.append(p)
        else:
            raise rt.fail(f"Fichier introuvable : {p}", rt.EXIT_CONFIG)
    return files


@app.command()
@rt.guard
def upload(
    ctx: Ctx,
    paths: Annotated[list[Path], typer.Argument(help="Fichiers ou dossiers à indexer.")],
    acl: Annotated[str | None, typer.Option("--acl", help="Principals séparés par des virgules (défaut : ACL du pipeline).")] = None,
    title: Annotated[str | None, typer.Option("--title", help="Titre (un seul fichier).")] = None,
) -> None:
    """Indexe des fichiers locaux (connecteur « upload »)."""
    settings = rt.settings_of(ctx)
    files = _expand_paths(paths)
    if title and len(files) != 1:
        raise rt.fail("--title n'est valable que pour un seul fichier.", rt.EXIT_CONFIG)
    acl_list = [a.strip() for a in acl.split(",") if a.strip()] if acl else None

    async def go() -> list[tuple[Path, Any, str | None]]:
        pipeline_cls = rt.load_class("ragkit.ingestion.pipeline", "IngestionPipeline")
        rows: list[tuple[Path, Any, str | None]] = []
        async with rt.open_services(settings) as services:
            pipeline = pipeline_cls(services)
            for f in files:
                try:
                    content = await asyncio.to_thread(f.read_bytes)
                    record = await pipeline.ingest_bytes(
                        content=content, filename=f.name, title=title, acl=acl_list,
                        connector="upload", metadata={"uploaded_from": str(f)},
                    )
                    rows.append((f, record, None))
                except Exception as exc:
                    rows.append((f, None, str(exc)))
        return rows

    rows = rt.run(go())
    table = Table(title="Téléversement", header_style="bold")
    for col in ("Fichier", "Identifiant", "Titre", "Résultat"):
        table.add_column(col, overflow="fold")
    for path, record, error in rows:
        if record is not None:
            table.add_row(escape(str(path)), str(record.id), escape(record.title), "[green]indexé[/green]")
        else:
            table.add_row(escape(str(path)), "-", "-", f"[red]{escape(error or '')}[/red]")
    console.print(table)
    if any(error for _, _, error in rows):
        raise typer.Exit(rt.EXIT_ERROR)


@app.command()
@rt.guard
def reindex(
    ctx: Ctx,
    document_id: Annotated[list[UUID] | None, typer.Option("--document-id", help="Limiter à ces documents (répétable).")] = None,
) -> None:
    """Recalcule chunks, embeddings et index (changement de modèle, de chunking...)."""
    settings = rt.settings_of(ctx)

    async def go() -> int:
        pipeline_cls = rt.load_class("ragkit.ingestion.pipeline", "IngestionPipeline")
        async with rt.open_services(settings) as services:
            return await pipeline_cls(services).reindex(document_id or None)

    count = rt.run(go())
    console.print(f"[green]{count} document(s) réindexé(s).[/green]")


# --------------------------------------------------------------------------- connectors


@connectors_app.command("list")
@rt.guard
def connectors_list(ctx: Ctx) -> None:
    """Liste les connecteurs configurés."""
    settings = rt.settings_of(ctx)
    table = Table(title="Connecteurs", header_style="bold")
    for col in ("Nom", "Type", "Actif", "Planification", "ACL par défaut"):
        table.add_column(col)
    for c in settings.connectors:
        table.add_row(
            c.name, c.type, "oui" if c.enabled else "non", c.schedule or "-", ", ".join(c.default_acl)
        )
    console.print(table)
    if not settings.connectors:
        console.print("[yellow]Aucun connecteur configuré.[/yellow]")


@connectors_app.command("check")
@rt.guard
def connectors_check(
    ctx: Ctx, name: Annotated[str | None, typer.Argument(help="Connecteur à tester (défaut : tous).")] = None
) -> None:
    """Teste la connexion de chaque connecteur actif (code retour 1 si échec)."""
    settings = rt.settings_of(ctx)
    if name:
        settings.connector(name)

    async def one(connector: Any) -> bool:
        try:
            return bool(await asyncio.wait_for(connector.healthcheck(), HEALTHCHECK_TIMEOUT))
        except Exception:
            return False

    async def go() -> dict[str, bool]:
        async with rt.open_services(settings) as services:
            targets = {n: c for n, c in services.connectors.items() if name in (None, n)}
            results = await asyncio.gather(*(one(c) for c in targets.values()))
            return dict(zip(targets, results, strict=True))

    results = rt.run(go())
    table = Table(title="Santé des connecteurs", header_style="bold")
    table.add_column("Nom")
    table.add_column("État")
    for n, ok in results.items():
        table.add_row(n, "[green]OK[/green]" if ok else "[red]ÉCHEC[/red]")
    console.print(table)
    if not results:
        console.print("[yellow]Aucun connecteur actif à tester.[/yellow]")
    if not all(results.values()):
        raise typer.Exit(rt.EXIT_ERROR)


# --------------------------------------------------------------------------- components, config


def _configured_types(settings: Settings) -> dict[str, list[str]]:
    return {
        "connector": sorted({c.type for c in settings.connectors}),
        "parser": [settings.parser.type],
        "chunker": [settings.chunker.type],
        "embedder": [settings.embedder.type],
        "vector_index": [settings.vector_index.type],
        "lexical_index": [settings.lexical_index.type],
        "metadata_store": [settings.metadata_store.type],
        "object_store": [settings.object_store.type],
        "queue": [settings.queue.type],
        "reranker": [settings.reranker.type],
        "llm": [settings.llm.type, *([settings.rewrite_llm.type] if settings.rewrite_llm else [])],
        "guardrail": [g.type for g in settings.guardrails],
        "tracer": [settings.observability.tracer.type],
    }


@app.command()
@rt.guard
def components(
    ctx: Ctx, kind: Annotated[str | None, typer.Argument(help="Famille (ex. llm, embedder).")] = None
) -> None:
    """Liste les implémentations disponibles par famille (★ = configurée)."""
    from ragkit.core import registry

    kinds = sorted(registry.KIND_PACKAGES)
    if kind and kind not in kinds:
        raise rt.fail(f"Famille inconnue « {kind} ». Familles : {', '.join(kinds)}", rt.EXIT_CONFIG)
    try:
        configured = _configured_types(rt.settings_of(ctx))
    except Exception:  # components must stay usable with a broken/missing config
        configured = {}
    table = Table(title="Composants disponibles", header_style="bold")
    table.add_column("Famille")
    table.add_column("Implémentations")
    for k in [kind] if kind else kinds:
        try:
            names = registry.available(k)
        except ImportError:
            names = []
        marked = [f"[bold green]{n} ★[/bold green]" if n in configured.get(k, []) else n for n in names]
        table.add_row(k, ", ".join(marked) or "[dim]aucune[/dim]")
    console.print(table)


@config_app.command("show")
@rt.guard
def config_show(
    ctx: Ctx,
    fmt: Annotated[str, typer.Option("--format", help="yaml ou json.")] = "yaml",
) -> None:
    """Affiche la configuration résolue (secrets masqués)."""
    if fmt not in ("yaml", "json"):
        raise rt.fail("--format doit valoir yaml ou json.", rt.EXIT_CONFIG)
    data = rt.mask_secrets(rt.settings_of(ctx).model_dump(mode="json"))
    if fmt == "json":
        sys.stdout.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    else:
        console.print(
            Syntax(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), "yaml", background_color="default")
        )


@config_app.command("validate")
@rt.guard
def config_validate(ctx: Ctx) -> None:
    """Vérifie le fichier de configuration et la résolution de chaque composant."""
    from ragkit.core import registry

    settings = rt.settings_of(ctx)  # schema errors -> ConfigError (exit 2)
    problems: list[str] = []

    for kind, types in _configured_types(settings).items():
        for type_name in types:
            try:
                registry.resolve(kind, type_name)
            except Exception as exc:
                problems.append(f"{kind} « {type_name} » : {exc}")
    names = [c.name for c in settings.connectors]
    problems.extend(f"connecteur « {n} » défini plusieurs fois" for n in sorted(set(names)) if names.count(n) > 1)
    if settings.auth.mode == "oidc":
        problems.extend(
            f"auth.{field} est obligatoire en mode oidc"
            for field in ("issuer", "audience")
            if not getattr(settings.auth, field)
        )

    if problems:
        for p in problems:
            err_console.print(f"[red]✗[/red] {escape(p)}", highlight=False)
        raise typer.Exit(rt.EXIT_CONFIG)
    console.print(
        f"[green]✓ Configuration valide[/green] (profil « {settings.profile} », "
        f"{len(settings.connectors)} connecteur(s))."
    )


# --------------------------------------------------------------------------- setup


def _project_config_dirs() -> list[Path]:
    # src layout: <root>/src/ragkit/cli/main.py -> <root>/config
    return [Path.cwd() / "config", Path(__file__).resolve().parents[3] / "config"]


@app.command()
@rt.guard
def init(
    profile: Annotated[str, typer.Option("--profile", help="demo, local ou production.")] = "demo",
    force: Annotated[bool, typer.Option("--force", help="Écrase config/ragkit.yaml existant.")] = False,
) -> None:
    """Crée config/ragkit.yaml à partir d'un profil."""
    if profile not in PROFILES:
        raise rt.fail(f"Profil inconnu « {profile} ». Profils : {', '.join(PROFILES)}", rt.EXIT_CONFIG)
    target = Path.cwd() / "config" / "ragkit.yaml"
    if target.exists() and not force:
        console.print(f"[yellow]{target.relative_to(Path.cwd())} existe déjà[/yellow] (--force pour l'écraser).")
        return
    source = next(
        (m for d in _project_config_dirs() for m in sorted(d.glob(f"ragkit.{profile}*.yaml"))), None
    )
    if source is None:
        raise rt.fail(f"Aucun modèle config/ragkit.{profile}*.yaml trouvé.", rt.EXIT_CONFIG)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    console.print(f"[green]✓[/green] {target.relative_to(Path.cwd())} créé depuis {source.name}.")
    console.print("Étapes suivantes : [bold]ragkit config validate[/bold] puis [bold]ragkit ingest[/bold].")


@app.command()
@rt.guard
def migrate(ctx: Ctx) -> None:
    """Applique les migrations du magasin de métadonnées (idempotent)."""
    settings = rt.settings_of(ctx)

    async def go() -> None:
        async with rt.open_services(settings, with_connectors=False) as services:
            await services.metadata.migrate()

    rt.run(go())
    console.print(f"[green]✓ Migrations appliquées[/green] ({settings.metadata_store.type}).")


# --------------------------------------------------------------------------- evaluation


@app.command("eval")
@rt.guard
def evaluate(
    ctx: Ctx,
    dataset: Annotated[Path | None, typer.Option("--dataset", help="Jeu d'évaluation (défaut : evaluation.dataset_path).")] = None,
    no_generation: Annotated[bool, typer.Option("--no-generation", help="Évalue uniquement la recherche.")] = False,
    report: Annotated[Path | None, typer.Option("--report", help="Écrit le rapport Markdown dans ce fichier.")] = None,
    k: Annotated[int | None, typer.Option("--k", min=1, help="Profondeur des métriques de recherche.")] = None,
    fail_under: Annotated[
        bool,
        typer.Option("--fail-under/--no-fail-under", help="Code retour 1 si un seuil de evaluation.thresholds n'est pas atteint."),
    ] = True,
) -> None:
    """Exécute l'évaluation et vérifie les seuils bloquants."""
    settings = rt.settings_of(ctx)
    path = dataset or Path(settings.evaluation.dataset_path)
    if not path.exists():
        raise rt.fail(f"Jeu d'évaluation introuvable : {path}", rt.EXIT_CONFIG)

    async def go() -> Any:
        run_evaluation = rt.load_class("ragkit.evaluation.runner", "run_evaluation")
        async with rt.open_services(settings) as services:
            return await run_evaluation(
                services, path, with_generation=not no_generation, k=k, report_path=report
            )

    result = rt.run(go())
    console.print(Markdown(result.to_markdown()))
    thresholds = settings.evaluation.thresholds
    if report:
        console.print(f"Rapport écrit : {report}")
    if not result.passed(thresholds):
        failures = getattr(result, "failures", None)
        detail = failures(thresholds) if callable(failures) else [
            f"{name} < {bound}" for name, bound in thresholds.items() if result.metrics.get(name, 0) < bound
        ]
        err_console.print("[red]✗ Seuils non atteints :[/red] " + escape("; ".join(map(str, detail))), highlight=False)
        if fail_under:
            raise typer.Exit(rt.EXIT_ERROR)
    else:
        console.print("[green]✓ Tous les seuils sont atteints.[/green]")


# --------------------------------------------------------------------------- maintenance


@app.command("purge-conversations")
@rt.guard
def purge_conversations(
    ctx: Ctx,
    days: Annotated[int | None, typer.Option("--days", min=1, help="Âge minimal (défaut : api.conversation_retention_days).")] = None,
) -> None:
    """Supprime les conversations plus anciennes que la durée de rétention."""
    settings = rt.settings_of(ctx)
    retention = days or settings.api.conversation_retention_days

    async def go() -> int:
        async with rt.open_services(settings, with_connectors=False) as services:
            purged = await services.metadata.purge_conversations(utcnow() - timedelta(days=retention))
            await services.metadata.audit(
                AuditEvent(user_id="cli", action="admin_purge_conversations", details={"days": retention, "purged": purged})
            )
            return purged

    console.print(f"[green]{rt.run(go())} conversation(s) supprimée(s)[/green] (plus de {retention} jours).")


@app.command("forget-user")
@rt.guard
def forget_user(
    ctx: Ctx,
    user_id: Annotated[str, typer.Argument(help="Identifiant de l'utilisateur à effacer.")],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Ne pas demander de confirmation.")] = False,
) -> None:
    """Droit à l'effacement (RGPD) : supprime conversations et messages d'un utilisateur."""
    settings = rt.settings_of(ctx)
    if not yes and not typer.confirm(f"Effacer définitivement les données de « {user_id} » ?"):
        raise typer.Abort()

    async def go() -> int:
        from ragkit.api.routes._util import pseudonymize

        async with rt.open_services(settings, with_connectors=False) as services:
            deleted = await services.metadata.delete_user_data(user_id)
            await services.metadata.audit(
                AuditEvent(
                    user_id="cli", action="gdpr_erasure",
                    details={"subject": pseudonymize(user_id), "deleted": deleted},
                )
            )
            return deleted

    console.print(f"[green]{rt.run(go())} élément(s) supprimé(s)[/green] pour « {user_id} ».")


if __name__ == "__main__":  # pragma: no cover
    app()
