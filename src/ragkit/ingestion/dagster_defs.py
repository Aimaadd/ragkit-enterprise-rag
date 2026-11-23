"""Optional Dagster definitions: one asset + job (+ schedule) per connector.

Usage: ``dagster dev -m ragkit.ingestion.dagster_defs`` (needs ``uv sync --extra orchestration``).
Dagster is imported lazily, so importing this module never fails without it. The config file is
taken from ``RAGKIT_CONFIG``; services are built once per run inside the asset.
"""

from __future__ import annotations

import asyncio
from typing import Any

from ragkit.core.config import Settings, load_settings
from ragkit.core.errors import optional_import
from ragkit.core.observability import get_logger
from ragkit.ingestion.scheduler import schedule_to_cron

log = get_logger(__name__)


async def _sync(settings: Settings, name: str, full: bool) -> dict[str, Any]:
    from ragkit.app.container import build_services
    from ragkit.ingestion.pipeline import IngestionPipeline

    services = await build_services(settings)
    try:
        report = await IngestionPipeline(services).sync_connector(name, full=full)
        return report.model_dump(mode="json")
    finally:
        await services.aclose()


def build_definitions(settings: Settings | None = None) -> Any:
    """Build ``dagster.Definitions`` with one ``ingest_<connector>`` asset/job per connector."""
    dg = optional_import("dagster", "orchestration")
    settings = settings or load_settings()
    assets: list[Any] = []
    jobs: list[Any] = []
    schedules: list[Any] = []

    for conn in settings.connectors:
        if not conn.enabled:
            continue

        def make_asset(connector_name: str) -> Any:
            @dg.asset(name=f"ingest_{connector_name.replace('-', '_')}", group_name="ingestion")
            def _asset(context: Any) -> Any:
                report = asyncio.run(_sync(settings, connector_name, full=False))
                context.log.info("sync %s: %s", connector_name, report)
                return dg.MaterializeResult(
                    metadata={
                        k: report[k]
                        for k in ("upserted", "unchanged", "deleted", "acl_updated", "failed")
                    }
                )

            return _asset

        asset = make_asset(conn.name)
        job = dg.define_asset_job(name=f"sync_{conn.name.replace('-', '_')}", selection=[asset])
        assets.append(asset)
        jobs.append(job)
        if conn.schedule:
            cron = schedule_to_cron(conn.schedule)
            if cron is None:
                log.warning("schedule '%s' of %s is not expressible in cron; skipped", conn.schedule, conn.name)
            else:
                schedules.append(dg.ScheduleDefinition(job=job, cron_schedule=cron))
    return dg.Definitions(assets=assets, jobs=jobs, schedules=schedules)


def __getattr__(name: str) -> Any:
    """``defs`` is built lazily so that importing the module does not require dagster."""
    if name == "defs":
        return build_definitions()
    raise AttributeError(name)
