"""Chat platform integrations, mounted only when their environment variables are set."""

from __future__ import annotations

import os

from fastapi import FastAPI

from ragkit.core.observability import get_logger

log = get_logger(__name__)


def include_integrations(app: FastAPI) -> list[str]:
    """Mount the enabled integrations (env-driven) and return their names."""
    enabled: list[str] = []
    if os.environ.get("SLACK_SIGNING_SECRET"):
        from ragkit.api.integrations.slack import SlackConfig, build_slack_router

        app.include_router(build_slack_router(SlackConfig.from_env()))
        enabled.append("slack")
    if os.environ.get("TEAMS_APP_ID") or os.environ.get("TEAMS_SKIP_AUTH") == "1":
        from ragkit.api.integrations.teams import TeamsConfig, build_teams_router

        app.include_router(build_teams_router(TeamsConfig.from_env()))
        enabled.append("teams")
    if enabled:
        log.info("Chat integrations enabled: %s", ", ".join(enabled))
    return enabled
