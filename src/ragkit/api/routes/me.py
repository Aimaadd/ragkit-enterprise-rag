"""Public UI config, caller identity, GDPR erasure."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from ragkit.api.auth import CurrentUser
from ragkit.api.deps import SettingsDep, StoreDep
from ragkit.api.routes._util import pseudonymize, safe_audit

router = APIRouter(tags=["me"])

DISCLAIMER = "Les réponses peuvent contenir des erreurs, vérifiez les sources."


@router.get("/config")
async def public_config(settings: SettingsDep) -> dict[str, Any]:
    """Non-sensitive settings for the web UI (no authentication required)."""
    dev = settings.auth.mode == "dev"
    config: dict[str, Any] = {
        "auth_mode": settings.auth.mode,
        "company_name": settings.generation.company_name,
        "max_question_chars": settings.api.max_question_chars,
        "disclaimer": DISCLAIMER,
    }
    if dev:
        config["dev_user"] = settings.auth.dev_user
        config["dev_groups"] = settings.auth.dev_groups
    return config


@router.get("/me")
async def me(user: CurrentUser) -> dict[str, Any]:
    return {
        "id": user.id,
        "email": user.email,
        "name": user.name,
        "groups": user.groups,
        "is_admin": user.is_admin,
    }


@router.delete("/me/data")
async def erase_my_data(user: CurrentUser, store: StoreDep) -> dict[str, int]:
    """GDPR right to erasure: delete the caller's conversations and messages."""
    deleted = await store.delete_user_data(user.id)
    # The audit trail keeps a pseudonymous proof of erasure, not the identifier itself.
    await safe_audit(store, "erased-user", "gdpr_erasure", subject=pseudonymize(user.id), deleted=deleted)
    return {"deleted": deleted}
