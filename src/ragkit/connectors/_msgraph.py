"""Microsoft Graph helpers: MSAL client-credentials auth with token caching + a thin client."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx

from ragkit.connectors._collab import AclMapper, dedupe, json_or_raise, raise_for_status
from ragkit.connectors._http import HttpClient
from ragkit.core.errors import ConnectorError, optional_import
from ragkit.core.observability import get_logger

log = get_logger(__name__)

GRAPH_BASE_URL = "https://graph.microsoft.com/v1.0"
GRAPH_SCOPE = "https://graph.microsoft.com/.default"
LOGIN_HOST = "https://login.microsoftonline.com"

TokenProvider = Callable[[], Awaitable[str]]


class GraphAuth:
    """Client-credentials flow (secret or certificate) with an in-process token cache.

    ``app`` allows injecting a pre-built MSAL application (tests, custom clouds).
    """

    def __init__(
        self,
        *,
        tenant_id: str | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
        certificate_path: str | None = None,
        certificate_thumbprint: str | None = None,
        certificate_passphrase: str | None = None,
        authority: str | None = None,
        scope: str = GRAPH_SCOPE,
        app: Any = None,
    ):
        self._scope = scope
        self._app = app
        self._cfg = (
            tenant_id,
            client_id,
            client_secret,
            certificate_path,
            certificate_thumbprint,
            certificate_passphrase,
            authority,
        )
        self._token: str | None = None
        self._expires_at = 0.0
        self._lock = asyncio.Lock()

    def _build_app(self) -> Any:
        tenant, client_id, secret, cert_path, thumb, passphrase, authority = self._cfg
        if not (tenant and client_id):
            raise ConnectorError("Microsoft Graph auth requires tenant_id and client_id")
        credential: Any
        if secret:
            credential = secret
        elif cert_path and thumb:
            try:
                private_key = Path(cert_path).read_text(encoding="utf-8")
            except OSError as exc:
                raise ConnectorError(f"Cannot read certificate '{cert_path}': {exc}") from exc
            credential = {"private_key": private_key, "thumbprint": thumb}
            if passphrase:
                credential["passphrase"] = passphrase
        else:
            raise ConnectorError(
                "Microsoft Graph auth requires client_secret, or "
                "certificate_path + certificate_thumbprint"
            )
        msal = optional_import("msal", "microsoft")
        return msal.ConfidentialClientApplication(
            client_id,
            client_credential=credential,
            authority=authority or f"{LOGIN_HOST}/{tenant}",
        )

    def _acquire(self) -> dict[str, Any]:
        if self._app is None:
            self._app = self._build_app()
        return self._app.acquire_token_for_client(scopes=[self._scope])

    async def token(self) -> str:
        async with self._lock:
            if self._token and time.monotonic() < self._expires_at:
                return self._token
            result = await asyncio.to_thread(self._acquire)
            if "access_token" not in result:
                desc = result.get("error_description") or result.get("error") or "unknown error"
                raise ConnectorError(f"Microsoft Graph authentication failed: {desc}")
            self._token = result["access_token"]
            self._expires_at = time.monotonic() + max(60, int(result.get("expires_in", 3600)) - 120)
            return self._token

    async def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {await self.token()}"}


class GraphClient:
    """Minimal async Graph client (retries / 429 handling come from HttpClient)."""

    def __init__(
        self,
        token_provider: TokenProvider,
        *,
        base_url: str = GRAPH_BASE_URL,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 60.0,
        max_retries: int = 5,
        rate_limit_per_sec: float | None = None,
    ):
        async def auth_headers() -> dict[str, str]:
            return {"Authorization": f"Bearer {await token_provider()}"}

        self.base_url = base_url.rstrip("/")
        self.http = HttpClient(
            self.base_url,
            auth_headers=auth_headers,
            timeout=timeout,
            max_retries=max_retries,
            rate_limit_per_sec=rate_limit_per_sec,
            transport=transport,
        )

    def _url(self, path: str) -> str:
        return path if path.startswith("http") else f"{self.base_url}/{path.lstrip('/')}"

    async def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return json_or_raise(await self.http.get(self._url(path), params=params))

    async def get_bytes(self, path: str) -> bytes:
        resp = await self.http.get(self._url(path))
        raise_for_status(resp)
        return resp.content

    async def paged(
        self, path: str, params: dict[str, Any] | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield each page of a collection following ``@odata.nextLink``.

        The last page carries ``@odata.deltaLink`` for delta queries.
        """
        url: str | None = self._url(path)
        while url:
            page = await self.get(url, params=params)
            params = None  # nextLink already embeds the query
            yield page
            url = page.get("@odata.nextLink")

    async def aclose(self) -> None:
        await self.http.aclose()


# --------------------------------------------------------------------------- permissions


def _is_everyone(login: str) -> bool:
    return "spo-grid-all-users" in login or login.startswith("c:0(.s|true")


def identity_principals(identity: dict[str, Any], acl: AclMapper) -> list[str]:
    """Map one Graph ``identitySet`` (user / group / siteUser / siteGroup) to principals."""
    out: list[str] = []
    if user := identity.get("user"):
        out += acl.principals("user", user.get("email"), user.get("userPrincipalName"), user.get("id"))
    if group := identity.get("group"):
        out += acl.principals("group", group.get("id"), group.get("email"), group.get("displayName"))
    if site_user := identity.get("siteUser"):
        login = site_user.get("loginName") or ""
        if _is_everyone(login):
            out.append(acl.org_wide)
        else:
            account = login.rsplit("|", 1)[-1] if login else None
            out += acl.principals("user", site_user.get("email"), account)
    if site_group := identity.get("siteGroup"):
        login = site_group.get("loginName") or ""
        if _is_everyone(login):
            out.append(acl.org_wide)
        else:
            out += acl.principals("group", site_group.get("displayName"), login)
    return out


def map_permissions(
    permissions: list[dict[str, Any]], acl: AclMapper, anonymous_principal: str
) -> list[str]:
    """Graph ``permission`` resources -> ragkit principals (sharing links included)."""
    out: list[str] = []
    for perm in permissions:
        scope = (perm.get("link") or {}).get("scope")
        if scope == "anonymous":
            out.append(anonymous_principal)
        elif scope == "organization":
            out.append(acl.org_wide)
        identities: list[dict[str, Any]] = []
        if perm.get("grantedToV2"):
            identities.append(perm["grantedToV2"])
        identities += perm.get("grantedToIdentitiesV2") or []
        if perm.get("grantedTo"):  # legacy shapes
            identities.append(perm["grantedTo"])
        identities += perm.get("grantedToIdentities") or []
        for identity in identities:
            out += identity_principals(identity, acl)
    return dedupe(out)
