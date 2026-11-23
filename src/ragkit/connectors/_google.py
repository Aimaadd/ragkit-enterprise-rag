"""Google helpers: service-account credentials with async token refresh."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from ragkit.core.errors import ConnectorError, optional_import
from ragkit.core.observability import get_logger

log = get_logger(__name__)

DRIVE_READONLY_SCOPE = "https://www.googleapis.com/auth/drive.readonly"


class GoogleAuth:
    """Service-account credentials (optionally impersonating ``subject`` via domain-wide
    delegation). Token refresh is blocking in google-auth, hence ``asyncio.to_thread``.

    ``credentials`` allows injecting a ready object exposing ``valid``/``token``/``refresh``.
    """

    def __init__(
        self,
        *,
        credentials_file: str | None = None,
        credentials_json: str | dict[str, Any] | None = None,
        subject: str | None = None,
        scopes: tuple[str, ...] = (DRIVE_READONLY_SCOPE,),
        credentials: Any = None,
    ):
        self._file = credentials_file
        self._json = credentials_json
        self._subject = subject
        self._scopes = list(scopes)
        self._creds = credentials
        self._request: Any = None
        self._lock = asyncio.Lock()
        if credentials is None and not (credentials_file or credentials_json):
            raise ConnectorError("Google auth requires credentials_file or credentials_json")

    def _build(self) -> Any:
        service_account = optional_import("google.oauth2.service_account", "google")
        try:
            if self._json:
                info = json.loads(self._json) if isinstance(self._json, str) else self._json
                creds = service_account.Credentials.from_service_account_info(
                    info, scopes=self._scopes
                )
            else:
                creds = service_account.Credentials.from_service_account_file(
                    self._file, scopes=self._scopes
                )
        except (OSError, ValueError, KeyError) as exc:
            raise ConnectorError(f"Invalid Google service-account credentials: {exc}") from exc
        return creds.with_subject(self._subject) if self._subject else creds

    def _refresh(self) -> None:
        if self._creds is None:
            self._creds = self._build()
        if self._request is None:
            transport = optional_import("google.auth.transport.requests", "google")
            self._request = transport.Request()
        try:
            self._creds.refresh(self._request)
        except Exception as exc:  # google.auth.exceptions.RefreshError and transport errors
            raise ConnectorError(f"Google authentication failed: {exc}") from exc

    async def token(self) -> str:
        async with self._lock:
            if self._creds is None or not self._creds.valid:
                await asyncio.to_thread(self._refresh)
            return self._creds.token

    async def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {await self.token()}"}
