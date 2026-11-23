"""Authentication: dev headers or OIDC bearer tokens (JWT validated against the IdP JWKS)."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable, Iterable
from typing import Annotated, Any

import httpx
import jwt
from fastapi import Depends, HTTPException, Request
from jwt import PyJWKClient

from ragkit.core.config import AuthConfig, Settings
from ragkit.core.errors import ConfigError
from ragkit.core.models import User
from ragkit.core.observability import get_logger

log = get_logger(__name__)

ALLOWED_ALGORITHMS = ["RS256", "RS384", "RS512", "ES256", "ES384", "PS256", "PS384", "PS512"]
KeyResolver = Callable[[str], Awaitable[Any]]


class AuthError(Exception):
    """Token rejected; the message is safe to log, never sent to the client."""


class JWKSKeyResolver:
    """Resolves the signing key of a JWT from a JWKS (explicit URL or OIDC discovery), cached."""

    def __init__(
        self,
        jwks_url: str | None = None,
        *,
        discovery_url: str | None = None,
        cache_seconds: int = 3600,
    ) -> None:
        if not jwks_url and not discovery_url:
            raise ConfigError("JWKS: jwks_url ou issuer/discovery requis")
        self._jwks_url = jwks_url
        self._discovery_url = discovery_url
        self._cache_seconds = cache_seconds
        self._client: PyJWKClient | None = None
        self._lock = asyncio.Lock()

    async def _ensure_client(self) -> PyJWKClient:
        if self._client is not None:
            return self._client
        async with self._lock:
            if self._client is None:
                url = self._jwks_url
                if not url:
                    async with httpx.AsyncClient(timeout=10) as http:
                        resp = await http.get(str(self._discovery_url))
                        resp.raise_for_status()
                        url = resp.json()["jwks_uri"]
                self._client = PyJWKClient(
                    url, cache_keys=True, cache_jwk_set=True, lifespan=self._cache_seconds
                )
        return self._client

    async def __call__(self, token: str) -> Any:
        client = await self._ensure_client()
        signing_key = await asyncio.to_thread(client.get_signing_key_from_jwt, token)
        return signing_key.key


def split_groups(raw: Any) -> list[str]:
    """Normalise a groups claim: list, or string separated by spaces/commas."""
    if raw is None:
        return []
    items: Iterable[Any] = re.split(r"[,\s]+", raw) if isinstance(raw, str) else raw
    if not isinstance(items, Iterable):
        return []
    return [str(i).strip() for i in items if str(i).strip()]


def _claim(claims: dict[str, Any], path: str) -> Any:
    if path in claims:
        return claims[path]
    node: Any = claims
    for part in path.split("."):  # nested claim, e.g. "realm_access.roles"
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def user_from_claims(claims: dict[str, Any], auth: AuthConfig) -> User:
    user_id = _claim(claims, auth.user_id_claim)
    if not isinstance(user_id, str) or not user_id.strip():
        raise AuthError(f"claim '{auth.user_id_claim}' missing")
    raw_groups = split_groups(_claim(claims, auth.groups_claim))
    mapped = list(dict.fromkeys(auth.group_mapping.get(g, g) for g in raw_groups))
    admin_principals = set(auth.admin_groups)
    is_admin = any(g in admin_principals for g in (*mapped, *raw_groups))
    email = claims.get("email") or claims.get("preferred_username")
    return User(
        id=user_id.strip(),
        email=email if isinstance(email, str) else None,
        name=claims.get("name") if isinstance(claims.get("name"), str) else None,
        groups=mapped,
        is_admin=is_admin,
    )


def validate_auth_config(settings: Settings) -> None:
    """Fail fast on an unsafe/incomplete OIDC configuration."""
    auth = settings.auth
    if auth.mode != "oidc":
        return
    missing = [
        name
        for name, ok in (
            ("auth.issuer", bool(auth.issuer)),
            ("auth.audience", bool(auth.audience)),
        )
        if not ok
    ]
    if missing:
        raise ConfigError(f"Mode OIDC : paramètres obligatoires manquants : {', '.join(missing)}")


class OIDCValidator:
    """Validates bearer tokens: signature, issuer, audience, expiry."""

    def __init__(self, auth: AuthConfig, key_resolver: KeyResolver | None = None) -> None:
        self.auth = auth
        if key_resolver is None:
            discovery = (
                f"{auth.issuer.rstrip('/')}/.well-known/openid-configuration"
                if auth.issuer
                else None
            )
            key_resolver = JWKSKeyResolver(auth.jwks_url, discovery_url=discovery)
        self._resolve_key = key_resolver

    async def validate(self, token: str) -> User:
        try:
            key = await self._resolve_key(token)
            claims = jwt.decode(
                token,
                key,
                algorithms=ALLOWED_ALGORITHMS,
                audience=self.auth.audience,
                issuer=self.auth.issuer,
                leeway=30,
                options={"require": ["exp", "iss"]},
            )
        except jwt.PyJWTError as exc:
            raise AuthError(f"invalid token: {exc}") from exc
        except (httpx.HTTPError, KeyError, OSError) as exc:
            # IdP unreachable: not the client's fault, but still unauthenticated for now.
            log.error("JWKS retrieval failed: %s", exc)
            raise AuthError("jwks unavailable") from exc
        return user_from_claims(claims, self.auth)


def _unauthorized(detail: str = "Authentification requise") -> HTTPException:
    return HTTPException(
        status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"}
    )


async def current_user(request: Request) -> User:
    """Resolve the caller. In OIDC mode client-supplied identity headers are ignored."""
    cached = getattr(request.state, "user", None)
    if cached is not None:
        return cached
    settings: Settings = request.app.state.settings
    auth = settings.auth
    if auth.mode == "dev":
        user_id = (request.headers.get("x-dev-user") or auth.dev_user).strip()
        header_groups = request.headers.get("x-dev-groups")
        groups = split_groups(header_groups) if header_groups is not None else list(auth.dev_groups)
        user = User(
            id=user_id,
            email=user_id if "@" in user_id else None,
            groups=groups,
            is_admin=any(g in auth.admin_groups for g in groups),
        )
    else:
        header = request.headers.get("authorization", "")
        scheme, _, token = header.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise _unauthorized()
        validator: OIDCValidator = request.app.state.oidc
        try:
            user = await validator.validate(token.strip())
        except AuthError as exc:
            log.info("Rejected bearer token: %s", exc)
            raise _unauthorized("Jeton invalide ou expiré") from exc
    request.state.user = user
    return user


async def require_admin(user: Annotated[User, Depends(current_user)]) -> User:
    if not user.is_admin:
        raise HTTPException(status_code=403, detail="Droits administrateur requis")
    return user


CurrentUser = Annotated[User, Depends(current_user)]
AdminUser = Annotated[User, Depends(require_admin)]
