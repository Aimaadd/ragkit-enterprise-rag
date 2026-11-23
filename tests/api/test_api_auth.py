from __future__ import annotations

import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from ragkit.api.app import create_app
from ragkit.api.auth import OIDCValidator, split_groups, validate_auth_config
from ragkit.core.errors import ConfigError

ISSUER = "https://idp.example/realms/corp"
AUDIENCE = "ragkit"


@pytest.fixture(scope="module")
def keypair():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture
def oidc_app(settings, services, rag, pipeline, keypair):
    settings.auth.mode = "oidc"
    settings.auth.issuer = ISSUER
    settings.auth.audience = AUDIENCE
    settings.auth.group_mapping = {"grp-finance-uuid": "finance"}
    settings.auth.admin_groups = ["rag-admins"]
    app = create_app(settings, services=services, rag=rag, pipeline=pipeline)

    async def resolver(token: str):
        return keypair.public_key()

    app.state.oidc = OIDCValidator(settings.auth, key_resolver=resolver)
    return app


def make_token(keypair, **overrides) -> str:
    claims = {
        "iss": ISSUER, "aud": AUDIENCE, "sub": "user-42", "exp": int(time.time()) + 600,
        "groups": ["grp-finance-uuid", "unmapped"], "email": "u@corp.com",
    }
    claims.update(overrides)
    claims = {k: v for k, v in claims.items() if v is not None}
    return jwt.encode(claims, keypair, algorithm="RS256")


def test_split_groups():
    assert split_groups("a, b  c") == ["a", "b", "c"]
    assert split_groups(["x", " y "]) == ["x", "y"]
    assert split_groups(None) == []


async def test_dev_mode_defaults_and_headers(client, settings, hdr):
    me = (await client.get("/v1/me")).json()
    assert me["id"] == settings.auth.dev_user and me["is_admin"] is True
    me = (await client.get("/v1/me", headers=hdr.alice)).json()
    assert me["id"] == "alice@corp.com"
    assert me["groups"] == ["public", "rh"] and me["is_admin"] is False


async def test_oidc_requires_token(oidc_app, make_client):
    async with make_client(oidc_app) as c:
        r = await c.get("/v1/me")
        assert r.status_code == 401
        assert r.headers["www-authenticate"] == "Bearer"
        assert r.json()["error"]["code"] == "unauthorized"
        assert (await c.get("/v1/me", headers={"Authorization": "Bearer garbage"})).status_code == 401


async def test_oidc_valid_token_maps_groups(oidc_app, make_client, keypair):
    async with make_client(oidc_app) as c:
        r = await c.get("/v1/me", headers={"Authorization": f"Bearer {make_token(keypair)}"})
    body = r.json()
    assert r.status_code == 200
    assert body["id"] == "user-42" and body["email"] == "u@corp.com"
    assert body["groups"] == ["finance", "unmapped"]  # mapped + unmapped kept as-is
    assert body["is_admin"] is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"aud": "someone-else"},
        {"iss": "https://evil.example"},
        {"exp": int(time.time()) - 3600},
        {"exp": None},
        {"sub": None},
    ],
)
async def test_oidc_rejects_bad_tokens(oidc_app, make_client, keypair, overrides):
    token = make_token(keypair, **overrides)
    async with make_client(oidc_app) as c:
        r = await c.get("/v1/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 401


async def test_oidc_rejects_foreign_signature_and_hs256(oidc_app, make_client):
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    hs = jwt.encode({"iss": ISSUER, "aud": AUDIENCE, "sub": "x", "exp": int(time.time()) + 60},
                    "secret-secret-secret-secret-secret", algorithm="HS256")
    async with make_client(oidc_app) as c:
        r1 = await c.get("/v1/me", headers={"Authorization": f"Bearer {make_token(other)}"})
        r2 = await c.get("/v1/me", headers={"Authorization": f"Bearer {hs}"})
    assert (r1.status_code, r2.status_code) == (401, 401)


async def test_oidc_ignores_client_supplied_dev_headers(oidc_app, make_client, keypair):
    headers = {
        "Authorization": f"Bearer {make_token(keypair)}",
        "X-Dev-User": "root@corp.com",
        "X-Dev-Groups": "rag-admins",
    }
    async with make_client(oidc_app) as c:
        me = (await c.get("/v1/me", headers=headers)).json()
        denied = await c.get("/v1/admin/failures", headers=headers)
        no_token = await c.get("/v1/me", headers={"X-Dev-User": "root@corp.com"})
    assert me["id"] == "user-42" and me["is_admin"] is False
    assert denied.status_code == 403
    assert no_token.status_code == 401


async def test_oidc_admin_via_group_string_claim(oidc_app, make_client, keypair):
    token = make_token(keypair, groups="devs rag-admins")
    async with make_client(oidc_app) as c:
        me = (await c.get("/v1/me", headers={"Authorization": f"Bearer {token}"})).json()
    assert me["is_admin"] is True and me["groups"] == ["devs", "rag-admins"]


async def test_oidc_custom_claims(settings, services, rag, pipeline, keypair, make_client):
    settings.auth.mode = "oidc"
    settings.auth.issuer, settings.auth.audience = ISSUER, AUDIENCE
    settings.auth.user_id_claim = "email"
    settings.auth.groups_claim = "realm_access.roles"
    app = create_app(settings, services=services, rag=rag, pipeline=pipeline)

    async def resolver(token):
        return keypair.public_key()

    app.state.oidc = OIDCValidator(settings.auth, key_resolver=resolver)
    token = make_token(keypair, realm_access={"roles": ["a", "rag-admins"]})
    async with make_client(app) as c:
        me = (await c.get("/v1/me", headers={"Authorization": f"Bearer {token}"})).json()
    assert me["id"] == "u@corp.com" and me["groups"] == ["a", "rag-admins"] and me["is_admin"]


def test_oidc_config_requires_issuer_and_audience(settings):
    settings.auth.mode = "oidc"
    with pytest.raises(ConfigError, match="auth.issuer"):
        validate_auth_config(settings)
    settings.auth.issuer = ISSUER
    with pytest.raises(ConfigError, match="auth.audience"):
        validate_auth_config(settings)
    settings.auth.audience = AUDIENCE
    validate_auth_config(settings)


async def test_docs_only_in_dev_mode(client, oidc_app, make_client):
    assert (await client.get("/openapi.json")).status_code == 200
    async with make_client(oidc_app) as c:
        assert (await c.get("/openapi.json")).status_code == 404
