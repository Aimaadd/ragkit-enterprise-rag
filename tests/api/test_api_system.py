from __future__ import annotations

from types import SimpleNamespace

from ragkit.api import _compat
from ragkit.api.app import create_app


async def test_health_and_ready(client, services):
    assert (await client.get("/healthz")).json() == {"status": "ok"}
    ready = await client.get("/readyz")
    assert ready.status_code == 200 and ready.json()["status"] == "ready"
    services.health_result["Index"] = False
    degraded = await client.get("/readyz")
    assert degraded.status_code == 503
    assert degraded.json()["checks"] == {"Store": True, "Index": False}


async def test_metrics_endpoint(client, monkeypatch):
    monkeypatch.setattr(_compat, "_metrics", None)
    assert (await client.get("/metrics")).status_code == 503
    fake = SimpleNamespace(render_latest=lambda: (b"ragkit_up 1\n", "text/plain; version=0.0.4"))
    monkeypatch.setattr(_compat, "_metrics", fake)
    r = await client.get("/metrics")
    assert r.status_code == 200 and r.content == b"ragkit_up 1\n"


async def test_metrics_can_be_disabled(settings, services, rag, pipeline, make_client):
    settings.observability.metrics_enabled = False
    app = create_app(settings, services=services, rag=rag, pipeline=pipeline)
    async with make_client(app) as c:
        assert (await c.get("/metrics")).status_code == 404


async def test_public_config_exposes_only_safe_settings(client, settings):
    body = (await client.get("/v1/config")).json()
    assert body["auth_mode"] == "dev" and body["dev_user"] == settings.auth.dev_user
    assert "issuer" not in body and "jwks_url" not in body
    assert body["disclaimer"].startswith("Les réponses peuvent contenir des erreurs")


async def test_public_config_hides_dev_identity_in_oidc(settings, services, rag, pipeline, make_client):
    settings.auth.mode = "oidc"
    settings.auth.issuer, settings.auth.audience = "https://idp", "aud"
    app = create_app(settings, services=services, rag=rag, pipeline=pipeline)
    async with make_client(app) as c:
        body = (await c.get("/v1/config")).json()
    assert body["auth_mode"] == "oidc" and "dev_user" not in body and "dev_groups" not in body


async def test_ui_served_with_hardening_headers(client):
    r = await client.get("/")
    assert r.status_code == 200 and "Les réponses peuvent contenir des erreurs" in r.text
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    for asset in ("/static/app.js", "/static/styles.css"):
        assert (await client.get(asset)).status_code == 200


async def test_ui_can_be_disabled(settings, services, rag, pipeline, make_client):
    settings.api.ui_enabled = False
    app = create_app(settings, services=services, rag=rag, pipeline=pipeline)
    async with make_client(app) as c:
        assert (await c.get("/")).status_code == 404
        assert (await c.get("/static/app.js")).status_code == 404


async def test_request_id_roundtrip_and_json_404(client):
    r = await client.get("/v1/nope", headers={"X-Request-ID": "trace-abcdef123"})
    assert r.status_code == 404
    assert r.headers["x-request-id"] == "trace-abcdef123"
    assert r.json()["error"]["request_id"] == "trace-abcdef123"
    generated = await client.get("/healthz", headers={"X-Request-ID": "bad id with spaces!"})
    assert generated.headers["x-request-id"] != "bad id with spaces!"
    assert len(generated.headers["x-request-id"]) == 32


async def test_validation_errors_do_not_echo_input(client, hdr):
    r = await client.post("/v1/feedback", json={"message_id": "not-a-uuid-SECRETVALUE"}, headers=hdr.alice)
    assert r.status_code == 422
    assert "SECRETVALUE" not in r.text
    assert r.json()["error"]["details"][0]["loc"]


async def test_cors_preflight_allows_configured_origin_only(client):
    ok = await client.options(
        "/v1/chat",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST",
                 "Access-Control-Request-Headers": "authorization,content-type"},
    )
    assert ok.headers["access-control-allow-origin"] == "http://localhost:3000"
    bad = await client.options(
        "/v1/chat",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in bad.headers


async def test_lifespan_builds_and_closes_services(settings, services, monkeypatch):
    """Without injected services the app builds them in the lifespan and closes them."""
    import ragkit.app.container as container

    built = []

    async def fake_build(s):
        built.append(s)
        return services

    from ragkit.api import deps

    monkeypatch.setattr(container, "build_services", fake_build)
    monkeypatch.setattr(deps, "build_rag", lambda s: "rag")
    monkeypatch.setattr(deps, "build_pipeline", lambda s: "pipeline")
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        assert app.state.services is services and built == [settings]
        assert (app.state.rag, app.state.pipeline) == ("rag", "pipeline")
    assert services.closed is True


async def test_injected_services_are_not_closed(app, services):
    async with app.router.lifespan_context(app):
        pass
    assert services.closed is False
