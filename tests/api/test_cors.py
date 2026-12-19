from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app, get_cors_allowed_origins


ALLOWED_ORIGIN = "https://frontend.example"


def test_cors_origins_are_empty_when_environment_variable_is_unset(monkeypatch):
    monkeypatch.delenv("BACKEND_CORS_ORIGINS", raising=False)

    assert get_cors_allowed_origins() == []


def test_cors_origins_are_empty_when_environment_variable_is_blank(monkeypatch):
    monkeypatch.setenv("BACKEND_CORS_ORIGINS", "  ,  ")

    assert get_cors_allowed_origins() == []


def test_cors_origins_are_parsed_and_deduplicated(monkeypatch):
    monkeypatch.setenv(
        "BACKEND_CORS_ORIGINS",
        "https://actualplate.tech, https://www.actualplate.tech, https://actualplate.tech/",
    )

    assert get_cors_allowed_origins() == [
        "https://actualplate.tech",
        "https://www.actualplate.tech",
    ]


def test_cors_origins_reject_paths_and_non_http_schemes(monkeypatch):
    monkeypatch.setenv("BACKEND_CORS_ORIGINS", "https://frontend.example/app")

    with pytest.raises(ValueError, match="HTTP\\(S\\) origins"):
        get_cors_allowed_origins()


def test_cors_origins_reject_wildcard(monkeypatch):
    monkeypatch.setenv("BACKEND_CORS_ORIGINS", "*")

    with pytest.raises(ValueError, match="wildcard origins are not allowed"):
        get_cors_allowed_origins()


def test_cors_preflight_allows_configured_origin():
    client = TestClient(create_app(cors_origins=[ALLOWED_ORIGIN]))

    response = client.options(
        "/upload-image",
        headers={
            "Origin": ALLOWED_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == ALLOWED_ORIGIN
    assert "POST" in response.headers["access-control-allow-methods"]


def test_cors_preflight_rejects_unconfigured_origin():
    client = TestClient(create_app(cors_origins=[ALLOWED_ORIGIN]))

    response = client.options(
        "/upload-image",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


def test_cors_preflight_rejects_all_origins_when_not_configured(monkeypatch):
    monkeypatch.delenv("BACKEND_CORS_ORIGINS", raising=False)
    client = TestClient(create_app())

    response = client.options(
        "/upload-image",
        headers={
            "Origin": ALLOWED_ORIGIN,
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


def test_cors_headers_are_added_to_normal_error_responses():
    client = TestClient(create_app(cors_origins=[ALLOWED_ORIGIN]))

    response = client.post(
        "/upload-image",
        files={"file": ("document.pdf", b"not-an-image", "application/pdf")},
        headers={"Origin": ALLOWED_ORIGIN},
    )

    assert response.status_code == 400
    assert response.headers["access-control-allow-origin"] == ALLOWED_ORIGIN


def test_cors_headers_are_added_to_server_error_responses():
    client = TestClient(
        create_app(cors_origins=[ALLOWED_ORIGIN]),
        raise_server_exceptions=False,
    )

    with patch(
        "backend.app.modules.food_analysis.service.process_image",
        side_effect=RuntimeError("injected test failure"),
    ):
        response = client.post(
            "/upload-image",
            files={"file": ("image.jpg", b"image-bytes", "image/jpeg")},
            headers={"Origin": ALLOWED_ORIGIN},
        )

    assert response.status_code == 500
    assert response.headers["access-control-allow-origin"] == ALLOWED_ORIGIN
