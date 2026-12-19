from fastapi.testclient import TestClient

from backend.app.main import create_app


def test_liveness_endpoint_reports_alive():
    client = TestClient(create_app(cors_origins=[]))

    response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_readiness_is_unavailable_before_startup_and_after_shutdown():
    app = create_app(cors_origins=[])
    client = TestClient(app)

    before_startup = client.get("/health/ready")

    assert before_startup.status_code == 503
    assert before_startup.json() == {"detail": "Service Unavailable"}

    with TestClient(app) as lifespan_client:
        during_startup = lifespan_client.get("/health/ready")

    assert during_startup.status_code == 200
    assert during_startup.json() == {"status": "ready"}

    after_shutdown = TestClient(app).get("/health/ready")

    assert after_shutdown.status_code == 503
    assert after_shutdown.json() == {"detail": "Service Unavailable"}
