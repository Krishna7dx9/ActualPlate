import pytest

from backend.app.config import get_vision_service_timeouts


def test_vision_service_timeouts_use_documented_defaults(monkeypatch):
    monkeypatch.delenv("VISION_SERVICE_CONNECT_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("VISION_SERVICE_READ_TIMEOUT_SECONDS", raising=False)

    assert get_vision_service_timeouts() == (5.0, 300.0)


def test_vision_service_timeouts_read_environment_configuration(monkeypatch):
    monkeypatch.setenv("VISION_SERVICE_CONNECT_TIMEOUT_SECONDS", "2.5")
    monkeypatch.setenv("VISION_SERVICE_READ_TIMEOUT_SECONDS", "45")

    assert get_vision_service_timeouts() == (2.5, 45.0)


@pytest.mark.parametrize("invalid_value", ["0", "-1", "nan", "inf", "invalid"])
@pytest.mark.parametrize(
    "setting",
    [
        "VISION_SERVICE_CONNECT_TIMEOUT_SECONDS",
        "VISION_SERVICE_READ_TIMEOUT_SECONDS",
    ],
)
def test_vision_service_timeouts_reject_invalid_values(
    monkeypatch,
    setting,
    invalid_value,
):
    monkeypatch.setenv(setting, invalid_value)

    with pytest.raises(ValueError, match=setting):
        get_vision_service_timeouts()
