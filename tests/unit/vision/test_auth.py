import os
import subprocess
import sys
from pathlib import Path

import pytest

from vision_service.modules.food_analysis import auth
from vision_service.modules.food_analysis.auth import (
    VisionAuthenticationError,
    check_auth,
)


def test_auth_accepts_the_configured_token():
    check_auth("test-token")


def test_auth_rejects_a_missing_token():
    with pytest.raises(VisionAuthenticationError, match="Missing API token"):
        check_auth(None)


@pytest.mark.parametrize("provided_token", ["", " ", "\t"])
def test_auth_rejects_blank_tokens(provided_token):
    with pytest.raises(VisionAuthenticationError, match="Missing API token"):
        check_auth(provided_token)


def test_auth_rejects_an_incorrect_token_without_echoing_it():
    supplied_token = "incorrect-sensitive-token"

    with pytest.raises(VisionAuthenticationError) as exc_info:
        check_auth(supplied_token)

    assert str(exc_info.value) == "Invalid API token."
    assert supplied_token not in str(exc_info.value)
    assert "test-token" not in str(exc_info.value)


def test_auth_uses_constant_time_token_comparison(monkeypatch):
    comparisons = []

    def compare_digest(candidate, configured):
        comparisons.append((candidate, configured))
        return True

    monkeypatch.setattr(auth.secrets, "compare_digest", compare_digest)

    check_auth("test-token")

    assert comparisons == [(b"test-token", b"test-token")]


def test_vision_service_configuration_fails_when_token_is_missing():
    environment = os.environ.copy()
    environment.pop("VISION_API_TOKEN", None)
    repository_root = Path(__file__).resolve().parents[3]

    result = subprocess.run(
        [sys.executable, "-c", "import vision_service.config"],
        cwd=repository_root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "Required environment variable VISION_API_TOKEN is not configured." in (
        result.stderr
    )
