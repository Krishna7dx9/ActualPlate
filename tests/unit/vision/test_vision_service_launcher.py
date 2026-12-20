from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import threading

import pytest

from scripts.vision_service import launch_colab


def test_launcher_targets_the_final_fastapi_application_entrypoint():
    command = launch_colab._build_uvicorn_command("/venv/bin/python", "0.0.0.0", 8123)

    assert command[:4] == [
        "/venv/bin/python",
        "-m",
        "uvicorn",
        "vision_service.main:app",
    ]
    assert command[command.index("--port") + 1] == "8123"


@pytest.mark.parametrize("arguments", [
    ["--port", "0"],
    ["--port", "65536"],
    ["--port", "not-a-port"],
    ["--startup-timeout", "0"],
    ["--startup-timeout", "nan"],
    ["--tunnel-timeout", "inf"],
])
def test_launcher_rejects_invalid_cli_values(arguments):
    with pytest.raises(SystemExit):
        launch_colab.build_parser().parse_args(arguments)


def test_launcher_parses_supported_host_port_and_tunnel_arguments():
    args = launch_colab.build_parser().parse_args(
        ["--host", "127.0.0.1", "--port", "8123", "--tunnel"]
    )

    assert args.host == "127.0.0.1"
    assert args.port == 8123
    assert args.tunnel is True


def test_process_identity_requires_the_actual_vision_application():
    assert launch_colab._is_expected_uvicorn_command([
        "/venv/bin/python",
        "-m",
        "uvicorn",
        "vision_service.main:app",
        "--port",
        "8000",
    ])
    assert not launch_colab._is_expected_uvicorn_command([
        "/venv/bin/python",
        "-m",
        "uvicorn",
        "other_service.main:app",
        "--port",
        "8000",
    ])
    assert not launch_colab._is_expected_uvicorn_command([
        "/venv/bin/python",
        "some_other_script.py",
    ])


class _FakeProcess:
    def __init__(self, *, timeout: bool = False):
        self.pid = 43210
        self.returncode = None
        self.terminated = False
        self.killed = False
        self.timeout = timeout

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        if self.timeout and not self.killed:
            raise subprocess.TimeoutExpired("uvicorn", timeout)
        self.returncode = 0
        return 0

    def kill(self):
        self.killed = True


def test_cleanup_terminates_only_the_owned_child_process(capsys):
    process = _FakeProcess()

    launch_colab._terminate_process(process, name="Uvicorn", timeout=1)

    assert process.terminated is True
    assert process.killed is False
    assert process.returncode == 0
    assert "PID 43210" in capsys.readouterr().out


def test_cleanup_kills_owned_child_only_after_grace_period():
    process = _FakeProcess(timeout=True)

    launch_colab._terminate_process(process, name="Cloudflare tunnel", timeout=0.1)

    assert process.terminated is True
    assert process.killed is True
    assert process.returncode == 0


def test_launcher_refuses_an_occupied_port_without_killing_any_process(monkeypatch):
    monkeypatch.setattr(launch_colab, "_port_is_available", lambda _host, _port: False)

    with pytest.raises(launch_colab.LaunchError, match="will not terminate an unknown process"):
        launch_colab._ensure_port_available("0.0.0.0", 8000)


def test_cloudflared_process_identity_is_verified(monkeypatch):
    class _TunnelProcess:
        pid = 12345
        args = [
            "/usr/local/bin/cloudflared",
            "tunnel",
            "--url",
            "http://127.0.0.1:8000",
        ]

        @staticmethod
        def poll():
            return None

    monkeypatch.setattr(
        launch_colab,
        "_read_process_arguments",
        lambda _pid: _TunnelProcess.args,
    )
    launch_colab._verify_cloudflared_child(_TunnelProcess(), port=8000)

    monkeypatch.setattr(
        launch_colab,
        "_read_process_arguments",
        lambda _pid: ["/usr/bin/other-process", "--unrelated"],
    )
    with pytest.raises(launch_colab.LaunchError, match="expected Cloudflare tunnel"):
        launch_colab._verify_cloudflared_child(_TunnelProcess(), port=8000)


def test_bootstrap_help_and_invalid_arguments_exit_without_installing():
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("The notebook bootstrap is a Linux bash script.")

    root = Path(__file__).resolve().parents[3]
    script = root / "scripts" / "vision_service" / "bootstrap.sh"

    help_result = subprocess.run(
        [bash, str(script), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert help_result.returncode == 0
    assert "--repo-dir PATH" in help_result.stdout

    invalid_result = subprocess.run(
        [bash, str(script), "--not-a-valid-option"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert invalid_result.returncode == 2


def test_bootstrap_rejects_missing_repository_path_before_install():
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("The notebook bootstrap is a Linux bash script.")

    root = Path(__file__).resolve().parents[3]
    script = root / "scripts" / "vision_service" / "bootstrap.sh"

    result = subprocess.run(
        [bash, str(script), "--repo-dir", str(root / "missing-repository")],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "Repository directory does not exist" in result.stderr


def test_local_readiness_uses_bounded_health_polling(monkeypatch):
    process = _FakeProcess()
    monkeypatch.setattr(launch_colab, "_verify_uvicorn_child", lambda _process: None)
    monkeypatch.setattr(launch_colab, "_health_status", lambda _url: (True, "HTTP 200"))

    launch_colab._wait_for_local_health(
        process,
        port=8000,
        timeout=1,
        stop_event=threading.Event(),
    )


def test_runtime_launcher_files_live_outside_vision_service_package():
    root = Path(__file__).resolve().parents[3]

    assert (root / "scripts" / "vision_service" / "bootstrap.sh").is_file()
    assert (root / "scripts" / "vision_service" / "launch_colab.py").is_file()
    assert not (root / "vision_service" / "server.py").exists()
