"""Launch the Vision Service as an owned Uvicorn child process.

Deployment orchestration stays outside the FastAPI application package. This
launcher targets Linux notebook runtimes such as Google Colab and Kaggle.
"""

from __future__ import annotations

import argparse
from collections import deque
import math
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Sequence
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


REPO_ROOT = Path(__file__).resolve().parents[2]
CLOUDFLARE_URL_PATTERN = re.compile(r"https://[a-zA-Z0-9.-]+\.trycloudflare\.com")


class LaunchError(RuntimeError):
    """Raised when the API or optional tunnel cannot become healthy."""


def _port_number(value: str) -> int:
    try:
        port = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("port must be an integer.") from exc
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535.")
    return port


def _positive_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("timeout must be a number.") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("timeout must be a finite number greater than zero.")
    return seconds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run ActualPlate Vision Service and optionally expose it using Cloudflare."
    )
    parser.add_argument("--host", default=os.environ.get("VISION_HOST", "0.0.0.0"))
    parser.add_argument(
        "--port",
        type=_port_number,
        default=os.environ.get("VISION_PORT", "8000"),
    )
    parser.add_argument("--tunnel", action="store_true")
    parser.add_argument("--cloudflared-bin", default=os.environ.get("CLOUDFLARED_BIN"))
    parser.add_argument("--startup-timeout", type=_positive_seconds, default=45.0)
    parser.add_argument("--tunnel-timeout", type=_positive_seconds, default=90.0)
    parser.add_argument("--shutdown-timeout", type=_positive_seconds, default=10.0)
    return parser


def _build_uvicorn_command(python: str, host: str, port: int) -> list[str]:
    """Build the child command with the launcher's selected interpreter."""
    return [
        python,
        "-m",
        "uvicorn",
        "vision_service.main:app",
        "--host",
        host,
        "--port",
        str(port),
        "--log-level",
        "info",
    ]


def _port_is_available(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        try:
            server.bind((host, port))
        except OSError:
            return False
    return True


def _ensure_port_available(host: str, port: int) -> None:
    if not _port_is_available(host, port):
        raise LaunchError(
            f"{host}:{port} is already in use. The launcher will not terminate "
            "an unknown process; choose another VISION_PORT or stop the process you own."
        )


def _read_process_arguments(pid: int) -> list[str]:
    """Read Linux procfs arguments for the exact child created by Popen."""
    command_path = Path("/proc") / str(pid) / "cmdline"
    try:
        raw = command_path.read_bytes()
    except OSError as exc:
        raise LaunchError(
            f"Cannot verify Uvicorn child PID {pid} through Linux /proc."
        ) from exc
    return [
        part.decode("utf-8", errors="replace")
        for part in raw.split(b"\0")
        if part
    ]


def _is_expected_uvicorn_command(arguments: Sequence[str]) -> bool:
    try:
        module_index = arguments.index("-m")
    except ValueError:
        return False
    return (
        module_index + 2 < len(arguments)
        and arguments[module_index + 1] == "uvicorn"
        and "vision_service.main:app" in arguments
    )


def _verify_uvicorn_child(process: subprocess.Popen) -> None:
    return_code = process.poll()
    if return_code is not None:
        raise LaunchError(
            f"Uvicorn child PID {process.pid} exited during startup with status {return_code}."
        )
    if not _is_expected_uvicorn_command(_read_process_arguments(process.pid)):
        raise LaunchError(
            f"Child PID {process.pid} is not running the expected "
            "vision_service.main:app Uvicorn command."
        )


def _verify_cloudflared_child(process: subprocess.Popen[str], *, port: int) -> None:
    """Verify the tracked child is the expected Cloudflare tunnel command."""
    return_code = process.poll()
    if return_code is not None:
        raise LaunchError(
            f"cloudflared child PID {process.pid} exited with status {return_code}."
        )
    arguments = _read_process_arguments(process.pid)
    expected_endpoint = f"http://127.0.0.1:{port}"
    if (
        len(arguments) < 4
        or Path(arguments[0]).resolve() != Path(process.args[0]).resolve()
        or arguments[1:4] != ["tunnel", "--url", expected_endpoint]
    ):
        raise LaunchError(
            f"Child PID {process.pid} is not running the expected Cloudflare tunnel command."
        )


def _health_status(url: str, timeout: float = 2.0) -> tuple[bool, str]:
    try:
        with urlopen(url, timeout=timeout) as response:
            status = response.getcode()
            return status == 200, f"HTTP {status}"
    except HTTPError as exc:
        return False, f"HTTP {exc.code}"
    except (URLError, TimeoutError, OSError) as exc:
        return False, str(exc)


def _wait_for_local_health(
    process: subprocess.Popen,
    *,
    port: int,
    timeout: float,
    stop_event: threading.Event,
) -> None:
    """Poll bounded liveness checks and verify that the owned child is alive."""
    health_url = f"http://127.0.0.1:{port}/health/live"
    deadline = time.monotonic() + timeout
    last_error = "the endpoint did not respond"
    while time.monotonic() < deadline:
        if stop_event.is_set():
            raise LaunchError("Startup was interrupted by a shutdown signal.")
        _verify_uvicorn_child(process)
        ready, detail = _health_status(health_url)
        if ready:
            _verify_uvicorn_child(process)
            print(f"Vision Service is live at {health_url}.", flush=True)
            return
        last_error = detail
        stop_event.wait(min(0.5, max(0.0, deadline - time.monotonic())))
    raise LaunchError(
        f"Vision Service did not become healthy within {timeout:g}s at {health_url}. "
        f"Last health-check result: {last_error}. Review Uvicorn output above."
    )


def _resolve_cloudflared(value: str | None) -> str:
    candidate = (value or "").strip()
    if not candidate:
        candidate = shutil.which("cloudflared") or ""
    elif not (os.path.isfile(candidate) and os.access(candidate, os.X_OK)):
        candidate = shutil.which(candidate) or ""
    if not candidate:
        raise LaunchError(
            "Cloudflare tunnelling was requested, but cloudflared was not found. "
            "Install the official Cloudflare binary or set CLOUDFLARED_BIN."
        )
    return str(Path(candidate).resolve())


def _read_cloudflared_output(stream, output_queue: queue.Queue[str | None]) -> None:
    try:
        for line in iter(stream.readline, ""):
            output_queue.put(line.rstrip())
    finally:
        output_queue.put(None)
        stream.close()


def _start_cloudflared(
    binary: str,
    *,
    port: int,
) -> tuple[subprocess.Popen[str], queue.Queue[str | None], deque[str]]:
    output_queue: queue.Queue[str | None] = queue.Queue()
    recent_output: deque[str] = deque(maxlen=40)
    try:
        process = subprocess.Popen(
            [binary, "tunnel", "--url", f"http://127.0.0.1:{port}"],
            cwd=REPO_ROOT,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            close_fds=True,
        )
    except OSError as exc:
        raise LaunchError(f"Could not start cloudflared: {exc}") from exc

    reader = threading.Thread(
        target=_read_cloudflared_output,
        args=(process.stdout, output_queue),
        name=f"cloudflared-output-{process.pid}",
        daemon=True,
    )
    reader.start()
    return process, output_queue, recent_output


def _wait_for_tunnel_url(
    process: subprocess.Popen[str],
    output_queue: queue.Queue[str | None],
    recent_output: deque[str],
    *,
    timeout: float,
    stop_event: threading.Event,
) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if stop_event.is_set():
            raise LaunchError("Tunnel startup was interrupted by a shutdown signal.")
        return_code = process.poll()
        if return_code is not None:
            details = "\n".join(recent_output) or "(no cloudflared output)"
            raise LaunchError(
                f"cloudflared exited with status {return_code} before publishing a URL. "
                f"Recent output:\n{details}"
            )
        try:
            line = output_queue.get(
                timeout=min(0.25, max(0.0, deadline - time.monotonic()))
            )
        except queue.Empty:
            continue
        if line is None:
            continue
        recent_output.append(line)
        print(f"[cloudflared] {line}", flush=True)
        match = CLOUDFLARE_URL_PATTERN.search(line)
        if match:
            return match.group(0).rstrip("/")
    details = "\n".join(recent_output) or "(no cloudflared output)"
    raise LaunchError(
        f"cloudflared did not publish a tunnel URL within {timeout:g}s. "
        f"Recent output:\n{details}"
    )


def _wait_for_tunnel_health(
    public_url: str,
    *,
    api_process: subprocess.Popen,
    tunnel_process: subprocess.Popen,
    port: int,
    timeout: float,
    stop_event: threading.Event,
) -> None:
    health_url = f"{public_url}/health/live"
    deadline = time.monotonic() + timeout
    last_error = "the endpoint did not respond"
    while time.monotonic() < deadline:
        if stop_event.is_set():
            raise LaunchError("Tunnel verification was interrupted by a shutdown signal.")
        _verify_uvicorn_child(api_process)
        _verify_cloudflared_child(tunnel_process, port=port)
        ready, detail = _health_status(health_url, timeout=5.0)
        if ready:
            print(f"Cloudflare tunnel is healthy: {public_url}", flush=True)
            return
        last_error = detail
        stop_event.wait(min(1.0, max(0.0, deadline - time.monotonic())))
    raise LaunchError(
        f"Cloudflare tunnel did not reach {health_url} within {timeout:g}s. "
        f"Last health-check result: {last_error}."
    )


def _terminate_process(process: subprocess.Popen | None, *, name: str, timeout: float) -> None:
    """Gracefully stop only the specific child process owned by this launcher."""
    if process is None or process.poll() is not None:
        return
    print(f"Stopping {name} (PID {process.pid})...", flush=True)
    try:
        process.terminate()
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"{name} did not stop within {timeout:g}s; killing owned PID.", flush=True)
        process.kill()
        process.wait(timeout=5)


def run(args: argparse.Namespace) -> int:
    stop_event = threading.Event()
    original_handlers: dict[int, object] = {}

    def request_shutdown(signum, _frame) -> None:
        print(f"Received signal {signum}; shutting down child processes.", flush=True)
        stop_event.set()

    for signum in (signal.SIGINT, signal.SIGTERM):
        original_handlers[signum] = signal.getsignal(signum)
        signal.signal(signum, request_shutdown)

    api_process = None
    tunnel_process = None
    try:
        cloudflared = _resolve_cloudflared(args.cloudflared_bin) if args.tunnel else None
        _ensure_port_available(args.host, args.port)

        environment = os.environ.copy()
        existing_pythonpath = environment.get("PYTHONPATH", "")
        environment["PYTHONPATH"] = (
            str(REPO_ROOT)
            if not existing_pythonpath
            else str(REPO_ROOT) + os.pathsep + existing_pythonpath
        )
        command = _build_uvicorn_command(sys.executable, args.host, args.port)
        print(f"Starting Vision Service on port {args.port}.", flush=True)
        try:
            api_process = subprocess.Popen(
                command,
                cwd=REPO_ROOT,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=None,
                stderr=None,
                close_fds=True,
            )
        except OSError as exc:
            raise LaunchError(f"Could not start Uvicorn with {sys.executable}: {exc}") from exc

        _verify_uvicorn_child(api_process)
        _wait_for_local_health(
            api_process,
            port=args.port,
            timeout=args.startup_timeout,
            stop_event=stop_event,
        )

        if cloudflared:
            tunnel_process, output_queue, recent_output = _start_cloudflared(
                cloudflared,
                port=args.port,
            )
            _verify_cloudflared_child(tunnel_process, port=args.port)
            public_url = _wait_for_tunnel_url(
                tunnel_process,
                output_queue,
                recent_output,
                timeout=args.tunnel_timeout,
                stop_event=stop_event,
            )
            _wait_for_tunnel_health(
                public_url,
                api_process=api_process,
                tunnel_process=tunnel_process,
                port=args.port,
                timeout=args.tunnel_timeout,
                stop_event=stop_event,
            )
            print("=" * 64, flush=True)
            print(f"VISION_INFERENCE_ENDPOINT={public_url}", flush=True)
            print("=" * 64, flush=True)

        print("Press Ctrl+C to stop the Vision Service.", flush=True)
        while not stop_event.wait(1.0):
            _verify_uvicorn_child(api_process)
            if tunnel_process is not None:
                _verify_cloudflared_child(tunnel_process, port=args.port)
        return 0
    except KeyboardInterrupt:
        print("Keyboard interrupt received; stopping Vision Service.", flush=True)
        return 130
    except LaunchError as exc:
        print(f"Vision Service launch failed: {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        _terminate_process(
            tunnel_process,
            name="Cloudflare tunnel",
            timeout=args.shutdown_timeout,
        )
        _terminate_process(
            api_process,
            name="Uvicorn",
            timeout=args.shutdown_timeout,
        )
        for signum, handler in original_handlers.items():
            signal.signal(signum, handler)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.host.strip():
        raise SystemExit("--host must not be empty.")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
