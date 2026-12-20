"""Build and install the pinned MoGe V2 runtime package.

The upstream MoGe distribution metadata also declares demo and newer-model
dependencies that this service does not use. We package the pinned upstream
source under a service-owned distribution name, preserve its license, and
keep the actual runtime dependency contract in vision_service/requirements.txt.
No upstream model source files are modified.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


MOGE_REPOSITORY = "https://github.com/microsoft/MoGe.git"
MOGE_SOURCE_COMMIT = "7ff472ddecc2f05fa2efc5396337b3e0de5f7247"
MOGE_DISTRIBUTION = "actualplate-moge-v2-runtime"
MOGE_VERSION = "2.0.0+actualplate.7ff472d"


def _run(command: list[str], *, cwd: Path | None = None) -> None:
    """Run one installation step and stop immediately on failure."""
    subprocess.run(command, cwd=cwd, check=True)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="actualplate-moge-v2-") as temporary:
        temporary_path = Path(temporary)
        source_path = temporary_path / "upstream"
        package_path = temporary_path / "runtime-package"

        _run(["git", "init", "--quiet", str(source_path)])
        _run(
            ["git", "remote", "add", "origin", MOGE_REPOSITORY],
            cwd=source_path,
        )
        _run(
            [
                "git",
                "fetch",
                "--quiet",
                "--depth",
                "1",
                "--filter=blob:none",
                "origin",
                MOGE_SOURCE_COMMIT,
            ],
            cwd=source_path,
        )
        _run(
            ["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"],
            cwd=source_path,
        )

        upstream_package = source_path / "moge"
        if not (upstream_package / "model" / "v2.py").is_file():
            raise RuntimeError(
                f"Pinned MoGe source does not contain model/v2.py: "
                f"{MOGE_SOURCE_COMMIT}"
            )

        shutil.copytree(
            upstream_package,
            package_path / "moge",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        shutil.copy2(source_path / "LICENSE", package_path / "LICENSE")

        (package_path / "pyproject.toml").write_text(
            """[build-system]
requires = ["setuptools>=77.0.3", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "actualplate-moge-v2-runtime"
version = "2.0.0+actualplate.7ff472d"
description = "Pinned MoGe V2 source package for the ActualPlate Vision Service"
requires-python = ">=3.11"
license-files = ["LICENSE"]

[tool.setuptools.packages.find]
where = ["."]
include = ["moge*"]
""",
            encoding="utf-8",
        )

        # Remove a previously installed upstream "moge" distribution so its
        # unrelated Requires-Dist metadata cannot remain in the environment.
        _run(
            [sys.executable, "-m", "pip", "uninstall", "--yes", "moge"]
        )
        _run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                str(package_path),
            ]
        )

    print(
        f"Installed {MOGE_DISTRIBUTION}=={MOGE_VERSION} "
        f"from microsoft/MoGe@{MOGE_SOURCE_COMMIT}."
    )
    print(
        "Runtime dependencies remain centrally managed by "
        "vision_service/requirements.txt."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
