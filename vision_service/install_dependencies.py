"""Install the Vision Service stack into the interpreter running this module."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = Path(__file__).with_name("requirements.txt")
ALLOWED_TORCH_BUILDS = {"cpu", "cu126", "cu130", "cu132"}
EXPECTED_SAM2_REPOSITORY = "https://github.com/facebookresearch/sam2.git"


@dataclass(frozen=True)
class RuntimeDependencyContract:
    torch_version: str
    torchvision_version: str
    sam2_requirement: str
    sam2_commit: str


def read_runtime_dependency_contract(
    manifest: Path = REQUIREMENTS,
) -> RuntimeDependencyContract:
    """Read exact PyTorch pins and immutable Meta SAM2 source from the manifest."""
    versions: dict[str, str] = {}
    sam2_requirement: str | None = None

    for raw_line in manifest.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("sam-2 @ "):
            if sam2_requirement is not None:
                raise ValueError("Vision manifest contains multiple SAM-2 sources.")
            sam2_requirement = line
            continue

        match = re.fullmatch(r"(torch|torchvision)==([0-9]+(?:\.[0-9]+){2})", line)
        if match:
            name, version = match.groups()
            if name in versions:
                raise ValueError(f"Vision manifest pins {name} more than once.")
            versions[name] = version

    if set(versions) != {"torch", "torchvision"}:
        raise ValueError("Vision manifest must exactly pin torch and torchvision.")
    if sam2_requirement is None:
        raise ValueError("Vision manifest must install SAM-2 from the official Meta repository.")

    source_match = re.fullmatch(
        r"SAM-2 @ git\+" + re.escape(EXPECTED_SAM2_REPOSITORY) + r"@([0-9a-f]{40})",
        sam2_requirement,
        flags=re.IGNORECASE,
    )
    if source_match is None:
        raise ValueError(
            "SAM-2 must use the official facebookresearch/sam2 Git repository "
            "at an immutable 40-character commit."
        )

    return RuntimeDependencyContract(
        torch_version=versions["torch"],
        torchvision_version=versions["torchvision"],
        sam2_requirement=sam2_requirement,
        sam2_commit=source_match.group(1),
    )


def resolve_torch_index_url(value: str | None = None) -> str:
    """Allow only official PyTorch wheel indexes with supported build tags."""
    raw_value = (value or os.environ.get("VISION_TORCH_INDEX_URL") or "").strip()
    if not raw_value:
        raw_value = "https://download.pytorch.org/whl/cu126"

    prefix = "https://download.pytorch.org/whl/"
    if not raw_value.startswith(prefix):
        raise ValueError("VISION_TORCH_INDEX_URL must use the official PyTorch wheel index.")
    build = raw_value.removeprefix(prefix).rstrip("/")
    if build not in ALLOWED_TORCH_BUILDS:
        raise ValueError(
            "VISION_TORCH_INDEX_URL build must be one of: "
            + ", ".join(sorted(ALLOWED_TORCH_BUILDS))
        )
    return prefix + build


def _run(command: list[str], *, env: dict[str, str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def main() -> int:
    if sys.version_info < (3, 11) or sys.version_info >= (3, 13):
        raise RuntimeError(
            "Vision Service supports Python >=3.11,<3.13; "
            f"current interpreter is {sys.version.split()[0]}."
        )

    contract = read_runtime_dependency_contract()
    torch_index_url = resolve_torch_index_url()

    env = os.environ.copy()
    # SAM2's custom CUDA extension is optional for the predictor inference path.
    # Set SAM2_BUILD_CUDA=1 explicitly on a host with a matching nvcc toolkit.
    env.setdefault("SAM2_BUILD_CUDA", "0")
    env.setdefault("SAM2_BUILD_ALLOW_ERRORS", "0")

    python = sys.executable
    _run(
        [python, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"],
        env=env,
    )
    _run(
        [
            python,
            "-m",
            "pip",
            "install",
            "--index-url",
            torch_index_url,
            f"torch=={contract.torch_version}",
            f"torchvision=={contract.torchvision_version}",
        ],
        env=env,
    )
    # Meta's setup.py imports torch to configure its optional CUDA extension.
    # Install the full manifest without build isolation so SAM2 builds against
    # the already-pinned torch wheel instead of downloading a second build copy.
    _run(
        [
            python,
            "-m",
            "pip",
            "install",
            "--no-build-isolation",
            "--requirement",
            str(REQUIREMENTS),
        ],
        env=env,
    )

    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch index: {torch_index_url}")
    print(f"PyTorch pair: {contract.torch_version} / {contract.torchvision_version}")
    print(f"Meta SAM2 commit: {contract.sam2_commit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
