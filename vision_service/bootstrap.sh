#!/usr/bin/env bash
#
# Linux GPU-host bootstrap for the ActualPlate Vision Service.
# VISION_PYTHON can point to an existing Python 3.11 environment.
# Otherwise vision_service/.venv is created and used for every install/check/run.

set -euo pipefail

REPO_DIR="${REPO_DIR:-/content/ActualPlate}"
TUNNEL="${TUNNEL:-false}"
if [[ "${1:-}" == "--tunnel" ]]; then
    TUNNEL="true"
fi
VISION_VENV="${VISION_VENV:-$REPO_DIR/vision_service/.venv}"
VISION_PYTHON="${VISION_PYTHON:-}"

if [[ -z "$VISION_PYTHON" ]]; then
    if [[ ! -x "$VISION_VENV/bin/python" ]]; then
        BASE_PYTHON="$(command -v python3.11 || command -v python3 || true)"
        if [[ -z "$BASE_PYTHON" ]]; then
            echo "Python 3.11 is required to create the Vision Service environment." >&2
            exit 1
        fi
        "$BASE_PYTHON" -m venv "$VISION_VENV"
    fi
    VISION_PYTHON="$VISION_VENV/bin/python"
fi

if [[ ! -x "$VISION_PYTHON" ]]; then
    echo "VISION_PYTHON is not executable: $VISION_PYTHON" >&2
    exit 1
fi

"$VISION_PYTHON" -c "import sys; assert (3, 11) <= sys.version_info[:2] < (3, 13), sys.version"
export VISION_TORCH_INDEX_URL="${VISION_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}"
export SAM2_BUILD_CUDA="${SAM2_BUILD_CUDA:-0}"
export SAM2_BUILD_ALLOW_ERRORS="${SAM2_BUILD_ALLOW_ERRORS:-0}"
export VISION_REQUIRE_CUDA="${VISION_REQUIRE_CUDA:-1}"
export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export REPO_DIR
export TUNNEL

echo "============================================================"
echo "ActualPlate Vision Service bootstrap"
echo "Repository:       $REPO_DIR"
echo "Python:           $VISION_PYTHON"
echo "PyTorch index:    $VISION_TORCH_INDEX_URL"
echo "SAM2 CUDA build:  $SAM2_BUILD_CUDA"
echo "Require CUDA:     $VISION_REQUIRE_CUDA"
echo "============================================================"

echo "[1/4] Install pinned Vision Service dependencies."
"$VISION_PYTHON" -m vision_service.install_dependencies

echo "[2/4] Install pinned MoGe V2 runtime."
"$VISION_PYTHON" "$REPO_DIR/scripts/install_moge_v2_runtime.py"

echo "[3/4] Verify package consistency, imports and native operations."
"$VISION_PYTHON" -m pip check
RUN_VISION_DEPENDENCY_SMOKE=1 "$VISION_PYTHON" -m unittest tests.integration.vision.test_dependency_smoke -v

echo "[4/4] Start Vision Service using the same interpreter."
"$VISION_PYTHON" -c "
import os, sys, time
sys.path.insert(0, os.environ['REPO_DIR'])
from vision_service.server import launch

tunnel = os.environ.get('TUNNEL', 'false').lower() == 'true'
public_url = launch(tunnel=tunnel)

if public_url:
    print()
    print('Service is running at: %s' % public_url)
else:
    print()
    print('Service is running on port %s.' % os.environ.get('VISION_PORT', '8000'))

print('The cell will stay open until you stop it.')
sys.stdout.flush()

while True:
    time.sleep(60)
"
