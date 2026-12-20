#!/usr/bin/env bash
#
# Bootstrap script for the ActualPlate vision inference service.
#
# Runs on a GPU host with a compatible PyTorch/CUDA environment.
#
# Usage:
#     bash bootstrap.sh              start uvicorn only
#     bash bootstrap.sh --tunnel     start uvicorn + Cloudflare tunnel
#
# Environment overrides:
#     REPO_DIR        default /content/ActualPlate
#     VISION_PORT     default 8000 (consumed by server.py)
#

set -euo pipefail

REPO_DIR="${REPO_DIR:-/content/ActualPlate}"

TUNNEL="false"
if [[ "${1:-}" == "--tunnel" ]]; then
    TUNNEL="true"
fi

echo "============================================================"
echo "ActualPlate inference service — bootstrap"
echo "============================================================"
echo "REPO_DIR:       $REPO_DIR"
echo "TUNNEL:         $TUNNEL"
echo "============================================================"
echo

# ------------------------------------------------------------
# 1. Install the service runtime and pinned MoGe V2 source.
# ------------------------------------------------------------

echo "[1/3] Installing Vision Service runtime dependencies."
python -m pip install -r "$REPO_DIR/vision_service/requirements.txt"

echo "[2/3] Installing the pinned MoGe V2 source without its
       unrelated MoGe V3/demo dependency set."
python -m pip install --no-deps "git+https://github.com/microsoft/MoGe.git@7ff472ddecc2f05fa2efc5396337b3e0de5f7247"

echo "[3/3] Checking dependency consistency and required imports."
python -m pip check
export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
python -m vision_service.dependency_smoke_test

echo
echo "Vision Service dependency checks passed."
echo

# ------------------------------------------------------------
# Launch the service.
# ------------------------------------------------------------

echo "Starting the Vision Service."
export REPO_DIR
export TUNNEL

python -c "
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
