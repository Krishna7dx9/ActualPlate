#!/usr/bin/env bash
#
# Configurable Linux notebook bootstrap for Google Colab and Kaggle.
#
# Examples:
#   bash scripts/vision_service/bootstrap.sh --repo-dir /content/ActualPlate --tunnel
#   bash scripts/vision_service/bootstrap.sh --repo-dir /kaggle/working/ActualPlate --tunnel
#   bash scripts/vision_service/bootstrap.sh --repo-dir "$PWD" --skip-install
#
# The selected interpreter must be Python 3.11, 3.12 or 3.13.

set -euo pipefail

usage() {
    cat <<'USAGE'
Usage:
  bootstrap.sh --repo-dir PATH [--python PATH] [--venv PATH] [--tunnel] [--skip-install]

Options:
  --repo-dir PATH   Explicit repository root. May also be supplied via REPO_DIR.
  --python PATH     Use an existing Python 3.11/3.12/3.13 interpreter directly.
                    May also be supplied via VISION_PYTHON.
  --venv PATH       Virtual environment path when --python is not supplied.
                    Defaults to REPO_DIR/vision_service/.venv.
  --tunnel          Expose the local API through an installed Cloudflare binary.
  --skip-install    Skip package installation; still run pip check and smoke tests.
  -h, --help        Show this help.
USAGE
}

CLI_REPO_DIR=""
CLI_PYTHON=""
CLI_VENV=""
ENABLE_TUNNEL=0
SKIP_INSTALL=0

while (($# > 0)); do
    case "$1" in
        --repo-dir)
            (($# >= 2)) || { echo "Missing value for --repo-dir." >&2; exit 2; }
            CLI_REPO_DIR="$2"
            shift 2
            ;;
        --python)
            (($# >= 2)) || { echo "Missing value for --python." >&2; exit 2; }
            CLI_PYTHON="$2"
            shift 2
            ;;
        --venv)
            (($# >= 2)) || { echo "Missing value for --venv." >&2; exit 2; }
            CLI_VENV="$2"
            shift 2
            ;;
        --tunnel)
            ENABLE_TUNNEL=1
            shift
            ;;
        --no-tunnel)
            ENABLE_TUNNEL=0
            shift
            ;;
        --skip-install)
            SKIP_INSTALL=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

REPO_DIR="${CLI_REPO_DIR:-${REPO_DIR:-}}"
if [[ -z "$REPO_DIR" ]]; then
    echo "Repository path is required. Pass --repo-dir or set REPO_DIR." >&2
    usage >&2
    exit 2
fi
if [[ ! -d "$REPO_DIR" ]]; then
    echo "Repository directory does not exist: $REPO_DIR" >&2
    exit 1
fi
REPO_DIR="$(cd "$REPO_DIR" && pwd -P)"

REQUIRED_PATHS=(
    "vision_service/__init__.py"
    "vision_service/main.py"
    "vision_service/requirements.txt"
    "scripts/vision_service/install_dependencies.py"
    "scripts/install_moge_v2_runtime.py"
    "scripts/vision_service/launch_colab.py"
    "tests/integration/vision/test_dependency_smoke.py"
)
for relative_path in "${REQUIRED_PATHS[@]}"; do
    if [[ ! -f "$REPO_DIR/$relative_path" ]]; then
        echo "Repository validation failed: missing $relative_path under $REPO_DIR." >&2
        exit 1
    fi
done

REQUIREMENTS="$REPO_DIR/vision_service/requirements.txt"
if [[ ! -s "$REQUIREMENTS" ]]; then
    echo "Vision Service requirements file is missing or empty: $REQUIREMENTS" >&2
    exit 1
fi
grep -Eq '^torch==[0-9]' "$REQUIREMENTS" || {
    echo "Vision requirements must pin torch." >&2
    exit 1
}
grep -Eq '^torchvision==[0-9]' "$REQUIREMENTS" || {
    echo "Vision requirements must pin torchvision." >&2
    exit 1
}
grep -Eq '^SAM-2 @ git\+https://github\.com/facebookresearch/sam2\.git@[0-9a-f]{40}$' "$REQUIREMENTS" || {
    echo "Vision requirements must pin SAM-2 to an immutable official Meta commit." >&2
    exit 1
}

if [[ -n "$CLI_PYTHON" ]]; then
    SELECTED_PYTHON="$CLI_PYTHON"
elif [[ -n "${VISION_PYTHON:-}" ]]; then
    SELECTED_PYTHON="$VISION_PYTHON"
else
    BASE_PYTHON="$(command -v python3.11 || command -v python3.12 || command -v python3.13 || command -v python3 || true)"
    if [[ -z "$BASE_PYTHON" ]]; then
        echo "Python 3.11/3.12/3.13 is required. Install it or pass --python." >&2
        exit 1
    fi
    VISION_VENV="${CLI_VENV:-${VISION_VENV:-$REPO_DIR/vision_service/.venv}}"
    if [[ "$VISION_VENV" != /* ]]; then
        VISION_VENV="$REPO_DIR/$VISION_VENV"
    fi
    if [[ ! -x "$VISION_VENV/bin/python" ]]; then
        if ! "$BASE_PYTHON" -c 'import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] < (3, 14) else 1)'; then
            echo "Cannot create Vision Service environment: $BASE_PYTHON must be Python 3.11, 3.12 or 3.13." >&2
            exit 1
        fi
        "$BASE_PYTHON" -m venv "$VISION_VENV"
    fi
    SELECTED_PYTHON="$VISION_VENV/bin/python"
fi

if [[ "$SELECTED_PYTHON" == */* ]]; then
    if [[ ! -x "$SELECTED_PYTHON" ]]; then
        echo "Selected Python interpreter is not executable: $SELECTED_PYTHON" >&2
        exit 1
    fi
    SELECTED_PYTHON="$(cd "$(dirname "$SELECTED_PYTHON")" && pwd -P)/$(basename "$SELECTED_PYTHON")"
else
    SELECTED_PYTHON="$(command -v "$SELECTED_PYTHON" || true)"
    if [[ -z "$SELECTED_PYTHON" ]]; then
        echo "Selected Python command could not be found." >&2
        exit 1
    fi
fi

cd "$REPO_DIR"
"$SELECTED_PYTHON" -c '
import sys
if not ((3, 11) <= sys.version_info[:2] < (3, 13)):
    raise SystemExit(
        "Vision Service requires Python 3.11, 3.12 or 3.13; found "
        + sys.version.split()[0]
    )
'

if [[ -z "${VISION_API_TOKEN:-}" ]]; then
    echo "VISION_API_TOKEN must be set before starting the Vision Service." >&2
    exit 1
fi

export REPO_DIR
export VISION_TORCH_INDEX_URL="${VISION_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}"
export SAM2_BUILD_CUDA="${SAM2_BUILD_CUDA:-0}"
export SAM2_BUILD_ALLOW_ERRORS="${SAM2_BUILD_ALLOW_ERRORS:-0}"
export VISION_REQUIRE_CUDA="${VISION_REQUIRE_CUDA:-1}"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

echo "============================================================"
echo "ActualPlate Vision Service bootstrap"
echo "Repository:       $REPO_DIR"
echo "Python:           $SELECTED_PYTHON"
echo "Requirements:     $REQUIREMENTS"
echo "PyTorch index:    $VISION_TORCH_INDEX_URL"
echo "SAM2 CUDA build:  $SAM2_BUILD_CUDA"
echo "Require CUDA:     $VISION_REQUIRE_CUDA"
if [[ "$ENABLE_TUNNEL" == 1 ]]; then
    echo "Cloudflare:       enabled"
else
    echo "Cloudflare:       disabled"
fi
echo "============================================================"

if [[ "$SKIP_INSTALL" == 0 ]]; then
    echo "[1/4] Install pinned Vision Service dependencies."
    "$SELECTED_PYTHON" -m scripts.vision_service.install_dependencies

    echo "[2/4] Install pinned MoGe V2 runtime."
    "$SELECTED_PYTHON" "$REPO_DIR/scripts/install_moge_v2_runtime.py"
else
    echo "[1/4] Package installation skipped by --skip-install."
    echo "[2/4] MoGe installation skipped by --skip-install."
fi

echo "[3/4] Verify package consistency, imports and native operations."
"$SELECTED_PYTHON" -m pip check
RUN_VISION_DEPENDENCY_SMOKE=1 \
    "$SELECTED_PYTHON" -m unittest tests.integration.vision.test_dependency_smoke -v

echo "[4/4] Start Vision Service with the same interpreter."
LAUNCH_ARGS=(
    --host "${VISION_HOST:-0.0.0.0}"
    --port "${VISION_PORT:-8000}"
)
if [[ "$ENABLE_TUNNEL" == 1 ]]; then
    LAUNCH_ARGS+=(--tunnel)
fi

exec "$SELECTED_PYTHON" "$REPO_DIR/scripts/vision_service/launch_colab.py" "${LAUNCH_ARGS[@]}"
