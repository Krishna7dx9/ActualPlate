param(
    [switch]$SkipMoGe
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $RepoRoot

$Python = Join-Path $RepoRoot "vision_service/.venv/Scripts/python.exe"
if (-not (Test-Path $Python)) {
    py -3.11 -m venv (Join-Path $RepoRoot "vision_service/.venv")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$env:VISION_TORCH_INDEX_URL = "https://download.pytorch.org/whl/cpu"
$env:SAM2_BUILD_CUDA = "0"
$env:SAM2_BUILD_ALLOW_ERRORS = "0"
$env:VISION_REQUIRE_CUDA = "0"
$env:VISION_API_TOKEN = "local-dependency-smoke-test-token"
$env:RUN_VISION_DEPENDENCY_SMOKE = "1"

& $Python -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python -m scripts.vision_service.install_dependencies
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not $SkipMoGe) {
    & $Python scripts/install_moge_v2_runtime.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

& $Python -m pip check
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python -m unittest tests.integration.vision.test_dependency_smoke -v
exit $LASTEXITCODE
