# Vision Service runtime and dependency contract

## Supported environment

- Python 3.11, 3.12 and 3.13 are supported by the clean dependency installer and notebook deployment bootstrap.
- PyTorch 2.14.1 and TorchVision 0.29.1 are pinned as a matched pair.
- The default deployment wheel is CUDA 12.6 (cu126).
- Supported PyTorch wheel index selections are cu126, cu130, cu132, and cpu. Select a CUDA build only after confirming the NVIDIA driver on the target host.
- Transformers 5.27.1 is pinned for the GroundingDINO AutoProcessor / AutoModelForZeroShotObjectDetection implementation. Its declared huggingface-hub range is >=2.4.0,<3.0; the service pins huggingface-hub 2.8.0 because MoGe imports it directly.
- SAM 2 is installed from Meta's official facebookresearch/sam2 repository at the immutable commit in vision_service/requirements.txt.
- MoGe-2 is installed from the immutable Microsoft/MoGe source commit by scripts/install_moge_v2_runtime.py. The pinned utils3d_moge package is installed from its immutable Git commit.

The Backend root requirements.txt remains independent. Do not install the Vision Service model stack into the Backend interpreter.

## Install into a dedicated Linux environment

From the repository root:

    python3.11 -m venv vision_service/.venv
    source vision_service/.venv/bin/activate
    VISION_TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 python -m scripts.vision_service.install_dependencies
    python scripts/install_moge_v2_runtime.py
    python -m pip check
    RUN_VISION_DEPENDENCY_SMOKE=1 python -m unittest tests.integration.vision.test_dependency_smoke -v

The runtime dependency smoke test is stored under tests/integration/vision because it validates the installed environment, rather than implementing a Vision Service application feature. It is skipped during ordinary unit/API test collection and is enabled explicitly in the dependency CI job and deployment bootstrap.

scripts/vision_service/install_dependencies.py reads the exact torch/torchvision pins and SAM2 commit from the single Vision Service manifest. It installs the selected matching PyTorch wheels first, installs the pinned Meta source into the same environment, and then installs the remaining manifest. It accepts only the official PyTorch wheel indexes for cpu, cu126, cu130, and cu132.

The default CUDA wheel is cu126. Override VISION_TORCH_INDEX_URL only when the target driver's CUDA compatibility has been confirmed. Do not change torch and torchvision versions independently. Inspect the host driver with nvidia-smi and run the CUDA smoke checks after installation.

SAM2's custom CUDA extension is disabled by default (SAM2_BUILD_CUDA=0). Meta documents that this extension can be skipped, with some optional post-processing functionality limited. The SAM2 predictor path is exercised separately by verify_model_inference.py. To build the extension, set SAM2_BUILD_CUDA=1 on a host with a matching CUDA toolkit and nvcc; installation is configured to fail on build errors instead of silently continuing.

## Colab and Kaggle deployment bootstrap

Deployment tooling lives under `scripts/vision_service/`; the FastAPI application remains `vision_service/main.py`. The bootstrap requires an explicit repository location so it does not assume one notebook platform's filesystem layout.

Google Colab:

    bash scripts/vision_service/bootstrap.sh --repo-dir /content/ActualPlate --tunnel

Kaggle:

    bash scripts/vision_service/bootstrap.sh --repo-dir /kaggle/working/ActualPlate --tunnel

The same script accepts any repository root through `--repo-dir` or the `REPO_DIR` environment variable. It validates the repository marker files and `vision_service/requirements.txt` before installing anything. Pass `--python /path/to/python` or set `VISION_PYTHON` to select an existing interpreter. Otherwise it creates `vision_service/.venv` using Python 3.11, 3.12 or 3.13 found on PATH.

The bootstrap installs and verifies dependencies with the selected interpreter using `python -m pip`, then launches Uvicorn with that same interpreter. Set `VISION_API_TOKEN` before startup. GPU deployment defaults to `VISION_REQUIRE_CUDA=1`; set it to `0` only for intentional CPU debugging. Use `--skip-install` to reuse an already-installed environment while still running `pip check` and the dependency smoke test.

The Colab/Kaggle launcher is `scripts/vision_service/launch_colab.py`. It starts `uvicorn vision_service.main:app` in a tracked child process, polls `/health/live` with a deadline, and handles SIGINT/SIGTERM cleanup. It never kills processes by name. If the configured port is occupied, it fails and asks the operator to choose another port or stop the process they own.

For a public endpoint, install the official Cloudflare `cloudflared` executable on PATH or set `CLOUDFLARED_BIN`, then pass `--tunnel`. The launcher tracks the tunnel child, waits for its URL, verifies the public `/health/live` endpoint with bounded polling, and terminates the tunnel and Uvicorn child on shutdown or startup failure. It does not download an unverified "latest" binary automatically.

## VS Code on Windows

The workspace settings select vision_service/.venv/Scripts/python.exe, not the Backend/root interpreter. Run Tasks: Run Task, then choose "Vision Service: Create local CPU environment". The task creates the local CPU development environment, installs the pinned model packages and MoGe-2 runtime, then verifies imports. VS Code terminals activate this interpreter automatically.

Meta recommends WSL with Ubuntu for SAM2 on Windows. Use the Windows CPU environment for editor feedback and local API development; use the Linux GPU bootstrap for supported inference.

If VS Code already has a different interpreter cached, run Python: Select Interpreter and choose vision_service/.venv/Scripts/python.exe once.

## Verification levels

### Clean dependency/import/native check

    python -m pip check
    RUN_VISION_DEPENDENCY_SMOKE=1 python -m unittest tests.integration.vision.test_dependency_smoke -v

This integration test verifies pinned package versions, the official SAM2 commit, GroundingDINO/SAM2/MoGe imports, the FastAPI application entry point, Uvicorn, TorchVision's compiled NMS operator, OpenCV PNG encode/decode, and CUDA tensor execution when CUDA is present.

### Real GPU model inference

Import checks do not load model checkpoints. On the target GPU runtime, set VISION_DEVICE=cuda:0 and pass a real food photograph:

    VISION_REQUIRE_CUDA=1 VISION_DEVICE=cuda:0 python -m scripts.vision_service.verify_model_inference --image /path/to/food-photo.jpg --labels pizza,burger,fries

This loads the GroundingDINO, SAM2, and MoGe-2 checkpoints and executes the production detect_and_measure path. It fails unless GroundingDINO returns at least one food, SAM2 returns a non-empty source-sized mask for each detection, and MoGe-2 returns valid positive metric depth. Use a clear, well-lit food photo and labels that match visible items.

The regular GitHub Actions dependency job uses CPU wheels. It verifies clean installation, imports, package consistency and native CPU operations; it cannot prove the target GPU driver's compatibility or run model checkpoints on a GPU. The real inference command must be run on the actual deployment runtime before release.

## Upstream compatibility references

- PyTorch's official version matrix publishes the PyTorch 2.14.1 / TorchVision 0.29.1 pair and CPU, CUDA 12.6, CUDA 13.0 and CUDA 13.2 wheel indexes: https://pytorch.org/get-started/previous-versions/
- Meta SAM 2 installation requirements and source-install instructions: https://github.com/facebookresearch/sam2#installation
- Hugging Face GroundingDINO AutoModel / AutoProcessor API: https://huggingface.co/docs/transformers/model_doc/grounding-dino
