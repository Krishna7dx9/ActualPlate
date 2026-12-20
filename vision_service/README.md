# Vision Service environment

The Vision Service is a Python runtime separate from the Backend. Its only
runtime dependency manifest is `requirements.txt` in this directory.

## Install and verify

- `python -m scripts.vision_service.install_dependencies` installs the pinned
  PyTorch/TorchVision pair and official Meta SAM2 source into the current
  interpreter.
- `python scripts/install_moge_v2_runtime.py` installs pinned MoGe V2.
- `python -m pip check` validates the selected interpreter's dependency graph.
- `RUN_VISION_DEPENDENCY_SMOKE=1 python -m unittest tests.integration.vision.test_dependency_smoke -v`
  verifies imports, the FastAPI entry point and native operations.
- `python -m scripts.vision_service.verify_model_inference --image PATH` runs the
  GroundingDINO, SAM2 and MoGe-2 inference path on a target CUDA host.

## Start on notebook runtimes

Deployment tools are kept under `scripts/vision_service/`, outside the
application modules.

Google Colab:

```bash
bash scripts/vision_service/bootstrap.sh --repo-dir /content/ActualPlate --tunnel
```

Kaggle:

```bash
bash scripts/vision_service/bootstrap.sh --repo-dir /kaggle/working/ActualPlate --tunnel
```

Set `VISION_API_TOKEN` before starting. Use `--skip-install` to reuse an
environment already installed in the current notebook session. Python 3.11, 3.12 or 3.13 is supported by the current pinned runtime.
For Cloudflare, install the official `cloudflared` executable on PATH or set
`CLOUDFLARED_BIN`.

See `docs/integrations/vision-service-runtime.md` for interpreter selection,
GPU requirements, startup arguments and lifecycle behavior.
