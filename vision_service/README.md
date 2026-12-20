# Vision Service environment

The Vision Service is a Python runtime separate from the Backend. Its only
runtime dependency manifest is requirements.txt in this directory.

Use:

- python -m vision_service.install_dependencies to install the pinned
  PyTorch/TorchVision pair and the official Meta SAM2 source into the current
  interpreter.
- python scripts/install_moge_v2_runtime.py to install pinned MoGe V2.
- RUN_VISION_DEPENDENCY_SMOKE=1 python -m unittest
  tests.integration.vision.test_dependency_smoke -v to verify imports and
  native operations. This is an integration test under tests/, not application
  runtime code.
- python -m vision_service.verify_model_inference --image PATH on the target
  CUDA host to run GroundingDINO, SAM2 and MoGe-2 inference.

See docs/integrations/vision-service-runtime.md for VS Code setup, supported
CUDA wheel selections and deployment commands.
