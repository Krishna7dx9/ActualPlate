# Vision model release gates

This checklist separates software verification from model-weight rights and
hardware validation. Passing CI does not imply that model licenses or live
inference have been approved.

## Model-weight licensing

| Model | Configured checkpoint | Required release action |
|---|---|---|
| MoGe-2 | `microsoft/moge-2-vitl-normal` | The published model card identifies the weights as CC BY-NC-SA 4.0. Non-commercial use only; obtain permission or replace the weights before commercial deployment. |
| SAM2 | `facebook/sam2-hiera-large` | The official SAM 2 repository states that model checkpoints and code are Apache-2.0; retain the license and notices. |
| GroundingDINO | `IDEA-Research/grounding-dino-base` | The Hugging Face model card declares Apache-2.0; retain the license and notices. |

Do not infer checkpoint-weight rights from the source repository's software
license. Source code, pretrained weights, and training datasets can have
different terms. Record the exact model ID, immutable revision, license URL,
review date, and approval before release.

## Required verification before deployment

- [ ] Clean environment installation using `vision_service/requirements.txt` and the pinned MoGe V2 `pip
      install --no-deps` command in `vision_service/bootstrap.sh`.
- [ ] `python -m pip check` passes.
- [ ] `python -m vision_service.dependency_smoke_test` passes.
- [ ] On the target deployment host, run
      `python -m vision_service.verify_model_inference`.
- [ ] Confirm the configured model IDs and checkpoint revisions are the
      intended release versions.
- [ ] Run representative food-image inference and evaluate detection,
      segmentation, depth, and volume quality against ground truth.
- [ ] Run GPU memory, latency, and concurrent-request tests at the intended
      deployment settings.
- [ ] Complete and record the model-weight license review above.

The dependency CI job verifies imports and package consistency using CPU-only
PyTorch. It does not download model weights, execute GPU inference, establish
food-measurement accuracy, or grant rights to use model checkpoints.