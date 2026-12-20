# Vision inference pipeline

The Vision Service owns GroundingDINO detection, SAM2 instance segmentation,
and MoGe-2 depth estimation. The Backend's food-analysis application owns
food recognition, scale-map construction, volume integration and nutrition
enrichment. Within the Vision Service, the application service owns the full
`/detect` use case and the inference pipeline only coordinates model
stages.

## Execution flow

1. `food_analysis/service.py` acquires an asynchronous inference slot
   and dispatches synchronous model work to a worker thread.
2. `inference/pipeline.py` decodes the validated image and obtains the
   process-scoped model bundle from `inference/models.py`.
3. `inference/stages/detection.py` runs GroundingDINO and returns
   image-space boxes, scores, labels and stable detection IDs.
4. `inference/stages/segmentation.py` runs SAM2 and returns one
   source-image-sized boolean mask for each detection ID.
5. `inference/stages/depth_estimation.py` runs MoGe-2 and returns a
   metric depth map with the exact source-image dimensions. MoGe's validity
   mask is applied explicitly; unknown pixels remain `NaN`.
6. The pipeline validates stage identity, count and dimensions, calculates
   per-food depth statistics, and assembles `InferenceResult`. When no valid
   depth overlaps one food mask, its depth statistics are `null`; that
   food remains in the response and its volume is marked unreliable.
7. `food_analysis/response_builder.py` validates the inference result, resolves
   each food's supplied scale measurements, invokes the volume calculator,
   serializes masks/depth previews, and validates the public `/detect` response.
   `food_analysis/service.py` only orchestrates inference and response building.

## Stage contracts

The model-specific implementations live in:

| Module | Input | Output |
|---|---|---|
| `inference/stages/detection.py` | RGB PIL image, labels, GroundingDINO processor/model, device | `DetectionBatch`: ordered IDs, labels, scores and image-space boxes |
| `inference/stages/segmentation.py` | RGB uint8 image, `DetectionBatch`, SAM2 predictor | `SegmentationBatch`: same IDs and one non-empty boolean mask per detection |
| `inference/stages/depth_estimation.py` | RGB uint8 image, MoGe-2 model, device | `DepthEstimate`: source-sized metric depth map; invalid pixels are `NaN` |

The stage data structures and internal `FoodDetection`/`InferenceResult`
types are declared in `inference/types.py`. Internal result validation lives
in `inference/contracts.py`; API response types live in
`food_analysis/types.py`, and the serialized `/detect` contract lives in
`food_analysis/contracts.py`. Model-specific constructors are isolated in
`food_analysis/providers/`; `inference/models.py` owns the process-scoped
model lifecycle and delegates loading to those providers. `pipeline.py` is
responsible for stage order,
cross-stage identity and geometry checks, and final inference-result assembly.
It does not implement model-specific tensor preprocessing or model calls.

A mask's detection ID is preserved through segmentation. The pipeline rejects
count or identity/order differences before pairing masks with detections; it
never relies on `zip()` truncation as validation. SAM2 masks are resized
once with nearest-neighbour interpolation to the source image dimensions. The
same mask instance is used for depth statistics, encoding and the returned
inference result.

## MoGe-2 geometry contract

The Vision Service uses the MoGe-2 V2 model configured by
`MOGE_MODEL_ID` (default: `microsoft/moge-2-vitl-normal`). The supported installation path is
`vision_service/requirements.txt` followed by
`python scripts/install_moge_v2_runtime.py`. The installer fetches the
immutable MoGe source revision, builds the V2 source as a service-owned
runtime package, and preserves the upstream license. It deliberately does not
install MoGe's distribution metadata, which also declares unused MoGe V3/demo
dependencies. Runtime dependencies are centrally declared in
`vision_service/requirements.txt`; CI and `scripts/vision_service/bootstrap.sh` use the same
installer before running `pip check` and the import smoke test.
The service uses `opencv-python-headless` only to avoid conflicting GUI and
headless OpenCV wheels. `scripts/vision_service/bootstrap.sh` runs `pip check` and the dependency
import smoke test before launching the API. The smoke test does not download
model weights or prove GPU inference. The former
`Ruicheng/moge-2-vitl-normal` Hugging Face repository was migrated and its
weights removed. The Hugging Face model card identifies the current weights
as CC BY-NC-SA 4.0 (non-commercial use only). This checkpoint is therefore
not cleared for commercial deployment. Do not deploy the default model for a
commercial service unless the required rights are obtained or the model is
replaced with weights whose license has been reviewed and approved. See
`docs/operations/vision-model-release-gates.md`.

Its `infer()` output depth map and validity mask use the
input image's spatial dimensions. The depth map is metric depth in metres;
the model also returns normalized camera intrinsics, but the production
application does not consume or convert those intrinsics.

The stage calls `infer(..., apply_mask=False)` and applies the model's
validity mask itself. Pixels marked invalid are represented as `NaN`, not
as fabricated depth values. Valid pixels must contain positive finite depth.
The pipeline and result contract require the depth map to match the original
RGB image dimensions; unexpected dimensions are rejected rather than silently
resized.

Focal length is deliberately absent from the production inference contract.
The selected volume calculation uses food diameter, thickness, depth and
segmentation masks; it does not use camera focal length. MoGe's inferred
intrinsics are not treated as calibrated camera measurements. The API no
longer accepts `focal_px` or returns `focal_length_px`.

## Active volume calculation

`food_analysis/response_builder.py` owns response construction and invokes
`food_analysis/volume_calculator.py`. The application use case in
`food_analysis/service.py` coordinates pipeline execution and response
building. Volume calculation is not performed in `router.py` or
`inference/pipeline.py`. The calculator receives the source
depth map, matching boolean food mask, image-space bounding box, and explicit
positive finite thickness and diameter. It preserves the selected formula:
normalize depth within the mask, multiply by thickness, derive pixel area from
diameter divided by bounding-box width, then sum the mask's height contributions.

The calculator rejects malformed array contracts and returns an unreliable
result with a null volume for invalid measurements, depth, masks, bounding
boxes, insufficient mask/depth support, zero-height results or arithmetic
overflow. It does not supply defaults or estimate missing measurements.
Backend nutrition processing accepts only food records with
`volume_status: valid` and positive finite volume values. An unreliable
volume is excluded before mass and nutrition calculations.

The previous supporting-plane/RANSAC volume estimator was experimental and
is not part of the production system. Its focal-calibration, local support
surface, ray-intersection and plane-specific debug dependencies have been
retired. See [ADR-0003](../decisions/ADR-0003-retire-plane-fitting-volume-estimator.md)
and the [historical benchmark index](../benchmarks/plane-fitting-retirement.md).

The remote diagnostic-array endpoint downsamples depth and binary masks to a
maximum side of 512 pixels. Continuous depth uses area interpolation for this
downsampling; categorical masks use nearest-neighbour interpolation.
Standalone depth-quality diagnostics may compare predictions and ground-truth
depth after aligning both arrays to the same grid. These diagnostics do not
invoke the production volume calculation or a camera-calibrated ray estimator.


Reference: [Pinned Microsoft MoGe V2 inference implementation](https://github.com/microsoft/MoGe/blob/7ff472ddecc2f05fa2efc5396337b3e0de5f7247/moge/model/v2.py).

## Empty detection outcome

An empty, structurally valid GroundingDINO result means no food was detected.
It is not treated as a model failure. SAM2 segmentation and MoGe-2 depth
estimation are skipped. The API keeps its existing response keys; depth fields
are explicitly `null` because no depth model ran. No depth map is fabricated.

## Concurrency and model state

`VISION_MAX_CONCURRENT_INFERENCES` controls the maximum number of inference
requests executing simultaneously in one Vision Service process. Its default
is `1`, which serializes GPU inference. Requests waiting for a slot await
an asynchronous semaphore and do not block an ASGI event-loop thread or occupy
a worker thread while waiting. Once admitted, synchronous inference runs in
Starlette's thread pool.

The limit is per process, not global across Uvicorn/Gunicorn workers or
replicas. The default deployment policy is one worker process per GPU and a
concurrency limit of one. Increase concurrency only after validating GPU
memory headroom, latency and model thread safety in the target deployment.

SAM2's predictor mutates its cached image features in `set_image()`. The
SAM2 stage protects `set_image()` and every `predict()` call for the
same request under one lock. This prevents another request from replacing
the predictor's image state between box prompts. Model loading remains the
responsibility of the thread-safe process-scoped lifecycle in
`inference/models.py`.

## Configuration

| Setting | Default | Validation |
|---|---:|---|
| `BOX_THRESHOLD` | `0.35` | finite number in [0, 1] |
| `TEXT_THRESHOLD` | `0.25` | finite number in [0, 1] |
| `VISION_MAX_CONCURRENT_INFERENCES` | `1` | positive integer |

Invalid values fail during configuration import/startup rather than being
silently coerced or passed to the model.

## Failure behavior

Each stage validates its inputs and model outputs before returning. Known
model failures and malformed intermediate outputs are raised as
`InferenceStageError` with an internal stage identifier. The router logs
the failure with request context and returns the existing controlled
inference error response rather than exposing model exception details.

PIL image resources are opened using context managers and closed after
pipeline processing. OpenCV/NumPy arrays are in-memory objects and require no
external resource lifecycle.
