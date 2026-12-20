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
   positive finite depth map, resized to the source image dimensions, and a
   validated focal length.
6. The pipeline validates stage identity, count and dimensions, calculates
   per-food depth statistics, and assembles `InferenceResult`.
7. `food_analysis/service.py` validates the result and builds the
   existing HTTP response, including optional array serialization and the
   existing volume calculation.

## Stage contracts

The model-specific implementations live in:

| Module | Input | Output |
|---|---|---|
| `inference/stages/detection.py` | RGB PIL image, labels, GroundingDINO processor/model, device | `DetectionBatch`: ordered IDs, labels, scores and image-space boxes |
| `inference/stages/segmentation.py` | RGB uint8 image, `DetectionBatch`, SAM2 predictor | `SegmentationBatch`: same IDs and one non-empty boolean mask per detection |
| `inference/stages/depth_estimation.py` | RGB uint8 image, MoGe-2 model, device, optional focal override | `DepthEstimate`: positive finite source-sized depth map and focal length |

The stage data structures are declared in
`inference/types.py`. `pipeline.py` is responsible for stage order,
cross-stage identity and geometry checks, and final inference-result assembly.
It does not implement model-specific tensor preprocessing or model calls.

A mask's detection ID is preserved through segmentation. The pipeline rejects
count or identity/order differences before pairing masks with detections; it
never relies on `zip()` truncation as validation. SAM2 masks are resized
once with nearest-neighbour interpolation to the source image dimensions. The
same mask instance is used for depth statistics, encoding and the returned
inference result.

## Empty detection outcome

An empty, structurally valid GroundingDINO result means no food was detected.
It is not treated as a model failure. SAM2 segmentation and MoGe-2 depth
estimation are skipped. The API keeps its existing response keys; depth fields
are explicitly `null` because no depth model ran. No depth map or focal
length is fabricated.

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
