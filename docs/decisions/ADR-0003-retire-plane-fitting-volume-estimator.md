# ADR-0003: Retire supporting-plane volume estimation

## Status

Accepted

## Context

The Vision Service previously contained a second, experimental volume estimator
in `vision_service/inference/volume.py`. That estimator back-projected food and
background pixels using a camera focal length, fitted a supporting plane to
background samples with RANSAC and SVD, intersected food rays with that plane,
and integrated the resulting ray volumes.

It is not called by the production `POST /detect` request path. The active
implementation is the diameter/thickness and depth-based calculation in
`vision_service/modules/food_analysis/volume_calculator.py`, invoked by
`vision_service/modules/food_analysis/service.py`.

## Decision

Remove the supporting-plane estimator and its production-adjacent diagnostics
and tests. Do not move or preserve the rejected implementation under another
module name.

Keep one volume-calculation boundary:
`modules/food_analysis/volume_calculator.py`. It accepts the source-aligned
depth map, boolean food mask, image-space bounding box, and explicit positive
finite food thickness and diameter. It does not infer missing physical
measurements, fit planes, or consume camera focal length.

The selected calculation is kept unchanged:
1. Find minimum and maximum finite depth inside the food mask.
2. Normalize depth as `(max_depth - depth) / (max_depth - min_depth)`.
3. Clip normalized height to [0, 1] and scale by the supplied thickness.
4. Derive centimetres per pixel from `diameter_cm / bbox_width_px`.
5. Multiply pixel area by each normalized height and sum the food-mask pixels.

Missing scale, invalid depth overlap, malformed or out-of-image boxes, empty or
insufficient masks, zero-height results, non-finite values and arithmetic
overflow produce no volume. The API returns `volume_cm3: null` with
`volume_status: unreliable`; no fallback dimensions or volume are fabricated.

## Evidence and rationale

The retired estimator imposed assumptions that are not part of the supported
single-RGB-image production contract:

- It required independently calibrated focal length in pixel coordinates.
  The production Vision API intentionally removed focal-length request and
  response fields because general uploaded images do not provide reliable
  per-image camera calibration.
- It assumed enough visible background around each food to estimate a local
  support plane. The implementation searched an 8-pixel dilated mask and a
  wider 60-pixel ring, fell back to all background pixels, and still required
  at least 200 candidate background points.
- Its support-plane fit used up to 5,000 sampled background points,
  300 RANSAC iterations, an adaptive MAD-based refinement threshold
  `max(0.015 m, 3 × 1.4826 × MAD)`, SVD refinement when at least 100
  inliers were available, and a minimum support ratio of 0.25. These are
  assumptions about a sufficiently planar, visible support surface, not
  guarantees from arbitrary food photographs.
- It required at least 200 candidate support pixels, at least 50 valid food
  pixels, and at least 50 valid positive-volume ray intersections.
- It integrated camera rays to a fitted surface, so its result depended on
  camera calibration and support-surface selection even though the active
  application calculation does not use either input.

The retired executable benchmarks exercised flat and tilted synthetic slabs,
swept dataset depth mappings against ground-truth volume, compared predicted
and ground-truth depth through the same estimator, or sampled background pixels
for the plane fit. Those are useful records of the experiment, but they are
not an independent validation of the selected production calculation. In
particular, choosing depth encoding by minimizing volume error through the
same estimator can conflate depth scale, camera calibration, mask quality and
estimator assumptions.

No run-result CSVs for the retired plane-fit benchmark suite are tracked in
`benchmarks/ablation/results`; that directory contains only its placeholder.
Accordingly, this ADR does not claim a numerical head-to-head win or that the
retired plane-fit benchmarks all failed. The tracked D0A report and the earlier
123.67% SimpleFood45 baseline describe other historical diagnostics and are
not attributed to supporting-plane fitting.

## Consequences

- Production has one volume calculator and one call site in the application
  service. The router and inference pipeline do not calculate volume.
- Focal calibration, support-plane sampling, RANSAC/SVD plane fitting,
  plane-specific debug payloads and the unused `debug` form field are removed.
- Executable benchmark paths whose measured result depended on the retired
  estimator are retired. Dataset adapters and depth-only diagnostics remain.
- Mesh projection remains available as a source of synthetic depth/mask data;
  its CLI no longer compares projected data using the retired estimator.
- The selected diameter/thickness calculation remains an estimate. It still
  depends on MoGe depth and externally supplied physical size estimates.
  Structural centralization and input validation do not establish volume
  accuracy. Accuracy must be measured separately against held-out food images
  with trustworthy diameter, thickness and volume ground truth.
- Backend nutrition accepts only records explicitly marked
  `volume_status: valid` with a positive finite volume. Unreliable or invalid
  values are excluded before mass and nutrition calculations.
