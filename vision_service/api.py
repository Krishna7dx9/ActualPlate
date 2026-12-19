"""
FastAPI app for the ActualPlate vision inference service.

Two endpoints:

    GET  /health    readiness check (are models loaded?)
    POST /detect    image + labels -> per-food volume + metadata

The app holds no model state of its own. Model loading is owned by
models.py and is triggered lazily by the first /detect request.

Auth: if VISION_API_TOKEN is set in the environment, /detect requires
the header X-API-Token to match. If unset, the endpoint is open.
This is intended for local/Colab development; set the token in
production.

Response format:

The default response includes only summary fields. If the request
sets `include_arrays=true`, the response additionally includes
base64-encoded numpy arrays, downsampled to a 512-pixel max side:

    depth_map_b64    one per request, (H, W) float32
    mask_b64         one per food, (H, W) uint8

Downsampling bounds the response size; Cloudflare free tunnels
drop the connection on multi-megabyte bodies.

If the request sets `debug=true`, each food record includes a
`_debug` sub-dict from estimate_volume_cm3: plane normal, plane
offset, support inliers, per-stage ray distances, and the height
distribution. This runs on the full-resolution depth map and
mask on the server, so the numbers reflect the pipeline's actual
geometry.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import os
import threading
import uuid
import warnings

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from vision_service.inference.pipeline import detect_and_measure
from vision_service.inference.models import models_loaded


VISION_API_TOKEN = os.environ.get("VISION_API_TOKEN")
if not VISION_API_TOKEN:
    raise ValueError("VISION_API_TOKEN environment variable must be set.")

# Maximum side length for arrays returned when include_arrays=true.
MAX_ARRAY_SIDE = 512
MAX_FOOD_LABEL_LENGTH = 100
_SUPPORTED_MEDIA_TYPES = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}
_INFERENCE_LOCK = threading.Lock()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ActualPlate Vision API",
    version="1.0.0",
)


def _check_auth(x_api_token: str | None) -> None:
    if VISION_API_TOKEN is None:
        return
    if x_api_token != VISION_API_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid API token.")


def _run_inference_serially(
    image_bytes: bytes,
    labels: list[str],
    focal_px_override: float | None,
):
    """Serialize GPU access while executing outside the ASGI event loop."""
    with _INFERENCE_LOCK:
        return detect_and_measure(
            image_bytes=image_bytes,
            labels=labels,
            focal_px_override=focal_px_override,
        )


def _encode_npz(array: np.ndarray) -> str:
    buf = io.BytesIO()
    np.savez_compressed(buf, arr=array)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _downsample_u8(arr: np.ndarray, max_side: int = MAX_ARRAY_SIDE) -> np.ndarray:
    h, w = arr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return arr
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_NEAREST)


def _downsample_f32(arr: np.ndarray, max_side: int = MAX_ARRAY_SIDE) -> np.ndarray:
    h, w = arr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return arr
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _is_positive_finite_number(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value) and value > 0
    except (OverflowError, TypeError, ValueError):
        return False


def _validate_scale_map(parsed_scale_map: object) -> dict:
    if not isinstance(parsed_scale_map, dict):
        raise HTTPException(status_code=400, detail="scale_map must be a JSON object.")

    validated = {}
    for label, measurements in parsed_scale_map.items():
        normalized_label = label.strip() if isinstance(label, str) else ""
        if (
            not normalized_label
            or len(normalized_label) > MAX_FOOD_LABEL_LENGTH
            or not normalized_label.isprintable()
            or not isinstance(measurements, dict)
        ):
            raise HTTPException(status_code=400, detail="scale_map contains an invalid food entry.")

        normalized = {}
        for key in ("diameter", "thickness"):
            value = measurements.get(key)
            if value is None:
                normalized[key] = None
            elif _is_positive_finite_number(value):
                normalized[key] = float(value)
            else:
                raise HTTPException(
                    status_code=400,
                    detail="scale_map measurements must be positive finite numbers or null.",
                )
        validated[normalized_label.lower()] = normalized

    return validated


def _build_detection_response(
    result,
    parsed_scale_map: dict,
    include_arrays: bool,
    request_id: str,
) -> JSONResponse:
    """Serialize inference results outside the ASGI event loop."""
    if len(result.foods) != len(result.masks):
        raise ValueError("Inference foods and masks must have matching lengths.")
    if not isinstance(result.depth_map, np.ndarray) or result.depth_map.ndim != 2:
        raise ValueError("Inference depth map must be a two-dimensional array.")

    foods = []
    for food, mask in zip(result.foods, result.masks):
        if not isinstance(food.label, str) or not food.label.strip() or len(food.label.strip()) > MAX_FOOD_LABEL_LENGTH:
            raise ValueError("Inference returned an invalid food label.")
        if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != result.depth_map.shape:
            raise ValueError("Inference returned an invalid food mask.")
        if not np.any(mask):
            raise ValueError("Inference returned an empty food mask.")
        
        # Look up the correct scale for THIS specific food
        food_label_lower = food.label.strip().lower()
        food_scale = {}
        
        # 1. Try exact match
        if food_label_lower in parsed_scale_map:
            food_scale = parsed_scale_map[food_label_lower]
        else:
            # 2. Controlled Alias Match (Handles known DINO truncations safely)
            aliases = {
                "corn": "corn on the cob",
                "nuggets": "chicken nugget",
                "fries": "french fries"
            }
            alias_target = aliases.get(food_label_lower, food_label_lower)
            
            if alias_target in parsed_scale_map:
                food_scale = parsed_scale_map[alias_target]
            else:
                # 3. Strict unambiguous substring match
                # ONLY use it if there is exactly ONE match to prevent wrong scale assignment
                possible_matches = [k for k in parsed_scale_map.keys() if food_label_lower in k or k in food_label_lower]
                if len(possible_matches) == 1:
                    food_scale = parsed_scale_map[possible_matches[0]]
                    
        estimated_thickness_cm = food_scale.get("thickness")
        estimated_diameter_cm = food_scale.get("diameter")
        if not _is_positive_finite_number(estimated_thickness_cm):
            estimated_thickness_cm = None
        if not _is_positive_finite_number(estimated_diameter_cm):
            estimated_diameter_cm = None
    
        food_record = {
            "label": food.label,
            "score": food.score,
            "mask_pixels": food.mask_pixels,
            "depth_m": food.depth_m,
            "bbox": getattr(food, "bbox", None),
            "mask_b64": getattr(food, "mask_b64", None),
        }
    
        # --- NEW 3D NORMALIZATION MATH ---
        if estimated_thickness_cm is not None and estimated_diameter_cm is not None:
            food_depth = result.depth_map[mask]
            finite_food_depth = food_depth[np.isfinite(food_depth)]
            bbox = getattr(food, "bbox", None)
            bbox_is_valid = (
                isinstance(bbox, (list, tuple, np.ndarray))
                and len(bbox) == 4
                and all(isinstance(v, (int, float, np.number)) and not isinstance(v, (bool, np.bool_)) and math.isfinite(float(v)) and float(v) >= 0 for v in bbox)
                and float(bbox[2]) > float(bbox[0])
                and float(bbox[3]) > float(bbox[1])
            )
            if len(finite_food_depth) > 0 and bbox_is_valid:
                min_d = float(np.min(finite_food_depth))
                max_d = float(np.max(finite_food_depth))
                
                if max_d > min_d:
                    # 1. Normalize to 0-1 (Compresses the shape)
                    normalized = (max_d - result.depth_map) / (max_d - min_d)
                    normalized = np.clip(normalized, 0, 1)
                    normalized = np.where(np.isfinite(normalized), normalized, 0.0)
                else:
                    normalized = np.zeros_like(result.depth_map)
                    
                # 2. Multiply by Gemma's real-world thickness
                real_height = normalized * float(estimated_thickness_cm)
                
                # 3. Calculate real-world pixel area
                bbox_w_px = float(bbox[2]) - float(bbox[0])
                cm_per_px = float(estimated_diameter_cm) / bbox_w_px
                pixel_area_cm2 = cm_per_px ** 2
                
                # 4. Integrate Volume (Sum of Height * Area for each pixel)
                vol = float(np.sum(real_height[mask]) * pixel_area_cm2)
                if _is_positive_finite_number(vol) and _is_positive_finite_number(cm_per_px):
                    food_record["volume_cm3"] = vol
                    food_record["volume_status"] = "valid"
                    food_record["scale_factor_applied"] = cm_per_px
                else:
                    food_record["volume_cm3"] = None
                    food_record["volume_status"] = "unreliable"
                    food_record["volume_error"] = "Calculated volume is not positive and finite"
            else:
                food_record["volume_cm3"] = None
                food_record["volume_status"] = "unreliable"
                food_record["volume_error"] = "Insufficient finite depth or invalid bounding box"
        else:
            # FAIL SAFELY: Do not use the unvalidated MoGe-2 absolute scale fallback
            food_record["volume_cm3"] = None
            food_record["volume_status"] = "unreliable"
            food_record["volume_error"] = "No scale available or label mismatch"
    
        if include_arrays:
            m = np.asarray(mask, dtype=np.uint8)
            m = _downsample_u8(m, MAX_ARRAY_SIDE)
            food_record["mask_b64"] = _encode_npz(m)
    
        foods.append(food_record)
    
    # Encode REAL depth map to Base64 for the UI
    depth_m = result.depth_map
    
    # 1. Sanitize NaN/Inf
    depth_m = np.nan_to_num(depth_m, nan=0.0, posinf=0.0, neginf=0.0)
    
    # 2. Create a combined mask of ALL foods to focus the color scale
    combined_mask = np.zeros_like(depth_m, dtype=bool)
    for mask in result.masks:
        if mask.shape == depth_m.shape:
            combined_mask |= mask
    
    # 3. Clip outliers based ONLY on the food's depth range
    food_depths = depth_m[combined_mask]
    if len(food_depths) > 100:
        p1, p99 = np.percentile(food_depths, [1, 99])
    else:
        valid_depths = depth_m[depth_m > 0]
        p1, p99 = np.percentile(valid_depths, [1, 99]) if len(valid_depths) > 0 else (0, 1)
        
    depth_m = np.clip(depth_m, p1, p99)
        
    depth_norm = cv2.normalize(depth_m, None, 0, 255, cv2.NORM_MINMAX)
    depth_uint8 = depth_norm.astype(np.uint8)
    
    # 4. Bilateral Filter: smooths flat areas (background) but preserves edges (food)
    depth_uint8 = cv2.bilateralFilter(depth_uint8, 9, 75, 75)
    
    # 5. Apply colormap
    depth_color = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_INFERNO)
    
    # 6. Dim the background (outside the mask) so the food pops and the halo noise is hidden
    depth_color[~combined_mask] = (depth_color[~combined_mask] * 0.3).astype(np.uint8)
    
    encoded, depth_buffer = cv2.imencode(".png", depth_color)
    if (
        not encoded
        or not isinstance(depth_buffer, np.ndarray)
        or depth_buffer.size == 0
    ):
        raise RuntimeError("Unable to encode depth preview.")

    depth_b64 = base64.b64encode(depth_buffer).decode("utf-8")
    
    response = {
        "foods": foods,
        "image_width": result.image_width,
        "image_height": result.image_height,
        "focal_length_px": result.focal_length_px,
        "depth_unit": result.depth_unit,
        "request_id": request_id,
        "depth_b64": depth_b64,
    }
    
    if include_arrays:
        dm = np.asarray(result.depth_map, dtype=np.float32)
        dm = _downsample_f32(dm, MAX_ARRAY_SIDE)
        response["depth_map_b64"] = _encode_npz(dm)
    
    return JSONResponse(content=response)


def _validate_uploaded_image(
    image_bytes: bytes,
    declared_media_type: str,
) -> None:
    """Validate worker requests independently of the backend upload validator."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)

            with Image.open(io.BytesIO(image_bytes)) as uploaded_image:
                actual_media_type = _SUPPORTED_MEDIA_TYPES.get(uploaded_image.format)
                if actual_media_type != declared_media_type:
                    raise HTTPException(
                        status_code=415,
                        detail="Image content does not match the declared media type.",
                    )
                if getattr(uploaded_image, "n_frames", 1) != 1:
                    raise HTTPException(
                        status_code=415,
                        detail="Animated images are not supported.",
                    )
                uploaded_image.verify()

            # verify() checks structure; load() forces a complete pixel decode.
            with Image.open(io.BytesIO(image_bytes)) as uploaded_image:
                uploaded_image.load()
    except HTTPException:
        raise
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
    ) as exc:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid image.",
        ) from exc


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "service": "ActualPlate Vision API",
        "models_loaded": models_loaded(),
    }


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    labels: str = Form(...),
    include_arrays: bool = Form(False),
    debug: bool = Form(False),
    focal_px: float | None = Form(None),
    scale_map: str | None = Form(None), # <--- Replaced individual floats with map
    x_api_token: str | None = Header(default=None),
) -> JSONResponse:

    _check_auth(x_api_token)

    request_id = str(uuid.uuid4())

    declared_media_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    if declared_media_type not in _SUPPORTED_MEDIA_TYPES.values():
        raise HTTPException(
            status_code=415,
            detail="Unsupported image media type.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    await run_in_threadpool(
        _validate_uploaded_image,
        image_bytes,
        declared_media_type,
    )

    food_labels = [label.strip() for label in labels.split(",") if label.strip()]
    if not food_labels:
        raise HTTPException(status_code=400, detail="No labels provided.")
    if any(len(label) > MAX_FOOD_LABEL_LENGTH or not label.isprintable() or "," in label for label in food_labels):
        raise HTTPException(status_code=400, detail="Food labels contain an invalid value.")

    # Parse the scale map JSON string
    parsed_scale_map = {}
    if scale_map:
        try:
            parsed_scale_map = json.loads(scale_map)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Invalid scale_map JSON format.") from exc

        parsed_scale_map = _validate_scale_map(parsed_scale_map)

    try:
        result = await run_in_threadpool(
            _run_inference_serially,
            image_bytes,
            food_labels,
            focal_px,
        )

        return await run_in_threadpool(
            _build_detection_response,
            result,
            parsed_scale_map,
            include_arrays,
            request_id,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "Vision inference request failed",
            extra={
                "event": "vision_inference_failed",
                "request_id": request_id,
            },
        )
        raise HTTPException(
            status_code=500,
            detail="Vision inference could not be completed.",
        ) from exc