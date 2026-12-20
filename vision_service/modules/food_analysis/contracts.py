import base64
import binascii
import io
import math
import re
import struct
import zipfile

import cv2
import numpy as np

from vision_service.config import (
    MAX_ARRAY_SIDE,
    MAX_FOOD_LABEL_LENGTH,
    MAX_IMAGE_HEIGHT,
    MAX_IMAGE_PIXEL_COUNT,
    MAX_IMAGE_WIDTH,
)
from vision_service.modules.food_analysis.types import (
    DetectResponse,
    DiagnosticDetectResponse,
    ErrorResponse,
    InferenceResult,
)


_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._:-]{1,128}\Z")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_MAX_NPZ_MEMBER_BYTES = MAX_ARRAY_SIDE * MAX_ARRAY_SIDE * 4 + 1024


def is_finite_number(value: object) -> bool:
    """Accept finite numeric values while excluding booleans."""
    if not isinstance(value, (int, float, np.number)) or isinstance(
        value, (bool, np.bool_)
    ):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def is_positive_finite_number(value: object) -> bool:
    """Accept positive finite numbers, excluding booleans."""
    return is_finite_number(value) and float(value) > 0


def _is_positive_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _validate_source_dimensions(width: object, height: object) -> tuple[int, int]:
    if not _is_positive_integer(width) or not _is_positive_integer(height):
        raise ValueError("/detect image dimensions must be positive integers.")

    if (
        width > MAX_IMAGE_WIDTH
        or height > MAX_IMAGE_HEIGHT
        or width * height > MAX_IMAGE_PIXEL_COUNT
    ):
        raise ValueError("/detect image dimensions exceed the supported limits.")

    return width, height


def _decode_base64(payload: object, field_name: str) -> bytes:
    if not isinstance(payload, str) or not payload:
        raise ValueError(f"{field_name} must be a non-empty Base64 string.")

    try:
        return base64.b64decode(payload, validate=True)
    except (ValueError, binascii.Error, UnicodeEncodeError) as exc:
        raise ValueError(f"{field_name} is not valid Base64.") from exc


def _decode_png(
    payload: object,
    field_name: str,
    *,
    expected_shape: tuple[int, int],
    channels: int,
) -> np.ndarray:
    encoded = _decode_base64(payload, field_name)
    if len(encoded) < 24 or not encoded.startswith(_PNG_SIGNATURE):
        raise ValueError(f"{field_name} must contain a bare PNG payload.")
    if encoded[12:16] != b"IHDR":
        raise ValueError(f"{field_name} has no valid PNG IHDR chunk.")

    png_width, png_height = struct.unpack(">II", encoded[16:24])
    expected_height, expected_width = expected_shape
    if (
        png_width != expected_width
        or png_height != expected_height
        or png_width > MAX_IMAGE_WIDTH
        or png_height > MAX_IMAGE_HEIGHT
    ):
        raise ValueError(f"{field_name} dimensions do not match the source image.")

    try:
        decoded = cv2.imdecode(
            np.frombuffer(encoded, dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
    except cv2.error as exc:
        raise ValueError(f"{field_name} contains an invalid PNG.") from exc

    if (
        decoded is None
        or decoded.dtype != np.uint8
        or decoded.ndim != (2 if channels == 1 else 3)
        or (channels == 3 and decoded.shape[2] != 3)
        or decoded.size == 0
        or decoded.shape[:2] != expected_shape
    ):
        raise ValueError(f"{field_name} has an invalid PNG pixel format.")
    return decoded


def _decode_npz_array(payload: object, field_name: str) -> np.ndarray:
    encoded = _decode_base64(payload, field_name)
    try:
        with zipfile.ZipFile(io.BytesIO(encoded)) as archive:
            members = archive.infolist()
            if len(members) != 1 or members[0].filename != "arr.npy":
                raise ValueError(f"{field_name} must contain exactly one arr member.")
            if members[0].file_size > _MAX_NPZ_MEMBER_BYTES:
                raise ValueError(f"{field_name} contains an oversized array.")

        with np.load(io.BytesIO(encoded), allow_pickle=False) as archive:
            if archive.files != ["arr"]:
                raise ValueError(f"{field_name} must contain exactly one arr member.")
            array = archive["arr"]
    except (zipfile.BadZipFile, OSError, EOFError, KeyError) as exc:
        raise ValueError(f"{field_name} is not a valid NPZ archive.") from exc
    except ValueError as exc:
        if str(exc).startswith(field_name):
            raise
        raise ValueError(f"{field_name} is not a valid NPZ archive.") from exc

    if not isinstance(array, np.ndarray) or array.ndim != 2 or array.size == 0:
        raise ValueError(f"{field_name} must contain a non-empty 2D array.")
    if max(array.shape) > MAX_ARRAY_SIDE:
        raise ValueError(f"{field_name} array exceeds the maximum side length.")
    return array


def _validate_depth_statistics(value: object) -> None:
    if not isinstance(value, dict) or set(value) != {"min", "median", "max"}:
        raise ValueError("Food depth statistics must contain min, median and max.")

    values = [value["min"], value["median"], value["max"]]
    if all(item is None for item in values):
        return
    if not all(is_positive_finite_number(item) for item in values):
        raise ValueError("Food depth statistics must be all null or positive finite meters.")
    if not float(values[0]) <= float(values[1]) <= float(values[2]):
        raise ValueError("Food depth statistics are not ordered.")


def _validate_food_record(
    food: object,
    *,
    image_width: int,
    image_height: int,
    include_arrays: bool,
) -> tuple[int, int]:
    if not isinstance(food, dict):
        raise ValueError("Each food record must be an object.")

    required_fields = {
        "label",
        "score",
        "mask_pixels",
        "depth_m",
        "bbox",
        "mask_b64",
        "volume_cm3",
        "volume_status",
    }
    optional_fields = {"scale_factor_applied", "volume_error"}
    if (
        not required_fields.issubset(food)
        or set(food) - required_fields - optional_fields
    ):
        raise ValueError("Food record fields do not match the /detect response contract.")

    label = food["label"]
    if (
        not isinstance(label, str)
        or not label
        or label != label.strip()
        or len(label) > MAX_FOOD_LABEL_LENGTH
        or "," in label
        or not label.isprintable()
    ):
        raise ValueError("Food record label is invalid for Backend matching.")

    if not is_finite_number(food["score"]) or not 0.0 <= float(food["score"]) <= 1.0:
        raise ValueError("Food detection score must be finite and between zero and one.")

    mask_pixels = food["mask_pixels"]
    if (
        not isinstance(mask_pixels, int)
        or isinstance(mask_pixels, bool)
        or not 1 <= mask_pixels <= image_width * image_height
    ):
        raise ValueError("Food mask pixel count is invalid.")

    _validate_depth_statistics(food["depth_m"])

    bbox = food["bbox"]
    if bbox is not None:
        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or not all(is_finite_number(value) for value in bbox)
        ):
            raise ValueError("Food bounding box must be null or four finite xyxy coordinates.")
        x1, y1, x2, y2 = (float(value) for value in bbox)
        if not (
            0 <= x1 < x2 <= image_width
            and 0 <= y1 < y2 <= image_height
        ):
            raise ValueError("Food bounding box is outside source image dimensions.")

    volume_status = food["volume_status"]
    volume = food["volume_cm3"]
    if volume_status == "valid":
        if not is_positive_finite_number(volume):
            raise ValueError("Valid food volume must be positive and finite cm3.")
        if (
            "volume_error" in food
            or not is_positive_finite_number(food.get("scale_factor_applied"))
        ):
            raise ValueError("Valid food volume requires a positive cm-per-pixel scale and no error.")
    elif volume_status == "unreliable":
        if volume is not None:
            raise ValueError("Unreliable food volume must be null.")
        if (
            "scale_factor_applied" in food
            or not isinstance(food.get("volume_error"), str)
            or not food["volume_error"].strip()
        ):
            raise ValueError("Unreliable food volume requires an explanatory error.")
    else:
        raise ValueError("Food volume_status must be valid or unreliable.")

    if include_arrays:
        mask_array = _decode_npz_array(food["mask_b64"], "foods[].mask_b64")
        if (
            mask_array.dtype != np.uint8
            or not np.isin(mask_array, (0, 1)).all()
            or not np.any(mask_array)
        ):
            raise ValueError("Diagnostic food masks must be uint8 binary NPZ arrays.")
    else:
        mask_array = _decode_png(
            food["mask_b64"],
            "foods[].mask_b64",
            expected_shape=(image_height, image_width),
            channels=1,
        )
        if not np.isin(mask_array, (0, 255)).all() or not np.any(mask_array):
            raise ValueError("Food masks must be non-empty binary grayscale PNGs.")
        if int(np.count_nonzero(mask_array)) != mask_pixels:
            raise ValueError("Food mask_pixels does not match the PNG foreground count.")

    return mask_array.shape


def validate_detect_response(
    response: object,
    *,
    include_arrays: bool,
) -> DetectResponse | DiagnosticDetectResponse:
    """Validate the complete serialized /detect success response before return.

    The normal Backend request omits include_arrays and receives source-resolution
    grayscale PNG masks. Diagnostic requests receive downsampled NPZ masks and
    a separate raw metric-depth NPZ array.
    """
    if not isinstance(response, dict):
        raise ValueError("/detect response must be a JSON object.")

    required_fields = {
        "foods",
        "image_width",
        "image_height",
        "depth_unit",
        "request_id",
        "depth_b64",
    }
    allowed_fields = required_fields | ({"depth_map_b64"} if include_arrays else set())
    if not required_fields.issubset(response) or set(response) - allowed_fields:
        raise ValueError("/detect response fields do not match the declared contract.")

    image_width, image_height = _validate_source_dimensions(
        response["image_width"],
        response["image_height"],
    )
    if response["depth_unit"] != "meters":
        raise ValueError("/detect depth_unit must be meters.")

    request_id = response["request_id"]
    if (
        not isinstance(request_id, str)
        or _REQUEST_ID_PATTERN.fullmatch(request_id) is None
    ):
        raise ValueError("/detect request_id is invalid.")

    foods = response["foods"]
    if not isinstance(foods, list):
        raise ValueError("/detect foods must be a list.")

    mask_shape = None
    for food in foods:
        current_shape = _validate_food_record(
            food,
            image_width=image_width,
            image_height=image_height,
            include_arrays=include_arrays,
        )
        if include_arrays:
            if mask_shape is not None and current_shape != mask_shape:
                raise ValueError("Diagnostic food masks must share the same array dimensions.")
            mask_shape = current_shape

    depth_preview = response["depth_b64"]
    if depth_preview is not None:
        _decode_png(
            depth_preview,
            "depth_b64",
            expected_shape=(image_height, image_width),
            channels=3,
        )
    elif foods:
        raise ValueError("depth_b64 is required when foods are present.")

    if include_arrays:
        if "depth_map_b64" not in response:
            raise ValueError("Diagnostic response is missing depth_map_b64.")
        depth_map_payload = response["depth_map_b64"]
        if depth_map_payload is not None:
            depth_array = _decode_npz_array(depth_map_payload, "depth_map_b64")
            if (
                depth_array.dtype != np.float32
                or np.isinf(depth_array).any()
                or not np.isfinite(depth_array).any()
                or np.any(depth_array[np.isfinite(depth_array)] <= 0)
            ):
                raise ValueError("depth_map_b64 must contain positive float32 meters or NaN unknowns.")
            if mask_shape is not None and depth_array.shape != mask_shape:
                raise ValueError("Diagnostic depth and mask array dimensions must match.")
        elif foods:
            raise ValueError("depth_map_b64 is required when foods are present.")

    return response  # type: ignore[return-value]


def validate_error_response(response: object) -> ErrorResponse:
    """Validate the stable FastAPI error body used by the Backend client."""
    if (
        not isinstance(response, dict)
        or set(response) != {"detail"}
        or not isinstance(response["detail"], str)
        or not response["detail"].strip()
    ):
        raise ValueError("Vision Service error response must contain a non-empty detail.")
    return response  # type: ignore[return-value]


def validate_inference_result(result: InferenceResult) -> None:
    """Validate pipeline output before the application service consumes it."""
    if len(result.foods) != len(result.masks):
        raise ValueError("Inference foods and masks must have matching lengths.")

    if result.image_width <= 0 or result.image_height <= 0:
        raise ValueError("Inference image dimensions must be positive.")
    if result.depth_unit != "meters":
        raise ValueError("Inference depth unit must be meters.")

    if result.depth_map is None:
        if result.foods or result.masks:
            raise ValueError("Depth may be omitted only for an empty detection result.")
        return

    if (
        not isinstance(result.depth_map, np.ndarray)
        or result.depth_map.ndim != 2
        or result.depth_map.shape != (result.image_height, result.image_width)
        or not np.issubdtype(result.depth_map.dtype, np.floating)
    ):
        raise ValueError("Inference depth map has an invalid shape or type.")

    # MoGe-2 uses a validity mask for pixels with valid geometry. Unknown
    # pixels are represented as NaN; infinities and non-positive finite
    # depths are never valid production measurements.
    valid_depth = np.isfinite(result.depth_map)
    if (
        not valid_depth.any()
        or np.isinf(result.depth_map).any()
        or np.any(result.depth_map[valid_depth] <= 0)
    ):
        raise ValueError("Inference depth map contains invalid metric depth values.")

    for food, mask in zip(result.foods, result.masks):
        if (
            not isinstance(food.label, str)
            or not food.label.strip()
            or len(food.label.strip()) > MAX_FOOD_LABEL_LENGTH
        ):
            raise ValueError("Inference returned an invalid food label.")
        if (
            not is_finite_number(food.score)
            or not 0.0 <= float(food.score) <= 1.0
        ):
            raise ValueError("Inference returned an invalid detection score.")
        if (
            not isinstance(mask, np.ndarray)
            or mask.dtype != np.bool_
            or mask.shape != result.depth_map.shape
        ):
            raise ValueError("Inference returned an invalid food mask.")
        if not np.any(mask):
            raise ValueError("Inference returned an empty food mask.")
        # A food mask may contain no valid depth pixels. Keep the detection
        # in the response with null depth statistics; volume calculation
        # marks that food as unreliable instead of failing the whole request.
        if food.mask_pixels != int(np.count_nonzero(mask)):
            raise ValueError("Inference mask pixel count does not match its mask.")
