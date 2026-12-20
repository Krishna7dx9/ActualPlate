import logging
import uuid

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from vision_service.modules.food_analysis import service
from vision_service.modules.food_analysis.auth import (
    VisionAuthenticationError,
    check_auth,
)
from vision_service.modules.food_analysis.inference.models import ModelInitializationError
from vision_service.modules.food_analysis.validation import (
    SUPPORTED_MEDIA_TYPES,
    VisionInputValidationError,
    parse_food_labels,
    parse_scale_map,
    validate_uploaded_image,
)


logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/detect")
async def detect(
    file: UploadFile = File(...),
    labels: str = Form(...),
    include_arrays: bool = Form(False),
    debug: bool = Form(False),
    focal_px: float | None = Form(None),
    scale_map: str | None = Form(None),
    x_api_token: str | None = Header(default=None, alias="x-api-token"),
) -> JSONResponse:
    try:
        check_auth(x_api_token)
    except VisionAuthenticationError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    request_id = str(uuid.uuid4())

    declared_media_type = (
        (file.content_type or "").split(";", 1)[0].strip().lower()
    )
    if declared_media_type not in SUPPORTED_MEDIA_TYPES.values():
        raise HTTPException(status_code=415, detail="Unsupported image media type.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        await run_in_threadpool(
            validate_uploaded_image,
            image_bytes,
            declared_media_type,
        )
        food_labels = parse_food_labels(labels)
        parsed_scale_map = parse_scale_map(scale_map)
    except VisionInputValidationError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.detail,
        ) from exc

    try:
        response_data = await service.analyze_food_image(
            image_bytes=image_bytes,
            labels=food_labels,
            focal_px_override=focal_px,
            scale_map=parsed_scale_map,
            include_arrays=include_arrays,
            request_id=request_id,
        )
        return JSONResponse(content=response_data)
    except HTTPException:
        raise
    except ModelInitializationError as exc:
        raise HTTPException(
            status_code=503,
            detail="Vision models are not ready.",
        ) from exc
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
