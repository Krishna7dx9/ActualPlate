import logging

from fastapi import APIRouter, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from vision_service.config import MAX_IMAGE_UPLOAD_BYTES
from vision_service.modules.food_analysis import service
from vision_service.modules.food_analysis.auth import (
    VisionAuthenticationError,
    check_auth,
)
from vision_service.modules.food_analysis.inference.models import ModelInitializationError
from vision_service.modules.food_analysis.inference.types import InferenceStageError
from vision_service.modules.food_analysis.validation import (
    VisionInputValidationError,
    parse_food_labels,
    parse_scale_map,
    validate_request_fields,
    validate_uploaded_image,
    validate_upload_size,
)


logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/detect")
async def detect(
    request: Request,
    file: UploadFile = File(...),
    labels: str = Form(...),
    include_arrays: bool = Form(False),
    scale_map: str | None = Form(None),
    x_api_token: str | None = Header(default=None, alias="x-api-token"),
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)

    try:
        check_auth(x_api_token)
    except VisionAuthenticationError as exc:
        logger.warning(
            "Vision request authentication failed",
            extra={
                "event": "vision_request_rejected",
                "request_id": request_id,
                "category": "authentication",
                "status_code": 401,
            },
        )
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    try:
        form_data = await request.form()
        validate_request_fields(form_data)

        food_labels = parse_food_labels(labels)
        parsed_scale_map = parse_scale_map(scale_map)

        # UploadFile.size is calculated by the multipart parser. Use it for an
        # early rejection, then enforce the same limit on a bounded stream read.
        if file.size is not None:
            validate_upload_size(file.size)

        image_bytes = await file.read(MAX_IMAGE_UPLOAD_BYTES + 1)
        validate_upload_size(len(image_bytes))

        declared_media_type = (
            (file.content_type or "").split(";", 1)[0].strip().lower()
        )
        await run_in_threadpool(
            validate_uploaded_image,
            image_bytes,
            declared_media_type,
        )
    except VisionInputValidationError as exc:
        logger.warning(
            "Vision request input validation failed",
            extra={
                "event": "vision_request_rejected",
                "request_id": request_id,
                "category": "validation",
                "status_code": exc.status_code,
            },
        )
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.detail,
        ) from exc

    try:
        response_data = await service.analyze_food_image(
            image_bytes=image_bytes,
            labels=food_labels,
            scale_map=parsed_scale_map,
            include_arrays=include_arrays,
            request_id=request_id,
        )
        return JSONResponse(content=response_data)
    except ModelInitializationError as exc:
        logger.error(
            "Vision model initialization is unavailable",
            extra={
                "event": "vision_processing_failed",
                "request_id": request_id,
                "category": "model_initialization",
                "exception_type": type(exc).__name__,
                "status_code": 503,
            },
        )
        raise HTTPException(
            status_code=503,
            detail="Vision models are not ready.",
        ) from exc
    except InferenceStageError as exc:
        logger.error(
            "Vision inference stage failed",
            extra={
                "event": "vision_processing_failed",
                "request_id": request_id,
                "category": "inference",
                "inference_stage": exc.stage,
                "exception_type": type(exc).__name__,
                "status_code": 500,
            },
        )
        raise HTTPException(
            status_code=500,
            detail="Vision inference could not be completed.",
        ) from exc
    except Exception as exc:
        logger.error(
            "Vision inference request failed",
            extra={
                "event": "vision_processing_failed",
                "request_id": request_id,
                "category": "internal_error",
                "exception_type": type(exc).__name__,
                "status_code": 500,
            },
        )
        raise HTTPException(
            status_code=500,
            detail="Vision inference could not be completed.",
        ) from exc
