from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from backend.app.integrations.vision_service_client import VisionServiceError
from backend.app.modules.food_analysis import service, streaming
from backend.app.modules.food_analysis.providers.food_recognition import (
    FoodRecognitionError,
)
from backend.app.modules.food_analysis.validation import validate_image_upload


router = APIRouter()


@router.post("/upload-image-stream")
async def upload_image_stream(file: UploadFile = File(...)):
    image = await validate_image_upload(file)

    return StreamingResponse(
        streaming.process_image_stream(image),
        media_type="text/event-stream",
        headers={"X-Accel-Buffering": "no"},
    )


@router.post("/upload-image")
async def upload_image(file: UploadFile = File(...)):
    image = await validate_image_upload(file)

    try:
        return await service.process_image(image)
    except FoodRecognitionError as exc:
        raise HTTPException(
            status_code=503,
            detail="Food recognition service is temporarily unavailable.",
        ) from exc
    except VisionServiceError as exc:
        raise HTTPException(
            status_code=503,
            detail="Vision analysis service is temporarily unavailable.",
        ) from exc
