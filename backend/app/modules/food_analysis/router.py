from fastapi import APIRouter, File, UploadFile
from fastapi.responses import StreamingResponse

from backend.app.modules.food_analysis import service, streaming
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
    return await service.process_image(image)
