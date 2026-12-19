from fastapi import APIRouter, File, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from backend.app.modules.food_analysis import service, streaming


router = APIRouter()


@router.post("/upload-image-stream")
async def upload_image_stream(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        return JSONResponse(status_code=400, content={"error": "Only image files allowed"})

    return StreamingResponse(
        streaming.process_image_stream(file),
        media_type="text/event-stream",
        headers={"X-Accel-Buffering": "no"},
    )


@router.post("/upload-image")
async def upload_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        return JSONResponse(status_code=400, content={"error": "Only image files allowed"})

    return await service.process_image(file)
