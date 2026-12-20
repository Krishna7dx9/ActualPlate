from fastapi import APIRouter

from vision_service.modules.food_analysis.inference.models import models_loaded


router = APIRouter()


@router.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "service": "ActualPlate Vision API",
        "models_loaded": models_loaded(),
    }
