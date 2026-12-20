from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool

from vision_service.config import VISION_API_TITLE
from vision_service.modules.food_analysis.inference.models import (
    ModelInitializationError,
    ensure_models_loaded,
    models_loaded,
)


router = APIRouter()


@router.get("/health/live")
async def liveness() -> dict:
    """Report that the process and HTTP application are alive.

    This endpoint deliberately does not inspect or initialize model state.
    """
    return {
        "status": "alive",
        "service": VISION_API_TITLE,
    }


@router.get("/health/ready")
async def readiness() -> dict:
    """Initialize required inference dependencies and report readiness.

    The service uses lazy model loading. The first readiness probe performs
    initialization; subsequent probes reuse the process-scoped model bundle.
    """
    try:
        bundle = await run_in_threadpool(ensure_models_loaded)
    except ModelInitializationError as exc:
        raise HTTPException(
            status_code=503,
            detail="Vision Service is not ready.",
        ) from exc

    return {
        "status": "ready",
        "service": VISION_API_TITLE,
        "models_loaded": True,
        "device": str(bundle.device),
        "models": {
            "grounding_dino": True,
            "sam2": True,
            "moge": True,
        },
    }


@router.get("/health")
async def health() -> dict:
    """Preserve the existing health response for current callers."""
    return {
        "status": "ok",
        "service": VISION_API_TITLE,
        "models_loaded": models_loaded(),
    }
