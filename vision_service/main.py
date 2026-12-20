from fastapi import FastAPI

from vision_service.config import VISION_API_TITLE, VISION_API_VERSION
from vision_service.modules.food_analysis.router import router as food_analysis_router
from vision_service.modules.health.router import router as health_router


def create_app() -> FastAPI:
    """Create the Vision Service application and register its routers."""
    application = FastAPI(
        title=VISION_API_TITLE,
        version=VISION_API_VERSION,
    )
    application.include_router(health_router)
    application.include_router(food_analysis_router)
    return application


app = create_app()
