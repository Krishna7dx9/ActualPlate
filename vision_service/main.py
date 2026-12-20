import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from vision_service.config import VISION_API_TITLE, VISION_API_VERSION
from vision_service.modules.food_analysis.router import router as food_analysis_router
from vision_service.modules.health.router import router as health_router
from vision_service.observability.logging import configure_logging
from vision_service.observability.middleware import RequestObservabilityMiddleware


logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Create the Vision Service application and register observability."""
    configure_logging()

    application = FastAPI(
        title=VISION_API_TITLE,
        version=VISION_API_VERSION,
    )
    application.add_middleware(RequestObservabilityMiddleware)
    application.include_router(health_router)
    application.include_router(food_analysis_router)

    @application.exception_handler(RequestValidationError)
    async def request_validation_error_handler(
        request: Request,
        _exc: RequestValidationError,
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.warning(
            "Vision request schema validation failed",
            extra={
                "event": "vision_request_validation_failed",
                "request_id": request_id,
                "category": "validation",
                "status_code": 422,
            },
        )
        return JSONResponse(
            status_code=422,
            content={"detail": "Request validation failed."},
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.error(
            "Unhandled Vision Service application error",
            extra={
                "event": "vision_unhandled_exception",
                "request_id": request_id,
                "category": "internal_error",
                "exception_type": type(exc).__name__,
                "status_code": 500,
            },
        )
        headers = {"X-Request-ID": request_id} if request_id else None
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal Server Error"},
            headers=headers,
        )

    return application


app = create_app()
