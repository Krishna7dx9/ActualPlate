import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.config import get_cors_allowed_origins
from backend.app.observability.logging import configure_logging
from backend.app.observability.middleware import RequestObservabilityMiddleware


configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Track whether application startup has completed."""
    app.state.ready = False
    logger.info(
        "Application startup started",
        extra={"event": "application_startup"},
    )
    app.state.ready = True
    logger.info(
        "Application startup completed",
        extra={"event": "application_ready"},
    )

    try:
        yield
    finally:
        app.state.ready = False
        logger.info(
            "Application shutdown completed",
            extra={"event": "application_shutdown"},
        )


def create_app(cors_origins: list[str] | None = None):
    # Import routes after logging is configured so import-time application
    # initialization is captured by the structured application logger.
    from backend.app.modules.food_analysis.router import router as upload_router
    from backend.app.modules.health.router import router as health_router
    from backend.app.modules.nutrition.router import router as nutrition_router

    fastapi_app = FastAPI(lifespan=lifespan)
    fastapi_app.state.ready = False

    fastapi_app.include_router(health_router)
    fastapi_app.include_router(nutrition_router)
    fastapi_app.include_router(upload_router)

    @fastapi_app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.exception(
            "Unhandled application exception",
            extra={
                "event": "unhandled_exception",
                "method": request.method,
                "path": request.url.path,
            },
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal Server Error"},
        )

    allowed_origins = (
        cors_origins if cors_origins is not None else get_cors_allowed_origins()
    )

    cors_app = CORSMiddleware(
        app=fastapi_app,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )

    # CORS wraps FastAPI for error responses; request middleware wraps CORS too,
    # so preflight requests also receive request IDs and duration logs.
    return RequestObservabilityMiddleware(app=cors_app)


app = create_app()
