from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.config import get_cors_allowed_origins
from backend.app.modules.food_analysis.router import router as upload_router
from backend.app.modules.nutrition.router import router as nutrition_router


def create_app(cors_origins: list[str] | None = None):
    fastapi_app = FastAPI()

    fastapi_app.include_router(nutrition_router)
    fastapi_app.include_router(upload_router)

    @fastapi_app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        import traceback

        print(f"ERROR CAUGHT: {traceback.format_exc()}")
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal Server Error", "error": str(exc)},
        )

    allowed_origins = (
        cors_origins if cors_origins is not None else get_cors_allowed_origins()
    )

    # Wrap the complete application so CORS also applies to server-error responses.
    return CORSMiddleware(
        app=fastapi_app,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )


app = create_app()
