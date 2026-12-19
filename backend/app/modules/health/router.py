from fastapi import APIRouter, HTTPException, Request, status


router = APIRouter(tags=["health"])


@router.get("/health/live", summary="Check whether the backend process is alive")
async def liveness():
    """Return success while the application process can serve HTTP requests."""
    return {"status": "alive"}


@router.get("/health/ready", summary="Check whether the backend has completed startup")
async def readiness(request: Request):
    """Return 503 until application startup has completed."""
    if not request.app.state.ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service Unavailable",
        )

    # External providers are called per request; this endpoint does not probe them.
    return {"status": "ready"}
