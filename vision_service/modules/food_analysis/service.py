"""Food-analysis application use case for the Vision Service."""

import asyncio
import threading
from weakref import WeakKeyDictionary

from starlette.concurrency import run_in_threadpool

from vision_service.config import VISION_MAX_CONCURRENT_INFERENCES
from vision_service.modules.food_analysis.inference.pipeline import detect_and_measure
from vision_service.modules.food_analysis.domain import ScaleMap
from vision_service.modules.food_analysis.response_builder import build_detection_response
from vision_service.modules.food_analysis.types import (
    DetectResponse,
    DiagnosticDetectResponse,
)


# Bound synchronous GPU inference per process without occupying worker threads
# while requests wait for a free inference slot.
_INFERENCE_CONCURRENCY_LIMIT = VISION_MAX_CONCURRENT_INFERENCES
_INFERENCE_SEMAPHORES: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    WeakKeyDictionary()
)
_INFERENCE_SEMAPHORES_LOCK = threading.Lock()


def _get_inference_semaphore() -> asyncio.Semaphore:
    """Return the concurrency semaphore scoped to the current event loop."""
    loop = asyncio.get_running_loop()
    with _INFERENCE_SEMAPHORES_LOCK:
        semaphore = _INFERENCE_SEMAPHORES.get(loop)
        if semaphore is None:
            semaphore = asyncio.Semaphore(_INFERENCE_CONCURRENCY_LIMIT)
            _INFERENCE_SEMAPHORES[loop] = semaphore
        return semaphore


async def analyze_food_image(
    image_bytes: bytes,
    labels: list[str],
    scale_map: ScaleMap,
    include_arrays: bool,
    request_id: str,
) -> DetectResponse | DiagnosticDetectResponse:
    """Run the inference use case and transform its result into API data."""
    async with _get_inference_semaphore():
        inference_result = await run_in_threadpool(
            detect_and_measure,
            image_bytes=image_bytes,
            labels=labels,
        )

    return await run_in_threadpool(
        build_detection_response,
        inference_result,
        scale_map,
        include_arrays,
        request_id,
    )
