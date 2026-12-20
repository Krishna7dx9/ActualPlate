"""
Thread-safe, process-scoped lifecycle management for Vision Service models.

All required models are loaded as one bundle. A bundle is published only
after Grounding DINO, SAM2 and MoGe have initialized successfully.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

import torch

from vision_service.config import (
    GROUNDING_DINO_MODEL_ID,
    MOGE_MODEL_ID,
    SAM2_MODEL_ID,
    VISION_DEVICE,
)

logger = logging.getLogger(__name__)


class ModelInitializationState(str, Enum):
    NOT_INITIALIZED = "not_initialized"
    LOADING = "loading"
    READY = "ready"
    FAILED = "failed"


class DeviceConfigurationError(RuntimeError):
    """Raised when the requested inference device cannot be used."""


class ModelInitializationError(RuntimeError):
    """Raised when the complete model bundle cannot be initialized."""


@dataclass(frozen=True)
class ModelBundle:
    """The complete, immutable set of model dependencies for this process."""

    processor: Any
    grounding_dino: Any
    sam2_predictor: Any
    moge_model: Any
    device: torch.device


_state_lock = threading.Lock()
_initialization_condition = threading.Condition(_state_lock)
_initialization_state = ModelInitializationState.NOT_INITIALIZED
_model_bundle: ModelBundle | None = None
_selected_device: torch.device | None = None


def _resolve_device(device_setting: str | None = None) -> torch.device:
    """Resolve auto, cpu or an available cuda device; never silently ignore an explicit choice."""
    setting = (device_setting if device_setting is not None else VISION_DEVICE)
    setting = setting.strip().lower()

    if setting == "auto":
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return torch.device("cuda:0")
        return torch.device("cpu")

    if setting == "cpu":
        return torch.device("cpu")

    if setting == "cuda" or setting.startswith("cuda:"):
        try:
            requested_device = torch.device(setting)
        except (RuntimeError, ValueError) as exc:
            raise DeviceConfigurationError(
                f"Invalid VISION_DEVICE value: {setting!r}."
            ) from exc

        if not torch.cuda.is_available():
            raise DeviceConfigurationError(
                "VISION_DEVICE requests CUDA, but CUDA is unavailable."
            )

        device_count = torch.cuda.device_count()
        device_index = requested_device.index if requested_device.index is not None else 0
        if device_index < 0 or device_index >= device_count:
            raise DeviceConfigurationError(
                f"VISION_DEVICE requests cuda:{device_index}, but only "
                f"{device_count} CUDA device(s) are available."
            )
        return torch.device("cuda", device_index)

    raise DeviceConfigurationError(
        "VISION_DEVICE must be 'auto', 'cpu', 'cuda' or a valid 'cuda:N' device."
    )


def _load_component(
    model_name: str,
    loader: Callable[[], Any],
) -> Any:
    """Load one model dependency and record its outcome and elapsed time."""
    started_at = time.perf_counter()
    logger.info(
        "Vision model loading started",
        extra={
            "event": "vision_model_load_started",
            "category": "model_initialization",
            "model_name": model_name,
        },
    )
    try:
        component = loader()
    except Exception as exc:
        logger.error(
            "Vision model loading failed",
            extra={
                "event": "vision_model_load_failed",
                "category": "model_initialization",
                "model_name": model_name,
                "duration_seconds": round(time.perf_counter() - started_at, 3),
                "exception_type": type(exc).__name__,
            },
        )
        raise

    logger.info(
        "Vision model loading succeeded",
        extra={
            "event": "vision_model_load_succeeded",
            "category": "model_initialization",
            "model_name": model_name,
            "duration_seconds": round(time.perf_counter() - started_at, 3),
        },
    )
    return component


def _load_grounding_dino(device: torch.device) -> tuple[Any, Any]:
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    processor = AutoProcessor.from_pretrained(GROUNDING_DINO_MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        GROUNDING_DINO_MODEL_ID
    )
    model.to(device)
    model.eval()
    return processor, model


def _load_sam2_predictor(device: torch.device) -> Any:
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    # The device must be passed to SAM2's builder; its default is CUDA.
    predictor = SAM2ImagePredictor.from_pretrained(
        SAM2_MODEL_ID,
        device=str(device),
    )
    sam_model = getattr(predictor, "model", None)
    if sam_model is None:
        raise RuntimeError("SAM2 predictor did not expose its underlying model.")

    sam_model.to(device)
    sam_model.eval()
    return predictor


def _load_moge(device: torch.device) -> Any:
    from moge.model.v2 import MoGeModel

    model = MoGeModel.from_pretrained(MOGE_MODEL_ID)
    model.to(device)
    model.eval()
    return model


def ensure_models_loaded() -> ModelBundle:
    """
    Ensure all required models are initialized exactly once per process.

    Concurrent callers wait for the active attempt and share its result.
    Model references remain local until every dependency loads successfully,
    so a partial initialization is never visible. A later request can retry
    after a failed attempt.
    """
    global _initialization_state, _model_bundle, _selected_device

    with _initialization_condition:
        if (
            _initialization_state is ModelInitializationState.READY
            and _model_bundle is not None
        ):
            return _model_bundle

        if _initialization_state is ModelInitializationState.LOADING:
            while _initialization_state is ModelInitializationState.LOADING:
                _initialization_condition.wait()

            if (
                _initialization_state is ModelInitializationState.READY
                and _model_bundle is not None
            ):
                return _model_bundle

            raise ModelInitializationError(
                "The active model initialization attempt failed. A later request may retry."
            )

        _initialization_state = ModelInitializationState.LOADING
        _selected_device = None

    started_at = time.perf_counter()
    logger.info(
        "Vision model bundle initialization started",
        extra={
            "event": "vision_models_initialization_started",
            "category": "model_initialization",
        },
    )

    try:
        device = _resolve_device()
        with _state_lock:
            _selected_device = device

        logger.info(
            "Vision inference device selected",
            extra={
                "event": "vision_device_selected",
                "device": str(device),
            },
        )

        processor, grounding_dino = _load_component(
            "grounding_dino",
            lambda: _load_grounding_dino(device),
        )
        if processor is None or grounding_dino is None:
            raise RuntimeError(
                "Model loader returned no instance for required component(s): "
                "grounding_dino_processor, grounding_dino_model."
            )

        sam2_predictor = _load_component(
            "sam2",
            lambda: _load_sam2_predictor(device),
        )
        if sam2_predictor is None:
            raise RuntimeError("Model loader returned no instance for required component: sam2_predictor.")

        moge_model = _load_component(
            "moge",
            lambda: _load_moge(device),
        )
        if moge_model is None:
            raise RuntimeError("Model loader returned no instance for required component: moge_model.")

        bundle = ModelBundle(
            processor=processor,
            grounding_dino=grounding_dino,
            sam2_predictor=sam2_predictor,
            moge_model=moge_model,
            device=device,
        )
    except Exception as exc:
        duration = round(time.perf_counter() - started_at, 3)
        with _initialization_condition:
            _model_bundle = None
            _selected_device = None
            _initialization_state = ModelInitializationState.FAILED
            _initialization_condition.notify_all()

        logger.error(
            "Vision model bundle initialization failed",
            extra={
                "event": "vision_models_initialization_failed",
                "category": "model_initialization",
                "duration_seconds": duration,
                "exception_type": type(exc).__name__,
            },
        )
        raise ModelInitializationError(
            "Vision models could not be initialized. A later request may retry."
        ) from exc

    with _initialization_condition:
        _model_bundle = bundle
        _selected_device = device
        _initialization_state = ModelInitializationState.READY
        _initialization_condition.notify_all()

    logger.info(
        "Vision model bundle initialization succeeded",
        extra={
            "event": "vision_models_initialization_succeeded",
            "category": "model_initialization",
            "duration_seconds": round(time.perf_counter() - started_at, 3),
            "device": str(device),
            "model_names": ["grounding_dino", "sam2", "moge"],
        },
    )
    return bundle


def get_grounding_dino() -> tuple[Any, Any]:
    bundle = ensure_models_loaded()
    return bundle.processor, bundle.grounding_dino


def get_sam2_predictor() -> Any:
    return ensure_models_loaded().sam2_predictor


def get_moge() -> Any:
    return ensure_models_loaded().moge_model


def get_device() -> torch.device:
    return ensure_models_loaded().device


def get_model_status() -> dict[str, Any]:
    """Return a stable, non-sensitive snapshot for health checks and diagnostics."""
    with _state_lock:
        return {
            "state": _initialization_state.value,
            "models_loaded": _model_bundle is not None,
            "device": str(_selected_device) if _selected_device is not None else None,
        }


def models_loaded() -> bool:
    return bool(get_model_status()["models_loaded"])
