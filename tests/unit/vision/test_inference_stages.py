import asyncio
import inspect
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from weakref import WeakKeyDictionary

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, patch
from PIL import Image
from io import BytesIO

os.environ.setdefault("VISION_API_TOKEN", "test-token")

from vision_service.main import app
from vision_service import config
from vision_service.modules.food_analysis import service
from vision_service.modules.food_analysis.inference import pipeline
from vision_service.modules.food_analysis.inference.stages.depth_estimation import estimate_depth
from vision_service.modules.food_analysis.inference.stages.detection import run_detection
from vision_service.modules.food_analysis.inference.stages.segmentation import run_segmentation
from vision_service.modules.food_analysis.inference.types import (
    DepthEstimate,
    Detection,
    DetectionBatch,
    InferenceStageError,
    Segmentation,
    SegmentationBatch,
)
from vision_service.modules.food_analysis.inference.types import InferenceResult


def make_image_bytes(size=(16, 16)) -> bytes:
    image = Image.new("RGB", size, color="white")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def make_detection_batch(width=16, height=16, count=1):
    detections = tuple(
        Detection(
            detection_id=index,
            label=f"food-{index}",
            score=0.9,
            box=(float(index + 1), 1.0, float(index + 5), 6.0),
        )
        for index in range(count)
    )
    return DetectionBatch(
        image_width=width,
        image_height=height,
        detections=detections,
    )


class FakeDetectionProcessor:
    def __init__(self, output):
        self.output = output
        self.received_threshold = None

    def __call__(self, **kwargs):
        assert kwargs["text"]
        return {"input_ids": torch.tensor([[1, 2]])}

    def post_process_grounded_object_detection(self, *_args, **kwargs):
        self.received_threshold = (
            kwargs["threshold"],
            kwargs["text_threshold"],
        )
        return [self.output]


def test_detection_stage_returns_ordered_validated_contract():
    processor = FakeDetectionProcessor(
        {
            "boxes": torch.tensor([[1.0, 2.0, 8.0, 9.0], [2.0, 3.0, 10.0, 12.0]]),
            "scores": torch.tensor([0.95, 0.82]),
            "text_labels": ["rice", "beans"],
        }
    )
    result = run_detection(
        image=Image.new("RGB", (16, 16)),
        labels=["rice", "beans"],
        processor=processor,
        model=lambda **_kwargs: object(),
        device=torch.device("cpu"),
    )

    assert result.image_width == 16
    assert result.image_height == 16
    assert [item.detection_id for item in result.detections] == [0, 1]
    assert [item.label for item in result.detections] == ["rice", "beans"]
    assert result.detections[0].box == (1.0, 2.0, 8.0, 9.0)
    assert processor.received_threshold is not None


def test_detection_stage_accepts_a_valid_empty_detection_batch():
    processor = FakeDetectionProcessor(
        {
            "boxes": torch.empty((0, 4)),
            "scores": torch.empty((0,)),
            "text_labels": [],
        }
    )
    result = run_detection(
        image=Image.new("RGB", (16, 16)),
        labels=["rice"],
        processor=processor,
        model=lambda **_kwargs: object(),
        device=torch.device("cpu"),
    )

    assert result.detections == ()


@pytest.mark.parametrize(
    "output",
    [
        {
            "boxes": torch.tensor([[1.0, 1.0, 8.0, 8.0]]),
            "scores": torch.tensor([0.9, 0.8]),
            "text_labels": ["rice"],
        },
        {
            "boxes": torch.tensor([[1.0, 1.0, 8.0, 8.0]]),
            "scores": torch.tensor([float("nan")]),
            "text_labels": ["rice"],
        },
        {
            "boxes": torch.tensor([[-1.0, 1.0, 8.0, 8.0]]),
            "scores": torch.tensor([0.9]),
            "text_labels": ["rice"],
        },
        {
            "boxes": torch.tensor([[1.0, 1.0, 1.0, 8.0]]),
            "scores": torch.tensor([0.9]),
            "text_labels": ["rice"],
        },
        {
            "boxes": torch.tensor([[1.0, 1.0, 8.0, 8.0]]),
            "scores": torch.tensor([0.9]),
            "text_labels": [""],
        },
    ],
)
def test_detection_stage_rejects_invalid_model_outputs(output):
    with pytest.raises(InferenceStageError, match="detection"):
        run_detection(
            image=Image.new("RGB", (16, 16)),
            labels=["rice"],
            processor=FakeDetectionProcessor(output),
            model=lambda **_kwargs: object(),
            device=torch.device("cpu"),
        )


def test_detection_stage_converts_model_exceptions_to_stage_errors():
    processor = FakeDetectionProcessor({})

    def fail_model(**_kwargs):
        raise RuntimeError("internal model detail")

    with pytest.raises(InferenceStageError, match="GroundingDINO inference failed"):
        run_detection(
            image=Image.new("RGB", (16, 16)),
            labels=["rice"],
            processor=processor,
            model=fail_model,
            device=torch.device("cpu"),
        )


def test_segmentation_stage_returns_masks_in_detection_order_and_source_dimensions():
    detections = make_detection_batch(count=2)
    
    class Predictor:
        def set_image(self, _image):
            pass

        def predict(self, **_kwargs):
            return np.ones((1, 8, 8), dtype=np.float32), None, None

    result = run_segmentation(
        image=np.zeros((16, 16, 3), dtype=np.uint8),
        detections=detections,
        predictor=Predictor(),
    )

    assert [item.detection_id for item in result.segmentations] == [0, 1]
    assert all(item.mask.shape == (16, 16) for item in result.segmentations)
    assert all(item.mask.dtype == np.bool_ for item in result.segmentations)
    assert all(item.mask.all() for item in result.segmentations)


def test_segmentation_stage_skips_sam2_for_empty_detections():
    class Predictor:
        def set_image(self, _image):
            raise AssertionError("SAM2 should not run for an empty detection batch")

    result = run_segmentation(
        image=np.zeros((16, 16, 3), dtype=np.uint8),
        detections=make_detection_batch(count=0),
        predictor=Predictor(),
    )
    assert result.segmentations == ()


def test_segmentation_stage_rejects_empty_or_malformed_masks():
    class EmptyMaskPredictor:
        def set_image(self, _image):
            pass

        def predict(self, **_kwargs):
            return np.zeros((1, 16, 16), dtype=bool), None, None

    with pytest.raises(InferenceStageError, match="empty"):
        run_segmentation(
            image=np.zeros((16, 16, 3), dtype=np.uint8),
            detections=make_detection_batch(),
            predictor=EmptyMaskPredictor(),
        )


def test_segmentation_stage_rejects_invalid_detection_identity_order():
    detections = DetectionBatch(
        image_width=16,
        image_height=16,
        detections=(
            Detection(1, "rice", 0.9, (1.0, 1.0, 8.0, 8.0)),
        ),
    )
    with pytest.raises(InferenceStageError, match="identities"):
        run_segmentation(
            image=np.zeros((16, 16, 3), dtype=np.uint8),
            detections=detections,
            predictor=object(),
        )


def test_sam2_set_image_and_predict_are_protected_as_one_critical_section():
    class SharedPredictor:
        def __init__(self):
            self.current_image = None
            self.mismatches = []
            self.state_lock = threading.Lock()

        def set_image(self, image):
            self.current_image = int(image[0, 0, 0])
            time.sleep(0.01)

        def predict(self, *, box, multimask_output):
            expected_image = int(box[0])
            if self.current_image != expected_image:
                self.mismatches.append((expected_image, self.current_image))
            time.sleep(0.01)
            mask = np.ones((1, 8, 8), dtype=bool)
            return mask, None, None

    predictor = SharedPredictor()

    def run_for_image(image_id):
        image = np.full((8, 8, 3), image_id, dtype=np.uint8)
        detection = Detection(
            detection_id=0,
            label=f"food-{image_id}",
            score=0.9,
            box=(float(image_id), 1.0, 6.0, 7.0),
        )
        batch = DetectionBatch(
            image_width=8,
            image_height=8,
            detections=(detection,),
        )
        return run_segmentation(
            image=image,
            detections=batch,
            predictor=predictor,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(run_for_image, (1, 2)))

    assert len(results) == 2
    assert predictor.mismatches == []


class FakeDepthModel:
    def __init__(self, prediction=None, error=None):
        self.prediction = prediction
        self.error = error
        self.infer_kwargs = None

    def infer(self, _image_tensor, **kwargs):
        self.infer_kwargs = kwargs
        if self.error:
            raise self.error
        return self.prediction


def test_depth_stage_returns_source_sized_metric_depth_and_ignores_intrinsics():
    model = FakeDepthModel(
        {
            "depth": torch.ones((1, 16, 16)),
            "mask": torch.ones((1, 16, 16), dtype=torch.bool),
            # The production pipeline deliberately does not interpret intrinsics.
            "intrinsics": torch.full((1, 3, 3), float("nan")),
        }
    )
    result = estimate_depth(
        image=np.zeros((16, 16, 3), dtype=np.uint8),
        model=model,
        device=torch.device("cpu"),
    )

    assert result.depth_map.shape == (16, 16)
    assert result.depth_map.dtype == np.float32
    assert np.isfinite(result.depth_map).all()
    assert np.all(result.depth_map == 1.0)
    assert model.infer_kwargs == {"apply_mask": False}


def test_depth_stage_preserves_invalid_moge_pixels_as_nan_without_fabricating_depth():
    depth = torch.ones((1, 16, 16))
    mask = torch.ones((1, 16, 16), dtype=torch.bool)
    mask[:, :4, :] = False
    depth[:, :4, :] = float("inf")

    result = estimate_depth(
        image=np.zeros((16, 16, 3), dtype=np.uint8),
        model=FakeDepthModel({"depth": depth, "mask": mask}),
        device=torch.device("cpu"),
    )

    assert np.isnan(result.depth_map[:4, :]).all()
    assert np.isfinite(result.depth_map[4:, :]).all()
    assert np.all(result.depth_map[4:, :] == 1.0)


@pytest.mark.parametrize(
    "depth",
    [
        torch.full((1, 16, 16), float("nan")),
        torch.full((1, 16, 16), float("inf")),
        torch.full((1, 16, 16), -1.0),
        torch.ones((16, 16, 1)),
        torch.ones((1, 8, 8)),
    ],
)
def test_depth_stage_rejects_invalid_or_mismatched_depth_outputs(depth):
    mask = torch.ones((1, 16, 16), dtype=torch.bool)
    if depth.shape != (1, 16, 16):
        mask = torch.ones_like(depth, dtype=torch.bool)
    with pytest.raises(InferenceStageError, match="depth_estimation"):
        estimate_depth(
            image=np.zeros((16, 16, 3), dtype=np.uint8),
            model=FakeDepthModel({"depth": depth, "mask": mask}),
            device=torch.device("cpu"),
        )


def test_depth_stage_rejects_missing_or_empty_validity_mask():
    with pytest.raises(InferenceStageError, match="validity mask"):
        estimate_depth(
            image=np.zeros((16, 16, 3), dtype=np.uint8),
            model=FakeDepthModel({"depth": torch.ones((1, 16, 16))}),
            device=torch.device("cpu"),
        )

    with pytest.raises(InferenceStageError, match="no valid depth pixels"):
        estimate_depth(
            image=np.zeros((16, 16, 3), dtype=np.uint8),
            model=FakeDepthModel(
                {
                    "depth": torch.ones((1, 16, 16)),
                    "mask": torch.zeros((1, 16, 16), dtype=torch.bool),
                }
            ),
            device=torch.device("cpu"),
        )


def test_depth_stage_rejects_non_positive_or_non_finite_depth_at_valid_pixels():
    for invalid_depth in (float("nan"), float("inf"), 0.0, -1.0):
        with pytest.raises(InferenceStageError, match="invalid metric depth"):
            estimate_depth(
                image=np.zeros((16, 16, 3), dtype=np.uint8),
                model=FakeDepthModel(
                    {
                        "depth": torch.full((1, 16, 16), invalid_depth),
                        "mask": torch.ones((1, 16, 16), dtype=torch.bool),
                    }
                ),
                device=torch.device("cpu"),
            )


def test_depth_stage_maps_model_exceptions_to_stage_errors():
    with pytest.raises(InferenceStageError, match="MoGe-2 depth estimation failed"):
        estimate_depth(
            image=np.zeros((16, 16, 3), dtype=np.uint8),
            model=FakeDepthModel(error=RuntimeError("internal model detail")),
            device=torch.device("cpu"),
        )


def test_pipeline_executes_model_stages_in_order_and_returns_the_same_resized_mask(monkeypatch):
    image_bytes = make_image_bytes()
    mask = np.zeros((16, 16), dtype=bool)
    mask[2:10, 3:11] = True
    events = []
    detections = make_detection_batch()

    monkeypatch.setattr(
        pipeline,
        "ensure_models_loaded",
        lambda: SimpleNamespace(
            processor=object(),
            grounding_dino=object(),
            sam2_predictor=object(),
            moge_model=object(),
            device=torch.device("cpu"),
        ),
    )

    def detect(**_kwargs):
        events.append("detection")
        return detections

    def segment(**_kwargs):
        events.append("segmentation")
        return SegmentationBatch(
            image_shape=(16, 16),
            segmentations=(Segmentation(detection_id=0, mask=mask),),
        )

    def depth(**_kwargs):
        events.append("depth")
        return DepthEstimate(
            depth_map=np.ones((16, 16), dtype=np.float32),
        )

    monkeypatch.setattr(pipeline, "run_detection", detect)
    monkeypatch.setattr(pipeline, "run_segmentation", segment)
    monkeypatch.setattr(pipeline, "estimate_depth", depth)

    result = pipeline.detect_and_measure(image_bytes, ["rice"])

    assert events == ["detection", "segmentation", "depth"]
    assert result.foods[0].label == "food-0"
    assert result.masks[0] is mask
    assert result.foods[0].mask_pixels == int(mask.sum())


def test_pipeline_preserves_food_when_its_mask_has_no_valid_depth(monkeypatch):
    image_bytes = make_image_bytes()
    mask = np.zeros((16, 16), dtype=bool)
    mask[2:10, 3:11] = True
    depth_map = np.ones((16, 16), dtype=np.float32)
    depth_map[mask] = np.nan

    monkeypatch.setattr(
        pipeline,
        "ensure_models_loaded",
        lambda: SimpleNamespace(
            processor=object(),
            grounding_dino=object(),
            sam2_predictor=object(),
            moge_model=object(),
            device=torch.device("cpu"),
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "run_detection",
        lambda **_kwargs: make_detection_batch(),
    )
    monkeypatch.setattr(
        pipeline,
        "run_segmentation",
        lambda **_kwargs: SegmentationBatch(
            image_shape=(16, 16),
            segmentations=(Segmentation(detection_id=0, mask=mask),),
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "estimate_depth",
        lambda **_kwargs: DepthEstimate(depth_map=depth_map),
    )

    result = pipeline.detect_and_measure(image_bytes, ["rice"])

    assert len(result.foods) == 1
    assert result.foods[0].label == "food-0"
    assert result.foods[0].depth_m == {
        "min": None,
        "median": None,
        "max": None,
    }
    assert result.masks[0] is mask
    assert np.isnan(result.depth_map[mask]).all()
    assert np.isfinite(result.depth_map[~mask]).all()

    response = service.build_detection_response(
        result,
        {"food-0": {"thickness": 2.0, "diameter": 3.0}},
        include_arrays=False,
        request_id="invalid-food-depth",
    )
    assert response["foods"][0]["depth_m"] == {
        "min": None,
        "median": None,
        "max": None,
    }
    assert response["foods"][0]["volume_cm3"] is None
    assert response["foods"][0]["volume_status"] == "unreliable"


def test_pipeline_skips_segmentation_and_depth_for_valid_no_detection(monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "ensure_models_loaded",
        lambda: SimpleNamespace(
            processor=object(),
            grounding_dino=object(),
            sam2_predictor=object(),
            moge_model=object(),
            device=torch.device("cpu"),
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "run_detection",
        lambda **_kwargs: make_detection_batch(count=0),
    )

    def unnecessary_stage(**_kwargs):
        raise AssertionError("A later stage must not run after empty detections")

    monkeypatch.setattr(pipeline, "run_segmentation", unnecessary_stage)
    monkeypatch.setattr(pipeline, "estimate_depth", unnecessary_stage)

    result = pipeline.detect_and_measure(make_image_bytes(), ["rice"])

    assert result.foods == []
    assert result.masks == []
    assert result.depth_map is None


@pytest.mark.parametrize(
    ("segmentation_result", "message"),
    [
        (
            SegmentationBatch(
                image_shape=(16, 16),
                segmentations=(),
            ),
            "counts do not match",
        ),
        (
            SegmentationBatch(
                image_shape=(16, 16),
                segmentations=(
                    Segmentation(1, np.ones((16, 16), dtype=bool)),
                ),
            ),
            "identity and ordering",
        ),
        (
            SegmentationBatch(
                image_shape=(8, 8),
                segmentations=(
                    Segmentation(0, np.ones((8, 8), dtype=bool)),
                ),
            ),
            "dimensions do not match",
        ),
    ],
)
def test_pipeline_rejects_detection_mask_mismatches(monkeypatch, segmentation_result, message):
    monkeypatch.setattr(
        pipeline,
        "ensure_models_loaded",
        lambda: SimpleNamespace(
            processor=object(),
            grounding_dino=object(),
            sam2_predictor=object(),
            moge_model=object(),
            device=torch.device("cpu"),
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "run_detection",
        lambda **_kwargs: make_detection_batch(),
    )
    monkeypatch.setattr(
        pipeline,
        "run_segmentation",
        lambda **_kwargs: segmentation_result,
    )
    monkeypatch.setattr(
        pipeline,
        "estimate_depth",
        lambda **_kwargs: DepthEstimate(
            depth_map=np.ones((16, 16), dtype=np.float32),
        ),
    )

    with pytest.raises(InferenceStageError, match=message):
        pipeline.detect_and_measure(make_image_bytes(), ["rice"])


def test_service_uses_pipeline_as_its_only_inference_entry_point():
    source = inspect.getsource(service)
    assert "detect_and_measure" in source
    assert "run_detection" not in source
    assert "run_segmentation" not in source
    assert "estimate_depth" not in source


def test_no_food_response_keeps_depth_fields_explicitly_null():
    result = InferenceResult(
        foods=[],
        image_width=16,
        image_height=16,
        depth_unit="meters",
        depth_map=None,
        masks=[],
    )

    response = service.build_detection_response(
        result,
        parsed_scale_map={},
        include_arrays=True,
        request_id="test-request",
    )

    assert response["foods"] == []
    assert response["depth_b64"] is None
    assert response["depth_map_b64"] is None
    assert "focal_length_px" not in response


def test_configured_gpu_inference_concurrency_limit_is_enforced(monkeypatch):
    monkeypatch.setattr(service, "_INFERENCE_CONCURRENCY_LIMIT", 2)
    monkeypatch.setattr(service, "_INFERENCE_SEMAPHORES", WeakKeyDictionary())

    active = 0
    maximum_active = 0
    counter_lock = threading.Lock()

    def fake_pipeline(**_kwargs):
        nonlocal active, maximum_active
        with counter_lock:
            active += 1
            maximum_active = max(maximum_active, active)
        time.sleep(0.025)
        with counter_lock:
            active -= 1
        return InferenceResult(
            foods=[],
            image_width=16,
            image_height=16,
            depth_unit="meters",
            depth_map=None,
            masks=[],
        )

    monkeypatch.setattr(service, "detect_and_measure", fake_pipeline)

    async def run_requests():
        return await asyncio.gather(
            *[
                service.analyze_food_image(
                    image_bytes=b"unused-in-test",
                    labels=["rice"],
                    scale_map={},
                    include_arrays=False,
                    request_id=str(index),
                )
                for index in range(8)
            ]
        )

    responses = asyncio.run(run_requests())

    assert len(responses) == 8
    assert maximum_active == 2



@pytest.mark.parametrize(
    "setting_value",
    ["nan", "inf", "-inf", "-0.01", "1.01", "invalid"],
)
def test_detection_threshold_configuration_rejects_invalid_values(
    monkeypatch,
    setting_value,
):
    monkeypatch.setenv("BOX_THRESHOLD", setting_value)
    with pytest.raises(ValueError, match="BOX_THRESHOLD"):
        config._threshold_setting("BOX_THRESHOLD", 0.35)


@pytest.mark.parametrize("setting_value", ["0", "-1", "1.5", "invalid"])
def test_inference_concurrency_setting_requires_a_positive_integer(
    monkeypatch,
    setting_value,
):
    monkeypatch.setenv("VISION_MAX_CONCURRENT_INFERENCES", setting_value)
    with pytest.raises(ValueError, match="VISION_MAX_CONCURRENT_INFERENCES"):
        config._positive_int_setting("VISION_MAX_CONCURRENT_INFERENCES", 1)


def test_router_returns_controlled_error_for_known_inference_stage_failure():
    client = TestClient(app)
    with patch(
        "vision_service.modules.food_analysis.router.service.analyze_food_image",
        new_callable=AsyncMock,
        side_effect=InferenceStageError("detection", "private model details"),
    ):
        response = client.post(
            "/detect",
            files={
                "file": (
                    "meal.png",
                    make_image_bytes(),
                    "image/png",
                )
            },
            data={"labels": "rice"},
            headers={"x-api-token": "test-token"},
        )

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Vision inference could not be completed."
    }
    assert "private model details" not in response.text



def test_pipeline_rejects_invalid_detection_before_segmentation(monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "ensure_models_loaded",
        lambda: SimpleNamespace(
            processor=object(),
            grounding_dino=object(),
            sam2_predictor=object(),
            moge_model=object(),
            device=torch.device("cpu"),
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "run_detection",
        lambda **_kwargs: DetectionBatch(
            image_width=16,
            image_height=16,
            detections=(
                Detection(0, "rice", 0.9, (-1.0, 1.0, 8.0, 8.0)),
            ),
        ),
    )

    def segmentation_must_not_run(**_kwargs):
        raise AssertionError("Segmentation must not receive invalid detections")

    monkeypatch.setattr(pipeline, "run_segmentation", segmentation_must_not_run)

    with pytest.raises(InferenceStageError, match="invalid detection"):
        pipeline.detect_and_measure(make_image_bytes(), ["rice"])


def test_pipeline_rejects_invalid_segmentation_before_depth(monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "ensure_models_loaded",
        lambda: SimpleNamespace(
            processor=object(),
            grounding_dino=object(),
            sam2_predictor=object(),
            moge_model=object(),
            device=torch.device("cpu"),
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "run_detection",
        lambda **_kwargs: make_detection_batch(),
    )
    monkeypatch.setattr(
        pipeline,
        "run_segmentation",
        lambda **_kwargs: SegmentationBatch(
            image_shape=(16, 16),
            segmentations=(
                Segmentation(0, np.ones((16, 16), dtype=np.uint8)),
            ),
        ),
    )

    def depth_must_not_run(**_kwargs):
        raise AssertionError("Depth estimation must not receive invalid masks")

    monkeypatch.setattr(pipeline, "estimate_depth", depth_must_not_run)

    with pytest.raises(InferenceStageError, match="invalid mask"):
        pipeline.detect_and_measure(make_image_bytes(), ["rice"])


def test_pipeline_rejects_invalid_depth_before_result_assembly(monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "ensure_models_loaded",
        lambda: SimpleNamespace(
            processor=object(),
            grounding_dino=object(),
            sam2_predictor=object(),
            moge_model=object(),
            device=torch.device("cpu"),
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "run_detection",
        lambda **_kwargs: make_detection_batch(),
    )
    monkeypatch.setattr(
        pipeline,
        "run_segmentation",
        lambda **_kwargs: SegmentationBatch(
            image_shape=(16, 16),
            segmentations=(
                Segmentation(0, np.ones((16, 16), dtype=bool)),
            ),
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "estimate_depth",
        lambda **_kwargs: DepthEstimate(
            depth_map=np.zeros((16, 16), dtype=np.float32),
        ),
    )

    with pytest.raises(InferenceStageError, match="invalid result"):
        pipeline.detect_and_measure(make_image_bytes(), ["rice"])


@pytest.mark.parametrize("threshold", [0.0, 0.35, 1.0])
def test_detection_threshold_configuration_accepts_valid_boundaries(
    monkeypatch,
    threshold,
):
    monkeypatch.setenv("TEXT_THRESHOLD", str(threshold))
    assert config._threshold_setting("TEXT_THRESHOLD", 0.25) == threshold
