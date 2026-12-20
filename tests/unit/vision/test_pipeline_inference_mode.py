from io import BytesIO
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from vision_service.modules.food_analysis.inference import pipeline
from vision_service.modules.food_analysis.inference.types import (
    DepthEstimate,
    Detection,
    DetectionBatch,
    Segmentation,
    SegmentationBatch,
)


def test_inference_pipeline_runs_model_operations_without_grad_tracking(monkeypatch):
    inference_states = []

    class FakeProcessor:
        def __call__(self, **kwargs):
            inference_states.append(torch.is_inference_mode_enabled())
            return {"input_ids": torch.tensor([[1]])}

        def post_process_grounded_object_detection(self, *args, **kwargs):
            inference_states.append(torch.is_inference_mode_enabled())
            return [
                {
                    "boxes": torch.tensor([[1.0, 1.0, 8.0, 8.0]]),
                    "scores": torch.tensor([0.9]),
                    "text_labels": ["food"],
                }
            ]

    class FakeGroundingModel:
        def __call__(self, **kwargs):
            inference_states.append(torch.is_inference_mode_enabled())
            return object()

    class FakeSam2Predictor:
        def set_image(self, image):
            inference_states.append(torch.is_inference_mode_enabled())

        def predict(self, **kwargs):
            inference_states.append(torch.is_inference_mode_enabled())
            return np.ones((1, 16, 16), dtype=bool), None, None

    class FakeMoGeModel:
        def infer(self, image_tensor, **kwargs):
            inference_states.append(torch.is_inference_mode_enabled())
            assert kwargs == {"apply_mask": False}
            intrinsics = torch.tensor(
                [[[800.0, 0.0, 0.0], [0.0, 800.0, 0.0], [0.0, 0.0, 1.0]]]
            )
            return {
                "depth": torch.ones((1, 16, 16)),
                "mask": torch.ones((1, 16, 16), dtype=torch.bool),
                "intrinsics": intrinsics,
            }

    monkeypatch.setattr(
        pipeline,
        "ensure_models_loaded",
        lambda: SimpleNamespace(
            processor=FakeProcessor(),
            grounding_dino=FakeGroundingModel(),
            sam2_predictor=FakeSam2Predictor(),
            moge_model=FakeMoGeModel(),
            device=torch.device("cpu"),
        ),
    )

    image = Image.new("RGB", (16, 16), color="white")
    image_buffer = BytesIO()
    image.save(image_buffer, format="JPEG")

    result = pipeline.detect_and_measure(
        image_bytes=image_buffer.getvalue(),
        labels=["food"],
    )

    assert result.foods[0].label == "food"
    assert inference_states
    assert all(inference_states)
