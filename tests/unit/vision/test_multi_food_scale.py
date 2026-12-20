import base64
import cv2
import pytest
import json
import io
from fastapi.testclient import TestClient
from unittest.mock import patch
import numpy as np
import os
from PIL import Image

# We must set the token before importing the app
os.environ["VISION_API_TOKEN"] = "test-token"

from vision_service.main import app
from vision_service.modules.food_analysis.inference.types import InferenceResult, FoodDetection

client = TestClient(app)



def make_valid_jpeg() -> bytes:
    image = Image.new("RGB", (16, 16), color="blue")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()

@pytest.fixture
def mock_inference_result():
    """Mocks the output of the heavy GPU pipeline."""
    food1 = FoodDetection(
        label="burger",
        score=0.95,
        mask_pixels=250000, # 500x500 area
        depth_m={"min": 1.0, "median": 1.25, "max": 1.5},
        bbox=[10.0, 10.0, 110.0, 110.0], # 100x100 box
    )
    food2 = FoodDetection(
        label="fries",
        score=0.90,
        mask_pixels=250000, 
        depth_m={"min": 1.2, "median": 1.25, "max": 1.3},
        bbox=[200.0, 200.0, 300.0, 300.0], # 100x100 box

    )
    
    # FIX: Make the masks 500x500 to match the depth map
    mask1 = np.ones((500, 500), dtype=bool)
    mask2 = np.ones((500, 500), dtype=bool)
    
    return InferenceResult(
        foods=[food1, food2],
        image_width=500,
        image_height=500,
        depth_unit="meters",
        depth_map=np.tile(np.linspace(1.0, 2.0, 500, dtype=np.float32), (500, 1)), 
        masks=[mask1, mask2]
    )

@patch("vision_service.modules.food_analysis.service.detect_and_measure")
def test_api_applies_per_food_scale_map(mock_detect_and_measure, mock_inference_result):
    """Test that the API correctly parses scale_map and applies correct dimensions."""
    mock_detect_and_measure.return_value = mock_inference_result

    # Build scale_map with DIFFERENT scales
    scale_map_payload = {
        "burger": {"thickness": 5.0, "diameter": 10.0},
        "fries": {"thickness": 1.0, "diameter": 2.0}
    }

    image_bytes = make_valid_jpeg()
    
    response = client.post(
        "/detect",
        files={"file": ("test.jpg", image_bytes, "image/jpeg")},
        data={
            "labels": "burger,fries",
            "scale_map": json.dumps(scale_map_payload)
        },
        headers={"x-api-token": "test-token"}
    )

    # Assertions
    assert response.status_code == 200
    mock_detect_and_measure.assert_called_once_with(
        image_bytes=image_bytes,
        labels=["burger", "fries"],
    )
    data = response.json()
    foods = data["foods"]
    
    assert len(foods) == 2
    
    burger = next(f for f in foods if f["label"] == "burger")
    fries = next(f for f in foods if f["label"] == "fries")

    # Verify Burger Math 
    assert burger["volume_status"] == "valid"
    # burger bbox width = 100. diameter = 10. So cm_per_px = 10/100 = 0.1
    assert abs(burger["scale_factor_applied"] - 0.1) < 0.0001 
    assert "volume_cm3" in burger

    # Verify Fries Math
    assert fries["volume_status"] == "valid"
    # fries bbox width = 100. diameter = 2. So cm_per_px = 2/100 = 0.02
    assert abs(fries["scale_factor_applied"] - 0.02) < 0.0001
    assert "volume_cm3" in fries
    
    # CRUCIAL: Ensure they didn't get the same scale applied
    assert burger["scale_factor_applied"] != fries["scale_factor_applied"]
    print("\n✅ TEST PASSED: Burger and Fries received different scale factors.")

@pytest.mark.parametrize(
    "scale_map",
    [
        {"burger": {"thickness": 0, "diameter": 10.0}},
        {"burger": {"thickness": -1.0, "diameter": 10.0}},
        {"burger": {"thickness": float("nan"), "diameter": 10.0}},
        {"burger": {"thickness": 2.0, "diameter": float("inf")}},
        {"burger": {"thickness": True, "diameter": 10.0}},
        {"burger": {"thickness": 2.0, "diameter": -10.0}},
        {"burger": "not-an-object"},
        {" ": {"thickness": 2.0, "diameter": 10.0}},
    ],
)
def test_api_rejects_invalid_scale_map_values(scale_map):
    response = client.post(
        "/detect",
        files={"file": ("test.jpg", make_valid_jpeg(), "image/jpeg")},
        data={"labels": "burger", "scale_map": json.dumps(scale_map)},
        headers={"x-api-token": "test-token"},
    )

    assert response.status_code == 400


def test_include_arrays_uses_npz_for_mask_and_keeps_raw_depth_separate(
    mock_inference_result,
):
    import base64
    import io
    from vision_service.modules.food_analysis.service import build_detection_response

    original_depth = mock_inference_result.depth_map.copy()
    response = build_detection_response(
        mock_inference_result,
        parsed_scale_map={},
        include_arrays=True,
        request_id="array-contract",
    )

    mask_payload = base64.b64decode(
        response["foods"][0]["mask_b64"],
        validate=True,
    )
    with np.load(io.BytesIO(mask_payload), allow_pickle=False) as archive:
        assert archive.files == ["arr"]
        mask_array = archive["arr"]

    depth_payload = base64.b64decode(response["depth_map_b64"], validate=True)
    with np.load(io.BytesIO(depth_payload), allow_pickle=False) as archive:
        assert archive.files == ["arr"]
        depth_array = archive["arr"]

    preview_payload = base64.b64decode(response["depth_b64"], validate=True)
    preview = cv2.imdecode(
        np.frombuffer(preview_payload, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    assert mask_array.shape == (500, 500)
    assert mask_array.dtype == np.uint8
    assert set(np.unique(mask_array).tolist()) == {1}
    assert depth_array.shape == (500, 500)
    assert depth_array.dtype == np.float32
    assert np.allclose(depth_array, original_depth)
    assert preview is not None
    assert preview.shape == (500, 500, 3)
    assert np.allclose(mock_inference_result.depth_map, original_depth)


def test_response_encodes_each_mask_once_after_inference(mock_inference_result):
    from vision_service.modules.food_analysis import serialization
    from vision_service.modules.food_analysis.service import build_detection_response

    with patch(
        "vision_service.modules.food_analysis.serialization.encode_mask_png",
        wraps=serialization.encode_mask_png,
    ) as encode_mask:
        build_detection_response(
            mock_inference_result,
            parsed_scale_map={},
            include_arrays=False,
            request_id="single-mask-encoding",
        )

    assert encode_mask.call_count == len(mock_inference_result.masks)


def test_api_marks_zero_volume_unreliable_instead_of_valid(mock_inference_result):
    from vision_service.modules.food_analysis.service import build_detection_response

    # A constant depth map produces zero normalized height and therefore zero volume.
    mock_inference_result.depth_map[:] = 1.0
    scale_map = {"burger": {"thickness": 5.0, "diameter": 10.0}}

    response = build_detection_response(
        mock_inference_result,
        scale_map,
        False,
        "test-request",
    )
    food = response["foods"][0]

    assert food["volume_cm3"] is None
    assert food["volume_status"] == "unreliable"


def test_api_marks_missing_scale_unreliable_without_defaulting(mock_inference_result):
    from vision_service.modules.food_analysis.service import build_detection_response

    response = build_detection_response(
        mock_inference_result,
        {},
        False,
        "test-request",
    )
    food = response["foods"][0]

    assert food["volume_cm3"] is None
    assert food["volume_status"] == "unreliable"


def test_api_keeps_gemma_scale_in_volume_calculation(mock_inference_result):
    from vision_service.modules.food_analysis.service import build_detection_response

    response = build_detection_response(
        mock_inference_result,
        {"burger": {"thickness": 5.0, "diameter": 10.0}},
        False,
        "test-request",
    )
    food = response["foods"][0]

    assert food["volume_status"] == "valid"
    assert food["volume_cm3"] > 0
    assert food["scale_factor_applied"] == pytest.approx(0.1)
    encoded_mask = base64.b64decode(food["mask_b64"], validate=True)
    decoded_mask = cv2.imdecode(
        np.frombuffer(encoded_mask, dtype=np.uint8),
        cv2.IMREAD_UNCHANGED,
    )
    assert encoded_mask.startswith(b"\x89PNG\r\n\x1a\n")
    assert decoded_mask.shape == (500, 500)
    assert decoded_mask.dtype == np.uint8
    assert set(np.unique(decoded_mask).tolist()) == {255}



@pytest.mark.parametrize(
    "encode_result",
    [
        (False, np.array([1], dtype=np.uint8)),
        (True, None),
        (True, np.array([], dtype=np.uint8)),
    ],
)
def test_api_rejects_failed_or_empty_depth_preview_encoding(
    mock_inference_result,
    encode_result,
):
    from vision_service.modules.food_analysis.service import build_detection_response

    successful_mask_encoding = (True, np.array([1, 2, 3], dtype=np.uint8))
    with patch(
        "vision_service.modules.food_analysis.serialization.cv2.imencode",
        side_effect=[
            successful_mask_encoding,
            successful_mask_encoding,
            encode_result,
        ],
    ):
        with pytest.raises(RuntimeError, match="Unable to encode depth preview"):
            build_detection_response(
                mock_inference_result,
                {},
                False,
                "test-request",
            )

def test_volume_is_unreliable_when_moge_depth_is_unknown_inside_food_mask(
    mock_inference_result,
):
    from vision_service.modules.food_analysis.service import build_detection_response

    # MoGe validity masking represents unknown geometry as NaN. The
    # production volume calculation must not silently count it as zero height.
    mock_inference_result.depth_map[0, 0] = np.nan

    response = build_detection_response(
        mock_inference_result,
        {
            "burger": {"thickness": 5.0, "diameter": 10.0},
            "fries": {"thickness": 1.0, "diameter": 2.0},
        },
        False,
        "test-request",
    )

    assert all(food["volume_status"] == "unreliable" for food in response["foods"])
    assert all(food["volume_cm3"] is None for food in response["foods"])
    assert all(
        "invalid pixels" in food["volume_error"]
        for food in response["foods"]
    )
