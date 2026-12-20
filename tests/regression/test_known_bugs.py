import base64
import json
from unittest.mock import patch, MagicMock

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.app.main import app


client = TestClient(app)


def _mask_png_base64(width: int, height: int) -> str:
    mask = np.full((height, width), 255, dtype=np.uint8)
    success, buffer = cv2.imencode(".png", mask)
    assert success
    return base64.b64encode(buffer.tobytes()).decode("ascii")


@patch("requests.post")
@patch("backend.app.modules.food_analysis.service.detect_food")
def test_regression_multi_food_scale_mapping(
    mock_detect_food,
    mock_requests_post,
    valid_image_bytes,
):
    """Each detected food must retain its own scale measurements."""
    mock_detect_food.return_value = [
        {
            "search_query": "burger",
            "density_g_cm3": 1.0,
            "estimated_thickness_cm": 5.0,
            "estimated_diameter_cm": 10.0,
        },
        {
            "search_query": "fries",
            "density_g_cm3": 1.0,
            "estimated_thickness_cm": 1.0,
            "estimated_diameter_cm": 2.0,
        },
    ]

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "foods": [
            {
                "label": "burger",
                "volume_cm3": 250.0,
                "volume_status": "valid",
                "bbox": [0, 0, 100, 100],
                "mask_b64": _mask_png_base64(300, 300),
            },
            {
                "label": "fries",
                "volume_cm3": 50.0,
                "volume_status": "valid",
                "bbox": [100, 100, 200, 200],
                "mask_b64": _mask_png_base64(300, 300),
            },
        ],
        "image_width": 300,
        "image_height": 300,
        "depth_unit": "meters",
        "depth_b64": "fake",
    }
    mock_requests_post.return_value = mock_response

    response = client.post(
        "/upload-image",
        files={"file": ("food.jpg", valid_image_bytes, "image/jpeg")},
    )

    assert response.status_code == 200

    vision_call = mock_requests_post.call_args_list[0]
    sent_scale_map = json.loads(vision_call.kwargs["data"]["scale_map"])

    assert sent_scale_map["burger"]["thickness"] == 5.0
    assert sent_scale_map["fries"]["thickness"] == 1.0
    assert sent_scale_map["burger"]["diameter"] == 10.0
    assert sent_scale_map["fries"]["diameter"] == 2.0
