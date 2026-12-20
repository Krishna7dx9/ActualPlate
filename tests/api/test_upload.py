import base64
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
def test_single_food(mock_detect_food, mock_requests_post, valid_image_bytes):
    mock_detect_food.return_value = [
        {
            "search_query": "pizza",
            "density_g_cm3": 1.0,
            "estimated_thickness_cm": 2.0,
            "estimated_diameter_cm": 10.0,
        }
    ]

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "foods": [
            {
                "label": "pizza",
                "volume_cm3": 250.0,
                "volume_status": "valid",
                "bbox": [10, 10, 100, 100],
                "mask_b64": _mask_png_base64(100, 100),
            }
        ],
        "image_width": 100,
        "image_height": 100,
        "depth_unit": "meters",
        "depth_b64": "fake",
    }
    mock_requests_post.return_value = mock_response

    response = client.post(
        "/upload-image",
        files={"file": ("pizza.jpg", valid_image_bytes, "image/jpeg")},
    )
    assert response.status_code == 200


def test_invalid_file():
    response = client.post(
        "/upload-image",
        files={"file": ("doc.pdf", b"fake", "application/pdf")},
    )
    assert response.status_code == 415
    assert response.json() == {"detail": "Unsupported image media type"}
