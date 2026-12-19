from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
from backend.app.main import app

client = TestClient(app)

@patch("requests.post")
@patch("backend.app.modules.food_analysis.service.detect_food")
def test_single_food(mock_detect_food, mock_requests_post, valid_image_bytes):
    mock_detect_food.return_value = [
        {"search_query": "pizza", "density_g_cm3": 1.0, "estimated_thickness_cm": 2.0, "estimated_diameter_cm": 10.0}
    ]
    
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "foods": [{"label": "pizza", "volume_cm3": 250.0, "volume_status": "valid", "bbox": [10, 10, 100, 100], "mask_b64": "fake"}],
        "image_width": 100, "image_height": 100, "focal_length_px": 50, "depth_unit": "meters", "depth_b64": "fake"
    }
    mock_requests_post.return_value = mock_response

    response = client.post(
        "/upload-image",
        files={"file": ("pizza.jpg", valid_image_bytes, "image/jpeg")}
    )
    assert response.status_code == 200

def test_invalid_file():
    # This now hits the validation in upload.py, so it doesn't need mocks
    response = client.post(
        "/upload-image",
        files={"file": ("doc.pdf", b"fake", "application/pdf")}
    )
    assert response.status_code == 415
    assert response.json() == {"detail": "Unsupported image media type"}