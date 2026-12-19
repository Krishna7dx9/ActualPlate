from unittest.mock import MagicMock, patch

from backend.app.integrations.vision_service_client import VisionServiceClient


def test_detect_sends_original_filename_and_mime_type(tmp_path):
    image_path = tmp_path / "meal.png"
    image_bytes = b"original-png-content"
    image_path.write_bytes(image_bytes)

    response = MagicMock()
    response.json.return_value = {"foods": []}

    client = VisionServiceClient()

    uploaded_details = {}

    def capture_post(*args, **kwargs):
        uploaded_file = kwargs["files"]["file"]
        uploaded_details["filename"] = uploaded_file[0]
        uploaded_details["content"] = uploaded_file[1].read()
        uploaded_details["media_type"] = uploaded_file[2]
        return response

    with patch(
        "backend.app.integrations.vision_service_client.requests.post",
        side_effect=capture_post,
    ):
        result = client.detect(
            image_path=str(image_path),
            labels=["pizza"],
            media_type="image/png",
        )

    assert result == {"foods": []}
    response.raise_for_status.assert_called_once_with()
    assert uploaded_details == {
        "filename": "meal.png",
        "content": image_bytes,
        "media_type": "image/png",
    }
