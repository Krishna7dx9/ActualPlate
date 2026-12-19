import asyncio
from io import BytesIO
import threading
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.config import get_max_image_upload_bytes
from backend.app.main import create_app
from backend.app.modules.food_analysis.types import ValidatedImage
from backend.app.modules.food_analysis.validation import validate_image_upload


client = TestClient(create_app(cors_origins=[]))


def make_image(image_format: str) -> bytes:
    image = Image.new("RGB", (16, 16), color="blue")
    output = BytesIO()
    image.save(output, format=image_format)
    return output.getvalue()


@pytest.mark.parametrize(
    ("image_format", "mime_type"),
    [
        ("JPEG", "image/jpeg"),
        ("PNG", "image/png"),
        ("WEBP", "image/webp"),
    ],
)
def test_supported_images_preserve_original_bytes_and_format(
    image_format,
    mime_type,
):
    image_bytes = make_image(image_format)

    with patch(
        "backend.app.modules.food_analysis.router.service.process_image",
        new_callable=AsyncMock,
        return_value={"accepted": True},
    ) as mock_process:
        response = client.post(
            "/upload-image",
            files={"file": ("upload.jpg", image_bytes, mime_type)},
        )

    assert response.status_code == 200
    validated_image = mock_process.await_args.args[0]
    assert isinstance(validated_image, ValidatedImage)
    assert validated_image.content == image_bytes
    assert validated_image.media_type == mime_type
    assert validated_image.extension == {
        "JPEG": ".jpg",
        "PNG": ".png",
        "WEBP": ".webp",
    }[image_format]


@pytest.mark.parametrize(
    ("filename", "content", "mime_type", "expected_status", "expected_detail"),
    [
        ("empty.jpg", b"", "image/jpeg", 400, "Uploaded file is empty"),
        ("broken.jpg", b"not-an-image", "image/jpeg", 400, "Uploaded file is not a valid image"),
        ("photo.jpg", make_image("PNG"), "image/jpeg", 415, "Image content does not match the declared media type"),
        ("photo.png", make_image("JPEG"), "image/png", 415, "Image content does not match the declared media type"),
        ("document.pdf", b"%PDF-1.7", "application/pdf", 415, "Unsupported image media type"),
    ],
)
def test_invalid_uploads_are_rejected_before_processing(
    filename,
    content,
    mime_type,
    expected_status,
    expected_detail,
):
    with patch(
        "backend.app.modules.food_analysis.router.service.process_image",
        new_callable=AsyncMock,
    ) as mock_process:
        response = client.post(
            "/upload-image",
            files={"file": (filename, content, mime_type)},
        )

    assert response.status_code == expected_status
    assert response.json() == {"detail": expected_detail}
    mock_process.assert_not_awaited()


def test_empty_upload_is_rejected_even_without_declared_mime_type():
    response = client.post(
        "/upload-image",
        files={"file": ("empty.bin", b"", "")},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "Uploaded file is empty"}


def test_oversized_upload_is_rejected_before_processing(monkeypatch):
    monkeypatch.setenv("MAX_IMAGE_UPLOAD_MB", "1")

    with patch(
        "backend.app.modules.food_analysis.router.service.process_image",
        new_callable=AsyncMock,
    ) as mock_process:
        response = client.post(
            "/upload-image",
            files={"file": ("large.jpg", b"x" * (1024 * 1024 + 1), "image/jpeg")},
        )

    assert response.status_code == 413
    assert response.json() == {
        "detail": "Image upload exceeds the maximum allowed size"
    }
    mock_process.assert_not_awaited()


def test_stream_upload_rejects_invalid_image_before_starting_stream():
    with patch(
        "backend.app.modules.food_analysis.streaming.process_image_stream"
    ) as mock_stream:
        response = client.post(
            "/upload-image-stream",
            files={"file": ("broken.jpg", b"not-an-image", "image/jpeg")},
        )

    assert response.status_code == 400
    mock_stream.assert_not_called()


@pytest.mark.parametrize("configured_value", ["0", "-1", "invalid"])
def test_maximum_upload_size_rejects_invalid_configuration(
    monkeypatch,
    configured_value,
):
    monkeypatch.setenv("MAX_IMAGE_UPLOAD_MB", configured_value)

    with pytest.raises(ValueError, match="MAX_IMAGE_UPLOAD_MB"):
        get_max_image_upload_bytes()


def test_stream_upload_passes_original_png_to_stream_processor():
    image_bytes = make_image("PNG")

    async def events():
        yield "data: complete\\n\\n"

    with patch(
        "backend.app.modules.food_analysis.router.streaming.process_image_stream",
        return_value=events(),
    ) as mock_stream:
        response = client.post(
            "/upload-image-stream",
            files={"file": ("meal.png", image_bytes, "image/png")},
        )

    assert response.status_code == 200
    validated_image = mock_stream.call_args.args[0]
    assert validated_image.content == image_bytes
    assert validated_image.media_type == "image/png"
    assert validated_image.extension == ".png"



def test_image_content_validation_runs_outside_the_async_event_loop():
    from backend.app.modules.food_analysis.validation import _validate_image_content

    image_bytes = make_image("PNG")
    event_loop_thread = threading.get_ident()
    validation_threads = []

    class UploadedImage:
        size = len(image_bytes)
        content_type = "image/png"

        async def read(self, size):
            return image_bytes

    def capture_validation_thread(content, media_type):
        validation_threads.append(threading.get_ident())
        return _validate_image_content(content, media_type)

    with patch(
        "backend.app.modules.food_analysis.validation._validate_image_content",
        side_effect=capture_validation_thread,
    ):
        validated = asyncio.run(validate_image_upload(UploadedImage()))

    assert validated.content == image_bytes
    assert validated.media_type == "image/png"
    assert validation_threads
    assert validation_threads[0] != event_loop_thread
