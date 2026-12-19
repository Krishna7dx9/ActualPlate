import os
from io import BytesIO

import pytest
from PIL import Image

# Set dummy environment variables for testing BEFORE any imports happen.
# This prevents the app from crashing when it looks for tokens during test collection.
os.environ["VISION_API_TOKEN"] = "test-token"
os.environ.setdefault("VISION_INFERENCE_ENDPOINT", "https://vision.example")
os.environ["FATSECRET_CLIENT_ID"] = "test-id"
os.environ["FATSECRET_CLIENT_SECRET"] = "test-secret"


@pytest.fixture
def valid_image_bytes():
    """Return a small, fully encoded JPEG image for upload tests."""
    image = Image.new("RGB", (16, 16), color="red")
    output = BytesIO()
    image.save(output, format="JPEG")
    return output.getvalue()
