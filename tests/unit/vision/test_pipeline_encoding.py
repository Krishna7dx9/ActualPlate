import base64
from unittest.mock import patch

import numpy as np
import pytest

from vision_service.modules.food_analysis.serialization import encode_mask_png


@pytest.mark.parametrize(
    "encode_result",
    [
        (False, np.array([1], dtype=np.uint8)),
        (True, None),
        (True, np.array([], dtype=np.uint8)),
    ],
)
def test_encode_mask_png_rejects_failed_or_empty_encoder_output(encode_result):
    with patch(
        "vision_service.modules.food_analysis.serialization.cv2.imencode",
        return_value=encode_result,
    ):
        with pytest.raises(RuntimeError, match="Unable to encode segmentation mask"):
            encode_mask_png(np.ones((2, 2), dtype=bool))


def test_encode_mask_png_returns_base64_for_successful_encoding():
    encoded_png = np.array([1, 2, 3], dtype=np.uint8)

    with patch(
        "vision_service.modules.food_analysis.serialization.cv2.imencode",
        return_value=(True, encoded_png),
    ):
        result = encode_mask_png(np.ones((2, 2), dtype=bool))

    assert base64.b64decode(result) == encoded_png.tobytes()
