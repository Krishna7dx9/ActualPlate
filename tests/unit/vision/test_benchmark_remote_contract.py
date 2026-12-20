import base64
import io
from types import SimpleNamespace

import numpy as np
from PIL import Image

from benchmarks.ablation.remote import predictions_from_endpoint


def _encode_npz(array: np.ndarray) -> str:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, arr=array)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def test_remote_benchmark_uses_dataset_focal_and_authenticated_actual_media_type(
    monkeypatch,
    tmp_path,
):
    image_path = tmp_path / "sample.jpg"
    Image.new("RGB", (128, 96), color="white").save(image_path, format="JPEG")

    depth = np.ones((16, 12), dtype=np.float32)
    mask = np.ones((16, 12), dtype=bool)
    payload = {
        "depth_map_b64": _encode_npz(depth),
        "foods": [{"mask_b64": _encode_npz(mask)}],
        "image_width": 128,
        # This untrusted/obsolete field must not be used by the adapter.
        "focal_length_px": 12345.0,
    }
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return payload

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return FakeResponse()

    monkeypatch.setenv("VISION_API_TOKEN", "test-vision-token")
    monkeypatch.setattr(
        "benchmarks.ablation.remote.requests.post",
        fake_post,
    )

    item = SimpleNamespace(
        id="bagel/sample",
        rgb_path=image_path,
        food_label="bagel",
        focal_length_px=800.0,
    )
    predictions = predictions_from_endpoint(
        item,
        "https://vision.example/detect",
    )

    assert captured["url"] == "https://vision.example/detect"
    assert captured["headers"] == {"x-api-token": "test-vision-token"}
    assert captured["files"]["file"][2] == "image/jpeg"
    assert captured["data"] == {
        "labels": "bagel",
        "include_arrays": "true",
    }
    assert predictions.depth_map.shape == (16, 12)
    assert predictions.mask.shape == (16, 12)
    assert not hasattr(predictions, "focal_length_px")


def test_remote_benchmark_does_not_invent_missing_dataset_focal(
    monkeypatch,
    tmp_path,
):
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (128, 96), color="white").save(image_path, format="PNG")

    payload = {
        "depth_map_b64": _encode_npz(np.ones((16, 12), dtype=np.float32)),
        "foods": [{"mask_b64": _encode_npz(np.ones((16, 12), dtype=bool))}],
        "image_width": 128,
        "focal_length_px": 12345.0,
    }

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return payload

    monkeypatch.setenv("VISION_API_TOKEN", "test-vision-token")
    monkeypatch.setattr(
        "benchmarks.ablation.remote.requests.post",
        lambda *_args, **_kwargs: FakeResponse(),
    )

    item = SimpleNamespace(
        id="bagel/sample",
        rgb_path=image_path,
        food_label="bagel",
        focal_length_px=None,
    )
    predictions = predictions_from_endpoint(
        item,
        "https://vision.example/detect",
    )

    assert not hasattr(predictions, "focal_length_px")

def test_experimental_volume_variant_uses_only_item_dataset_calibration(
    monkeypatch,
    tmp_path,
):
    from benchmarks.ablation.base import Item
    from benchmarks.ablation.variants import Predictions, variant_A

    captured = {}

    def fake_estimate_volume_cm3(**kwargs):
        captured.update(kwargs)
        return {"volume_cm3": 12.5}

    monkeypatch.setattr(
        "benchmarks.ablation.variants.estimate_volume_cm3",
        fake_estimate_volume_cm3,
    )

    item = Item(
        id="Bagel/bagel_1",
        rgb_path=tmp_path / "bagel.png",
        focal_length_px=750.0,
        gt_volume_cm3=100.0,
    )
    predictions = Predictions(
        depth_map=np.ones((8, 8), dtype=np.float32),
        mask=np.ones((8, 8), dtype=bool),
    )

    assert variant_A(item, predictions) == 12.5
    assert captured["focal_length_px"] == 750.0


def test_experimental_volume_variant_rejects_missing_dataset_calibration(
    tmp_path,
):
    import pytest

    from benchmarks.ablation.base import Item
    from benchmarks.ablation.variants import Predictions, variant_A

    item = Item(
        id="Bagel/bagel_1",
        rgb_path=tmp_path / "bagel.png",
        focal_length_px=None,
        gt_volume_cm3=100.0,
    )
    predictions = Predictions(
        depth_map=np.ones((8, 8), dtype=np.float32),
        mask=np.ones((8, 8), dtype=bool),
    )

    with pytest.raises(ValueError, match="independently calibrated focal length"):
        variant_A(item, predictions)
