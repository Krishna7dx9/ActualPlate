import base64
import json

import cv2
import numpy as np

from backend.app.modules.food_analysis import service
from backend.app.modules.food_analysis.types import ValidatedImage


async def process_image_stream(image: ValidatedImage):
    """Stream progress events while using the shared analysis operations."""

    with service.temporary_image(image) as image_path:

        yield f"data: {json.dumps({'step': 'gemma', 'status': 'running', 'message': 'Gemma is analyzing...'})}\n\n"

        detected_foods = service.recognize_foods(image)

        yield f"data: {json.dumps({'step': 'gemma', 'status': 'done', 'message': 'Gemma identified foods', 'data': detected_foods})}\n\n"

        if not detected_foods:
            return

        yield f"data: {json.dumps({'step': 'dino', 'status': 'running', 'message': 'Running DINO, SAM2, and 3D Math...'})}\n\n"

        detections = service.detect_geometry(image_path, detected_foods, image.media_type)
        foods_data = detections.get("foods", [])

        img_array = cv2.imread(image_path)

        dino_img = img_array.copy()
        colors = [
            (0, 255, 0),
            (0, 165, 255),
            (255, 0, 0),
            (255, 255, 0),
        ]

        for idx, item in enumerate(foods_data):
            bbox = item.get("bbox")

            if bbox:
                x1, y1, x2, y2 = map(int, bbox)
                color = colors[idx % len(colors)]
                cv2.rectangle(dino_img, (x1, y1), (x2, y2), color, 2)

        _, buffer = cv2.imencode(".jpg", dino_img)
        dino_b64 = base64.b64encode(buffer).decode("utf-8")

        yield f"data: {json.dumps({'step': 'dino', 'status': 'done', 'message': 'DINO localized', 'image': dino_b64})}\n\n"

        sam2_img = img_array.copy()

        for idx, item in enumerate(foods_data):
            mask_b64 = item.get("mask_b64")

            if mask_b64:
                mask_bytes = base64.b64decode(mask_b64)
                mask_np = cv2.imdecode(
                    np.frombuffer(mask_bytes, np.uint8),
                    cv2.IMREAD_GRAYSCALE,
                )

                if mask_np.shape != img_array.shape[:2]:
                    mask_np = cv2.resize(
                        mask_np,
                        (img_array.shape[1], img_array.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )

                color = colors[idx % len(colors)]
                colored_mask = np.zeros_like(sam2_img)
                colored_mask[mask_np > 127] = color

                sam2_img = cv2.addWeighted(
                    sam2_img,
                    1.0,
                    colored_mask,
                    0.35,
                    0,
                )

        _, buffer = cv2.imencode(".jpg", sam2_img)
        sam2_b64 = base64.b64encode(buffer).decode("utf-8")

        yield f"data: {json.dumps({'step': 'sam2', 'status': 'done', 'message': 'SAM2 segmented', 'image': sam2_b64})}\n\n"

        real_depth_b64 = detections.get("depth_b64", "")

        yield f"data: {json.dumps({'step': 'depth', 'status': 'done', 'message': 'Depth map generated', 'image': real_depth_b64})}\n\n"

        yield f"data: {json.dumps({'step': 'volume', 'status': 'done', 'message': 'Volume calculated'})}\n\n"

        yield f"data: {json.dumps({'step': 'nutrition', 'status': 'running', 'message': 'Fetching FatSecret...'})}\n\n"

        nutrition_results = service.build_nutrition_results(
            detected_foods,
            foods_data,
        )

        final_payload = service.build_response(
            detected_foods,
            foods_data,
            nutrition_results,
            strip_masks=True,
        )

        yield f"data: {json.dumps({'step': 'nutrition', 'status': 'done', 'message': 'Complete', 'final': final_payload})}\n\n"
