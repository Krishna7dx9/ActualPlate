import cv2
import numpy as np


def visualize_boxes(image_np, boxes, labels, scores) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(image_np)

    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = box
        ax.add_patch(
            patches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=2,
                edgecolor="red",
                facecolor="none",
            )
        )
        ax.text(
            x1,
            max(y1 - 8, 5),
            f"{label} {score:.2f}",
            color="red",
            bbox={"facecolor": "white", "alpha": 0.8},
        )

    ax.axis("off")
    plt.show()


def visualize_masks(image_np, masks, boxes, labels, scores) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    for mask, box, label, score in zip(masks, boxes, labels, scores):
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.imshow(image_np)
        ax.imshow(
            np.ma.masked_where(~mask, mask),
            alpha=0.6,
        )
        x1, y1, x2, y2 = box
        ax.add_patch(
            patches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=2,
                edgecolor="red",
                facecolor="none",
            )
        )
        ax.set_title(f"{label} ({score:.2f})")
        ax.axis("off")
        plt.show()


def visualize_depth(depth_map) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 8))
    plt.imshow(depth_map, cmap="inferno")
    plt.colorbar(label="Depth (meters)")
    plt.title("MoGe-2 Depth")
    plt.axis("off")
    plt.show()


def create_depth_preview(
    depth_map: np.ndarray,
    masks: list[np.ndarray],
) -> np.ndarray:
    """Create the colorized depth preview returned by the existing API."""
    depth = np.nan_to_num(
        np.asarray(depth_map).copy(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    combined_mask = np.zeros_like(depth, dtype=bool)
    for mask in masks:
        if mask.shape == depth.shape:
            combined_mask |= mask

    food_depths = depth[combined_mask]
    if len(food_depths) > 100:
        lower, upper = np.percentile(food_depths, [1, 99])
    else:
        valid_depths = depth[depth > 0]
        lower, upper = (
            np.percentile(valid_depths, [1, 99])
            if len(valid_depths) > 0
            else (0, 1)
        )

    depth = np.clip(depth, lower, upper)
    depth_normalized = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
    depth_uint8 = depth_normalized.astype(np.uint8)
    depth_uint8 = cv2.bilateralFilter(depth_uint8, 9, 75, 75)
    depth_color = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_INFERNO)
    depth_color[~combined_mask] = (
        depth_color[~combined_mask] * 0.3
    ).astype(np.uint8)
    return depth_color
