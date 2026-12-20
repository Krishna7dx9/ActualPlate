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


def _validate_depth_for_visualization(depth_map: np.ndarray) -> np.ndarray:
    if (
        not isinstance(depth_map, np.ndarray)
        or depth_map.ndim != 2
        or depth_map.size == 0
        or not np.issubdtype(depth_map.dtype, np.floating)
    ):
        raise ValueError("Depth visualization requires a non-empty 2D floating-point map.")

    if np.isinf(depth_map).any():
        raise ValueError("Depth visualization does not accept infinite depth values.")

    valid_depth = np.isfinite(depth_map)
    if not valid_depth.any() or np.any(depth_map[valid_depth] <= 0):
        raise ValueError("Depth visualization requires positive finite depth or NaN unknowns.")

    with np.errstate(over="ignore", invalid="ignore"):
        depth = depth_map.astype(np.float32, copy=True)

    converted_valid = np.isfinite(depth)
    if (
        np.isinf(depth).any()
        or not np.array_equal(valid_depth, converted_valid)
        or np.any(depth[converted_valid] <= 0)
    ):
        raise ValueError("Depth values cannot be represented safely for visualization.")

    return depth


def create_depth_preview(
    depth_map: np.ndarray,
    masks: list[np.ndarray],
) -> np.ndarray:
    """Create a colorized preview without modifying or replacing raw depth.

    NaN pixels represent unknown depth and are rendered black. Depth values
    used for display normalization are selected from valid food pixels when
    enough are available, otherwise from all valid pixels.
    """
    depth = _validate_depth_for_visualization(depth_map)

    if not isinstance(masks, (list, tuple)):
        raise ValueError("Depth visualization masks must be a list or tuple.")

    combined_mask = np.zeros(depth.shape, dtype=bool)
    for mask in masks:
        if (
            not isinstance(mask, np.ndarray)
            or mask.ndim != 2
            or mask.dtype != np.bool_
            or mask.shape != depth.shape
            or mask.size == 0
            or not np.any(mask)
        ):
            raise ValueError("Depth visualization mask has an invalid shape or value type.")
        combined_mask |= mask

    valid_depth = np.isfinite(depth)
    food_sample = depth[combined_mask & valid_depth]
    if food_sample.size > 100:
        sample = food_sample
    else:
        sample = depth[valid_depth]

    lower, upper = np.percentile(sample, [1, 99])
    depth_uint8 = np.zeros(depth.shape, dtype=np.uint8)

    if upper > lower:
        clipped = np.clip(depth[valid_depth], lower, upper)
        normalized = (clipped - lower) * (255.0 / (upper - lower))
        depth_uint8[valid_depth] = np.rint(normalized).astype(np.uint8)

    filtered = cv2.bilateralFilter(depth_uint8, 9, 75, 75)
    filtered[~valid_depth] = 0
    depth_color = cv2.applyColorMap(filtered, cv2.COLORMAP_INFERNO)

    if masks:
        background = ~combined_mask
        depth_color[background] = (
            depth_color[background].astype(np.float32) * 0.3
        ).astype(np.uint8)

    depth_color[~valid_depth] = 0
    if depth_color.shape != (*depth.shape, 3) or depth_color.dtype != np.uint8:
        raise ValueError("Depth visualization produced an invalid image.")
    return depth_color
