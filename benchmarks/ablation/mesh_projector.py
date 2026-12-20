"""Project a MetaFood3D mesh into metric depth and a binary food mask.

This utility produces geometry inputs for independent depth diagnostics. It
does not calculate food volume or invoke the production volume calculator.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import trimesh


_MESH_CACHE: dict[tuple[str, float], trimesh.Trimesh] = {}


def _load_camera(transforms_path: Path):
    """Return camera position, world-from-camera rotation and horizontal FOV."""
    with open(transforms_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    angle_x = float(data["camera_angle_x"])
    transform = np.asarray(data["frames"][0]["transform_matrix"], dtype=np.float64)
    return transform[:3, 3], transform[:3, :3], angle_x


def _load_mesh(mesh_path: Path) -> trimesh.Trimesh:
    key = (str(mesh_path), mesh_path.stat().st_mtime)
    if key in _MESH_CACHE:
        return _MESH_CACHE[key]
    mesh = trimesh.load_mesh(str(mesh_path), process=False)
    _MESH_CACHE.clear()
    _MESH_CACHE[key] = mesh
    return mesh


def project_depth(
    mesh_path: str | Path,
    transforms_path: str | Path,
    image_size: tuple[int, int] = (1024, 1024),
    plate_z: float = 0.0,
    chunk: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Ray-cast a mesh to source-grid z-depth (metres) and food-hit mask."""
    if (
        not isinstance(image_size, tuple)
        or len(image_size) != 2
        or any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in image_size)
    ):
        raise ValueError("image_size must contain two positive integers.")
    if not isinstance(chunk, int) or isinstance(chunk, bool) or chunk <= 0:
        raise ValueError("chunk must be a positive integer.")

    started = time.time()
    mesh_path = Path(mesh_path)
    transforms_path = Path(transforms_path)
    width, height = image_size

    camera_position, rotation, angle_x = _load_camera(transforms_path)
    if not np.isfinite(angle_x) or not 0.0 < angle_x < np.pi:
        raise ValueError("Camera horizontal field of view must be finite and in (0, pi).")
    focal_px = (width / 2.0) / np.tan(angle_x / 2.0)
    if not np.isfinite(focal_px) or focal_px <= 0:
        raise ValueError("Camera projection scale is invalid.")

    rows, columns = np.meshgrid(
        np.arange(height),
        np.arange(width),
        indexing="ij",
    )
    x_camera = (columns - (width - 1) / 2.0) / focal_px
    y_camera = (rows - (height - 1) / 2.0) / focal_px
    directions_camera = np.stack(
        (x_camera, y_camera, -np.ones_like(x_camera)),
        axis=-1,
    )
    directions_camera /= np.linalg.norm(
        directions_camera,
        axis=-1,
        keepdims=True,
    )
    directions_world = directions_camera @ rotation.T
    directions_flat = directions_world.reshape(-1, 3)
    ray_count = directions_flat.shape[0]

    mesh = _load_mesh(mesh_path)
    points = np.full((ray_count, 3), np.nan, dtype=np.float64)
    mask_flat = np.zeros(ray_count, dtype=bool)
    origins_base = np.broadcast_to(camera_position, (chunk, 3))

    for start in range(0, ray_count, chunk):
        end = min(start + chunk, ray_count)
        origins = origins_base[: end - start]
        hit_locations, hit_indices, _ = mesh.ray.intersects_location(
            ray_origins=origins,
            ray_directions=directions_flat[start:end],
            multiple_hits=False,
        )
        if len(hit_locations):
            points[start + hit_indices] = hit_locations
            mask_flat[start + hit_indices] = True

    missing = ~mask_flat
    if missing.any():
        direction_z = directions_flat[missing, 2]
        distance = np.where(
            direction_z < -1e-9,
            (plate_z - camera_position[2]) / direction_z,
            np.nan,
        )
        points[missing] = camera_position[None, :] + distance[:, None] * directions_flat[missing]

    deltas_camera = (points - camera_position[None, :]) @ rotation
    depth = (-deltas_camera[:, 2]).reshape(height, width).astype(np.float32)
    food_mask = mask_flat.reshape(height, width)

    if not np.isfinite(depth).all():
        raise ValueError("Mesh projection produced invalid depth pixels.")
    if np.any(depth <= 0):
        raise ValueError("Mesh projection produced non-positive depth pixels.")

    print(
        f"[mesh-projector] {width}x{height}; "
        f"{int(food_mask.sum())} mesh hits; {time.time() - started:.1f}s",
        flush=True,
    )
    return depth, food_mask


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="mesh_projector",
        description="Project a MetaFood3D mesh to metric depth and a food mask.",
    )
    parser.add_argument("--mesh", required=True, type=Path)
    parser.add_argument("--transforms", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--size", type=int, default=1024)
    args = parser.parse_args()

    depth, mask = project_depth(
        args.mesh,
        args.transforms,
        image_size=(args.size, args.size),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        depth_map_m=depth,
        food_mask=mask,
    )
    print(f"Depth shape: {depth.shape}")
    print(f"Food mask pixels: {int(mask.sum())}")
    print(f"Depth range (m): {float(depth.min()):.4f} - {float(depth.max()):.4f}")
    print(f"Arrays saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
