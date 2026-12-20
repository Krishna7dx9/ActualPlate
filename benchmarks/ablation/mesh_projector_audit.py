"""Audit mesh geometry directly, independently of image-volume estimation."""

from __future__ import annotations

import argparse
from pathlib import Path

import trimesh


DEFAULT_MESH = (
    Path.home()
    / "Downloads"
    / "mf3d_mesh"
    / "3D_Mesh"
    / "Almond(bowl)"
    / "almond_1"
    / "Almond_1.obj"
)
DEFAULT_GT_VOLUME_CM3 = 341.29


def inspect_mesh(mesh_path: Path, gt_volume_cm3: float) -> dict:
    """Return direct mesh and convex-hull volume measurements."""
    mesh = trimesh.load_mesh(str(mesh_path), process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("The selected file did not load as a single triangular mesh.")
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("The selected mesh is empty.")
    if gt_volume_cm3 <= 0:
        raise ValueError("Ground-truth volume must be positive.")

    return {
        "watertight": bool(mesh.is_watertight),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "bounds_min": mesh.bounds[0].tolist(),
        "bounds_max": mesh.bounds[1].tolist(),
        "mesh_volume_cm3": float(mesh.volume * 1_000_000.0),
        "convex_hull_volume_cm3": float(mesh.convex_hull.volume * 1_000_000.0),
        "gt_volume_cm3": float(gt_volume_cm3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mesh_projector_audit",
        description="Compare direct mesh geometry volume with dataset metadata.",
    )
    parser.add_argument("--mesh", type=Path, default=DEFAULT_MESH)
    parser.add_argument("--gt-volume-cm3", type=float, default=DEFAULT_GT_VOLUME_CM3)
    args = parser.parse_args(argv)

    if not args.mesh.is_file():
        parser.error(f"Mesh file does not exist: {args.mesh}")

    result = inspect_mesh(args.mesh, args.gt_volume_cm3)
    print(f"Mesh: {args.mesh}")
    print(f"Watertight: {result['watertight']}")
    print(f"Vertices / faces: {result['vertices']} / {result['faces']}")
    print(f"Bounds min: {result['bounds_min']}")
    print(f"Bounds max: {result['bounds_max']}")
    print(f"Direct mesh volume: {result['mesh_volume_cm3']:.4f} cm^3")
    print(f"Convex hull volume: {result['convex_hull_volume_cm3']:.4f} cm^3")
    print(f"Dataset GT volume: {result['gt_volume_cm3']:.4f} cm^3")
    if result["gt_volume_cm3"] > 0:
        print(
            "Mesh / GT ratio: "
            f"{result['mesh_volume_cm3'] / result['gt_volume_cm3']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
