"""Standalone EXIF metadata inspection for the SimpleFood45 bagel images.

This utility reports available focal-length metadata. A 35 mm-equivalent
value can be converted to an approximate pixel focal using the image
diagonal; raw focal length in millimetres cannot be converted to pixels
without the camera sensor dimensions and image crop information.

It does not inspect or validate MoGe predictions and does not provide a
production calibration value.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from PIL.ExifTags import TAGS


JPG_DIR = Path.home() / "Downloads" / "simple_food_45" / "ordered_dataset"
N = 5


def read_exif(path: Path) -> dict:
    out = {}
    with Image.open(path) as im:
        out["ImageWidth"] = im.width
        out["ImageLength"] = im.height
        exif = im.getexif()
        for tag_id, value in exif.items():
            name = TAGS.get(tag_id, tag_id)
            out[name] = value
    return out


def focal_px_from_exif(exif: dict):
    """
    Return (f_px_35mm_equiv, f_px_actual_mm_derived) or (None, None).
    """
    f35 = exif.get("FocalLengthIn35mmFilm")
    f_mm = exif.get("FocalLength")
    w = exif.get("ImageWidth")
    h = exif.get("ImageLength")
    if not (w and h):
        return None, None

    # Diagonal in the 35mm standard: 43.266 mm. Use image diagonal.
    diag = (w ** 2 + h ** 2) ** 0.5

    f_px_35 = None
    if f35:
        f_px_35 = (float(f35) / 43.266) * diag

    f_px_mm = None
    if f_mm:
        # Need sensor width to convert. Assume a typical 1/1.7" sensor
        # width is unknown, so this branch is approximate. We report
        # it but do not trust it for absolute scale.
        f_px_mm = float(f_mm)  # raw value, in mm

    return f_px_35, f_px_mm


def main():
    jpgs = sorted(JPG_DIR.glob("*.jpg"))[:N]
    print("=" * 72)
    print("EXIF FOCAL METADATA AUDIT")
    print("=" * 72)
    print(f"  folder: {JPG_DIR}")
    print(f"  images: {len(jpgs)}")
    print()
    print("The 35 mm-equivalent pixel focal is an estimate, not a calibrated")
    print("production parameter. Raw focal length in mm cannot be converted")
    print("to pixel focal without sensor and crop information.")
    print()

    for index, image_path in enumerate(jpgs, 1):
        try:
            exif = read_exif(image_path)
        except Exception as exc:
            print(f"[{index}/{len(jpgs)}] {image_path.name}: EXIF read failed: {exc}")
            continue

        focal_35mm_px, raw_focal_mm = focal_px_from_exif(exif)
        print(f"[{index}/{len(jpgs)}] {image_path.name}")
        print(f"    make / model:      {exif.get('Make')}  {exif.get('Model')}")
        print(
            "    image size (WxH):  "
            f"{exif.get('ImageWidth')} x {exif.get('ImageLength')}"
        )
        print(f"    orientation:       {exif.get('Orientation')}")
        print(f"    focal length:      {exif.get('FocalLength')} mm")
        print(f"    35mm equivalent:   {exif.get('FocalLengthIn35mmFilm')}")
        if focal_35mm_px is not None:
            print(f"    estimated f_px:    {focal_35mm_px:.1f} px (35mm equivalent)")
        else:
            print("    estimated f_px:    unavailable (no 35mm-equivalent EXIF tag)")
        if raw_focal_mm is not None:
            print(f"    raw focal value:   {raw_focal_mm} mm (not converted to pixels)")
        print()

    print("=" * 72)
    print("This diagnostic only reports EXIF metadata. It does not infer or")
    print("validate MoGe's focal length and does not establish camera calibration.")
    print("Check sensor crop, orientation and image resizing before using any")
    print("35mm-equivalent pixel estimate in an experimental geometry benchmark.")
    print("=" * 72)



if __name__ == "__main__":
    main()