from io import BytesIO
import warnings

from fastapi import HTTPException, UploadFile, status
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from backend.app.config import get_max_image_upload_bytes
from backend.app.modules.food_analysis.types import ValidatedImage


_SUPPORTED_FORMATS = {
    "JPEG": ("image/jpeg", ".jpg"),
    "PNG": ("image/png", ".png"),
    "WEBP": ("image/webp", ".webp"),
}


def _validate_image_content(
    image_bytes: bytes,
    declared_mime_type: str,
) -> tuple[str, str]:
    """Verify image structure and content type outside the ASGI event loop."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)

            with Image.open(BytesIO(image_bytes)) as image:
                actual_format = image.format

                if actual_format not in _SUPPORTED_FORMATS:
                    raise HTTPException(
                        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                        detail="Unsupported image format",
                    )

                media_type, extension = _SUPPORTED_FORMATS[actual_format]
                if media_type != declared_mime_type:
                    raise HTTPException(
                        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                        detail="Image content does not match the declared media type",
                    )

                if getattr(image, "n_frames", 1) != 1:
                    raise HTTPException(
                        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                        detail="Animated images are not supported",
                    )

                image.verify()

            # Decode the full image too; verify() only checks its structure.
            with Image.open(BytesIO(image_bytes)) as image:
                image.load()

    except HTTPException:
        raise
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is not a valid image",
        ) from exc

    return media_type, extension


async def validate_image_upload(file: UploadFile) -> ValidatedImage:
    """Verify an uploaded image and preserve its original bytes and format."""
    max_upload_bytes = get_max_image_upload_bytes()
    if file.size is not None and file.size > max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Image upload exceeds the maximum allowed size",
        )

    image_bytes = await file.read(max_upload_bytes + 1)

    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )

    if len(image_bytes) > max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Image upload exceeds the maximum allowed size",
        )

    declared_mime_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    if declared_mime_type not in {
        mime_type for mime_type, _ in _SUPPORTED_FORMATS.values()
    }:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported image media type",
        )

    media_type, extension = await run_in_threadpool(
        _validate_image_content,
        image_bytes,
        declared_mime_type,
    )

    return ValidatedImage(
        content=image_bytes,
        media_type=media_type,
        extension=extension,
    )
