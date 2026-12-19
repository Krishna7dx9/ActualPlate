from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ValidatedImage:
    """Image bytes and verified media metadata accepted by the analysis pipeline."""

    content: bytes
    media_type: str
    extension: str
