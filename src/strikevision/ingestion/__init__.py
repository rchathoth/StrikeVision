"""Load photos without importing the video decoder's FFmpeg libraries."""

from pathlib import Path

from PIL import Image, ImageOps


def read_photo(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")
