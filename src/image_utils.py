import hashlib
from pathlib import Path

from PIL import Image


def image_id_from_pixels(image: Image.Image) -> str:
    rgb_image = image.convert("RGB")
    digest = hashlib.sha256()
    digest.update(f"{rgb_image.width}x{rgb_image.height}:RGB:".encode("ascii"))
    digest.update(rgb_image.tobytes())
    return f"image-{digest.hexdigest()}"


def save_thumbnail(image: Image.Image, path: str | Path) -> None:
    thumbnail = image.convert("RGB")
    thumbnail.thumbnail((320, 320))
    thumbnail.save(path, format="JPEG", quality=82)
