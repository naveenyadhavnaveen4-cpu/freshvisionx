"""
FreshVision AI - Image Preprocessing & Validation Utilities
Handles safe upload validation, EXIF-aware loading, resizing, and
EfficientNet-B0 input preparation.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

import config


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails validation or decoding checks."""


def is_allowed_filename(filename: str) -> bool:
    """Return True if filename has a supported image extension."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in config.ALLOWED_EXTENSIONS


def validate_and_load_image(source: str | Path | BinaryIO | FileStorage) -> Image.Image:
    """
    Validate and decode an image into an RGB PIL Image.

    Raises ImageValidationError with a user-friendly message on invalid inputs.
    """
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists() or not path.is_file():
                raise ImageValidationError("Image file could not be found on disk.")
            img = Image.open(path)
        else:
            if hasattr(source, "seek"):
                source.seek(0)
            img = Image.open(source)

        # Fully decode the image payload to catch truncated or corrupted files
        img.load()
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(
            "The uploaded file is not a valid or readable JPG, JPEG, or PNG image."
        ) from exc

    img_format = (img.format or "").upper()
    if img_format not in {"JPEG", "JPG", "PNG", "MPO"}:
        # MPO is sometimes used by mobile cameras for JPEG images
        raise ImageValidationError(
            f"Unsupported image format ({img_format or 'unknown'}). Please upload a JPG, JPEG, or PNG image."
        )

    # Respect EXIF orientation from phone cameras
    img = ImageOps.exif_transpose(img)

    width, height = img.size
    if width < config.MIN_IMAGE_DIMENSION or height < config.MIN_IMAGE_DIMENSION:
        raise ImageValidationError(
            f"Image resolution is too small ({width}x{height}px). "
            f"Minimum supported size is {config.MIN_IMAGE_DIMENSION}x{config.MIN_IMAGE_DIMENSION}px."
        )
    if width > config.MAX_IMAGE_DIMENSION or height > config.MAX_IMAGE_DIMENSION:
        raise ImageValidationError(
            f"Image resolution is too large ({width}x{height}px). "
            f"Maximum supported size is {config.MAX_IMAGE_DIMENSION}x{config.MAX_IMAGE_DIMENSION}px."
        )

    # Composite alpha channels onto a clean white background before converting to RGB
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, rgba).convert("RGB")
    else:
        img = img.convert("RGB")

    return img


def save_validated_upload(file_storage: FileStorage, inspection_id: str) -> tuple[Path, str, Image.Image]:
    """
    Validate a Flask FileStorage upload, save a sanitized RGB JPEG/PNG copy,
    and return (saved_path, original_filename, pil_image).
    """
    if file_storage is None or not file_storage.filename:
        raise ImageValidationError("Please select an image file before clicking Analyse Image.")

    raw_name = file_storage.filename
    if not is_allowed_filename(raw_name):
        raise ImageValidationError(
            "Invalid file type. Only JPG, JPEG, and PNG images are accepted."
        )

    # Enforce file size check if stream length is inspectable
    file_storage.stream.seek(0, 2)
    size_bytes = file_storage.stream.tell()
    file_storage.stream.seek(0)

    if size_bytes == 0:
        raise ImageValidationError("The uploaded file is empty.")
    if size_bytes > config.MAX_CONTENT_LENGTH:
        limit_mb = config.MAX_CONTENT_LENGTH // (1024 * 1024)
        raise ImageValidationError(
            f"File exceeds the maximum allowed size of {limit_mb} MB."
        )

    pil_image = validate_and_load_image(file_storage.stream)

    safe_orig = secure_filename(raw_name) or "upload.jpg"
    ext = safe_orig.rsplit(".", 1)[-1].lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        ext = "jpg"

    stored_name = f"{inspection_id}_{uuid.uuid4().hex[:6]}.{ext}"
    config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    saved_path = config.UPLOADS_DIR / stored_name

    # Re-encode cleanly so metadata/EXIF quirks cannot break PDF or OpenCV later
    if ext in {"jpg", "jpeg"}:
        pil_image.save(saved_path, format="JPEG", quality=92, optimize=True)
    else:
        pil_image.save(saved_path, format="PNG", optimize=True)

    return saved_path, safe_orig, pil_image


def preprocess_for_efficientnet(
    pil_image: Image.Image,
    target_size: tuple[int, int] = config.IMAGE_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Resize an RGB PIL image for EfficientNet-B0.

    IMPORTANT (Keras 3 / TensorFlow 2.x EfficientNet):
    EfficientNet-B0 includes internal `Rescaling(1./255)` and `Normalization`
    layers directly inside the backbone, so `preprocess_input` expects float32
    pixel values in the `[0, 255]` range — do NOT divide by 255 manually.

    Returns:
        batch_tensor: float32 array of shape (1, H, W, 3) ready for model inference.
        display_rgb: uint8 array of shape (H, W, 3) suitable for Grad-CAM overlay.
    """
    resized = pil_image.resize(target_size, Image.Resampling.BICUBIC)
    display_rgb = np.asarray(resized, dtype=np.uint8)
    batch = np.expand_dims(display_rgb.astype(np.float32), axis=0)

    try:
        from tensorflow.keras.applications.efficientnet import preprocess_input

        batch = preprocess_input(batch)
    except Exception:
        # Keras 3 EfficientNet preprocess_input is effectively float32 [0, 255]
        pass

    return batch, display_rgb
