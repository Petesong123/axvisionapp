from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import TypeAlias

import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog

ImageSource: TypeAlias = Image.Image | bytes | bytearray | Path | str

PREPROCESSING_VERSION = "gray-letterbox-hog-v1"
IMAGE_WIDTH = 64
IMAGE_HEIGHT = 160
HOG_OPTIONS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}


def load_grayscale(source: ImageSource) -> Image.Image:
    if isinstance(source, Image.Image):
        image = source.copy()
    elif isinstance(source, (bytes, bytearray)):
        with Image.open(BytesIO(source)) as opened:
            image = opened.copy()
    else:
        with Image.open(source) as opened:
            image = opened.copy()

    image = ImageOps.exif_transpose(image).convert("L")
    image.thumbnail((IMAGE_WIDTH, IMAGE_HEIGHT), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (IMAGE_WIDTH, IMAGE_HEIGHT), color=0)
    offset = ((IMAGE_WIDTH - image.width) // 2, (IMAGE_HEIGHT - image.height) // 2)
    canvas.paste(image, offset)
    return canvas


def extract_features(source: ImageSource) -> np.ndarray:
    gray = load_grayscale(source)
    pixels = np.asarray(gray, dtype=np.float32) / 255.0
    gradient = hog(pixels, **HOG_OPTIONS, feature_vector=True)
    brightness = np.asarray(
        [
            pixels.mean(),
            pixels.std(),
            *np.percentile(pixels, [10, 50, 90]),
        ],
        dtype=np.float32,
    )
    return np.concatenate((gradient.astype(np.float32), brightness))


def preprocessing_spec() -> dict[str, object]:
    return {
        "version": PREPROCESSING_VERSION,
        "input": "JPG or browser-decoded image; EXIF orientation applied",
        "grayscale": "Pillow L mode",
        "resize": {
            "width": IMAGE_WIDTH,
            "height": IMAGE_HEIGHT,
            "policy": "aspect-preserving LANCZOS fit, centered on black canvas",
        },
        "pixel_range": [0.0, 1.0],
        "hog": {
            "orientations": HOG_OPTIONS["orientations"],
            "pixels_per_cell": list(HOG_OPTIONS["pixels_per_cell"]),
            "cells_per_block": list(HOG_OPTIONS["cells_per_block"]),
            "block_norm": HOG_OPTIONS["block_norm"],
        },
        "brightness_features": ["mean", "standard_deviation", "p10", "p50", "p90"],
        "feature_scaling": "StandardScaler fitted on training split only",
    }
