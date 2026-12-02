"""Deterministic rotation and mild shrinking, stored without additional pixel loss."""

import copy
import hashlib

import cv2
import numpy as np
from ar03_solver.common.geometry import transform_box

from dataset.config import DEFAULT_SEED, IMAGE_SUFFIX, SCALE_MAX, SCALE_MIN


def page_rng(page_id: str, seed: int) -> np.random.Generator:
    key = hashlib.sha256(f"{seed}:{page_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(key[:8], "big"))


def transform_truth(truth: dict, matrix: np.ndarray, width: int, height: int) -> dict:
    result = copy.deepcopy(truth)
    for table in result["tables"]:
        table["bbox"] = transform_box(table["bbox"], matrix, width, height)
        for cell in table["cells"]:
            cell["bbox"] = transform_box(cell["bbox"], matrix, width, height)
    return result


def distort(
    image: np.ndarray, truth: dict, page_id: str, seed: int = DEFAULT_SEED
) -> tuple[np.ndarray, dict, dict]:
    """Return lossless WebP bytes, transformed annotations, and geometry parameters."""
    rng = page_rng(page_id, seed)
    height, width = image.shape[:2]

    # Rotation and scaling. Keep the random draw order fixed.
    angle = float(rng.uniform(-2, 2))
    scale = float(rng.uniform(SCALE_MIN, SCALE_MAX))
    new_width, new_height = round(width * scale), round(height * scale)

    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
    matrix[0] *= new_width / width
    matrix[1] *= new_height / height
    image = cv2.warpAffine(image, matrix, (new_width, new_height), borderValue=(255, 255, 255))

    success, encoded = cv2.imencode(IMAGE_SUFFIX, image, [cv2.IMWRITE_WEBP_QUALITY, 101])
    if not success:
        raise ValueError("Lossless WebP encoding failed")

    transformed = transform_truth(truth, matrix, new_width, new_height)
    profile = {
        "angle": angle,
        "scale": scale,
        "blur": 0,
        "noise": 0,
        "jpeg": None,
        "encoding": "lossless-webp",
        "matrix": matrix.tolist(),
    }
    return encoded, transformed, profile
