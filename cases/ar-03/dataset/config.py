"""Fixed dataset configuration and project paths."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = PROJECT_ROOT.parents[1]
RESOURCES = Path(
    os.environ.get("AR03_RESOURCES", str(REPOSITORY.parent / f"{REPOSITORY.name}-operator"))
)
ROOT = RESOURCES / "data"

REVISION = "35b1c097807e0b07ec5313879b85956b7b3890db"

DEFAULT_SEED = 42
PROCESSING_VERSION = "ar03-geometry-lossless-v2"
IMAGE_SUFFIX = ".webp"
SCALE_MIN = 0.825
SCALE_MAX = 1.0

SPLITS = {"train": 100, "public": 100, "private": 200}
OFFICIAL_SPLITS = {"train": "train", "public": "val", "private": "test"}
