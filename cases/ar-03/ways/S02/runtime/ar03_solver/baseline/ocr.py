import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from ar03_solver.common.postprocess import normalize

OCR_BATCH_SIZE = 8


MODEL_DIR = Path("/assets/models/PP-OCRv6_tiny_rec")


@lru_cache(maxsize=1)
def ocr_model():
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"OCR weights not found: {MODEL_DIR}")

    from paddlex import create_model

    return create_model(
        model_name="PP-OCRv6_tiny_rec",
        model_dir=str(MODEL_DIR),
        device="cpu",
    )


def cell_image(image, box):
    """Extract a cell in deskewed coordinates."""

    x0, y0, x1, y1 = box
    height, width = image.shape[:2]

    x0 = max(0, int(np.floor(x0)))
    y0 = max(0, int(np.floor(y0)))
    x1 = min(width, int(np.ceil(x1)))
    y1 = min(height, int(np.ceil(y1)))

    if x0 >= x1 or y0 >= y1:
        return None

    return np.ascontiguousarray(image[y0:y1, x0:x1])


def recognize(image, table, *, timings=None):
    """Recognize cell text using PP-OCRv6_tiny_rec."""

    crops = []
    cells = []

    def recognize_batch():
        started = time.perf_counter()
        model = ocr_model()
        if timings is not None:
            timings["ocr_load"] += time.perf_counter() - started
        results = list(model.predict(crops, batch_size=OCR_BATCH_SIZE))
        if len(results) != len(cells):
            raise ValueError(
                "OCR returned an unexpected result count: "
                f"{len(results)} instead of {len(cells)}"
            )
        for cell, result in zip(cells, results, strict=True):
            cell["text"] = normalize(result["rec_text"])
        crops.clear()
        cells.clear()

    for cell in table["cells"]:
        cell["text"] = ""

        crop = cell_image(image, cell["bbox"])

        if crop is None:
            continue

        crops.append(crop)
        cells.append(cell)

        if len(crops) == OCR_BATCH_SIZE:
            recognize_batch()

    if crops:
        recognize_batch()
