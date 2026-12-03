"""Cell recognition with a confidence-selected tight/expanded crop pair."""

import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from ar03_solver.common.postprocess import normalize

OCR_BATCH_SIZE = 16
CONFIDENCE_MARGIN = 0.02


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


def _median(values):
    values = sorted(values)
    if not values:
        return None
    middle = len(values) // 2
    if len(values) % 2:
        return values[middle]
    return 0.5 * (values[middle - 1] + values[middle])


def _grid_edges(table):
    """Estimate shared row/column boundaries from single-span cell boxes."""

    cols = int(table.get("cols") or 0)
    rows = int(table.get("rows") or 0)
    if cols <= 1 and rows <= 1:
        return None

    lefts = [[] for _ in range(cols)]
    rights = [[] for _ in range(cols)]
    tops = [[] for _ in range(rows)]
    bottoms = [[] for _ in range(rows)]

    for cell in table["cells"]:
        bbox = cell.get("bbox")
        if bbox is None:
            continue
        x0, y0, x1, y1 = (float(v) for v in bbox)
        if not (x1 > x0 and y1 > y0):
            continue
        if cell["c0"] == cell["c1"] and 0 <= cell["c0"] < cols:
            lefts[cell["c0"]].append(x0)
            rights[cell["c0"]].append(x1)
        if cell["r0"] == cell["r1"] and 0 <= cell["r0"] < rows:
            tops[cell["r0"]].append(y0)
            bottoms[cell["r0"]].append(y1)

    left = [_median(values) for values in lefts]
    right = [_median(values) for values in rights]
    top = [_median(values) for values in tops]
    bottom = [_median(values) for values in bottoms]

    for c in range(cols):
        if left[c] is None or right[c] is None:
            left[c] = right[c] = None
    for r in range(rows):
        if top[r] is None or bottom[r] is None:
            top[r] = bottom[r] = None

    return left, right, top, bottom


def _expanded_bbox(cell, edges, table_bbox):
    """Widen a cell box to the midpoint between neighbouring text edges."""

    if edges is None:
        return None
    left, right, top, bottom = edges
    cols = len(left)
    rows = len(top)
    c0, c1 = int(cell["c0"]), int(cell["c1"])
    r0, r1 = int(cell["r0"]), int(cell["r1"])
    if not (0 <= c0 <= c1 < cols and 0 <= r0 <= r1 < rows):
        return None
    for values, index in (
        (left, range(c0, c1 + 1)),
        (right, range(c0, c1 + 1)),
        (top, range(r0, r1 + 1)),
        (bottom, range(r0, r1 + 1)),
    ):
        if any(values[i] is None for i in index):
            return None

    x0 = left[c0] if c0 == 0 else 0.5 * (right[c0 - 1] + left[c0])
    x1 = right[c1] if c1 == cols - 1 else 0.5 * (right[c1] + left[c1 + 1])
    y0 = top[r0] if r0 == 0 else 0.5 * (bottom[r0 - 1] + top[r0])
    y1 = bottom[r1] if r1 == rows - 1 else 0.5 * (bottom[r1] + top[r1 + 1])

    if not (x1 > x0 and y1 > y0):
        return None
    bx0, by0, bx1, by1 = (float(v) for v in table_bbox)
    x0 = max(x0, bx0 - 4.0)
    x1 = min(x1, bx1 + 4.0)
    y0 = max(y0, by0)
    y1 = min(y1, by1)
    if not (x1 > x0 and y1 > y0):
        return None
    return [x0, y0, x1, y1]


def recognize(image, table, *, timings=None):
    """Recognize cells, keeping whichever crop the recognizer trusts more.

    Tight SLANet boxes cut glyphs, but widening them can pull in neighbouring
    ink.  Both crops are therefore recognized and the reading with the higher
    model confidence wins; the tight reading is kept when scores are close.
    """

    pending = []  # (cell, tight_index, expanded_index or None)
    crops = []
    edges = _grid_edges(table)

    for cell in table["cells"]:
        cell["text"] = ""

        bbox = cell.get("bbox")
        if bbox is None:
            continue
        crop = cell_image(image, bbox)
        if crop is None:
            continue

        tight_index = len(crops)
        crops.append(crop)

        expanded_index = None
        wide = _expanded_bbox(cell, edges, table["bbox"])
        if wide is not None:
            wide_crop = cell_image(image, wide)
            if wide_crop is not None and wide_crop.size:
                expanded_index = len(crops)
                crops.append(wide_crop)

        pending.append((cell, tight_index, expanded_index))

    if not crops:
        return

    started = time.perf_counter()
    model = ocr_model()
    if timings is not None:
        timings["ocr_load"] += time.perf_counter() - started

    results = list(model.predict(crops, batch_size=OCR_BATCH_SIZE))
    if len(results) != len(crops):
        raise ValueError(
            "OCR returned an unexpected result count: "
            f"{len(results)} instead of {len(crops)}"
        )

    def reading(index):
        result = results[index]
        text = normalize(result.get("rec_text") or "")
        score = result.get("rec_score")
        return text, None if score is None else float(score)

    for cell, tight_index, expanded_index in pending:
        text, score = reading(tight_index)
        if expanded_index is not None:
            wide_text, wide_score = reading(expanded_index)
            if wide_score is not None and score is not None:
                if wide_score > score + CONFIDENCE_MARGIN:
                    text = wide_text
                elif abs(wide_score - score) <= CONFIDENCE_MARGIN and len(wide_text) > len(text):
                    text = wide_text
            elif wide_text and not text:
                text = wide_text
        cell["text"] = text
