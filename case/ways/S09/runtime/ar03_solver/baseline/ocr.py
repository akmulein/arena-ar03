"""Cell recognition with a confidence-selected tight/expanded crop pair."""

import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from ar03_solver.common.postprocess import normalize

OCR_BATCH_SIZE = 16
CONFIDENCE_MARGIN = 0.02
BAND_CONFIDENCE_MARGIN = 0.06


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


def _text_bands(crop):
    """Split a cell crop into horizontal ink bands (text lines)."""

    import cv2

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    height, width = mask.shape[:2]
    if height < 6 or width < 6:
        return []

    projection = (mask > 0).sum(axis=1)
    threshold = max(1, int(round(0.012 * width)))

    runs = []
    start = None
    for y in range(height):
        if projection[y] > threshold and start is None:
            start = y
        elif projection[y] <= threshold and start is not None:
            runs.append([start, y])
            start = None
    if start is not None:
        runs.append([start, height])

    gap = max(1, height // 60)
    merged = []
    for band in runs:
        if merged and band[0] - merged[-1][1] <= gap:
            merged[-1][1] = band[1]
        else:
            merged.append(band)

    minimum = max(4, height // 30)
    bands = [(y0, y1) for y0, y1 in merged if y1 - y0 >= minimum]
    return bands if len(bands) >= 2 else []


def _rule_lines(image, table_bbox):
    """Detect ruled table borders and return (xs, ys) in image coordinates."""

    import cv2

    height, width = image.shape[:2]
    bx0, by0, bx1, by1 = (float(v) for v in table_bbox)
    x0 = max(0, int(np.floor(bx0)))
    y0 = max(0, int(np.floor(by0)))
    x1 = min(width, int(np.ceil(bx1)))
    y1 = min(height, int(np.ceil(by1)))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return [], []

    region = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) if region.ndim == 3 else region
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    rh, rw = mask.shape[:2]
    vertical = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(8, rh // 25)))
    )
    horizontal = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(8, rw // 25), 1))
    )

    def centroids(sums, length, offset, minimum):
        positions = [i for i, value in enumerate(sums) if value > minimum]
        groups = []
        for position in positions:
            if groups and position - groups[-1][-1] <= 2:
                groups[-1].append(position)
            else:
                groups.append([position])
        return [offset + sum(group) / len(group) for group in groups]

    xs = centroids(
        (vertical > 0).sum(axis=0), rh, x0, max(3, int(0.25 * rh))
    )
    ys = centroids(
        (horizontal > 0).sum(axis=1), rw, y0, max(3, int(0.25 * rw))
    )
    return xs, ys


def _snap_edges(edges, lines, table_bbox):
    """Snap estimated boundaries to nearby ruled lines (keeps estimates otherwise)."""

    if edges is None or not (lines[0] or lines[1]):
        return edges
    left, right, top, bottom = [list(values) for values in edges]
    bx0, by0, bx1, by1 = (float(v) for v in table_bbox)
    tolerance_x = max(2.0, 0.02 * (bx1 - bx0))
    tolerance_y = max(2.0, 0.02 * (by1 - by0))

    def nearest(value, centres, tolerance):
        best = None
        for centre in centres:
            if abs(centre - value) <= tolerance and (
                best is None or abs(centre - value) < abs(best - value)
            ):
                best = centre
        return value if best is None else best

    xs, ys = lines
    for c in range(len(left) - 1):
        boundary = 0.5 * (right[c] + left[c + 1])
        snapped = nearest(boundary, xs, tolerance_x)
        if snapped != boundary:
            right[c] = snapped
            left[c + 1] = snapped
    for r in range(len(top) - 1):
        boundary = 0.5 * (bottom[r] + top[r + 1])
        snapped = nearest(boundary, ys, tolerance_y)
        if snapped != boundary:
            bottom[r] = snapped
            top[r + 1] = snapped
    return left, right, top, bottom


def recognize(image, table, *, timings=None):
    """Recognize cells, keeping whichever crop the recognizer trusts more.

    Tight SLANet boxes cut glyphs, but widening them can pull in neighbouring
    ink.  Both crops are therefore recognized and the reading with the higher
    model confidence wins; the tight reading is kept when scores are close.
    """

    pending = []  # (cell, tight_index, expanded_index or None, band_indexes)
    crops = []
    edges = _grid_edges(table)
    edges = _snap_edges(edges, _rule_lines(image, table["bbox"]), table["bbox"])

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

        band_indexes = []
        for y0, y1 in _text_bands(crop):
            band_crop = crop[max(0, y0 - 1):min(crop.shape[0], y1 + 1)]
            if band_crop.size:
                band_indexes.append(len(crops))
                crops.append(np.ascontiguousarray(band_crop))

        pending.append((cell, tight_index, expanded_index, band_indexes))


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

    for cell, tight_index, expanded_index, band_indexes in pending:
        text, score = reading(tight_index)
        if expanded_index is not None:
            wide_text, wide_score = reading(expanded_index)
            if wide_score is not None and score is not None:
                if wide_score > score + CONFIDENCE_MARGIN:
                    text, score = wide_text, wide_score
                elif abs(wide_score - score) <= CONFIDENCE_MARGIN and len(wide_text) > len(text):
                    text, score = wide_text, wide_score
            elif wide_text and not text:
                text, score = wide_text, wide_score

        if band_indexes:
            parts = []
            band_scores = []
            empty_band = False
            for index in band_indexes:
                band_text, band_score = reading(index)
                if band_text:
                    parts.append(band_text)
                else:
                    empty_band = True
                if band_score is not None:
                    band_scores.append(band_score)
            # A band that reads as nothing usually means the split cut a line:
            # drop the whole band view rather than silently losing text.
            if parts and not empty_band:
                joined = normalize(" ".join(parts))
                floor_score = min(band_scores) if band_scores else None
                # Bands are the riskiest view: require a clear confidence win.
                if floor_score is not None and score is not None:
                    if floor_score > score + BAND_CONFIDENCE_MARGIN:
                        text = joined
                elif not text:
                    text = joined

        cell["text"] = text
