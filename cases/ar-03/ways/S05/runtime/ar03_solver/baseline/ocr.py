import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from ar03_solver.common.postprocess import normalize

OCR_BATCH_SIZE = 16
MAX_CHUNKS_PER_CELL = 24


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


def _remove_rules(mask):
    """Keep the ink mask unchanged.

    Removing ruling lines with morphological kernels also erases the long
    vertical and horizontal strokes of glyphs in tight cell crops, which
    destroyed numerals and short words in practice.  Predicted cell boxes are
    text-tight, so leaving the mask intact is safer.
    """

    return mask


def _text_bands(mask):
    """Split a cell into horizontal text-line bands using ink projection."""

    height, width = mask.shape[:2]
    if height < 3 or width < 3:
        return []

    projection = (mask > 0).sum(axis=1)
    threshold = max(1, int(round(0.012 * width)))

    bands = []
    start = None
    for y in range(height):
        inked = projection[y] > threshold
        if inked and start is None:
            start = y
        elif not inked and start is not None:
            bands.append([start, y])
            start = None
    if start is not None:
        bands.append([start, height])

    merged = []
    gap = max(1, height // 60)
    for band in bands:
        if merged and band[0] - merged[-1][1] <= gap:
            merged[-1][1] = band[1]
        else:
            merged.append(band)

    minimum = max(2, height // 60)
    return [
        (y0, y1)
        for y0, y1 in merged
        if y1 - y0 >= minimum and not (y0 == 0 and y1 <= 2)
    ]


def _split_wide(crop, mask):
    """Cut an over-wide single-line crop at low-ink columns."""

    height, width = mask.shape[:2]
    max_width = max(96, 12 * height)
    if width <= max_width:
        return [crop]

    column_ink = (mask > 0).sum(axis=0)
    quiet = column_ink <= 1

    chunks = []
    start = 0
    while start < width:
        end = min(width, start + max_width)
        if end >= width:
            chunks.append(crop[:, start:end])
            break

        cut = None
        floor = max(start + max_width // 2, start + 1)
        for column in range(end, floor, -1):
            if quiet[column - 1]:
                cut = column
                break
        if cut is None:
            cut = end
        chunks.append(crop[:, start:cut])
        start = cut

    return chunks


def _prepare_chunks(crop, *, allow_wide_split):
    """Return OCR-ready variants of one cell crop."""

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, mask = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    mask = _remove_rules(mask)

    height, width = mask.shape[:2]
    bands = _text_bands(mask)

    if not bands:
        if (mask > 0).sum() >= max(2, height * width // 400):
            bands = [(0, height)]
        else:
            return []

    chunks = []
    for y0, y1 in bands:
        top = max(0, y0 - 1)
        bottom = min(height, y1 + 1)
        band = crop[top:bottom]
        band_mask = mask[top:bottom]

        if band.shape[0] < 24:
            scale = min(4, max(2, int(np.ceil(24.0 / band.shape[0]))))
            band = cv2.resize(
                band,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC,
            )
            band_mask = cv2.resize(
                band_mask,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_NEAREST,
            )

        variants = (
            _split_wide(band, band_mask)
            if allow_wide_split
            else [band]
        )
        for variant in variants:
            chunks.append(cv2.copyMakeBorder(
                variant,
                4,
                4,
                4,
                4,
                cv2.BORDER_CONSTANT,
                value=(255, 255, 255) if variant.ndim == 3 else 255,
            ))

    return chunks[:MAX_CHUNKS_PER_CELL]


def _median(values):
    values = sorted(values)
    if not values:
        return None
    middle = len(values) // 2
    if len(values) % 2:
        return values[middle]
    return 0.5 * (values[middle - 1] + values[middle])


def _grid_edges(table):
    """Estimate shared row/column boundaries from single-span cell boxes.

    SLANet cell boxes hug the text, so adjacent boxes leave the inter-column
    gap uncovered and glyphs at the box edge get cut.  Placing a boundary at
    the midpoint between the two neighbouring text edges recovers those pixels
    without reaching into the neighbouring cell body.
    """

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
            left[c] = None
            right[c] = None
    for r in range(rows):
        if top[r] is None or bottom[r] is None:
            top[r] = None
            bottom[r] = None

    return left, right, top, bottom


def _expanded_bbox(cell, edges, table_bbox):
    """Widen a cell box to the estimated grid boundaries, or return None."""

    if edges is None:
        return None
    left, right, top, bottom = edges
    cols = len(left)
    rows = len(top)
    c0, c1 = int(cell["c0"]), int(cell["c1"])
    r0, r1 = int(cell["r0"]), int(cell["r1"])
    if not (0 <= c0 <= c1 < cols and 0 <= r0 <= r1 < rows):
        return None
    if any(left[c] is None for c in range(c0, c1 + 1)):
        return None
    if any(right[c] is None for c in range(c0, c1 + 1)):
        return None
    if any(top[r] is None for r in range(r0, r1 + 1)):
        return None
    if any(bottom[r] is None for r in range(r0, r1 + 1)):
        return None

    x0 = left[c0] if c0 == 0 else 0.5 * (right[c0 - 1] + left[c0])
    x1 = right[c1] if c1 == cols - 1 else 0.5 * (right[c1] + left[c1 + 1])
    y0 = top[r0] if r0 == 0 else 0.5 * (bottom[r0 - 1] + top[r0])
    y1 = bottom[r1] if r1 == rows - 1 else 0.5 * (bottom[r1] + top[r1 + 1])

    if not (x1 > x0 and y1 > y0):
        return None
    # Never let the guess escape the table by more than one tight box width.
    bx0, by0, bx1, by1 = (float(v) for v in table_bbox)
    span = max(4.0, 0.25 * (bx1 - bx0) / max(1, cols))
    x0 = min(max(x0, bx0 - span), bx1)
    x1 = max(min(x1, bx1 + span), bx0)
    y0 = max(y0, by0)
    y1 = min(y1, by1)
    if not (x1 > x0 and y1 > y0):
        return None
    return [x0, y0, x1, y1]


def recognize(image, table, *, timings=None):
    """Recognize cell text using PP-OCRv6_tiny_rec.

    Multi-line cells are split into text-line bands before recognition so the
    single-line recognizer does not have to compress several lines into one.
    Over-wide single-line cells are cut at whitespace into readable chunks.
    """

    pending = []  # (cell, [chunk indexes])
    crops = []
    edges = _grid_edges(table)

    for cell in table["cells"]:
        cell["text"] = ""

        bbox = cell.get("bbox")
        if bbox is None:
            continue

        crop_box = _expanded_bbox(cell, edges, table["bbox"]) or bbox
        crop = cell_image(image, crop_box)
        if crop is None:
            continue

        chunks = _prepare_chunks(crop, allow_wide_split=True)
        if not chunks:
            continue

        indexes = []
        for chunk in chunks:
            indexes.append(len(crops))
            crops.append(chunk)
        pending.append((cell, indexes))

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

    for cell, indexes in pending:
        parts = []
        for index in indexes:
            text = normalize(results[index]["rec_text"])
            if text:
                parts.append(text)
        cell["text"] = normalize(" ".join(parts))
