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
    """Remove long straight ruling lines from a binary ink mask."""

    height, width = mask.shape[:2]
    if height < 6 or width < 6:
        return mask

    horizontal = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(8, width // 4), 1)),
    )
    vertical = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(8, height // 4))),
    )
    return cv2.subtract(mask, cv2.bitwise_or(horizontal, vertical))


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


def recognize(image, table, *, timings=None):
    """Recognize cell text using PP-OCRv6_tiny_rec.

    Multi-line cells are split into text-line bands before recognition so the
    single-line recognizer does not have to compress several lines into one.
    Over-wide single-line cells are cut at whitespace into readable chunks.
    """

    pending = []  # (cell, [chunk indexes])
    crops = []

    for cell in table["cells"]:
        cell["text"] = ""

        bbox = cell.get("bbox")
        if bbox is None:
            continue

        crop = cell_image(image, bbox)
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
