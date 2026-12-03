import logging
import time
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


MODEL_DIR = Path("/assets/models/SLANet_plus")


@lru_cache(maxsize=1)
def structure_model():
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"SLANet_plus weights not found: {MODEL_DIR}")

    from paddlex import create_model

    return create_model(
        model_name="SLANet_plus",
        model_dir=str(MODEL_DIR),
        device="cpu",
    )


class TableParser(HTMLParser):
    """Convert HTML table structure into logical cells."""

    def __init__(self):
        super().__init__()
        self.row = -1
        self.col = 0
        self.cells = []
        self.occupied = set()

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row += 1
            self.col = 0
            return

        if tag not in ("td", "th") or self.row < 0:
            return

        attrs = dict(attrs)

        rowspan = max(1, int(attrs.get("rowspan", 1)))
        colspan = max(1, int(attrs.get("colspan", 1)))

        # Find an available position for the cell.
        while any(
            (r, c) in self.occupied
            for r in range(self.row, self.row + rowspan)
            for c in range(self.col, self.col + colspan)
        ):
            self.col += 1

        r0 = self.row
        r1 = self.row + rowspan - 1
        c0 = self.col
        c1 = self.col + colspan - 1

        self.cells.append(
            dict(
                r0=r0,
                r1=r1,
                c0=c0,
                c1=c1,
                text="",
            )
        )

        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                self.occupied.add((r, c))

        self.col += colspan


def parse_structure(structure):
    """Parse predicted HTML tokens."""

    html = (
        structure
        if isinstance(structure, str)
        else "".join(structure)
    )

    parser = TableParser()
    parser.feed(html)
    parser.close()

    return parser.cells


def normalize_bbox(points, box):
    """Convert local cell polygon into page coordinates."""

    x0, y0, x1, y1 = box
    width = x1 - x0
    height = y1 - y0

    try:
        points = np.asarray(points, dtype=np.float32)
    except (ValueError, TypeError):
        return None

    if points.size not in (4, 8):
        return None

    points = points.reshape(-1, 2)

    if not np.isfinite(points).all():
        return None

    xmin = int(np.floor(points[:, 0].min()))
    ymin = int(np.floor(points[:, 1].min()))
    xmax = int(np.ceil(points[:, 0].max()))
    ymax = int(np.ceil(points[:, 1].max()))

    xmin = int(np.clip(xmin, 0, width))
    xmax = int(np.clip(xmax, 0, width))
    ymin = int(np.clip(ymin, 0, height))
    ymax = int(np.clip(ymax, 0, height))

    if xmin >= xmax or ymin >= ymax:
        return None

    return [
        x0 + xmin,
        y0 + ymin,
        x0 + xmax,
        y0 + ymax,
    ]


def _fill_grid(cells):
    """Make the cell set a complete, non-overlapping rectangular grid.

    SLANet HTML can leave gaps (uncovered grid positions) or overlapping
    spans.  The Arena output contract requires every grid position to be
    covered exactly once, so missing positions are padded with empty cells
    instead of dropping the whole table.
    """

    if not cells:
        return [], 0, 0

    rows = max(cell["r1"] for cell in cells) + 1
    cols = max(cell["c1"] for cell in cells) + 1

    occupied = {}
    kept = []

    for cell in sorted(cells, key=lambda c: (c["r0"], c["c0"])):
        r0 = max(0, min(int(cell["r0"]), rows - 1))
        r1 = max(r0, min(int(cell["r1"]), rows - 1))
        c0 = max(0, min(int(cell["c0"]), cols - 1))
        c1 = max(c0, min(int(cell["c1"]), cols - 1))

        positions = {
            (r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)
        }

        if any(position in occupied for position in positions):
            # Conflicting span: keep the table valid by shifting the cell
            # right until it fits on its starting row.
            placed = False
            for shift in range(1, cols):
                c0s = c0 + shift
                c1s = c1 + shift
                if c1s >= cols:
                    break
                shifted = {
                    (r, c) for r in range(r0, r1 + 1) for c in range(c0s, c1s + 1)
                }
                if not any(position in occupied for position in shifted):
                    c0, c1, positions = c0s, c1s, shifted
                    placed = True
                    break
            if not placed:
                continue

        cell["r0"], cell["r1"], cell["c0"], cell["c1"] = r0, r1, c0, c1
        for position in positions:
            occupied[position] = cell
        kept.append(cell)

    for row in range(rows):
        for col in range(cols):
            if (row, col) not in occupied:
                filler = dict(r0=row, r1=row, c0=col, c1=col, text="", bbox=None)
                occupied[(row, col)] = filler
                kept.append(filler)

    kept.sort(key=lambda c: (c["r0"], c["c0"]))
    return kept, rows, cols


def _interpolate(values, index):
    """Linear interpolation over known anchors; None when nothing is known."""

    known = [i for i, value in enumerate(values) if value is not None]
    if not known:
        return None
    if index in known:
        return values[index]

    left = [i for i in known if i < index]
    right = [i for i in known if i > index]

    if left and right:
        lo, hi = left[-1], right[0]
        fraction = (index - lo) / (hi - lo)
        return values[lo] + (values[hi] - values[lo]) * fraction
    if left:
        return values[left[-1]]
    return values[right[0]]


def _x_boundaries(cells, box, cols):
    """Estimate column edges from single-column cells, else equal division."""

    x0, y0, x1, y1 = box
    starts = [None] * cols
    ends = [None] * cols

    for cell in cells:
        bbox = cell.get("bbox")
        if not bbox or cell["c0"] != cell["c1"] or not 0 <= cell["c0"] < cols:
            continue
        starts[cell["c0"]] = float(bbox[0]) if starts[cell["c0"]] is None else min(
            starts[cell["c0"]], float(bbox[0])
        )
        ends[cell["c0"]] = float(bbox[2]) if ends[cell["c0"]] is None else max(
            ends[cell["c0"]], float(bbox[2])
        )

    width = max(1.0, float(x1 - x0))
    boundaries = [None] * (cols + 1)
    for col in range(cols):
        if starts[col] is not None:
            boundaries[col] = starts[col] if boundaries[col] is None else boundaries[col]
        if ends[col] is not None and col + 1 < len(boundaries):
            boundaries[col + 1] = ends[col] if boundaries[col + 1] is None else max(
                boundaries[col + 1], ends[col]
            )

    for index in range(cols + 1):
        if boundaries[index] is None:
            value = _interpolate(boundaries, index)
            boundaries[index] = value if value is not None else x0 + width * index / cols

    boundaries = [float(np.clip(value, x0, x1)) for value in boundaries]
    for index in range(1, cols + 1):
        boundaries[index] = max(boundaries[index], boundaries[index - 1] + 1.0)
    boundaries[cols] = max(boundaries[cols], boundaries[cols - 1] + 1.0)
    return boundaries


def _y_boundaries(cells, box, rows):
    """Estimate row edges from single-row cells, else equal division."""

    x0, y0, x1, y1 = box
    starts = [None] * rows
    ends = [None] * rows

    for cell in cells:
        bbox = cell.get("bbox")
        if not bbox or cell["r0"] != cell["r1"] or not 0 <= cell["r0"] < rows:
            continue
        starts[cell["r0"]] = float(bbox[1]) if starts[cell["r0"]] is None else min(
            starts[cell["r0"]], float(bbox[1])
        )
        ends[cell["r0"]] = float(bbox[3]) if ends[cell["r0"]] is None else max(
            ends[cell["r0"]], float(bbox[3])
        )

    height = max(1.0, float(y1 - y0))
    boundaries = [None] * (rows + 1)
    for row in range(rows):
        if starts[row] is not None:
            boundaries[row] = starts[row] if boundaries[row] is None else boundaries[row]
        if ends[row] is not None and row + 1 < len(boundaries):
            boundaries[row + 1] = ends[row] if boundaries[row + 1] is None else max(
                boundaries[row + 1], ends[row]
            )

    for index in range(rows + 1):
        if boundaries[index] is None:
            value = _interpolate(boundaries, index)
            boundaries[index] = value if value is not None else y0 + height * index / rows

    boundaries = [float(np.clip(value, y0, y1)) for value in boundaries]
    for index in range(1, rows + 1):
        boundaries[index] = max(boundaries[index], boundaries[index - 1] + 1.0)
    boundaries[rows] = max(boundaries[rows], boundaries[rows - 1] + 1.0)
    return boundaries


def synthesize_bboxes(cells, box, rows, cols):
    """Give every cell a usable crop box even if SLANet bbox count mismatched."""

    xbounds = _x_boundaries(cells, box, cols)
    ybounds = _y_boundaries(cells, box, rows)

    for cell in cells:
        bbox = cell.get("bbox")
        if bbox is not None:
            continue
        x0 = xbounds[max(0, cell["c0"])]
        x1 = xbounds[min(cols, cell["c1"] + 1)]
        y0 = ybounds[max(0, cell["r0"])]
        y1 = ybounds[min(rows, cell["r1"] + 1)]
        if x1 <= x0 or y1 <= y0:
            cell["bbox"] = None
        else:
            cell["bbox"] = [x0, y0, x1, y1]


def recover(box, image, *, timings=None):
    """Recover table structure using SLANet_plus, tolerating imperfect HTML."""

    x0, y0, x1, y1 = map(int, box)
    box = (x0, y0, x1, y1)

    crop = image[y0:y1, x0:x1]

    if crop.size == 0:
        logger.debug("Empty table crop: %s", box)
        return None

    crop = np.ascontiguousarray(crop)

    started = time.perf_counter()
    model = structure_model()
    if timings is not None:
        timings["slanet_load"] += time.perf_counter() - started
    result = next(
        model.predict(
            crop,
            batch_size=1,
        )
    )

    cells = parse_structure(result["structure"])
    bboxes = result.get("bbox") or []

    if not cells:
        logger.debug(
            "SLANet_plus returned no cells: %s",
            box,
        )
        return None

    for index, cell in enumerate(cells):
        if index < len(bboxes):
            cell["bbox"] = normalize_bbox(bboxes[index], box)
        else:
            cell["bbox"] = None

    cells, rows, cols = _fill_grid(cells)

    if not cells or rows <= 0 or cols <= 0:
        return None

    synthesize_bboxes(cells, box, rows, cols)

    return dict(
        bbox=list(box),
        rows=rows,
        cols=cols,
        cells=cells,
    )
