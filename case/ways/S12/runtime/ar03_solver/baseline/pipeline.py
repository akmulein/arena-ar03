import time

import cv2

from ar03_solver.baseline.detection import detect
from ar03_solver.baseline.ocr import recognize
from ar03_solver.baseline.preprocessing import preprocess
from ar03_solver.baseline.structure import recover
from ar03_solver.common.geometry import transform_box
from ar03_solver.common.schema import validate


def solve(image, *, detections=None, timings=None):
    """Recognize detected tables in a document image.

    Table-level failures are isolated: a broken table is skipped instead of
    discarding every table on the page.
    """

    if timings is None:
        timings = {}
    timings.update(dict.fromkeys((
        "preprocess", "yolo", "slanet", "ocr", "postprocess",
        "yolo_load", "slanet_load", "ocr_load",
    ), 0.0))
    started = time.perf_counter()
    cv2.setNumThreads(1)

    stage = time.perf_counter()
    deskewed, inverse = preprocess(image)
    timings["preprocess"] = time.perf_counter() - stage
    stage = time.perf_counter()
    boxes = detect(deskewed, timings=timings)
    timings["yolo"] = time.perf_counter() - stage

    tables = []
    height, width = image.shape[:2]

    if detections is not None:
        detections.extend(
            {"bbox": transform_box(box, inverse, width, height)}
            for box in boxes
        )

    for box in boxes:
        stage = time.perf_counter()
        try:
            table = recover(box, deskewed, timings=timings)
        except (RuntimeError, ValueError, OSError):
            table = None
        timings["slanet"] += time.perf_counter() - stage

        if table is None:
            continue

        stage = time.perf_counter()
        try:
            recognize(deskewed, table, timings=timings)
        except (RuntimeError, ValueError, OSError):
            # Keep the recovered structure; text simply stays empty.
            for cell in table["cells"]:
                cell["text"] = ""
        timings["ocr"] += time.perf_counter() - stage

        table["bbox"] = transform_box(
            table["bbox"],
            inverse,
            width,
            height,
        )

        for cell in table["cells"]:
            bbox = cell.get("bbox")
            if bbox is None:
                continue
            cell["bbox"] = transform_box(
                bbox,
                inverse,
                width,
                height,
            )

        try:
            validate({"tables": [table]})
        except (ValueError, KeyError, TypeError):
            continue

        tables.append(table)

    result = validate({"tables": tables})
    timings["postprocess"] = time.perf_counter() - started - sum(
        timings[name] for name in ("preprocess", "yolo", "slanet", "ocr")
    )
    for name in ("yolo", "slanet", "ocr"):
        timings[name] -= timings[name + "_load"]
    return result
