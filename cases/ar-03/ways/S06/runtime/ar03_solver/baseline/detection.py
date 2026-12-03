import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from ar03_solver.runtime import CPU_THREADS


MODEL_PATH = Path(
    "/assets/models/DocLayout-YOLO/doclayout_yolo_docstructbench_imgsz1024.pt"
)


@lru_cache(maxsize=1)
def table_detector():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"YOLO weights not found: {MODEL_PATH}")

    import torch
    from doclayout_yolo import YOLOv10

    torch.set_num_threads(CPU_THREADS)
    return YOLOv10(str(MODEL_PATH))


def detect(image, *, timings=None):
    """Detect tables in deskewed BGR image."""

    started = time.perf_counter()
    model = table_detector()
    if timings is not None:
        timings["yolo_load"] += time.perf_counter() - started
    result = model.predict(
        image,
        imgsz=1024,
        conf=0.25,
        device="cpu",
        verbose=False,
    )[0]

    height, width = image.shape[:2]
    boxes = []

    for item in result.boxes:
        label = result.names[int(item.cls.item())]

        if label.casefold() != "table":
            continue

        x0, y0, x1, y1 = np.clip(
            item.xyxy[0].cpu().numpy(),
            0,
            [width, height, width, height],
        )

        box = (
            int(np.floor(x0)),
            int(np.floor(y0)),
            int(np.ceil(x1)),
            int(np.ceil(y1)),
        )

        if box[0] < box[2] and box[1] < box[3]:
            boxes.append(box)

    return sorted(boxes, key=lambda b: (b[1], b[0]))
