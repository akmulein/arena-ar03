"""Synthetic checks for the detector → structure → OCR pipeline; no model calls."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

RUNTIME = Path(__file__).resolve().parents[1] / "ways/baseline/runtime"


@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.syspath_prepend(str(RUNTIME))
    for name in tuple(sys.modules):
        if name == "ar03_solver" or name.startswith("ar03_solver."):
            monkeypatch.delitem(sys.modules, name)
    try:
        yield importlib.import_module("ar03_solver.baseline.pipeline")
    finally:
        for name in tuple(sys.modules):
            if name == "ar03_solver" or name.startswith("ar03_solver."):
                del sys.modules[name]


@pytest.mark.parametrize("collect_detections", [False, True])
def test_detected_region_reaches_structure_and_ocr_before_coordinate_restore(
    monkeypatch, pipeline, collect_detections
):
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    deskewed = np.ones((40, 50, 3), dtype=np.uint8)
    inverse = np.array([[1, 0, 4], [0, 1, 7]], dtype=float)
    monkeypatch.setattr(pipeline, "preprocess", lambda value: (deskewed, inverse))
    calls = []

    def detect(value, *, timings=None):
        assert value is deskewed
        calls.append("detection")
        return [(10, 8, 44, 35)]

    def recover(box, value, *, timings=None):
        assert box == (10, 8, 44, 35)
        assert value is deskewed
        calls.append("structure")
        return {
            "bbox": list(box), "rows": 1, "cols": 1,
            "cells": [{"r0": 0, "r1": 0, "c0": 0, "c1": 0,
                       "bbox": [13, 12, 24, 25], "text": ""}],
        }

    def recognize(value, table, *, timings=None):
        assert value is deskewed
        assert table["cells"][0]["bbox"] == [13, 12, 24, 25]
        calls.append("ocr")
        table["cells"][0]["text"] = "42"

    monkeypatch.setattr(pipeline, "detect", detect, raising=False)
    monkeypatch.setattr(pipeline, "recover", recover)
    monkeypatch.setattr(pipeline, "recognize", recognize)
    detections = [] if collect_detections else None
    result = pipeline.solve(image, detections=detections)

    assert calls == ["detection", "structure", "ocr"]
    assert result == {"tables": [{
        "bbox": [14, 15, 48, 42], "rows": 1, "cols": 1,
        "cells": [{"r0": 0, "r1": 0, "c0": 0, "c1": 0,
                   "bbox": [17, 19, 28, 32], "text": "42"}],
    }]}
    if collect_detections:
        assert detections == [{"bbox": [14, 15, 48, 42]}]


def test_no_structure_skips_ocr(monkeypatch, pipeline):
    image = np.zeros((32, 40, 3), dtype=np.uint8)
    inverse = np.array([[1, 0, 0], [0, 1, 0]], dtype=float)
    monkeypatch.setattr(pipeline, "preprocess", lambda value: (image, inverse))
    monkeypatch.setattr(pipeline, "detect", lambda value, **kwargs: [(2, 3, 30, 20)])
    monkeypatch.setattr(pipeline, "recover", lambda box, value, **kwargs: None)

    def unexpected_ocr(*args):
        pytest.fail("OCR must not run without a recovered table")

    monkeypatch.setattr(pipeline, "recognize", unexpected_ocr)
    detections = []
    assert pipeline.solve(image, detections=detections) == {"tables": []}
    assert detections == [{"bbox": [2, 3, 30, 20]}]


def test_page_timings_sum_tables_and_separate_model_loading(monkeypatch, pipeline):
    clock = [0.0]
    monkeypatch.setattr(pipeline.time, "perf_counter", lambda: clock[0])
    image = np.zeros((48, 64, 3), dtype=np.uint8)

    def preprocess(value):
        clock[0] += 1
        return value, np.array([[1, 0, 0], [0, 1, 0]], dtype=float)

    def detect(value, *, timings):
        timings["yolo_load"] += 2
        clock[0] += 5
        return [(2, 3, 30, 20), (32, 3, 60, 20)]

    def recover(box, value, *, timings):
        load = 0 if timings["slanet_load"] else 0.5
        timings["slanet_load"] += load
        clock[0] += 4 + load
        return {"bbox": list(box), "rows": 1, "cols": 1, "cells": [
            {"r0": 0, "r1": 0, "c0": 0, "c1": 0, "bbox": list(box), "text": ""},
        ]}

    def recognize(value, table, *, timings):
        load = 0 if timings["ocr_load"] else 1
        timings["ocr_load"] += load
        clock[0] += 5 + load
        table["cells"][0]["text"] = "42"

    monkeypatch.setattr(pipeline, "preprocess", preprocess)
    monkeypatch.setattr(pipeline, "detect", detect)
    monkeypatch.setattr(pipeline, "recover", recover)
    monkeypatch.setattr(pipeline, "recognize", recognize)
    timings = {}
    result = pipeline.solve(image, timings=timings)
    assert len(result["tables"]) == 2
    assert timings == {
        "preprocess": 1, "yolo": 3, "slanet": 8, "ocr": 10, "postprocess": 0,
        "yolo_load": 2, "slanet_load": 0.5, "ocr_load": 1,
    }
    assert sum(timings.values()) == clock[0]


def test_yolo_limits_torch_before_loading_model(monkeypatch, pipeline, tmp_path):
    detector = importlib.import_module("ar03_solver.baseline.detection")
    weights = tmp_path / "synthetic.pt"
    weights.touch()
    calls = []
    model = object()
    monkeypatch.setattr(detector, "MODEL_PATH", weights)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        set_num_threads=lambda value: calls.append(("threads", value))
    ))

    def load(path):
        calls.append(("load", path))
        return model

    monkeypatch.setitem(sys.modules, "doclayout_yolo", SimpleNamespace(YOLOv10=load))
    detector.table_detector.cache_clear()
    assert detector.table_detector() is model
    assert detector.table_detector() is model
    assert calls == [("threads", detector.CPU_THREADS), ("load", str(weights))]


def test_detector_uses_cpu_with_only_the_mounted_assets(monkeypatch, pipeline):
    detector = importlib.import_module("ar03_solver.baseline.detection")
    assert detector.MODEL_PATH == Path(
        "/assets/models/DocLayout-YOLO/doclayout_yolo_docstructbench_imgsz1024.pt"
    )
    monkeypatch.setenv("AR03_DETECTOR_DEVICE", "mps")
    calls = []

    class Model:
        def predict(self, image, **kwargs):
            calls.append(kwargs)
            return [SimpleNamespace(boxes=[], names={})]

    monkeypatch.setattr(detector, "table_detector", lambda: Model())
    assert detector.detect(np.zeros((10, 10, 3), dtype=np.uint8)) == []
    assert calls[0]["device"] == "cpu"


def test_structure_loads_current_mounted_assets_once(monkeypatch, pipeline, tmp_path):
    structure = importlib.import_module("ar03_solver.baseline.structure")
    assert structure.MODEL_DIR == Path("/assets/models/SLANet_plus")
    model_dir = tmp_path / "SLANet_plus"
    model_dir.mkdir()
    monkeypatch.setattr(structure, "MODEL_DIR", model_dir)
    calls = []
    model = object()

    def create_model(**kwargs):
        calls.append(kwargs)
        return model

    monkeypatch.setitem(sys.modules, "paddlex", SimpleNamespace(create_model=create_model))
    assert structure.structure_model() is structure.structure_model() is model
    assert calls == [{"model_name": "SLANet_plus", "model_dir": str(model_dir), "device": "cpu"}]
