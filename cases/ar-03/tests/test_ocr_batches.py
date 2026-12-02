"""Bounded OCR batches preserve cell order without loading any real model."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

RUNTIME = Path(__file__).resolve().parents[1] / "ways/baseline/runtime"


@pytest.fixture
def ocr(monkeypatch):
    monkeypatch.syspath_prepend(str(RUNTIME))
    for name in tuple(sys.modules):
        if name == "ar03_solver" or name.startswith("ar03_solver."):
            monkeypatch.delitem(sys.modules, name)
    try:
        yield importlib.import_module("ar03_solver.baseline.ocr")
    finally:
        for name in tuple(sys.modules):
            if name == "ar03_solver" or name.startswith("ar03_solver."):
                del sys.modules[name]


def test_large_table_uses_bounded_batches_and_keeps_cell_text_order(monkeypatch, ocr):
    image = np.zeros((2, 40, 3), np.uint8)
    cells = []
    for index in range(17):
        image[:, 2 * index] = index + 1
        cells.append({"bbox": [2 * index, 0, 2 * index + 1, 2], "text": "old"})
    cells.insert(8, {"bbox": [100, 0, 101, 2], "text": "old"})
    batches = []

    class Model:
        def predict(self, crops, batch_size):
            assert batch_size == 8
            assert len(crops) <= 8
            batches.append(len(crops))
            for crop in crops:
                yield {"rec_text": f" {int(crop[0, 0, 0])}\n"}

    monkeypatch.setattr(ocr, "ocr_model", lambda: Model())
    ocr.recognize(image, {"cells": cells})
    assert batches == [8, 8, 1]
    assert [cell["text"] for cell in cells] == (
        [str(index) for index in range(1, 9)] + [""]
        + [str(index) for index in range(9, 18)]
    )


def test_bad_batch_result_count_is_not_silently_truncated(monkeypatch, ocr):
    class Model:
        def predict(self, crops, batch_size):
            return iter([])

    monkeypatch.setattr(ocr, "ocr_model", lambda: Model())
    with pytest.raises(ValueError, match="unexpected result count"):
        ocr.recognize(np.zeros((2, 2, 3), np.uint8), {"cells": [{"bbox": [0, 0, 2, 2]}]})


def test_ocr_loads_only_current_asset_model_once(monkeypatch, ocr, tmp_path):
    assert ocr.MODEL_DIR == Path("/assets/models/PP-OCRv6_tiny_rec")
    tiny = tmp_path / "PP-OCRv6_tiny_rec"
    tiny.mkdir()
    monkeypatch.setattr(ocr, "MODEL_DIR", tiny)
    monkeypatch.setenv("AR03_OCR_MODEL_DIR", str(tmp_path / "obsolete-model"))
    calls = []
    model = object()

    def create_model(**kwargs):
        calls.append(kwargs)
        return model

    monkeypatch.setitem(sys.modules, "paddlex", SimpleNamespace(create_model=create_model))
    assert ocr.ocr_model() is model
    assert ocr.ocr_model() is model
    assert calls == [{"model_name": "PP-OCRv6_tiny_rec", "model_dir": str(tiny), "device": "cpu"}]


def test_missing_ocr_assets_fail_before_model_loading(monkeypatch, ocr, tmp_path):
    monkeypatch.setattr(ocr, "MODEL_DIR", tmp_path / "missing")

    def unexpected_load(**kwargs):
        pytest.fail("missing local weights must not trigger a model download")

    monkeypatch.setitem(sys.modules, "paddlex", SimpleNamespace(create_model=unexpected_load))
    with pytest.raises(FileNotFoundError, match="OCR weights not found"):
        ocr.ocr_model()
