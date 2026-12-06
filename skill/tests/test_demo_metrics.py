"""The two-page quality benchmark must not mix pages or alter the frozen metric."""

import importlib.util
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/demo_metrics.py"


@pytest.fixture
def benchmark():
    spec = importlib.util.spec_from_file_location("ar03_demo_metrics", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def native(page_index, text):
    return {
        "pdf_page_index": page_index, "pdf_full_page_bbox": [0, 0, 100, 100],
        "pdf_table_bbox": [10, 20, 30, 40], "exclude_for_detection": False,
        "exclude_for_structure": False, "rows": [{}], "columns": [{}],
        "cells": [{"row_nums": [0], "column_nums": [0], "pdf_text_content": text,
                   "pdf_bbox": [10, 20, 30, 40]}],
    }


def test_native_page_selection_and_coordinate_conversion(benchmark):
    data = json.dumps([native(2, "wrong page"), native(3, "42")])
    truth = benchmark.reference_for("PMC4967509_3", data, 200, 300)
    table, = truth["tables"]
    assert table["bbox"] == [20, 60, 60, 120]
    assert table["cells"][0]["text"] == "42"
    with pytest.raises(ValueError, match="No native tables"):
        benchmark.reference_for("PMC4967509_4", data, 200, 300)


def test_archive_and_directory_select_only_the_two_documents(benchmark, tmp_path):
    payloads = {f"{doc}_tables.json": b"[]" for doc in benchmark.DOCUMENTS}
    payloads["PMC1234567_tables.json"] = b"[]"
    archive = tmp_path / "native.tar.gz"
    directory = tmp_path / "native"
    directory.mkdir()
    with tarfile.open(archive, "w:gz") as stream:
        for name, content in payloads.items():
            (directory / name).write_bytes(content)
            member = tarfile.TarInfo(f"annotations/{name}")
            member.size = len(content)
            stream.addfile(member, io.BytesIO(content))
    expected = set(benchmark.DOCUMENTS)
    assert set(benchmark.read_documents(directory)) == expected
    assert benchmark.read_documents(archive) == benchmark.read_documents(directory)


def test_saved_answer_workflow_with_frozen_metric_and_reusable_refs(benchmark, tmp_path):
    # No matched table: real frozen metric exercises all counters without tree-distance backend.
    annotations = tmp_path / "native"
    annotations.mkdir()
    answers = tmp_path / "answers"
    answers.mkdir()
    for page in benchmark.PAGES:
        doc, index = page.rsplit("_", 1)
        (annotations / f"{doc}_tables.json").write_text(json.dumps([native(int(index), "42")]))
        (answers / f"{page}.json").write_text(json.dumps({
            "prediction": {"tables": []}, "detections": [], "error": None,
        }))
    output = tmp_path / "quality"
    result = benchmark.run(SimpleNamespace(
        annotations=annotations, references=None, answers=answers, resources=None, output=output,
    ))
    for page in benchmark.PAGES:
        row = json.loads((output / "metrics" / f"{page}.json").read_text())
        assert row["teds"] == row["cell_f1"] == row["detection_f1"] == 0
        assert row["detection_fn"] == row["numeric_total"] == 1
        assert row["valid"] is True
    assert result["aggregate"]["statistics"]["detection_fn"] == 2
    repeat = benchmark.run(SimpleNamespace(
        annotations=None, references=output / "references", answers=answers,
        resources=None, output=tmp_path / "repeat",
    ))
    assert repeat == result
    with pytest.raises(FileExistsError):
        benchmark.run(SimpleNamespace(
            annotations=annotations, references=None, answers=answers,
            resources=None, output=output,
        ))


def test_fresh_mode_calls_existing_s08_cli_for_both_pages(benchmark, tmp_path, monkeypatch):
    annotations = tmp_path / "native"
    annotations.mkdir()
    for page in benchmark.PAGES:
        doc, index = page.rsplit("_", 1)
        (annotations / f"{doc}_tables.json").write_text(json.dumps([native(int(index), "42")]))
    real_command = benchmark.command_json
    calls = []

    def fake_command(script, *args, payload=None):
        if script.name != "recognize.py":
            return real_command(script, *args, payload=payload)
        assert args[0] == "--image" and args[2] == "--output" and args[4] == "--resources"
        calls.append(args[1].stem)
        args[3].write_text(json.dumps({"prediction": {"tables": []},
                                       "detections": [], "error": None}))
        return {"runner_seconds": 1.25}

    monkeypatch.setattr(benchmark, "command_json", fake_command)
    result = benchmark.run(SimpleNamespace(
        annotations=annotations, references=None, answers=None, resources=tmp_path,
        output=tmp_path / "fresh",
    ))
    assert calls == list(benchmark.PAGES)
    assert result["mode"] == "fresh_s08"
    assert all(row["runner_seconds"] == 1.25 for row in result["pages"])
