"""Selection and visual diagnostics must preserve the campaign metric and data boundary."""

import importlib
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def gallery(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return importlib.import_module("demo_gallery")


def jpeg():
    stream = io.BytesIO()
    Image.new("RGB", (100, 100), "white").save(stream, "JPEG")
    return stream.getvalue()


def archive(path, pages):
    data = jpeg()
    with tarfile.open(path, "w:gz") as tar:
        for page in pages:
            member = tarfile.TarInfo(f"images/{page}.jpg")
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))


def cell(r0, r1, c0, c1, text):
    return {"r0": r0, "r1": r1, "c0": c0, "c1": c1, "text": text,
            "bbox": [10 + 10*c0, 10 + 10*r0, 20 + 10*c1, 20 + 10*r1]}


def table(cells, rows=2, cols=2):
    return {"bbox": [10, 10, 30, 30], "rows": rows, "cols": cols, "cells": cells}


def native(page):
    doc, index = page.rsplit("_", 1)
    return {"pdf_page_index": int(index), "pmc_id": doc, "split": "test",
            "pdf_full_page_bbox": [0, 0, 100, 100], "pdf_table_bbox": [10, 10, 30, 30],
            "exclude_for_detection": False, "exclude_for_structure": False,
            "rows": [{}], "columns": [{}], "cells": [
                {"row_nums": [0], "column_nums": [0], "pdf_text_content": "42",
                 "pdf_bbox": [10, 10, 30, 30]}]}


def test_color_classes_follow_exact_cell_rule(gallery):
    viz = importlib.import_module("demo_visualize")
    reference = table([cell(0, 0, 0, 1, "Merged"), cell(1, 1, 0, 0, "a b"),
                       cell(1, 1, 1, 1, "42")])
    prediction = table([cell(0, 0, 0, 0, "Merged"), cell(0, 0, 1, 1, ""),
                        cell(1, 1, 0, 0, "a   b"), cell(1, 1, 1, 1, "4<2")])
    pred, ref = viz.classify(prediction, reference)
    assert list(pred.values()) == ["extra", "extra", "exact", "text"]
    assert list(ref.values()) == ["missing", "exact", "text"]
    assert 'colspan="2"' in viz.html_table(reference, ref)
    assert "4&lt;2" in viz.html_table(prediction, pred)
    assert viz.pair_tables({"tables": []}, {"tables": [reference]}) == [(None, reference)]


def test_pool_excludes_closed_and_duplicate_documents(gallery, tmp_path):
    path = tmp_path / "images.tar.gz"
    archive(path, ["PMC10_1", "PMC11_1", "PMC11_2", "PMC12_1", "PMC13_1"])
    assert list(gallery.read_pool(path, {"PMC10"}, 3)) == ["PMC11_1", "PMC12_1", "PMC13_1"]


def test_three_pages_ranked_by_truth_without_scores(gallery):
    merged = table([cell(0, 1, 0, 1, "M")])
    nums = table([cell(r, r, c, c, "42") for r in range(2) for c in range(2)])
    large = table([cell(r, r, c, c, "a") for r in range(3) for c in range(2)], rows=3)
    simple = table([cell(0, 0, 0, 0, "a")], rows=1, cols=1)
    truths = {f"PMC{i}_0": {"tables": [t]} for i, t in enumerate((simple, nums, large, merged))}
    assert gallery.select_three(truths) == [("PMC3_0", "merged_cells"),
                                           ("PMC1_0", "numeric_cells"),
                                           ("PMC2_0", "cell_count")]


def test_five_page_workflow_uses_frozen_metric_and_renders(gallery, tmp_path, monkeypatch):
    case = tmp_path / "case"
    (case / "dataset").mkdir(parents=True)
    resources = tmp_path / "operator"
    manifests = resources / "data/subsets"
    manifests.mkdir(parents=True)
    monkeypatch.setattr(gallery, "CASE", case)
    monkeypatch.setattr(gallery, "SIZES", {"train": 1, "public": 1, "private": 1})
    frozen = {}
    for i, split in enumerate(gallery.SIZES):
        data = (json.dumps({"id": f"PMC1{i}_1", "document": f"PMC1{i}"}) + "\n").encode()
        (manifests / f"{split}-1.jsonl").write_bytes(data)
        frozen[split] = {"manifest_sha256": gallery.digest(data)}
    (case / "dataset/selection.json").write_text(json.dumps(frozen))
    demo = tmp_path / "demo"
    (demo / "inputs").mkdir(parents=True)
    monkeypatch.setattr(gallery, "DEMO", demo)
    for page in gallery.PAGES:
        (demo / "inputs" / f"{page}.jpg").write_bytes(jpeg())
    images = tmp_path / "images.tar.gz"
    extra = ["PMC21_0", "PMC22_0", "PMC23_0"]
    archive(images, ["PMC10_0", *extra])
    annotations = tmp_path / "annotations"
    annotations.mkdir()
    for page in (*gallery.PAGES, *extra):
        (annotations / f"{page.rsplit('_', 1)[0]}_tables.json").write_text(
            json.dumps([native(page)]))
    prepared = tmp_path / "gallery"
    selection = gallery.prepare(SimpleNamespace(output=prepared, resources=resources,
                                                 annotations=annotations, image_archive=images))
    assert selection["pages"] == [*gallery.PAGES, *extra]
    assert "PMC10" not in (prepared / "selection.json").read_text()
    answers = tmp_path / "answers"
    answers.mkdir()
    for page in selection["pages"]:
        (answers / f"{page}.json").write_text(json.dumps({
            "prediction": {"tables": []}, "detections": [], "error": None,
        }))
    output = tmp_path / "evaluation"
    result = gallery.evaluate_gallery(SimpleNamespace(gallery=prepared, output=output,
                                                      answers=answers, resources=None))
    assert len(result["pages"]) == 5
    assert result["aggregate"]["statistics"]["detection_fn"] == 5
    assert all(row["teds"] == 0 for row in result["pages"])
    assert len(list((output / "figures").glob("*-table-*.svg"))) == 5
    report = (output / "report.html").read_text()
    assert "No corresponding table" in report and 'class="missing"' in report
    for page in selection["pages"]:
        assert (output / "figures" / f"{page}-prediction.png").exists()
    # Extend the published five pages without changing their bytes or the campaign.
    mixed_pages = ["PMC31_0", "PMC32_0", "PMC33_0", "PMC34_0", "PMC35_0"]
    mixed_images = tmp_path / "mixed.tar.gz"
    archive(mixed_images, ["PMC10_0", extra[0], *mixed_pages])
    for page in mixed_pages:
        (annotations / f"{page.rsplit('_', 1)[0]}_tables.json").write_text(
            json.dumps([native(page)]))
    preview = tmp_path / "preview"
    preview_result = gallery.preview_mixed(SimpleNamespace(
        gallery=prepared, resources=resources, image_archive=mixed_images,
        annotations=annotations, output=preview, pool_size=5))
    assert preview_result["candidates"] == 5
    assert all(page in (preview / "index.html").read_text() for page in mixed_pages)
    assert "PMC10" not in (preview / "candidates.json").read_text()
    extended = tmp_path / "extended"
    extend_args = SimpleNamespace(gallery=prepared, resources=resources, candidates=preview,
                                  output=extended, pages=mixed_pages[:4])
    new_selection = gallery.extend_mixed(extend_args)
    assert gallery.gallery_pages(extended) == [*selection["pages"], *mixed_pages[:4]]
    assert new_selection["mixed_page_selection"]["pages"] == mixed_pages[:4]
    assert gallery.gallery_pages(prepared) == selection["pages"]
    for page in selection["pages"]:
        assert (extended / "inputs" / f"{page}.jpg").read_bytes() == (
            prepared / "inputs" / f"{page}.jpg").read_bytes()
        assert (extended / "references" / f"{page}.json").read_bytes() == (
            prepared / "references" / f"{page}.json").read_bytes()
    for page in mixed_pages[:4]:
        (answers / f"{page}.json").write_text(json.dumps({
            "prediction": {"tables": []}, "detections": [], "error": None,
        }))
    extended_output = tmp_path / "extended-evaluation"
    extended_result = gallery.evaluate_gallery(SimpleNamespace(
        gallery=extended, output=extended_output, answers=answers, resources=None))
    assert len(extended_result["pages"]) == 9
    assert extended_result["aggregate"]["statistics"]["detection_fn"] == 9
    assert len(list((extended_output / "figures").glob("*-table-*.svg"))) == 9
    extend_args.output = tmp_path / "invalid"
    extend_args.pages = mixed_pages
    with pytest.raises(ValueError, match="eligible candidate"):
        gallery.extend_mixed(extend_args)
    extend_args.pages = [extra[0]]
    with pytest.raises(ValueError, match="eligible candidate"):
        gallery.extend_mixed(extend_args)
    extend_args.pages = [mixed_pages[0]]
    (preview / "inputs" / f"{mixed_pages[0]}.jpg").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Invalid provenance"):
        gallery.extend_mixed(extend_args)
    assert not extend_args.output.exists()
    # Changed answer bytes must not silently produce stale visual diagnostics.
    (output / "answers" / f"{extra[0]}.json").write_text("{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        gallery.render(prepared / "inputs", output)
    (manifests / "private-1.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        gallery.campaign_documents(resources)


def test_svg_and_overlay_render_real_spans_and_text_differences(gallery, tmp_path):
    import xml.etree.ElementTree as et

    viz = importlib.import_module("demo_visualize")
    reference = table([cell(0, 0, 0, 1, "Title"), cell(1, 1, 0, 0, "42"),
                       cell(1, 1, 1, 1, "A")])
    prediction = table([cell(0, 0, 0, 1, "Title"), cell(1, 1, 0, 0, "43"),
                        cell(1, 1, 1, 1, "A")])
    ps, ts = viz.classify(prediction, reference)
    assert viz.pair_tables({"tables": [prediction]}, {"tables": [reference]}) == [
        (prediction, reference)]
    assert "<mark>3</mark>" in viz.html_table(prediction, ps, reference)
    assert "<mark>2</mark>" in viz.html_table(reference, ts, prediction)
    path = tmp_path / "pair.svg"
    viz.table_svg(path, "PMC1_0", 1, prediction, reference, ps, ts,
                  {"teds": 0.9, "teds_struct": 1.0, "cell_f1": 2 / 3})
    assert et.parse(path).getroot().tag == "{http://www.w3.org/2000/svg}svg"
    source = tmp_path / "source.jpg"
    source.write_bytes(jpeg())
    target = tmp_path / "overlay.png"
    assert viz.overlay(source, target, [prediction], [ps], [prediction]) == 0
    with Image.open(target) as image:
        assert image.size == (100, 100)
