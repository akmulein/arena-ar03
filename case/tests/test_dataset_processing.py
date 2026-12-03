"""Synthetic checks for the geometry-only lossless dataset recipe."""

import importlib
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

CASE = Path(__file__).resolve().parents[1]


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(CASE))
    monkeypatch.syspath_prepend(str(CASE / "ways/baseline/runtime"))
    for name in tuple(sys.modules):
        if name == "dataset" or name.startswith("dataset."):
            monkeypatch.delitem(sys.modules, name)
    return {
        name: importlib.import_module("dataset." + name)
        for name in ("config", "augment", "prepare", "audit", "subsets")
    }


def test_recipe_uses_current_geometry_and_decodes_to_exact_warp(modules, monkeypatch):
    augment = modules["augment"]
    image = np.random.default_rng(7).integers(0, 256, (51, 70, 3), dtype=np.uint8)
    truth = {
        "tables": [
            {
                "bbox": [10, 10, 55, 40],
                "rows": 1,
                "cols": 1,
                "cells": [
                    {"r0": 0, "r1": 0, "c0": 0, "c1": 0, "bbox": [12, 12, 50, 35], "text": "12"},
                ],
            }
        ]
    }

    def unwanted_blur(*args, **kwargs):
        pytest.fail("dataset preparation must not add Gaussian blur")

    monkeypatch.setattr(cv2, "GaussianBlur", unwanted_blur)
    before = json.loads(json.dumps(truth))
    encoded, transformed, profile = augment.distort(image, truth, "SYNTHETIC_3", 42)
    rng = augment.page_rng("SYNTHETIC_3", 42)
    assert profile["angle"] == float(rng.uniform(-2, 2))
    assert profile["scale"] == float(rng.uniform(0.825, 1))
    assert 0.825 <= profile["scale"] <= 1
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    h, w = decoded.shape[:2]
    exact = cv2.warpAffine(
        image, np.asarray(profile["matrix"]), (w, h), borderValue=(255, 255, 255)
    )
    assert np.array_equal(decoded, exact)
    assert profile["blur"] == profile["noise"] == 0
    assert profile["jpeg"] is None
    assert profile["encoding"] == "lossless-webp"
    assert transformed == augment.transform_truth(before, np.asarray(profile["matrix"]), w, h)
    assert truth == before


def test_saved_page_has_current_recipe(modules, tmp_path):
    config, prepare = modules["config"], modules["prepare"]
    directory = tmp_path / "train"
    (directory / "images").mkdir(parents=True)
    (directory / "truth").mkdir()
    encoded, truth, profile = modules["augment"].distort(
        np.full((40, 30, 3), 255, np.uint8), {"tables": []}, "SYNTHETIC_1", 42
    )
    row = prepare.write_page(
        directory, "SYNTHETIC_1", "SYNTHETIC", "train", 42, encoded, truth, profile
    )
    assert row["processing_version"] == config.PROCESSING_VERSION
    assert row["image_suffix"] == ".webp"
    assert (directory / "images/SYNTHETIC_1.webp").read_bytes() == encoded.tobytes()
    assert not list((directory / "images").glob("*.jpg"))


def test_file_audit_rejects_stale_jpeg(modules, tmp_path):
    directory = tmp_path / "train"
    (directory / "images").mkdir(parents=True)
    (directory / "truth").mkdir()
    (directory / "images/SYNTHETIC_1.webp").touch()
    (directory / "truth/SYNTHETIC_1.json").write_text('{"tables": []}')
    modules["audit"].check_split_files(directory, {"SYNTHETIC_1"})
    (directory / "images/SYNTHETIC_1.jpg").touch()
    with pytest.raises(ValueError, match="image format"):
        modules["audit"].check_split_files(directory, {"SYNTHETIC_1"})


def test_random_subset_is_reproducible_and_allows_many_pages_from_one_document(modules):
    records = [{"id": f"SYNTHETIC_{i}", "document": "SYNTHETIC"} for i in range(12)]
    expected = list(records)
    random.Random(42).shuffle(expected)
    choose = modules["subsets"].choose
    assert choose(records, 8, 42) == expected[:8]
    assert choose(records, 8, 42) == choose(records, 8, 42)
    assert choose(records, 8, 43) != choose(records, 8, 42)
    assert records == [{"id": f"SYNTHETIC_{i}", "document": "SYNTHETIC"} for i in range(12)]


def test_random_subset_preserves_official_split_without_structural_features(modules, tmp_path):
    records = [
        {
            "id": f"SYNTHETIC_{i}",
            "document": "SYNTHETIC",
            "source": "val",
            "processing_version": modules["config"].PROCESSING_VERSION,
        }
        for i in range(8)
    ]
    directory = tmp_path / "public"
    directory.mkdir()
    manifest = directory / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in records))
    report = modules["subsets"].write_subset(
        tmp_path, "public", 6, 42, tmp_path / "subsets"
    )
    selected = [
        json.loads(line)
        for line in (tmp_path / "subsets/public-6.jsonl").read_text().splitlines()
    ]
    assert selected == modules["subsets"].choose(records, 6, 42)
    assert {row["source"] for row in selected} == {"val"}
    assert report["subset"] == {"pages": 6, "documents": 1}
    records[0]["source"] = "train"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in records))
    with pytest.raises(ValueError, match="source/document"):
        modules["subsets"].load_population(tmp_path, "public")


def native_table(text="synthetic"):
    return {
        "exclude_for_detection": False,
        "exclude_for_structure": False,
        "pdf_full_page_bbox": [0, 0, 100, 80],
        "pdf_table_bbox": [10, 10, 90, 70],
        "rows": [{}],
        "columns": [{}],
        "cells": [
            {
                "row_nums": [0],
                "column_nums": [0],
                "pdf_bbox": [10, 10, 90, 70],
                "pdf_text_content": text,
            }
        ],
    }


def cached_rows(source, split, document, count):
    rows = [
        {
            "id": f"{document}_{i + 1}",
            "doc": document,
            "split": split,
            "tables": [
                {
                    **native_table(),
                    "split": {"train": "train", "public": "val", "private": "test"}[split],
                }
            ],
        }
        for i in range(count)
    ]
    directory = source / "originals" / split
    directory.mkdir(parents=True)
    for row in rows:
        assert cv2.imwrite(
            str(directory / (row["id"] + ".jpg")), np.full((80, 100, 3), 255, dtype=np.uint8)
        )
    (source / "source-annotations").mkdir(exist_ok=True)
    write_cached_rows(source, split, rows)
    return rows


def write_cached_rows(source, split, rows):
    (source / "source-annotations" / (split + ".jsonl")).write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )


def test_cached_prepare_is_random_cap_free_with_one_transform(modules, tmp_path, monkeypatch):
    prepare = modules["prepare"]
    monkeypatch.setattr(
        prepare, "SPLITS", {"train": 3, "public": 2, "private": 2}
    )
    source = tmp_path / "source"
    populations = {
        split: cached_rows(source, split, document, count)
        for split, document, count in (
            ("train", "PMC3287911", 3),
            ("public", "SYNTH_PUBLIC", 5),
            ("private", "SYNTH_PRIVATE", 5),
        )
    }

    def extra_resize(*args, **kwargs):
        pytest.fail("preparation must only use the configured geometric transformation")

    monkeypatch.setattr(cv2, "resize", extra_resize)
    root = tmp_path / "output"
    summary = prepare.prepare(source, root)
    assert summary["counts"] == {"train": 3, "public": 2, "private": 2}
    assert summary["elapsed_seconds"] >= 0
    assert prepare.dataset_is_complete(root, 42)
    for split, population in populations.items():
        random.Random(42).shuffle(population)
        records = [
            json.loads(line) for line in (root / split / "manifest.jsonl").read_text().splitlines()
        ]
        assert modules["subsets"].load_population(root, split) == records
        assert [row["id"] for row in records] == [
            row["id"] for row in population[:summary["counts"][split]]
        ]
        assert len({row["document"] for row in records}) == 1
        assert not any(summary["skipped"][split].values())
        for row in records:
            image = cv2.imread(str(root / split / "images" / (row["id"] + ".webp")))
            assert image.shape[:2] == (
                round(80 * row["distortion"]["scale"]),
                round(100 * row["distortion"]["scale"]),
            )
    monkeypatch.setattr(modules["audit"], "SPLITS", summary["counts"])
    monkeypatch.setattr(
        modules["audit"],
        "read_filelist",
        lambda official, root: {
            row["id"]
            for row in populations[{"train": "train", "val": "public", "test": "private"}[official]]
        },
    )
    audit = modules["audit"].audit_subsets(
        root,
        {split: root / split / "manifest.jsonl" for split in populations},
        root / "final-audit.json",
    )
    assert audit["status"] == "passed"
    before = (root / "train/manifest.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        prepare.prepare(source, root)
    assert (root / "train/manifest.jsonl").read_bytes() == before
    stale = [json.loads(line) for line in before.decode().splitlines()]
    stale[0].pop("processing_version")
    (root / "train/manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in stale))
    assert not prepare.dataset_is_complete(root, 42)
    with pytest.raises(ValueError, match="processing"):
        prepare.existing_records(root / "train/manifest.jsonl", 42)


def test_complete_cache_can_supply_smaller_frozen_splits(modules, tmp_path, monkeypatch):
    prepare = modules["prepare"]
    monkeypatch.setattr(prepare, "SPLITS", {"train": 2})
    manifest = tmp_path / "train/manifest.jsonl"
    manifest.parent.mkdir()
    rows = [
        {"id": f"SYNTHETIC_{index}", "seed": 42,
         "processing_version": prepare.PROCESSING_VERSION, "image_suffix": ".webp"}
        for index in range(3)
    ]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert prepare.dataset_is_complete(tmp_path, 42)
    manifest.write_text(json.dumps(rows[0]) + "\n")
    assert not prepare.dataset_is_complete(tmp_path, 42)


def test_cached_prepare_skips_only_invalid_images_annotations_and_transport_limits(
    modules, tmp_path, monkeypatch
):
    prepare = modules["prepare"]
    monkeypatch.setattr(prepare, "SPLITS", {"train": 2})
    source = tmp_path / "source"
    rows = cached_rows(source, "train", "SYNTHETIC", 6)
    # Random(42) considers pages 4, 2, 3, 5 before the two valid pages 1 and 6.
    rows[3]["tables"][0]["exclude_for_structure"] = True
    rows[1]["tables"][0]["cells"][0]["pdf_text_content"] = "x" * 500001
    images = source / "originals/train"
    (images / "SYNTHETIC_3.jpg").write_bytes(b"not an image")
    large = np.random.default_rng(8).integers(0, 256, (700, 700, 3), dtype=np.uint8)
    assert cv2.imwrite(str(images / "SYNTHETIC_5.jpg"), large, [cv2.IMWRITE_JPEG_QUALITY, 100])
    write_cached_rows(source, "train", rows)
    root = tmp_path / "output"
    summary = prepare.prepare(source, root)
    assert summary["counts"] == {"train": 2}
    assert summary["skipped"] == {
        "train": {"invalid_image": 1, "invalid_annotation": 1, "transport_limit": 2}
    }
    assert {path.stem for path in (root / "train/images").iterdir()} == {
        "SYNTHETIC_1", "SYNTHETIC_6"
    }
