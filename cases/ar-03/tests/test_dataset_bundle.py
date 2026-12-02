"""Exact frozen data transport uses synthetic images, no downloads or model calls."""

import hashlib
import importlib
import io
import json
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np
import pytest

CASE = Path(__file__).resolve().parents[1]


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CASE))
    monkeypatch.syspath_prepend(str(CASE / "ways/baseline/runtime"))
    for name in tuple(sys.modules):
        if name == "dataset" or name.startswith("dataset.") or name == "data":
            monkeypatch.delitem(sys.modules, name)
    config = importlib.import_module("dataset.config")
    monkeypatch.setattr(config, "SPLITS", {"train": 2, "public": 1, "private": 2})
    bundle = importlib.import_module("dataset.bundle")
    subsets = importlib.import_module("dataset.subsets")
    audit = importlib.import_module("dataset.audit")
    root = tmp_path / "operator/data"
    root.mkdir(parents=True)
    filelists = {}
    encoded = cv2.imencode(".webp", np.full((20, 30, 3), 255, np.uint8),
                           [cv2.IMWRITE_WEBP_QUALITY, 101])[1].tobytes()
    for split, target in config.SPLITS.items():
        directory = root / split
        (directory / "images").mkdir(parents=True)
        (directory / "truth").mkdir()
        rows = []
        for index in range(target + 1):
            page_id = f"SYN{split.upper()}{index}_1"
            rows.append({"id": page_id, "document": page_id.rsplit("_", 1)[0],
                         "source": config.OFFICIAL_SPLITS[split], "seed": 42,
                         "processing_version": config.PROCESSING_VERSION,
                         "image_suffix": ".webp", "sha256": hashlib.sha256(encoded).hexdigest()})
            (directory / "images" / f"{page_id}.webp").write_bytes(encoded)
            (directory / "truth" / f"{page_id}.json").write_text('{"tables": []}\n')
        (directory / "manifest.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
        filelists[config.OFFICIAL_SPLITS[split]] = [row["id"] for row in rows]
        subsets.write_subset(root, split, target, 42, root / "subsets")
    (root / "raw").mkdir()
    with tarfile.open(root / "raw/filelists.tar.gz", "w:gz") as archive:
        for split, ids in filelists.items():
            data = "".join(key + ".jpg\n" for key in ids).encode()
            info = tarfile.TarInfo(f"{split}_filelist.txt")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    report = audit.audit_subsets(root, {
        split: root / "subsets" / f"{split}-{size}.jsonl"
        for split, size in config.SPLITS.items()
    }, root / "subsets/arena-subsets-audit.json")
    assert report["status"] == "passed"
    recipe = {"processing_version": config.PROCESSING_VERSION}
    for split, size in config.SPLITS.items():
        detail = json.loads((root / "subsets" / f"{split}-{size}-selection.json").read_text())
        recipe[split] = {key: detail[key] for key in (
            "method", "seed", "source_manifest_sha256", "manifest_sha256",
        )}
    expected = tmp_path / "frozen-selection.json"
    expected.write_text(json.dumps(recipe))
    provenance = {"processing_version": config.PROCESSING_VERSION, "seed": 42,
                  "source_revision": config.REVISION, "original_image_cache_costs": "unknown",
                  "preparation": {"elapsed_seconds": 123.5}, "models_called": False}
    (root / "preparation.json").write_text(json.dumps(provenance))
    (root / ".env").write_text("DO_NOT_PACKAGE=this-secret")
    return bundle, root, expected, config.SPLITS


def test_exact_bundle_roundtrip_compacts_cache_and_retains_provenance(source, tmp_path):
    bundle, original, expected, splits = source
    before = {p.relative_to(original): p.read_bytes() for p in original.rglob("*") if p.is_file()}
    archive = tmp_path / "release.tar.gz"
    summary = bundle.pack_dataset(original, archive)
    assert summary["sizes"] == splits
    assert before == {p.relative_to(original): p.read_bytes()
                      for p in original.rglob("*") if p.is_file()}
    with tarfile.open(archive) as packed:
        assert all(not name.endswith(".env") for name in packed.getnames())
        assert not any("/arena/" in name or "/originals/" in name for name in packed.getnames())
    restored = tmp_path / "new-operator/data"
    result = bundle.install_dataset(archive, restored, expected_selection=expected)
    assert result["sizes"] == splits
    assert "SYN" not in json.dumps(result)
    for split, size in splits.items():
        relative = Path("subsets") / f"{split}-{size}.jsonl"
        assert (original / relative).read_bytes() == (restored / relative).read_bytes()
        active = [json.loads(line) for line in (original / relative).read_text().splitlines()]
        assert len(list((restored / split / "images").iterdir())) == size
        assert len(list((restored / "arena" / f"{split}-{size}.jsonl").open())) == size
        for row in active:
            for suffix, directory in ((".webp", "images"), (".json", "truth")):
                relative = Path(split) / directory / (row["id"] + suffix)
                assert (original / relative).read_bytes() == (restored / relative).read_bytes()
    restored_recipe = json.loads((restored / "selection.json").read_text())
    frozen = json.loads(expected.read_text())
    assert restored_recipe["train"]["source_manifest_sha256"] != (
        frozen["train"]["source_manifest_sha256"]
    )
    assert restored_recipe["train"]["manifest_sha256"] == frozen["train"]["manifest_sha256"]
    assert json.loads((restored / "preparation.json").read_text())["preparation"] == {
        "elapsed_seconds": 123.5
    }
    assert restored.stat().st_mode & 0o777 == 0o700
    assert (restored / "LICENSE-PubTables-1M.txt").read_text().startswith(
        "Community Data License Agreement - Permissive - Version 2.0"
    )
    assert "Microsoft" in (restored / "README.md").read_text()


@pytest.mark.parametrize("kind", ["absolute", "traversal", "symlink", "hardlink"])
def test_install_rejects_archive_path_or_link_without_writing_target(source, tmp_path, kind):
    bundle, _, expected, _ = source
    archive = tmp_path / "malicious.tar.gz"
    with tarfile.open(archive, "w:gz") as packed:
        info = tarfile.TarInfo({"absolute": "/escaped", "traversal": "data/../escaped",
                               "symlink": "data/linked", "hardlink": "data/linked"}[kind])
        if kind == "symlink":
            info.type, info.linkname = tarfile.SYMTYPE, "/tmp"
        elif kind == "hardlink":
            info.type, info.linkname = tarfile.LNKTYPE, "/tmp"
        packed.addfile(info)
    target = tmp_path / "fresh/data"
    with pytest.raises(ValueError, match="archive"):
        bundle.install_dataset(archive, target, expected_selection=expected)
    assert not target.exists()
    assert not (tmp_path / "escaped").exists()


def test_bundle_must_match_frozen_membership_and_not_replace_existing_data(source, tmp_path):
    bundle, original, expected, _ = source
    archive = tmp_path / "release.tar.gz"
    bundle.pack_dataset(original, archive)
    bad = json.loads(expected.read_text())
    bad["private"]["manifest_sha256"] = "0" * 64
    expected.write_text(json.dumps(bad))
    target = tmp_path / "new/data"
    with pytest.raises(ValueError, match="frozen"):
        bundle.install_dataset(archive, target, expected_selection=expected)
    assert not target.exists()
    target.mkdir()
    (target / "keep").write_text("existing")
    with pytest.raises(FileExistsError):
        bundle.install_dataset(archive, target, expected_selection=expected)
    assert (target / "keep").read_text() == "existing"


def rewrite_archive(path, change):
    temporary = path.with_name("rewritten.tar.gz")
    with tarfile.open(path) as source, tarfile.open(temporary, "w:gz") as output:
        for member in source:
            data = source.extractfile(member).read() if member.isfile() else None
            data = change(member.name, data)
            if data is not None:
                member.size = len(data)
            output.addfile(member, io.BytesIO(data) if data is not None else None)
    temporary.replace(path)


def test_install_rejects_changed_reference_and_unlisted_files(source, tmp_path):
    bundle, original, expected, _ = source
    archive = tmp_path / "release.tar.gz"
    bundle.pack_dataset(original, archive)
    rewrite_archive(archive, lambda name, data: b'{"tables":[]}  \n'
                    if "/truth/" in name else data)
    target = tmp_path / "new/data"
    with pytest.raises(ValueError, match="reference integrity"):
        bundle.install_dataset(archive, target, expected_selection=expected)
    assert not target.exists()
    extra = tmp_path / "extra.tar.gz"
    with tarfile.open(extra, "w:gz") as output:
        member = tarfile.TarInfo("data/.env")
        output.addfile(member)
    with pytest.raises(ValueError, match="archive"):
        bundle.install_dataset(extra, target, expected_selection=expected)
    assert not target.exists()


def test_optional_originals_include_only_active_pages(source, tmp_path):
    bundle, original, expected, splits = source
    for split in splits:
        originals = original / "originals" / split
        originals.mkdir(parents=True)
        source_rows = (original / split / "manifest.jsonl").read_text().splitlines()
        rows = [json.loads(line) for line in source_rows]
        for row in rows:
            (originals / (row["id"] + ".jpg")).write_bytes(b"synthetic-original")
        cache = original / "source-annotations" / f"{split}.jsonl"
        cache.parent.mkdir(exist_ok=True)
        cache.write_text("".join(
            json.dumps({"id": row["id"], "tables": []}) + "\n" for row in rows
        ))
    archive = tmp_path / "with-originals.tar.gz"
    bundle.pack_dataset(original, archive, include_originals=True)
    restored = tmp_path / "restored/data"
    bundle.install_dataset(archive, restored, expected_selection=expected)
    for split, size in splits.items():
        assert len(list((restored / "originals" / split).glob("*.jpg"))) == size
        native = restored / "source-annotations" / f"{split}.jsonl"
        assert len(native.read_text().splitlines()) == size


def test_archive_replacement_after_open_does_not_change_extracted_bytes(
    source, tmp_path, monkeypatch
):
    bundle, original, expected, _ = source
    archive = tmp_path / "release.tar.gz"
    bundle.pack_dataset(original, archive)
    replacement = tmp_path / "replacement.tar.gz"
    with tarfile.open(replacement, "w:gz") as output:
        output.addfile(tarfile.TarInfo("data/../../escaped"))
    open_file = bundle.os.open
    swapped = []

    def replacing_open(path, flags, *args, **kwargs):
        descriptor = open_file(path, flags, *args, **kwargs)
        if path == archive and not swapped:
            replacement.replace(archive)
            swapped.append(True)
        return descriptor

    monkeypatch.setattr(bundle.os, "open", replacing_open)
    target = tmp_path / "restored/data"
    result = bundle.install_dataset(archive, target, expected_selection=expected)
    assert swapped and result["installed"]
    assert (target / "arena/train-2.jsonl").is_file()
    assert not (tmp_path / "escaped").exists()
