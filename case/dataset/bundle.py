"""Transport the exact frozen pages without source pools, secrets or run state."""

import json
import os
import shutil
import stat
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from data import PAGE_ID, existing_audit, export_dataset, source_file
from dataset.audit import audit_subsets
from dataset.config import DEFAULT_SEED, PROCESSING_VERSION, REVISION, SPLITS
from dataset.storage import read_manifest, sha256_file
from dataset.subsets import profile


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _manifests(root):
    return {split: root / "subsets" / f"{split}-{size}.jsonl" for split, size in SPLITS.items()}


def _verify(root, expected_selection=None):
    license_file = Path(__file__).with_name("LICENSE-PubTables-1M.txt")
    if (root / license_file.name).read_bytes() != license_file.read_bytes():
        raise ValueError("dataset archive license text differs")
    recipe = json.loads((root / "selection.json").read_text())
    if recipe.get("processing_version") != PROCESSING_VERSION:
        raise ValueError("dataset archive processing version differs")
    if expected_selection is not None:
        expected = json.loads(Path(expected_selection).read_text())
        if expected.get("processing_version") != PROCESSING_VERSION or any(
            recipe[split]["manifest_sha256"] != expected[split]["manifest_sha256"]
            for split in SPLITS
        ):
            raise ValueError("dataset archive differs from the frozen selection")
    previous = json.loads((root / "subsets/arena-subsets-audit.json").read_text())
    for split, manifest in _manifests(root).items():
        existing_audit(root / "subsets/arena-subsets-audit.json", manifest, split)
        if sha256_file(root / split / "manifest.jsonl") != (
            recipe[split]["source_manifest_sha256"]
        ) or sha256_file(manifest) != recipe[split]["manifest_sha256"]:
            raise ValueError("dataset archive source/subset differs from its frozen selection")
    result = audit_subsets(root, _manifests(root), root / "subsets/arena-subsets-audit.json")
    if result["status"] != "passed" or any(
        result["splits"][split]["image_truth_fingerprint"] != (
            previous["splits"][split]["image_truth_fingerprint"]
        ) for split in SPLITS
    ):
        raise ValueError("dataset archive image/reference integrity differs")


def pack_dataset(root, destination, *, include_originals=False):
    """Copy selected pages into a compact operator archive, leaving the source intact."""
    root, destination = Path(root).resolve(strict=True), Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("dataset archive already exists")
    if destination.resolve().is_relative_to(root):
        raise ValueError("dataset archive must be outside the source data")
    destination.parent.mkdir(parents=True, exist_ok=True)
    old_audit = json.loads((root / "subsets/arena-subsets-audit.json").read_text())
    with tempfile.TemporaryDirectory(prefix=".ar03-pack-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "data"
        staged.mkdir(mode=0o700)
        recipe = {"processing_version": PROCESSING_VERSION}
        for split, manifest in _manifests(root).items():
            rows, _ = existing_audit(root / "subsets/arena-subsets-audit.json", manifest, split)
            directory = staged / split
            directory.mkdir()
            shutil.copyfile(manifest, directory / "manifest.jsonl")
            target = staged / "subsets" / manifest.name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(manifest, target)
            for row in rows:
                for folder, suffix in (("images", ".webp"), ("truth", ".json")):
                    relative = Path(folder) / (row["id"] + suffix)
                    copied = directory / relative
                    copied.parent.mkdir(exist_ok=True)
                    shutil.copyfile(source_file(root / split, relative), copied)
            selection_path = manifest.with_name(manifest.stem + "-selection.json")
            selection = json.loads(selection_path.read_text())
            selection.update(source_manifest_sha256=sha256_file(directory / "manifest.jsonl"),
                             population=profile(rows))
            _save(target.with_name(target.stem + "-selection.json"), selection)
            recipe[split] = {key: selection[key] for key in (
                "method", "seed", "source_manifest_sha256", "manifest_sha256",
            )}
            if include_originals:
                ids = {row["id"] for row in rows}
                selected_native = [row for row in read_manifest(
                    root / "source-annotations" / f"{split}.jsonl"
                ) if row["id"] in ids]
                if {row["id"] for row in selected_native} != ids:
                    raise ValueError("selected original annotation cache is incomplete")
                native = staged / "source-annotations" / f"{split}.jsonl"
                native.parent.mkdir(exist_ok=True)
                native.write_text("".join(json.dumps(row) + "\n" for row in selected_native))
                originals = staged / "originals" / split
                originals.mkdir(parents=True)
                for page_id in ids:
                    shutil.copyfile(source_file(root / "originals" / split, page_id + ".jpg"),
                                    originals / (page_id + ".jpg"))
        (staged / "raw").mkdir()
        shutil.copyfile(root / "raw/filelists.tar.gz", staged / "raw/filelists.tar.gz")
        _save(staged / "selection.json", recipe)
        _save(staged / "subsets/arena-subsets-audit.json", old_audit)
        provenance = json.loads((root / "preparation.json").read_text())
        permitted = {key: value for key, value in provenance.items() if key in {
            "status", "processing_version", "seed", "counts", "integrity", "overlap_errors",
            "preparation", "elapsed_seconds", "models_called", "source_annotation_cache",
            "original_image_cache_costs", "active_subset_selection", "source_revision",
        }}
        permitted.update(source_revision=REVISION, seed=DEFAULT_SEED, counts=SPLITS,
                         processing_version=PROCESSING_VERSION)
        _save(staged / "preparation.json", permitted)
        license_file = Path(__file__).with_name("LICENSE-PubTables-1M.txt")
        shutil.copyfile(license_file, staged / license_file.name)
        (staged / "README.md").write_text(
            "# AR-03 frozen PubTables-1M subset\n\n"
            "Source: PubTables-1M, Microsoft Research; "
            "https://github.com/microsoft/table-transformer and "
            f"https://huggingface.co/datasets/bsmock/pubtables-1m/tree/{REVISION}.\n\n"
            "Paper: PubTables-1M: Towards comprehensive table extraction from "
            "unstructured documents, CVPR 2022, "
            "https://openaccess.thecvf.com/content/CVPR2022/html/"
            "Smock_PubTables-1M_Towards_Comprehensive_Table_Extraction_From_Unstructured_"
            "Documents_CVPR_2022_paper.html.\n\n"
            "License: CDLA-Permissive-2.0; full text is provided in "
            "LICENSE-PubTables-1M.txt.\n\n"
            f"AR-03 transformation: {PROCESSING_VERSION}, seed {DEFAULT_SEED}, "
            "rotation within ±2 degrees, scale 0.825–1.0, lossless WebP; "
            "the original official train/validation/test assignments are retained. "
            "Frozen manifests record exact selected membership and transformations.\n"
        )
        _verify(staged)
        output = Path(temporary) / "dataset.tar.gz"
        with tarfile.open(output, "w:gz") as archive:
            archive.add(staged, arcname="data")
        output.chmod(0o600)
        # Same-filesystem create-if-absent: never replace an existing release file.
        os.link(output, destination)
    return {"packed": True, "sizes": dict(SPLITS), "bytes": destination.stat().st_size,
            "processing_version": PROCESSING_VERSION, "includes_originals": include_originals}


def _allowed_file(parts):
    relative = parts[1:]
    if relative in (("selection.json",), ("preparation.json",), ("README.md",),
                    ("LICENSE-PubTables-1M.txt",), ("raw", "filelists.tar.gz")):
        return True
    if len(relative) == 2 and relative[0] in SPLITS and relative[1] == "manifest.jsonl":
        return True
    if len(relative) == 3 and relative[0] in SPLITS and relative[1] in ("images", "truth"):
        suffix = ".webp" if relative[1] == "images" else ".json"
        return relative[2].endswith(suffix) and PAGE_ID.fullmatch(relative[2][:-len(suffix)])
    if len(relative) == 2 and relative[0] == "subsets":
        return relative[1] in {"arena-subsets-audit.json", *(
            f"{split}-{size}{suffix}" for split, size in SPLITS.items()
            for suffix in (".jsonl", "-selection.json")
        )}
    if len(relative) == 2 and relative[0] == "source-annotations":
        return relative[1] in {split + ".jsonl" for split in SPLITS}
    return (len(relative) == 3 and relative[0] == "originals" and relative[1] in SPLITS
            and relative[2].endswith(".jpg") and PAGE_ID.fullmatch(relative[2][:-4]))


def _extract(archive, directory):
    """Read one pinned archive descriptor; write regular files through pinned dirfds."""
    source_fd = os.open(archive, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        if not stat.S_ISREG(os.fstat(source_fd).st_mode):
            raise ValueError("dataset archive must be a regular file")
        with os.fdopen(source_fd, "rb", closefd=False) as source, tarfile.open(
            fileobj=source, mode="r|gz"
        ) as packed:
            root_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                for member in packed:
                    parts = PurePosixPath(member.name).parts
                    if (not parts or parts[0] != "data" or ".." in parts
                            or not (member.isdir() or member.isfile())
                            or (member.isfile() and not _allowed_file(parts))):
                        raise ValueError("dataset archive contains an unsafe path or link")
                    descriptor = os.dup(root_fd)
                    try:
                        for part in parts[:-1] if member.isfile() else parts:
                            try:
                                os.mkdir(part, 0o700, dir_fd=descriptor)
                            except FileExistsError:
                                pass
                            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                            dir_fd=descriptor)
                            os.close(descriptor)
                            descriptor = child
                        if member.isfile():
                            target_fd = os.open(parts[-1], os.O_WRONLY | os.O_CREAT | os.O_EXCL
                                                | os.O_NOFOLLOW, 0o600, dir_fd=descriptor)
                            with os.fdopen(target_fd, "wb") as output:
                                incoming = packed.extractfile(member)
                                if incoming is None:
                                    raise ValueError("dataset archive member is unreadable")
                                with incoming:
                                    shutil.copyfileobj(incoming, output)
                    finally:
                        os.close(descriptor)
            finally:
                os.close(root_fd)
    finally:
        os.close(source_fd)


def install_dataset(archive, root, *, expected_selection):
    """Install only into a new operator data root, after validation and JSONL export."""
    root = Path(root)
    if root.exists() or root.is_symlink():
        raise FileExistsError("operator data already exists; never replace a frozen dataset")
    root.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(prefix=".ar03-install-", dir=root.parent) as temporary:
        staging = Path(temporary)
        _extract(archive, staging)
        data = staging / "data"
        _verify(data, expected_selection)
        exports = staging / "exports"
        for split, manifest in _manifests(data).items():
            export_dataset(root=data, manifest=manifest, split=split,
                           output=exports / f"{split}-{SPLITS[split]}.jsonl",
                           audit=data / "subsets/arena-subsets-audit.json", operator=True)
        exports.rename(data / "arena")
        data.chmod(0o700)
        if root.exists() or root.is_symlink():
            raise FileExistsError("operator data appeared during installation")
        data.rename(root)
    return {"installed": True, "sizes": dict(SPLITS), "processing_version": PROCESSING_VERSION}
