"""Verify manifest integrity, labels, images, and split independence."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import cv2
from ar03_solver.common.schema import validate

from dataset.config import (
    DEFAULT_SEED,
    IMAGE_SUFFIX,
    OFFICIAL_SPLITS,
    PROCESSING_VERSION,
    REVISION,
    ROOT,
    SPLITS,
)
from dataset.storage import read_filelist, read_manifest, sha256_file


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_split_files(directory: Path, active_ids: set[str]) -> None:
    for path in (directory / "images").iterdir():
        if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            require(path.suffix == IMAGE_SUFFIX, f"{directory.name}: obsolete image format")
    for folder, pattern in (("images", "*" + IMAGE_SUFFIX), ("truth", "*.json")):
        stored_ids = {path.stem for path in (directory / folder).glob(pattern)}
        missing = active_ids - stored_ids
        unexpected = stored_ids - active_ids
        require(
            not missing,
            f"{directory.name}/{folder}: missing IDs {sorted(missing)[:10]}",
        )
        require(
            not unexpected,
            f"{directory.name}/{folder}: unexpected IDs {sorted(unexpected)[:10]}",
        )


def check_bbox(box, width: int, height: int, page_id: str) -> None:
    require(
        len(box) == 4 and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height,
        f"{page_id}: bbox outside image or degenerate: {box}",
    )


def check_truth(truth: dict, width: int, height: int, page_id: str) -> None:
    validate(truth)
    for table in truth["tables"]:
        check_bbox(table["bbox"], width, height, page_id)
        for cell in table["cells"]:
            check_bbox(cell["bbox"], width, height, page_id)


def audit_subsets(root, manifests, report_path, *, seed=DEFAULT_SEED):
    """Check selected files and official split independence as the trusted operator."""
    from dataset.subsets import load_population, profile

    require(set(manifests) == set(SPLITS), "Expected all official splits")
    errors = []
    details = {}
    page_ids = {}
    document_ids = {}
    for split, path in manifests.items():
        path = Path(path)
        records = read_manifest(path)
        population = load_population(root, split)
        available = {row["id"]: row for row in population}
        check_split_files(root / split, set(available))
        allowed = read_filelist(OFFICIAL_SPLITS[split], root)
        require(len(records) == SPLITS[split], f"{split}: expected {SPLITS[split]} pages")
        require(len({row["id"] for row in records}) == len(records), f"{split}: duplicate IDs")
        selection_path = path.with_name(path.stem + "-selection.json")
        if selection_path.exists():
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
            require(selection["manifest_sha256"] == sha256_file(path), f"{split}: manifest changed")
            require(
                selection["source_manifest_sha256"] == sha256_file(root / split / "manifest.jsonl"),
                f"{split}: source manifest changed",
            )
            require(
                selection["seed"] == seed and selection["dataset_revision"] == REVISION,
                f"{split}: selection seed or revision mismatch",
            )
            require(selection["split"] == split, f"{split}: incorrect selection report")
            require(
                selection.get("processing_version") == PROCESSING_VERSION,
                f"{split}: selection processing version mismatch",
            )
        fingerprint = hashlib.sha256()
        for record in records:
            pid = record["id"]
            require(available.get(pid) == record, f"{split}/{pid}: not an unchanged source record")
            require(
                pid in allowed,
                f"{split}/{pid}: outside official split",
            )
            require(record["seed"] == seed, f"{split}/{pid}: unexpected augmentation seed")
            require(
                record.get("processing_version") == PROCESSING_VERSION
                and record.get("image_suffix") == IMAGE_SUFFIX,
                f"{split}: unexpected dataset processing version",
            )
            directory = root / split
            image_path = directory / "images" / f"{pid}{IMAGE_SUFFIX}"
            actual_hash = sha256_file(image_path)
            require(actual_hash == record["sha256"], f"{split}/{pid}: image hash mismatch")
            image = cv2.imread(str(image_path))
            require(image is not None, f"{split}/{pid}: cannot decode image")
            height, width = image.shape[:2]
            truth_bytes = (directory / "truth" / f"{pid}.json").read_bytes()
            check_truth(json.loads(truth_bytes), width, height, pid)
            fingerprint.update(actual_hash.encode("ascii"))
            fingerprint.update(hashlib.sha256(truth_bytes).digest())
        page_ids[split] = {row["id"] for row in records}
        document_ids[split] = {row["document"] for row in records}
        details[split] = {
            "manifest_sha256": sha256_file(path),
            "image_truth_fingerprint": fingerprint.hexdigest(),
            "population": profile(population),
            "subset": profile(records),
        }
    for first, second in combinations(manifests, 2):
        if page_ids[first] & page_ids[second] or document_ids[first] & document_ids[second]:
            errors.append(
                {"first": first, "second": second, "reason": "cross-split page/document overlap"}
            )
    result = {
        "status": "failed" if errors else "passed",
        "dataset_revision": REVISION,
        "seed": seed,
        "splits": details,
        "processing_version": PROCESSING_VERSION,
        "errors": errors,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Audit: {result['status']}; overlap errors={len(errors)}; {report_path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest-dir", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    directory = args.manifest_dir or args.root / "subsets"
    result = audit_subsets(
        args.root,
        {split: directory / f"{split}-{size}.jsonl" for split, size in SPLITS.items()},
        args.report or directory / "arena-subsets-audit.json",
        seed=args.seed,
    )
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
