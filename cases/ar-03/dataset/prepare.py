"""Build fixed splits by seeded random sampling from cached original pages.

The source cache contains originals/<split>/<id>.jpg and source-annotations/<split>.jsonl.
Each cached row has id, doc, split and native tables; split uses train/public/private.
This command never downloads data or changes the configured image transformation.
Run the final split audit and export separately after preparation.
"""

import argparse
import base64
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np

from data import INPUT_VERSION, MAX_EXAMPLE_CHARACTERS, PAGE_ID, ExportError
from dataset.annotations import convert
from dataset.audit import check_truth
from dataset.augment import distort
from dataset.config import (
    DEFAULT_SEED,
    IMAGE_SUFFIX,
    OFFICIAL_SPLITS,
    PROCESSING_VERSION,
    ROOT,
    SPLITS,
)
from dataset.storage import read_manifest


def existing_records(path: Path, seed: int) -> list[dict]:
    records = read_manifest(path) if path.exists() else []
    if any(record["seed"] != seed for record in records):
        raise ValueError(f"Existing manifest uses a different seed: {path}")
    if any(
        record.get("processing_version") != PROCESSING_VERSION
        or record.get("image_suffix") != IMAGE_SUFFIX
        for record in records
    ):
        raise ValueError(f"Existing manifest uses different processing; replace it: {path}")
    if len({record["id"] for record in records}) != len(records):
        raise ValueError(f"Duplicate page IDs in manifest: {path}")
    return records


def prepare_page(
    image: np.ndarray, annotations: list[dict], page_id: str, seed: int
) -> tuple[np.ndarray, dict, dict]:
    """Apply the configured geometry once and enforce the existing export limits."""
    height, width = image.shape[:2]
    truth = convert(annotations, width, height)
    encoded, truth, profile = distort(image, truth, page_id, seed)
    check_truth(truth, round(width * profile["scale"]), round(height * profile["scale"]), page_id)
    input_text = json.dumps(
        {"version": INPUT_VERSION, "image_base64": base64.b64encode(encoded).decode("ascii")},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    reference = json.dumps(truth, ensure_ascii=False)
    if len(input_text) > MAX_EXAMPLE_CHARACTERS or len(reference) > MAX_EXAMPLE_CHARACTERS:
        raise ExportError("Page exceeds the Arena input or reference character limit")
    return encoded, truth, profile


def write_page(
    directory: Path,
    page_id: str,
    document: str,
    official: str,
    seed: int,
    encoded: np.ndarray,
    truth: dict,
    profile: dict,
) -> dict:
    image_bytes = encoded.tobytes()
    (directory / "images" / f"{page_id}{IMAGE_SUFFIX}").write_bytes(image_bytes)
    (directory / "truth" / f"{page_id}.json").write_text(
        json.dumps(truth, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "id": page_id,
        "document": document,
        "source": official,
        "seed": seed,
        "processing_version": PROCESSING_VERSION,
        "image_suffix": IMAGE_SUFFIX,
        "sha256": hashlib.sha256(image_bytes).hexdigest(),
        "distortion": profile,
    }


def prepare(source_root: Path, root: Path = ROOT, seed: int = DEFAULT_SEED) -> dict:
    """Select exact split sizes from local caches, reporting all rejected pages."""
    started = time.monotonic()
    source_root, root = Path(source_root), Path(root)
    for split in SPLITS:
        if (root / split).exists():
            raise FileExistsError(f"Prepared split already exists: {root / split}")
    counts = {}
    skipped = {}
    for split, target in SPLITS.items():
        official = OFFICIAL_SPLITS[split]
        rows = read_manifest(source_root / "source-annotations" / f"{split}.jsonl")
        ids = set()
        for row in rows:
            page_id = row["id"]
            if (
                not isinstance(page_id, str)
                or PAGE_ID.fullmatch(page_id) is None
                or row["split"] != split
                or row["doc"] != page_id.rsplit("_", 1)[0]
                or page_id in ids
            ):
                raise ValueError(f"Invalid cached page provenance in {split}")
            ids.add(page_id)
        random.Random(seed).shuffle(rows)
        directory = root / split
        (directory / "images").mkdir(parents=True)
        (directory / "truth").mkdir()
        count = 0
        rejected = {"invalid_image": 0, "invalid_annotation": 0, "transport_limit": 0}
        skipped[split] = rejected
        with (directory / "manifest.jsonl").open("x", encoding="utf-8") as manifest:
            for row in rows:
                page_id = row["id"]
                try:
                    original = source_root / "originals" / split / f"{page_id}.jpg"
                    image = cv2.imdecode(
                        np.frombuffer(original.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
                    )
                except (OSError, cv2.error):
                    image = None
                if image is None:
                    rejected["invalid_image"] += 1
                    continue
                try:
                    encoded, truth, profile = prepare_page(image, row["tables"], page_id, seed)
                except ExportError:
                    rejected["transport_limit"] += 1
                    continue
                except (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError):
                    rejected["invalid_annotation"] += 1
                    continue
                record = write_page(
                    directory, page_id, row["doc"], official, seed, encoded, truth, profile
                )
                manifest.write(json.dumps(record) + "\n")
                count += 1
                if count % 100 == 0:
                    print(
                        f"{split}: {count}/{target}; skipped={sum(rejected.values())}; "
                        f"elapsed_seconds={time.monotonic() - started:.3f}",
                        flush=True,
                    )
                if count == target:
                    break
        counts[split] = count
        if count != target:
            raise RuntimeError(
                f"{split}: only {count}/{target} valid cached pages; skipped={rejected}; "
                f"elapsed_seconds={time.monotonic() - started:.3f}"
            )
    return {
        "processing_version": PROCESSING_VERSION,
        "seed": seed,
        "counts": counts,
        "skipped": skipped,
        "elapsed_seconds": round(time.monotonic() - started, 6),
    }


def dataset_is_complete(root: Path, seed: int) -> bool:
    """The prepared cache must have enough pages for each frozen subset."""
    paths = {split: root / split / "manifest.jsonl" for split in SPLITS}
    if not all(path.exists() for path in paths.values()):
        return False
    try:
        records = {split: existing_records(path, seed) for split, path in paths.items()}
    except ValueError:
        return False
    return all(len(records[split]) >= target for split, target in SPLITS.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(prepare(args.source_root, args.root, args.seed), ensure_ascii=False))


if __name__ == "__main__":
    main()
