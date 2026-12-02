"""Seeded random page subsets from their existing official splits.

Run public/private selection as the trusted operator, not the researcher.
"""

import argparse
import json
import random
from pathlib import Path

from dataset.config import (
    DEFAULT_SEED,
    OFFICIAL_SPLITS,
    PROCESSING_VERSION,
    REVISION,
    ROOT,
    SPLITS,
)
from dataset.storage import read_manifest, sha256_file

METHOD = "ar03-seeded-random-v1"


def load_population(root, split):
    records = read_manifest(root / split / "manifest.jsonl")
    seen = set()
    for row in records:
        page_id = row["id"]
        if page_id in seen:
            raise ValueError(f"Duplicate page in {split}: {page_id}")
        if row.get("processing_version") != PROCESSING_VERSION:
            raise ValueError(f"{split}: unexpected dataset processing version")
        if row["source"] != OFFICIAL_SPLITS[split] or page_id.rsplit("_", 1)[0] != row["document"]:
            raise ValueError(f"Invalid source/document: {page_id}")
        seen.add(page_id)
    return records


def choose(records, size, seed):
    """Shuffle available pages once, without balancing or a document cap."""
    if not 0 < size <= len(records):
        raise ValueError(f"Requested {size} pages from {len(records)} available pages")
    rows = list(records)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate source IDs")
    random.Random(seed).shuffle(rows)
    return rows[:size]


def profile(records):
    return {"pages": len(records), "documents": len({row["document"] for row in records})}


def write_subset(root, split, size, seed, output_dir, *, overwrite=False):
    manifest = output_dir / f"{split}-{size}.jsonl"
    report_path = output_dir / f"{split}-{size}-selection.json"
    if not overwrite and (manifest.exists() or report_path.exists()):
        raise FileExistsError(
            f"Selection already exists: {manifest}; do not replace a frozen split"
        )
    records = load_population(root, split)
    subset = choose(records, size, seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in subset), encoding="utf-8"
    )
    report = {
        "processing_version": PROCESSING_VERSION,
        "method": METHOD,
        "dataset_revision": REVISION,
        "split": split,
        "seed": seed,
        "source_manifest_sha256": sha256_file(root / split / "manifest.jsonl"),
        "manifest_sha256": sha256_file(manifest),
        "population": profile(records),
        "subset": profile(subset),
    }
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"{split}: {size} pages, {report['subset']['documents']} documents; {manifest}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=list(SPLITS), required=True)
    parser.add_argument("--pages", type=int, help="Default: 100/100/200 by split")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--overwrite", action="store_true", help="Only before the campaign is frozen"
    )
    args = parser.parse_args()
    write_subset(
        args.root,
        args.split,
        SPLITS[args.split] if args.pages is None else args.pages,
        args.seed,
        args.output_dir or args.root / "subsets",
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
