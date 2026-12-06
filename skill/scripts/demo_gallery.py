"""Prepare and evaluate independent demo pages, then render their tables."""

import argparse
import base64
import io
import json
import re
import shutil
import tarfile
from html import escape
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw

from demo_metrics import (
    CASE,
    DEMO,
    PAGES,
    REVISION,
    SOURCE,
    digest,
    read_documents,
    reference_for,
    run,
    write_json,
)
from demo_visualize import render

IMAGE_SOURCE = SOURCE.replace("PDF_Annotations", "Detection_Images_Test")
PAGE_ID = re.compile(r"PMC\d+_\d+")
POOL = 24
MIXED_POOL = 96
SIZES = {"train": 100, "public": 100, "private": 200}


def campaign_documents(resources):
    """Check frozen manifests before selecting any public demo inputs; never export IDs."""
    frozen = json.loads((CASE / "dataset/selection.json").read_text())
    documents = set()
    for split, size in SIZES.items():
        path = resources / "data/subsets" / f"{split}-{size}.jsonl"
        data = path.read_bytes()
        if digest(data) != frozen[split]["manifest_sha256"]:
            raise ValueError(f"Frozen {split} manifest checksum mismatch")
        rows = [json.loads(line) for line in data.splitlines()]
        if len(rows) != size or len({row['id'] for row in rows}) != size:
            raise ValueError(f"Invalid frozen {split} manifest")
        documents.update(row["document"] for row in rows)
    return documents


def read_pool(source, excluded, limit=POOL):
    """Read a bounded prefix of the official test archive; no extractall."""
    images = {}
    seen = set(excluded)
    with tarfile.open(source, "r|*") as archive:
        for member in archive:
            name = Path(member.name)
            page = name.stem
            if (not member.isfile() or name.suffix.lower() != ".jpg"
                    or PAGE_ID.fullmatch(page) is None):
                continue
            doc = page.rsplit("_", 1)[0]
            if doc in seen or member.size > 374_900 or member.size <= 0:
                continue
            stream = archive.extractfile(member)
            assert stream is not None
            with stream:
                data = stream.read()
            try:
                with Image.open(io.BytesIO(data)) as image:
                    image.verify()
            except (OSError, ValueError):
                continue
            images[page] = data
            seen.add(doc)
            if len(images) == limit:
                break
    if len(images) < 3:
        raise ValueError("Not enough independent JPEG pages in official test archive")
    return images


def convert_page(page, data, documents):
    name, native = documents[page.rsplit("_", 1)[0]]
    with Image.open(io.BytesIO(data)) as image:
        width, height = image.size
    truth = reference_for(page, native, width, height)
    # Enforce the same transport cap as recognize.py, without transforming JPEGs.
    task = json.dumps({"version": "ar03-page-v1",
                       "image_base64": base64.b64encode(data).decode("ascii")},
                      separators=(",", ":"))
    if len(task) > 500_000 or len(json.dumps(truth, ensure_ascii=False)) > 500_000:
        raise ValueError("Page exceeds AR-03 transport limit")
    return truth, {
        "source": SOURCE, "source_revision": REVISION, "native_file": name,
        "native_sha256": digest(native), "image_sha256": digest(data),
        "pdf_page_index": int(page.rsplit("_", 1)[1]),
    }


def select_three(truths):
    """Choose three different pages using only GT structure, before running S08."""
    from ar03_metric.evaluation.metrics import numeric

    features = {}
    for page, truth in truths.items():
        cells = [cell for table in truth["tables"] for cell in table["cells"]]
        features[page] = (
            sum(c["r1"] > c["r0"] or c["c1"] > c["c0"] for c in cells),
            sum(numeric(c["text"]) for c in cells),
            len(cells),
        )
    if len(features) < 3:
        raise ValueError("Fewer than three usable annotated pages; use a larger image archive")
    chosen = []
    for i, reason in enumerate(("merged_cells", "numeric_cells", "cell_count")):
        page = min((p for p in features if p not in {row[0] for row in chosen}),
                   key=lambda p: (-features[p][i], p))
        chosen.append((page, reason))
    return chosen


def prepare(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    closed = campaign_documents(args.resources)
    original_docs = {page.rsplit("_", 1)[0] for page in PAGES}
    if closed & original_docs:
        raise ValueError("Existing demo overlaps frozen campaign documents")
    pool = read_pool(args.image_archive, closed | original_docs)
    images = {page: (DEMO / "inputs" / f"{page}.jpg").read_bytes() for page in PAGES}
    docs = {page.rsplit("_", 1)[0] for page in (*images, *pool)}
    documents = read_documents(args.annotations, docs, require_all=False)
    refs, records = {}, {}
    for page in images:
        refs[page], records[page] = convert_page(page, images[page], documents)
    valid = {}
    for page, data in pool.items():
        try:
            truth, record = convert_page(page, data, documents)
        except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError):
            continue
        valid[page] = truth
        records[page] = record
    selected = select_three(valid)
    pages = list(PAGES) + [page for page, _ in selected]
    # Only the five verified public examples are written; no frozen manifest or pool IDs.
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "inputs").mkdir()
    for page, _ in selected:
        images[page], refs[page] = pool[page], valid[page]
    provenance = {}
    for page in pages:
        (args.output / "inputs" / f"{page}.jpg").write_bytes(images[page])
        path = args.output / "references" / f"{page}.json"
        write_json(path, refs[page])
        provenance[page] = {**records[page], "reference_sha256": digest(path.read_bytes())}
    write_json(args.output / "references/provenance.json", provenance)
    selection = {
        "pages": pages, "source_revision": REVISION, "image_source": IMAGE_SOURCE,
        "selection": "two existing Hermes pages + three distinct documents from the first "
                     f"{POOL} eligible test JPEG documents, ranked by GT features before OCR",
        "additional_selection": dict(selected), "outside_campaign_documents": True,
        "verified_manifest_sha256": {
            split: digest((args.resources / "data/subsets" / f"{split}-{size}.jsonl").read_bytes())
            for split, size in SIZES.items()
        },
        "pool_size": len(pool), "usable_pool_size": len(valid),
        "license": "CDLA-Permissive-2.0",
    }
    write_json(args.output / "selection.json", selection)
    return selection


def gallery_pages(gallery):
    selection = json.loads((gallery / "selection.json").read_text())
    pages = selection["pages"]
    if (not 5 <= len(pages) <= 9 or len(set(pages)) != len(pages)
            or any(PAGE_ID.fullmatch(page) is None for page in pages)
            or len({p.rsplit("_", 1)[0] for p in pages}) != len(pages)
            or selection["source_revision"] != REVISION
            or selection["outside_campaign_documents"] is not True):
        raise ValueError("Expected five to nine independent gallery pages")
    return pages


def manifest_hashes(resources):
    return {
        split: digest((resources / "data/subsets" / f"{split}-{size}.jsonl").read_bytes())
        for split, size in SIZES.items()
    }


def checked_base(gallery, resources):
    pages = gallery_pages(gallery)
    closed = campaign_documents(resources)
    selection = json.loads((gallery / "selection.json").read_text())
    if len(pages) != 5 or closed & {p.rsplit("_", 1)[0] for p in pages}:
        raise ValueError("Expected the original five-page gallery outside the campaign")
    if selection["verified_manifest_sha256"] != manifest_hashes(resources):
        raise ValueError("Base gallery manifest hashes differ from frozen campaign")
    return pages, closed, selection


def illustration_hint(data, truth):
    """Rank candidate previews, not a figure detector; no predictions are involved."""
    with Image.open(io.BytesIO(data)) as image:
        thumb = image.convert("RGB")
    width, height = thumb.size
    thumb.thumbnail((256, 256))
    sx, sy = thumb.width / width, thumb.height / height
    draw = ImageDraw.Draw(thumb)
    for table in truth["tables"]:
        x0, y0, x1, y1 = table["bbox"]
        draw.rectangle((x0 * sx, y0 * sy, x1 * sx, y1 * sy), fill="white")
    # Colored regions and dense non-table blocks can be figures, but also text or decoration.
    chromatic, dense = 0, 0
    pixels = thumb.load()
    for y in range(0, thumb.height, 16):
        for x in range(0, thumb.width, 16):
            tile = [pixels[a, b] for b in range(y, min(y + 16, thumb.height))
                    for a in range(x, min(x + 16, thumb.width))]
            chromatic += sum(max(p) - min(p) > 35 and min(p) < 210 for p in tile)
            dark = sum(sum(p) < 3 * 175 for p in tile)
            if dark > 0.45 * len(tile):
                dense += dark
    return (chromatic + 0.25 * dense) / (thumb.width * thumb.height)


def preview_mixed(args):
    """Export an unpublished contact sheet of independent annotated test pages."""
    if args.output.exists():
        raise FileExistsError(args.output)
    if not 3 <= args.pool_size <= 300:
        raise ValueError("Pool size must be between 3 and 300")
    pages, closed, selection = checked_base(args.gallery, args.resources)
    excluded = closed | {page.rsplit("_", 1)[0] for page in pages}
    pool = read_pool(args.image_archive, excluded, args.pool_size)
    documents = read_documents(args.annotations, {p.rsplit("_", 1)[0] for p in pool},
                               require_all=False)
    candidates = []
    for page, data in pool.items():
        try:
            truth, record = convert_page(page, data, documents)
            hint = illustration_hint(data, truth)
        except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError, OSError):
            continue
        candidates.append((page, data, truth, record, hint))
    if not candidates:
        raise ValueError("No usable annotated candidates; increase the pool size")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "inputs").mkdir()
    provenance = {}
    entries = []
    html = ['<!doctype html><html lang="en"><meta charset="utf-8">',
            '<title>AR-03 mixed-page candidates</title>',
            '<style>body{font:16px system-ui;margin:24px;color:#243247}'
            '.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));'
            'gap:16px}article{border:1px solid #ccd3dd;padding:10px}img{width:100%;'
            'height:300px;object-fit:contain}</style>',
            '<h1>Choose one to four pages containing both a figure and a table</h1>',
            '<p>Click a page to inspect the full image. Order is only a visual hint '
            'from colored/dense regions outside annotated tables, not figure labels or OCR scores. '
            'Select visually before running S08. All pages have official table annotations '
            'and are outside the campaign and original gallery documents.</p><div class="grid">']
    for page, data, truth, record, hint in sorted(candidates, key=lambda c: (-c[4], c[0])):
        (args.output / "inputs" / f"{page}.jpg").write_bytes(data)
        ref_path = args.output / "references" / f"{page}.json"
        write_json(ref_path, truth)
        provenance[page] = {**record, "reference_sha256": digest(ref_path.read_bytes())}
        entries.append({"image_id": page, "table_count": len(truth["tables"])})
        html.append(f'<article><strong>{escape(page)}</strong> · {len(truth["tables"])} tables'
                    f'<a href="inputs/{page}.jpg"><img loading="lazy" src="inputs/{page}.jpg" '
                    f'alt="{page}"></a></article>')
    write_json(args.output / "references/provenance.json", provenance)
    metadata = {"base_pages": pages, "source_revision": REVISION,
                "verified_manifest_sha256": selection["verified_manifest_sha256"],
                "pool_size": len(pool), "candidates": entries}
    write_json(args.output / "candidates.json", metadata)
    (args.output / "index.html").write_text("\n".join(html) + "</div></html>\n")
    return {"preview": str(args.output / "index.html"), "candidates": len(entries)}


def extend_mixed(args):
    """Keep the five original inputs and add one to four visually confirmed mixed pages."""
    if args.output.exists():
        raise FileExistsError(args.output)
    pages, closed, selection = checked_base(args.gallery, args.resources)
    extra = list(args.pages)
    metadata = json.loads((args.candidates / "candidates.json").read_text())
    allowed = {row["image_id"] for row in metadata["candidates"]}
    if (metadata["base_pages"] != pages or metadata["source_revision"] != REVISION
            or metadata["verified_manifest_sha256"] != selection["verified_manifest_sha256"]):
        raise ValueError("Candidate preview does not match the verified base gallery")
    all_pages = pages + extra
    if (not 1 <= len(extra) <= 4 or any(PAGE_ID.fullmatch(p) is None for p in extra)
            or not set(extra) <= allowed or len(set(all_pages)) != len(all_pages)
            or len({p.rsplit("_", 1)[0] for p in all_pages}) != len(all_pages)
            or closed & {p.rsplit("_", 1)[0] for p in all_pages}):
        raise ValueError("Choose one to four distinct eligible candidate IDs")
    # Validate every source before creating the new gallery, and preserve exact bytes.
    assets, provenance = {}, {}
    for root, ids in ((args.gallery, pages), (args.candidates, extra)):
        records = json.loads((root / "references/provenance.json").read_text())
        for page in ids:
            image = root / "inputs" / f"{page}.jpg"
            ref = root / "references" / f"{page}.json"
            record = records[page]
            if (record["source"] != SOURCE or record["source_revision"] != REVISION
                    or record["image_sha256"] != digest(image.read_bytes())
                    or record["reference_sha256"] != digest(ref.read_bytes())):
                raise ValueError(f"Invalid provenance: {page}")
            assets[page] = (image, ref)
            provenance[page] = record
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "inputs").mkdir()
    (args.output / "references").mkdir()
    for page, (image, ref) in assets.items():
        shutil.copyfile(image, args.output / "inputs" / f"{page}.jpg")
        shutil.copyfile(ref, args.output / "references" / f"{page}.json")
    write_json(args.output / "references/provenance.json", provenance)
    selection = {**selection, "pages": all_pages, "base_gallery_pages": pages,
                 "mixed_page_selection": {
                     "pages": extra, "method": "manual visual confirmation of figure + table "
                     "from official test-page contact sheet, before S08 inference",
                     "pool_size": metadata["pool_size"],
                     "usable_pool_size": len(allowed),
                 }}
    write_json(args.output / "selection.json", selection)
    return selection


def evaluate_gallery(args):
    pages = gallery_pages(args.gallery)
    result = run(SimpleNamespace(
        annotations=None, references=args.gallery / "references", answers=args.answers,
        resources=args.resources, output=args.output, pages=pages, images=args.gallery / "inputs",
    ))
    render(args.gallery / "inputs", args.output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    prep = subs.add_parser("prepare", help="Select and export five public demo pages once")
    for flag in ("image-archive", "annotations", "resources", "output"):
        prep.add_argument(f"--{flag}", type=Path, required=True)
    preview = subs.add_parser("preview-mixed", help="Preview annotated figure/table candidates")
    for flag in ("gallery", "image-archive", "annotations", "resources", "output"):
        preview.add_argument(f"--{flag}", type=Path, required=True)
    preview.add_argument("--pool-size", type=int, default=MIXED_POOL)
    extend = subs.add_parser("extend-mixed", help="Add one to four visually selected pages")
    for flag in ("gallery", "candidates", "resources", "output"):
        extend.add_argument(f"--{flag}", type=Path, required=True)
    extend.add_argument("--pages", nargs="+", required=True)
    evaluation = subs.add_parser("run", help="Fresh S08 or saved-answer evaluation and rendering")
    evaluation.add_argument("--gallery", type=Path, required=True)
    evaluation.add_argument("--output", type=Path, required=True)
    mode = evaluation.add_mutually_exclusive_group(required=True)
    mode.add_argument("--resources", type=Path)
    mode.add_argument("--answers", type=Path)
    visual = subs.add_parser("render", help="Regenerate visuals for any existing metrics run")
    visual.add_argument("--images", type=Path, required=True)
    visual.add_argument("--evaluation", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args)
    elif args.command == "preview-mixed":
        result = preview_mixed(args)
    elif args.command == "extend-mixed":
        result = extend_mixed(args)
    elif args.command == "run":
        result = evaluate_gallery(args)
    else:
        render(args.images, args.evaluation)
        result = {"report": str(args.evaluation / "report.html")}
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
