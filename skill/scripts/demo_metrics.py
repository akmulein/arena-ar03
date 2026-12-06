"""Evaluate demo pages with the frozen AR-03 metric."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "case"
DEMO = ROOT / "skill/tests"
METRIC = CASE / "metric"
REVISION = "35b1c097807e0b07ec5313879b85956b7b3890db"
SOURCE = (
    "https://huggingface.co/datasets/bsmock/pubtables-1m/resolve/"
    f"{REVISION}/PubTables-1M-PDF_Annotations.tar.gz"
)
PAGES = ("PMC4967509_3", "PMC4608101_2")
DOCUMENTS = {page.rsplit("_", 1)[0] for page in PAGES}
sys.path.insert(0, str(CASE))
sys.path.insert(0, str(CASE / "ways/baseline/runtime"))
sys.path.insert(0, str(METRIC / "runtime"))

from ar03_metric.common.schema import validate  # noqa: E402
from ar03_metric.evaluation.detection import detection_summary  # noqa: E402
from dataset.annotations import convert  # noqa: E402


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def document_for(name):
    match = re.match(r"^(PMC\d+)(?:[_.-].*)?\.json$", Path(name).name)
    return match.group(1) if match else None


def read_documents(source, documents=DOCUMENTS, *, require_all=True):
    """Read only requested document JSONs; never extract an entire archive."""
    found = {}

    def add(name, data):
        doc = document_for(name)
        if doc in found:
            raise ValueError(f"Ambiguous native annotations for {doc}")
        found[doc] = (Path(name).name, data)

    if source.is_dir():
        for path in source.rglob("*.json"):
            if document_for(path.name) in documents:
                add(path.name, path.read_bytes())
    else:
        with tarfile.open(source, "r|*") as archive:
            for member in archive:
                if member.isfile() and document_for(member.name) in documents:
                    stream = archive.extractfile(member)
                    assert stream is not None
                    with stream:
                        add(member.name, stream.read())
                if set(found) == documents:
                    break
    if require_all and set(found) != documents:
        raise ValueError(f"Missing native annotations: {sorted(documents - set(found))}")
    return found


def reference_for(page, data, width, height):
    """Select a zero-based PDF page and use the campaign's original converter."""
    index = int(page.rsplit("_", 1)[1])
    tables = json.loads(data)
    if not isinstance(tables, list):
        raise ValueError("Expected native PubTables document JSON (a list of tables)")
    selected = [table for table in tables if table.get("pdf_page_index") == index]
    if not selected:
        raise ValueError(f"No native tables on {page}")
    document = page.rsplit("_", 1)[0]
    for table in selected:
        if table.get("pmc_id", document) != document:
            raise ValueError(f"Wrong document in native annotation: {page}")
        if table.get("split", "test") != "test":
            raise ValueError(f"Expected official test annotation: {page}")
    truth = convert(selected, width, height)
    if any(t["bbox"][2] > width or t["bbox"][3] > height for t in truth["tables"]):
        raise ValueError(f"Reference bbox outside image: {page}")
    return truth


def command_json(script, *args, payload=None):
    result = subprocess.run(
        [sys.executable, "-B", str(script), *map(str, args)],
        input=json.dumps(payload) if payload is not None else None,
        capture_output=True, text=True, check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"{script.name} failed (exit {result.returncode}):\n"
            f"{result.stderr.strip() or result.stdout.strip()}"
        )
    return json.loads(result.stdout)


def evaluate(page, answer, reference):
    result = command_json(METRIC / "score.py", payload={
        "example": {"reference": json.dumps(reference)}, "answer": json.dumps(answer),
    })
    stats = result["statistics"]
    counters = stats["counters"]
    return {"example_id": page, **result}, {
        "image_id": page, **stats["quality"], **counters,
        **detection_summary(counters["detection_tp"], counters["detection_fp"],
                            counters["detection_fn"]),
        "recognition_error": stats["recognition_error"],
    }


def run(args):
    pages = tuple(getattr(args, "pages", PAGES))
    images = getattr(args, "images", DEMO / "inputs")
    documents = (read_documents(args.annotations, {p.rsplit("_", 1)[0] for p in pages})
                 if args.annotations else None)
    provenance = (json.loads((args.references / "provenance.json").read_text())
                  if args.references else {})
    references = {}
    records = {}
    # Resolve and validate all references before any OCR or output writes.
    for page in pages:
        image = images / f"{page}.jpg"
        with Image.open(image) as source:
            width, height = source.size
        image_sha = digest(image.read_bytes())
        if documents is not None:
            name, data = documents[page.rsplit("_", 1)[0]]
            truth = reference_for(page, data, width, height)
            records[page] = {
                "source": SOURCE, "source_revision": REVISION, "native_file": name,
                "native_sha256": digest(data), "image_sha256": image_sha,
                "pdf_page_index": int(page.rsplit("_", 1)[1]),
            }
        else:
            path = args.references / f"{page}.json"
            records[page] = provenance[page]
            if (records[page]["image_sha256"] != image_sha or
                    records[page]["reference_sha256"] != digest(path.read_bytes()) or
                    records[page]["source"] != SOURCE):
                raise ValueError(f"Reference provenance mismatch: {page}")
            truth = validate(json.loads(path.read_text()))
        references[page] = truth
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    reports, rows = [], []
    for page in pages:
        image = images / f"{page}.jpg"
        ref_path = output / "references" / f"{page}.json"
        write_json(ref_path, references[page])
        records[page]["reference_sha256"] = digest(ref_path.read_bytes())
        answer_path = output / "answers" / f"{page}.json"
        answer_path.parent.mkdir(parents=True, exist_ok=True)
        timing = {}
        if args.answers:
            shutil.copyfile(args.answers / f"{page}.json", answer_path)
        else:
            result = command_json(ROOT / "skill/scripts/recognize.py", "--image", image,
                                  "--output", answer_path, "--resources", args.resources)
            timing = {"runner_seconds": result["runner_seconds"]}
        answer = json.loads(answer_path.read_text())
        report, row = evaluate(page, answer, references[page])
        reports.append(report)
        row.update(timing, answer_sha256=digest(answer_path.read_bytes()))
        rows.append(row)
        write_json(output / "metrics" / f"{page}.json", row)
    write_json(output / "references/provenance.json", records)
    aggregate = command_json(METRIC / "aggregate.py", payload={"results": reports})
    summary = {"metric_version": json.loads((METRIC / "metric.json").read_text())["version"],
               "mode": "saved_answers" if args.answers else "fresh_s08",
               "pages": rows, "aggregate": aggregate}
    write_json(output / "metrics.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--annotations", type=Path, help="Native PDF JSON directory or tar.gz")
    source.add_argument("--references", type=Path, help="Previously exported demo references")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--answers", type=Path, help="Directory of saved answers (no OCR)")
    mode.add_argument("--resources", type=Path, help="Run fresh S08 with prepared Docker resources")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    print(json.dumps(run(parser.parse_args()), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
