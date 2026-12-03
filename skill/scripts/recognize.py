"""A thin CLI for frozen S08 and the existing AR-03 schema/metric."""

import argparse
import base64
import importlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "case"
sys.path.insert(0, str(ROOT / "arena"))
sys.path.insert(0, str(CASE / "metric/runtime"))

from evaluator.runner import DockerRunner  # noqa: E402

validate = importlib.import_module("ar03_metric.common.schema").validate


def check_answer(answer, *, require_tables=False, image_size=None):
    if not isinstance(answer, dict) or set(answer) != {"prediction", "detections", "error"}:
        raise ValueError("invalid answer envelope")
    if answer["error"] is not None:
        raise ValueError("recognition failed; the result is not verified")
    if not isinstance(answer["detections"], list):
        raise ValueError("detections must be a list")
    prediction = validate(answer["prediction"])
    tables = prediction["tables"]
    if require_tables and not tables:
        raise ValueError("the requested table was not detected")
    if image_size is not None:
        width, height = image_size
        if any(table["bbox"][2] > width or table["bbox"][3] > height for table in tables):
            raise ValueError("table bbox is outside the source image")
    cells = [cell for table in tables for cell in table["cells"]]
    return {"valid": True, "tables": len(tables), "cells": len(cells),
            "nonempty_cells": sum(bool(cell["text"].strip()) for cell in cells)}


def verify(answer, *, reference=None, require_tables=False, image_size=None):
    summary = check_answer(answer, require_tables=require_tables, image_size=image_size)
    if image_size is not None:
        summary["image_size"] = list(image_size)
    if reference is not None:
        spec = importlib.util.spec_from_file_location("ar03_skill_metric", CASE / "metric/score.py")
        assert spec is not None and spec.loader is not None
        metric = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(metric)
        measured = metric.evaluate_payload({
            "example": {"reference": reference}, "answer": json.dumps(answer),
        })
        summary.update(teds=measured["score"], statistics=measured["statistics"])
    return summary


def recognize(image, output, *, runner):
    encoded = base64.b64encode(Path(image).read_bytes()).decode("ascii")
    task = json.dumps({"version": "ar03-page-v1", "image_base64": encoded}, separators=(",", ":"))
    if not encoded or len(task) > 500_000:
        raise ValueError("image exceeds AR-03 input limits or is empty")
    result = runner(CASE / "ways/S08", task, parameters={})
    answer = json.loads(result.answer)
    summary = check_answer(answer)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as target:
        json.dump(answer, target, ensure_ascii=False, allow_nan=False, indent=2)
        target.write("\n")
    return {**summary, "runner_seconds": result.wall_seconds, "output": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image", type=Path)
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resources", type=Path)
    parser.add_argument("--reference", type=Path, help="Optional open train reference JSON")
    parser.add_argument("--source-image", type=Path, help="Check bboxes against this image")
    parser.add_argument("--require-tables", action="store_true")
    args = parser.parse_args()
    if args.verify:
        image_size = None
        if args.source_image:
            from PIL import Image

            with Image.open(args.source_image) as source:
                image_size = source.size
        result = verify(json.loads(args.verify.read_text()), reference=(
            args.reference.read_text() if args.reference else None
        ), require_tables=args.require_tables, image_size=image_size)
    else:
        if args.resources is None or args.output is None:
            parser.error("--image requires --resources and --output")
        spec = importlib.util.spec_from_file_location(
            "ar03_skill_operator", CASE / "deploy/operatorctl.py",
        )
        assert spec is not None and spec.loader is not None
        operator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(operator)
        # A fresh temporary Docker config omits host proxy credentials.
        import tempfile

        with tempfile.TemporaryDirectory(prefix="ar03-skill-") as temporary:
            operator.configure_docker(Path(temporary))
            # Use bootstrap's local pins or its existing bundled-pin fallback.
            pins = importlib.import_module("security").image_pins(
                args.resources.resolve() / "runs/skill-demo",
            )
            runner = DockerRunner(
                image=pins["runner"], uses_model=False, network="none",
                assets_dir=args.resources.resolve() / "runner-assets", cpus="2", memory="2g",
                timeout=600, tmpfs_size="512m",
            )
            result = recognize(args.image, args.output, runner=runner)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
