"""Render permitted journal curves and a separate operator-only page dashboard.

Run once after a measurement, or use --watch in a separate process. Page progress
accepts only an explicitly supplied train API result/checkpoint. Operator counters
stay under private/progress; research feedback never includes closed page details.
The journal remains the authority for registration order and public AUC.
"""

import argparse
import csv
import io
import json
import math
import os
import sys
import tempfile
import threading
import time
from datetime import datetime
from functools import lru_cache
from html import escape
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARENA_ROOT = PROJECT_ROOT / "arena"
if not (ARENA_ROOT / "evaluator" / "search.py").is_file():
    ARENA_ROOT = Path(__file__).resolve().parents[2]  # The virtual research workspace stays flat.
if (ARENA_ROOT / "evaluator" / "search.py").is_file():
    sys.path.insert(0, str(ARENA_ROOT))

from evaluator.checkpoints import read_document  # noqa: E402
from evaluator.search import Journal  # noqa: E402

STAGES = ("detection", "structure", "ocr", "end-to-end")
COLORS = {
    "succeeded": "#087f5b", "failed": "#c92a2a",
    "running": "#1971c2", "unmeasured": "#868e96",
}


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def train_progress(record, *, now_ns=None):
    """Produce counters only; input must come from the open train service."""
    if record.get("split") != "train":
        raise ValueError("page progress accepts only train records")
    rows = record.get("examples", [])
    total = len(record.get("example_ids", []))
    if not total:
        total = record.get("progress", {}).get("total_examples", len(rows))
    processed = len(rows)
    evaluated = sum("score" in row or "statistics" in row for row in rows)
    errors = 0
    for row in rows:
        failed = bool(row.get("failure") or row.get("error"))
        stats = row.get("statistics", {})
        failed |= bool(stats.get("recognition_error") or stats.get("error"))
        if isinstance(row.get("answer"), str):
            try:
                answer = json.loads(row["answer"])
                failed |= isinstance(answer, dict) and bool(answer.get("error"))
            except (ValueError, TypeError):
                failed = True
        errors += bool(failed)
    started = record.get("start_time_ns")
    ended = record.get("end_time_ns")
    current = time.time_ns() if now_ns is None else now_ns
    if _finite(started):
        elapsed = max(0, ((ended if _finite(ended) else current) - started) / 1e9)
    else:
        elapsed = record.get("progress", {}).get("elapsed_seconds")
    remaining = (
        elapsed / processed * max(0, total - processed)
        if processed and _finite(elapsed) else None
    )
    return {
        "status": record.get("status"), "processed_pages": processed,
        "evaluated_pages": evaluated, "total_pages": total,
        "percent": 100 * processed / total if total else None,
        "elapsed_seconds": elapsed, "remaining_seconds": remaining, "errors": errors,
    }


def snapshot(journal, comparison, *, stage, train_record=None):
    """Use Arena's curve unchanged; expose no hypotheses, evidence or raw errors."""
    if comparison.get("split") not in ("train", "public"):
        raise ValueError("monitor comparison must be train or public")
    if stage not in STAGES:
        raise ValueError("unknown pipeline stage")
    exported = journal.export()
    campaign = exported["campaign"]
    curve = journal.curve(**comparison, direction="maximize")
    points = {point["candidate_id"]: point for point in curve["points"]}
    lineage = []
    for candidate in exported["candidates"]:
        point = points[candidate["candidate_id"]]
        state = point["state"]
        if candidate.get("snapshot_error") or candidate.get("bundle_error"):
            state = "failed"
        lineage.append({
            "candidate_id": candidate["candidate_id"],
            "solution_id": candidate["solution_id"], "proposal": candidate["proposal"],
            "parents": candidate["parents"], "state": state, "score": point["score"],
        })
    measured = [point for point in curve["points"] if point["state"] in ("succeeded", "failed")]
    summary = {
        "stage": stage, "split": comparison["split"],
        "max_solutions": campaign["max_solutions"],
        "proposed_candidates": campaign["proposed"],
        "evaluated_candidates": len(measured),
        "successful_candidates": sum(point["state"] == "succeeded" for point in measured),
        "failed_candidates": sum(point["state"] == "failed" for point in measured),
        "running_candidates": sum(point["state"] == "running" for point in curve["points"]),
        "best_teds": curve["final_quality"], "auc": curve["auc"],
        "observed_auc": curve["observed_auc"], "auc_applicable": curve["auc_applicable"],
        "auc_complete": curve["complete"] and curve["auc_applicable"],
        "stopped": campaign["stopped"], "finalized": campaign["finalization"] is not None,
    }
    if train_record is not None:
        if comparison["split"] != "train":
            raise ValueError("train page progress belongs to a train comparison")
        summary["train_progress"] = train_progress(train_record)
    return {"summary": summary, "curve": curve, "lineage": lineage}


def _svg(title, body, *, width=900, height=420):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="white"/>'
        '<style>text{font-family:system-ui,sans-serif;font-size:13px;fill:#212529}</style>'
        f'<text x="30" y="30" font-size="18">{escape(title)}</text>{body}</svg>\n'
    )


def _number(value):
    return "unknown" if value is None else f"{value:.6g}"


def curve_svg(curve, *, area=False):
    """Missing scores stay gaps; failed proposals remain visible without a zero."""
    horizon = max(1, curve["horizon"])
    x0, x1, y0, y1 = 65, 865, 335, 70
    body = [
        f'<path d="M{x0} {y1}V{y0}H{x1}" fill="none" stroke="#868e96"/>',
        f'<text x="{x0}" y="385">Proposal order / fixed horizon {horizon}</text>',
    ]
    for tick in range(6):
        value = tick / 5
        y = y0 - value * (y0 - y1)
        body.append(f'<path d="M{x0} {y}H{x1}" stroke="#e9ecef"/>')
        body.append(f'<text x="28" y="{y + 4}">{value:.1f}</text>')
    def x(proposal):
        return x0 + proposal / horizon * (x1 - x0)

    def y(quality):
        return y0 - quality * (y0 - y1)
    if area and not curve["auc_applicable"]:
        body.append('<text x="90" y="190">AUC is defined only for public.</text>')
        return _svg("Train TEDS: AUC not applicable", "".join(body))
    previous = previous_score = None
    for point in curve["points"]:
        proposal, score = point["proposal"], point["score"]
        quality = point["quality"]
        if area and quality is not None:
            left, right = x(proposal - 1), x(proposal)
            body.append(
                f'<rect x="{left}" y="{y(quality)}" width="{right - left}" '
                f'height="{y0 - y(quality)}" fill="#d0ebff" stroke="#74c0fc"/>'
            )
        if not area and score is not None:
            if previous_score is not None:
                proposal_before, score_before = previous_score
                body.append(
                    f'<path d="M{x(proposal_before)} {y(score_before)}'
                    f'L{x(proposal)} {y(score)}" fill="none" stroke="#1971c2"/>'
                )
            body.append(
                f'<circle cx="{x(proposal)}" cy="{y(score)}" r="4" fill="#1971c2">'
                f'<title>{escape(point["candidate_id"])} TEDS={score}</title></circle>'
            )
        previous_score = (proposal, score) if score is not None else None
        if not area and quality is not None:
            if previous is not None:
                previous_proposal, previous_quality = previous
                body.append(
                    f'<path d="M{x(previous_proposal)} {y(previous_quality)}'
                    f'H{x(proposal)}V{y(quality)}" fill="none" stroke="#087f5b" '
                    'stroke-width="2"/>'
                )
            previous = (proposal, quality)
        elif quality is None:
            previous = None
        if point["state"] == "failed":
            xx = x(proposal)
            body.append(
                f'<path d="M{xx - 4} 45l8 8m-8 0l8 -8" stroke="#c92a2a"/>'
                f'<text x="{xx + 8}" y="54">{escape(point["solution_id"])} failed</text>'
            )
    if area:
        title = (
            f'Public AUC={_number(curve["auc"])}; '
            f'observed prefix={_number(curve["observed_auc"])}'
        )
    else:
        title = (
            f'{curve["comparison"]["split"]} TEDS; best observed='
            f'{_number(curve["final_quality"])}; blue=score, green=covered best'
        )
    return _svg(title, "".join(body))


def lineage_svg(candidates):
    """All registered versions, including failed and unmeasured descendants."""
    levels = {}
    positions = {}
    buckets = {}
    for candidate in candidates:
        level = 1 + max((levels[parent] for parent in candidate["parents"]), default=-1)
        levels[candidate["candidate_id"]] = level
        buckets.setdefault(level, []).append(candidate)
    width = max(900, max((len(items) for items in buckets.values()), default=1) * 190 + 40)
    height = max(220, len(buckets) * 105 + 90)
    for level, items in buckets.items():
        for index, candidate in enumerate(items):
            positions[candidate["candidate_id"]] = (
                (index + 0.5) * width / len(items), 85 + level * 105,
            )
    body = [
        '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" '
        'orient="auto"><path d="M0 0L8 4L0 8" fill="#adb5bd"/></marker></defs>',
    ]
    for candidate in candidates:
        xx, yy = positions[candidate["candidate_id"]]
        for parent in candidate["parents"]:
            px, py = positions[parent]
            body.append(
                f'<path d="M{px} {py + 32}L{xx} {yy - 16}" stroke="#adb5bd" '
                'marker-end="url(#arrow)"/>'
            )
    for candidate in candidates:
        xx, yy = positions[candidate["candidate_id"]]
        state = candidate["state"]
        color = COLORS[state]
        label = candidate["solution_id"]
        if candidate["candidate_id"] != label:
            label += " / " + candidate["candidate_id"]
        body.extend([
            f'<rect x="{xx - 85}" y="{yy - 16}" width="170" height="64" '
            f'rx="8" fill="white" stroke="{color}" stroke-width="2"/>',
            f'<text x="{xx}" y="{yy + 4}" text-anchor="middle">{escape(label)}</text>',
            f'<text x="{xx}" y="{yy + 23}" text-anchor="middle">{state}</text>',
            f'<text x="{xx}" y="{yy + 41}" text-anchor="middle">'
            f'TEDS={_number(candidate["score"])}</text>',
        ])
    if not candidates:
        body.append('<text x="30" y="95">No registered proposals.</text>')
    return _svg("Candidate lineage", "".join(body), width=width, height=height)


def _atomic_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(value)
            output.flush()
            os.fsync(output.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def save_artifacts(result, output):
    _atomic_text(output / "summary.json", json.dumps(result["summary"], indent=2) + "\n")
    _atomic_text(output / "curve.json", json.dumps(result["curve"], indent=2) + "\n")
    _atomic_text(output / "curve.csv", curve_csv(result["curve"]))
    _atomic_text(output / "lineage.json", json.dumps(result["lineage"], indent=2) + "\n")
    _atomic_text(output / "teds.svg", curve_svg(result["curve"]))
    _atomic_text(output / "auc.svg", curve_svg(result["curve"], area=True))
    _atomic_text(output / "lineage.svg", lineage_svg(result["lineage"]))


def _bar(completed, total):
    fraction = min(1, max(0, completed / total)) if total else 0
    count = round(fraction * 20)
    return "[" + "=" * count + "." * (20 - count) + "]"


def progress_line(summary):
    limit = summary["max_solutions"]
    proposed, evaluated = summary["proposed_candidates"], summary["evaluated_candidates"]
    line = (
        f'{_bar(proposed, limit)} proposed={proposed}/{limit} '
        f'evaluated={evaluated}/{limit} failed={summary["failed_candidates"]} '
        f'stage={summary["stage"]} best_{summary["split"]}_TEDS={_number(summary["best_teds"])}'
    )
    pages = summary.get("train_progress")
    if pages is not None:
        line += (
            f' | pages {_bar(pages["processed_pages"], pages["total_pages"])} '
            f'{pages["processed_pages"]}/{pages["total_pages"]} '
            f'({_number(pages["percent"])}%) elapsed={_number(pages["elapsed_seconds"])}s '
            f'ETA={_number(pages["remaining_seconds"])}s errors={pages["errors"]}'
        )
    return line


def curve_csv(curve):
    """Keep every registered score, regressions and gaps alongside Arena's AUC."""
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow([
        "proposal", "solution_id", "candidate_id", "state", "score",
        "delta_previous_score", "best_so_far", "covered_best", "public_auc",
    ])
    previous = None
    for point in curve["points"]:
        score = point["score"]
        delta = score - previous if score is not None and previous is not None else None
        writer.writerow([
            point["proposal"], point["solution_id"], point["candidate_id"], point["state"],
            score, None if delta is None else f"{delta:.12g}", point["observed_quality"],
            point["quality"], curve["auc"],
        ])
        previous = score
    return stream.getvalue()


def _read_json(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def _timestamp(value):
    if not isinstance(value, str):
        return None
    try:
        return int(datetime.fromisoformat(value).timestamp() * 1e9)
    except ValueError:
        return None


@lru_cache(maxsize=4096)
def _terminal_stage(path, _revision):
    """Cache only a boolean projection of an immutable checkpoint stage."""
    value = _read_json(path)
    if value is None:
        return None
    if "detail" in value:
        return not value["detail"].get("status")
    update = value["update"]
    fields = update["set"]
    if "status" in fields:
        return False
    if "status" in update["remove"] or any(
        key in fields for key in ("failure", "score", "statistics")
    ):
        return True
    return None


def _closed_counters(path, total):
    """Project checkpoint statuses; never hydrate solver answers or metric calls."""
    document = _read_json(path)
    if document is None:
        return 0, False, None, None
    metadata = document.get("metadata", document)
    complete = metadata.get("aggregation", {}).get("status") == "complete"
    store = path.with_name(path.stem + ".examples")
    order = store / "order.json"
    started = order.stat().st_mtime_ns if order.exists() else None
    if complete:
        return total, True, started, path.stat().st_mtime_ns
    if "checkpoint_format" not in document:
        completed = sum(not item.get("status") for item in document.get("examples", []))
        return min(completed, total), False, started, None
    completed = 0
    for entry in store.iterdir():
        if not entry.name.isdigit() or not entry.is_dir() or int(entry.name) >= total:
            continue
        for stage in sorted(entry.glob("stage-*.json"), reverse=True):
            stat = stage.stat()
            terminal = _terminal_stage(stage, (stat.st_mtime_ns, stat.st_size))
            if terminal is not None:
                completed += terminal
                break
    return completed, False, started, None


def operator_snapshot(root, *, config=None, now_ns=None):
    """Host-only view. Do not expose this through researcher API or workspace."""
    from evaluator.train import _digest

    root = Path(root)
    config = config or _read_json(root / "config.json")
    sizes = config.get("split_sizes")
    if sizes is None:
        sizes = _read_json(Path(__file__).with_name("dataset") / "manifest.json")["sizes"]
    journal = Journal(root / "search/search.sqlite3")
    exported = journal.export()
    state = root / "private/state" / config["processing_version"]
    if config.get("resource_profile"):
        state /= config["resource_profile"]
    current = time.time_ns() if now_ns is None else now_ns
    comparisons = {
        split: {"split": split, "dataset_id": config["dataset_id"],
                "subset_id": _digest(config["evaluation_ids"]) if split == "train"
                else "public-fixed",
                "conditions_id": config["conditions_id"]
                + f"-{split}-{'warm' if split == 'train' else 'cold'}-v1"}
        for split in ("train", "public")
    }
    closed = {}
    for split in ("public", "private"):
        base = state / f"{split}-cold-v1"
        pattern = "*/public/*/record.json" if split == "public" else "*/record.json"
        release = config["conditions_id"] + f"-{split}-cold-v1"
        for path in base.glob(pattern):
            record = _read_json(path)
            if record is None or record.get("release_id") != release:
                continue
            for candidate in record["candidates"]:
                details = (
                    path.parent.parent / "candidate-results" / candidate["digest"] / "details.json"
                    if split == "public" else path.parent / "details" / f"{candidate['id']}.json"
                )
                closed[split, candidate["id"], candidate["digest"]] = (record["status"], details)
    finalists = _read_json(root / "private/finalists.json")
    selected = None if finalists is None else {item["id"] for item in finalists["candidates"]}
    rows = []
    for candidate in exported["candidates"]:
        identifier = candidate["candidate_id"]
        for split in ("train", "public", "private"):
            total = sizes[split]
            status, completed, started, ended, elapsed = "pending", 0, None, None, None
            measurements = [item for item in exported["measurements"]
                            if item["candidate_id"] == identifier
                            and item["comparison"] == comparisons.get(split)]
            measured = next((item for item in measurements if item["state"] == "succeeded"),
                            measurements[-1] if measurements else None)
            if measured:
                status = measured["state"]
                started = _timestamp(measured["started_at"])
                ended = _timestamp(measured.get("finished_at"))
                if _finite(measured.get("elapsed_seconds")):
                    elapsed = measured["elapsed_seconds"]
                if status == "succeeded":
                    status, completed = "complete", total
            if split == "train" and measured and status != "complete":
                binding = _read_json(
                    root / "private/bindings" / f"{measured['measurement_id']}.json"
                )
                evaluation = None if binding is None else (
                    binding.get("evaluation_id") or binding.get("expected_evaluation_id")
                )
                if evaluation:
                    path = state / "train-warm-v1/evaluations" / evaluation / "record.json"
                    record = _read_json(path)
                    if record:
                        metadata = record.get("metadata", record)
                        completed = metadata.get("progress", {}).get("completed_examples", 0)
                        started = metadata.get("start_time_ns", started)
                        ended = metadata.get("end_time_ns", ended)
                        status = {"RUNNING": "running", "FINISHED": "complete",
                                  "FAILED": "failed"}.get(metadata.get("status"), status)
                        if status == "complete":
                            completed = total
            if split == "private":
                status = "selection_pending" if selected is None else (
                    "queued" if identifier in selected else "not_selected"
                )
            entry = closed.get((split, identifier, candidate.get("digest")))
            if entry is not None and status != "complete":
                run_status, details = entry
                completed, complete, since, until = _closed_counters(details, total)
                started, ended = since or started, until or ended
                status = "complete" if complete else run_status if details.exists() else (
                    "queued" if run_status == "running" else "not_started"
                )
            if _finite(started):
                elapsed = max(0.0, ((ended if _finite(ended) else current) - started) / 1e9)
            remaining = (
                elapsed / completed * max(0, total - completed)
                if status == "running" and completed and _finite(elapsed) else None
            )
            rows.append({
                "solution_id": candidate["solution_id"], "candidate_id": identifier,
                "split": split, "status": status, "completed_pages": completed,
                "total_pages": total, "elapsed_seconds": elapsed, "remaining_seconds": remaining,
            })
    curves = {split: snapshot(journal, comparison, stage="end-to-end")
              for split, comparison in comparisons.items()}
    return {
        "summary": {"max_solutions": exported["campaign"]["max_solutions"],
                    "proposed_candidates": exported["campaign"]["proposed"],
                    "finalized": exported["campaign"]["finalization"] is not None,
                    "public_auc": curves["public"]["summary"]["auc"],
                    "best_public_teds": curves["public"]["summary"]["best_teds"]},
        "rows": rows, "curves": curves,
    }


def render_operator(result):
    summary = result["summary"]
    lines = [f"AR-03 | solutions {summary['proposed_candidates']}/{summary['max_solutions']} "
             f"| public AUC={_number(summary['public_auc'])}",
             "Solution Split   Pages                   Status             Elapsed(s) ETA(s)"]
    for row in result["rows"]:
        split = "test" if row["split"] == "private" else row["split"]
        pages = f"{row['completed_pages']}/{row['total_pages']}"
        lines.append(
            f"{row['solution_id']:<8} {split:<7} "
            f"{_bar(row['completed_pages'], row['total_pages'])} {pages:<7} "
            f"{row['status']:<18} {_number(row['elapsed_seconds']):<10} "
            f"{_number(row['remaining_seconds'])}"
        )
    if not result["rows"]:
        lines.append("No registered solutions yet.")
    return "\n".join(lines)


def save_operator_artifacts(result, output):
    """Write this operator-only output beneath <root>/private/progress."""
    output = Path(output)
    _atomic_text(output / "operator.json", json.dumps({
        "summary": result["summary"], "rows": result["rows"],
    }, indent=2, allow_nan=False) + "\n")
    for split, curve in result["curves"].items():
        save_artifacts(curve, output / split)


def watch_operator(root, *, interval=5, stop_event=None, stream=None):
    if not _finite(interval) or interval <= 0:
        raise ValueError("interval must be finite and positive")
    stopping = stop_event or threading.Event()
    stream = stream or sys.stderr
    try:
        while not stopping.is_set():
            try:
                result = operator_snapshot(root)
                save_operator_artifacts(result, Path(root) / "private/progress")
                if stream.isatty():
                    stream.write("\033[2J\033[H")
                print(render_operator(result), file=stream, flush=True)
            except (OSError, ValueError, KeyError) as error:
                print(f"Operator progress unavailable ({type(error).__name__})",
                      file=stream, flush=True)
            if stopping.wait(interval):
                break
    except KeyboardInterrupt:
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "public"), required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--subset", required=True)
    parser.add_argument("--conditions", required=True)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--train-record", type=Path, help="open train API result/checkpoint only")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=5)
    args = parser.parse_args(argv)
    if not _finite(args.interval) or args.interval <= 0:
        parser.error("interval must be finite and positive")
    if args.train_record is not None and args.split != "train":
        parser.error("train-record is supported only with split=train")
    comparison = {
        "split": args.split, "dataset_id": args.dataset,
        "subset_id": args.subset, "conditions_id": args.conditions,
    }
    result = None
    try:
        journal = Journal(args.journal)
        while True:
            record = read_document(args.train_record) if args.train_record is not None else None
            result = snapshot(journal, comparison, stage=args.stage, train_record=record)
            save_artifacts(result, args.output)
            print(progress_line(result["summary"]), file=sys.stderr, flush=True)
            if not args.watch:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    except Exception as error:
        print(f"AR03 monitoring failed ({type(error).__name__})", file=sys.stderr)
        return 1
    if result is not None:
        print(json.dumps(result["summary"], allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
