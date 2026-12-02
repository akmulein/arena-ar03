"""Publish permitted campaign sources/history using Arena export and restore."""

import base64
import importlib.util
import json
import math
import os
import re
import shutil
import stat
import tempfile
from contextlib import ExitStack
from pathlib import Path

from evaluator.search import Journal

CASE = Path(__file__).resolve().parents[1]
TEXT_FILES = {".py", ".json", ".md", ".toml", ".txt", ".yaml", ".yml", ".sh"}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def permitted_history(history):
    """Allowlist journal fields; do not publish evidence, jobs, endpoints or raw errors."""
    fields = (
        "measurement_id",
        "candidate_id",
        "digest",
        "comparison",
        "state",
        "score",
        "started_at",
        "finished_at",
        "elapsed_seconds",
        "completion_order",
        "proposal_count_at_finish",
    )
    result = {key: history[key] for key in ("schema_version", "campaign", "candidates")}
    result["research_usage"] = None
    result["measurements"] = []
    for measurement in history["measurements"]:
        split = measurement["comparison"]["split"]
        if split not in {"train", "public"}:
            raise ValueError("only train/public journal measurements can be published")
        row = {key: measurement[key] for key in fields if key in measurement}
        if split == "train":
            row.update({key: measurement.get(key) for key in ("solver", "judge")})
        row["error"] = "evaluation_failed" if measurement.get("error") else None
        result["measurements"].append(row)
    return result


def _open_directory(parent_fd, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("publication source must stay inside the researcher workspace")
    descriptor = os.dup(parent_fd)
    try:
        for part in relative.parts:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        return descriptor
    except OSError:
        os.close(descriptor)
        raise ValueError("publication source directory has a symlink or invalid parent") from None


def _copy_source_file(source_fd, name, target):
    descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=source_fd)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("publication source contains a non-source file")
        # Validation and copying use the same inode even if its name is replaced.
        with os.fdopen(descriptor, "rb", closefd=False) as source:
            contents = source.read()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents)
        target.chmod(0o755 if info.st_mode & 0o111 else 0o644)
    finally:
        os.close(descriptor)


def _copy_directory(source_fd, destination, *, markdown_only=False):
    for name in sorted(os.listdir(source_fd)):
        if name in {".git", "__pycache__", ".pytest_cache", ".ruff_cache"}:
            continue
        info = os.stat(name, dir_fd=source_fd, follow_symlinks=False)
        if stat.S_ISLNK(info.st_mode):
            raise ValueError("publication source contains a symlink")
        if name.startswith(".") or "token" in name.lower() or "secret" in name.lower():
            raise ValueError("publication source contains a restricted path")
        if stat.S_ISDIR(info.st_mode):
            copy_sources(
                name, destination / name, workspace_fd=source_fd, markdown_only=markdown_only,
            )
            continue
        suffix = Path(name).suffix
        if suffix not in TEXT_FILES:
            raise ValueError("publication source contains a non-source file")
        if markdown_only and suffix != ".md":
            raise ValueError("only Markdown research notes are published")
        _copy_source_file(source_fd, name, destination / name)


def copy_sources(source, destination, *, workspace_fd, markdown_only=False):
    """Copy only beneath a pinned workspace descriptor, without following any link."""
    descriptor = _open_directory(workspace_fd, source)
    try:
        _copy_directory(descriptor, destination, markdown_only=markdown_only)
    except OSError:
        raise ValueError("publication source changed or contains an invalid file") from None
    finally:
        os.close(descriptor)


def publish_workspace_sources(root, staged, skill):
    workspace = root / "research-workspace/cases/ar-03"
    with ExitStack() as opened:
        descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        opened.callback(os.close, descriptor)
        workspace_fd = _open_directory(descriptor, "research-workspace/cases/ar-03")
        opened.callback(os.close, workspace_fd)
        entries = set(os.listdir(workspace_fd))
        if "ways" in entries:
            copy_sources("ways", staged / "drafts", workspace_fd=workspace_fd)
        if "campaigns" in entries:
            campaigns_fd = _open_directory(workspace_fd, "campaigns")
            opened.callback(os.close, campaigns_fd)
            for name in sorted(os.listdir(campaigns_fd)):
                info = os.stat(name, dir_fd=campaigns_fd, follow_symlinks=False)
                if stat.S_ISLNK(info.st_mode):
                    raise ValueError("publication source contains a symlink")
                if not stat.S_ISDIR(info.st_mode):
                    continue
                campaign_fd = _open_directory(campaigns_fd, name)
                try:
                    if "board" in os.listdir(campaign_fd):
                        copy_sources(
                            "board", staged / "research" / name / "board",
                            workspace_fd=campaign_fd, markdown_only=True,
                        )
                finally:
                    os.close(campaign_fd)
        if skill is not None:
            skill = Path(skill)
            if ".." in skill.parts:
                raise ValueError("Skill must stay inside the permitted researcher workspace")
            try:
                relative = skill.absolute().relative_to(workspace)
            except ValueError:
                raise ValueError("Skill must stay inside the researcher workspace") from None
            copy_sources(relative, staged / "skill", workspace_fd=workspace_fd)
            if not (staged / "skill/SKILL.md").is_file():
                raise ValueError("Skill must already exist in the permitted researcher workspace")


def publication_secrets(root):
    values = []
    for path in [root / "research-token", *(root / "private").glob("*-token")]:
        if path.is_file():
            value = path.read_bytes().strip()
            if value:
                values.extend((value, base64.b64encode(value)))
    return values


def check_publication(directory, secrets):
    for path in directory.rglob("*"):
        if path.is_file():
            relative = path.relative_to(directory)
            if path.suffix not in TEXT_FILES | {".svg", ".csv"} or any(
                part.startswith(".") for part in relative.parts
            ):
                raise ValueError("publication contains a restricted file")
            contents = path.read_bytes()
            contents.decode("utf-8")
            if any(value in contents for value in secrets):
                raise ValueError("publication contains an operator or submit token")


def publish_graphs(journal, history, destination):
    spec = importlib.util.spec_from_file_location("ar03_publication_monitor", CASE / "monitor.py")
    monitor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(monitor)
    comparisons = []
    for row in history["measurements"]:
        if row["comparison"] not in comparisons:
            comparisons.append(row["comparison"])
    for index, comparison in enumerate(comparisons, start=1):
        result = monitor.snapshot(journal, comparison, stage="end-to-end")
        monitor.save_artifacts(result, destination / f"{index:02d}-{comparison['split']}")


def export_campaign(args):
    root = args.root.resolve()
    output = (args.output or CASE / "campaigns" / root.name / "publication").resolve()
    if not output.is_relative_to(CASE) or output.exists():
        raise ValueError("publication requires a new destination inside cases/ar-03")
    config = json.loads((root / "config.json").read_text())
    journal = Journal(root / "search/search.sqlite3")
    history = journal.export()
    state = history["campaign"]
    try:
        admission = json.loads((root / "private/security/admission.json").read_text())
    except FileNotFoundError:
        authorized = False
    except (OSError, ValueError):
        raise ValueError("invalid security admission; publication is blocked") from None
    else:
        if not isinstance(admission, dict) or type(admission.get("authorized")) is not bool:
            raise ValueError("invalid security admission; publication is blocked")
        authorized = admission["authorized"]
    if state["running"] or authorized:
        raise ValueError("pause the campaign and finish accepted evaluations before export")
    if not state["stopped"] and not state["finalization"] and state["remaining_proposals"]:
        raise ValueError("only completed or explicitly stopped campaigns can be published")
    with tempfile.TemporaryDirectory(dir=root / "private") as temporary:
        staged = Path(temporary) / "publication"
        staged.mkdir()
        write_json(staged / "history.json", permitted_history(history))
        write_json(
            staged / "conditions.json",
            {
                key: config[key]
                for key in (
                    "campaign_id",
                    "mode",
                    "max_solutions",
                    "finalists",
                    "output_count",
                    "dataset_id",
                    "conditions_id",
                )
            },
        )
        for candidate in history["candidates"]:
            identifier = candidate["solution_id"]
            if not re.fullmatch(r"S\d{2,}", identifier):
                raise ValueError("invalid canonical solution ID")
            if not candidate.get("snapshot_error"):
                journal.restore(candidate["candidate_id"], staged / "ways" / identifier)
        publish_workspace_sources(root, staged, args.skill)
        metrics = {}
        for row in history["measurements"]:
            identifier = row["measurement_id"]
            if row["comparison"]["split"] != "train" or not re.fullmatch(
                r"check-[a-f0-9]{32}", identifier
            ):
                continue
            result = root / "private/results" / f"{identifier}.json"
            if result.is_file():
                values = json.loads(result.read_text()).get("metrics", {})
                metrics[identifier] = {
                    key: value
                    for key, value in values.items()
                    if type(value) in (int, float) and math.isfinite(value)
                }
        write_json(staged / "train-metrics.json", metrics)
        publish_graphs(journal, history, staged / "graphs")
        check_publication(staged, publication_secrets(root))
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staged), output)
    print(json.dumps({"exported": True, "candidates": len(history["candidates"])}))
