"""Metric source is readable, while the trusted evaluator keeps its own fixed path."""

import ast
import errno
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

CASE = Path(__file__).resolve().parents[1]


@pytest.fixture
def operatorctl():
    spec = importlib.util.spec_from_file_location(
        "visibility_operator", CASE / "deploy/operatorctl.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_researcher_mount_exposes_only_readonly_frozen_metric():
    compose = (CASE / "deploy/compose.yaml").read_text()
    mount = (
        "${AR03_OPERATOR_ROOT}/private/metric:"
        "/workspace/cases/ar-03/metric:ro"
    )
    assert mount in compose
    volumes = compose.split("volumes: !override", 1)[1].split("mem_limit:", 1)[0]
    assert "/private/data/public" not in volumes
    assert "/private/data/private" not in volumes
    assert "/private/state" not in volumes
    assert "/private/visualizations" not in volumes
    assert "/private/admin-token" not in volumes


def test_workspace_mountpoint_is_empty_and_cannot_select_evaluator_metric(
    tmp_path, monkeypatch, operatorctl
):
    source, root = tmp_path / "source", tmp_path / "operator"
    case = source / "case"
    for directory in ("evaluator", "common", "prompts"):
        (source / "arena" / directory).mkdir(parents=True)
    for name in (
        "arena/AGENTS.md", "arena/pyproject.toml", "arena/uv.lock", "arena/.gitignore",
        "README.md", "pyproject.toml", "uv.lock", ".gitignore",
        "arena/preparations/README.md", "case/client.py", "case/monitor.py",
        "case/provenance.json", "case/RESEARCH.md", "case/.gitignore",
        "case/ways/baseline/solve.py",
        "case/campaign/campaign.md",
        "case/campaign/start.md",
        "case/campaign/preparation.md",
        "case/campaign/metric-description.json",
        "case/campaign/preparations/catalog.md",
        "case/metric/should-not-copy.py",
    ):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic source")
    root.mkdir()
    monkeypatch.setattr(operatorctl, "ROOT", source)
    monkeypatch.setattr(operatorctl, "ARENA", source / "arena")
    monkeypatch.setattr(operatorctl, "CASE", case)
    research_case = operatorctl.prepare_workspace(root)
    assert (research_case / "metric").is_dir()
    assert list((research_case / "metric").iterdir()) == []

    trusted = root / "private/metric"
    trusted.mkdir(parents=True)
    (trusted / "score.py").write_text("# approved frozen metric\n")
    (root / "private/train-token").write_text("synthetic")
    config = {
        "metric": str(trusted), "train_data": str(root / "private/data/train.jsonl"),
        "conditions_id": "synthetic", "assets": str(tmp_path / "runner-assets"),
        "finalists": 1, "output_count": 1, "max_solutions": 1,
        "processing_version": "ar03-geometry-lossless-v2",
    }
    monkeypatch.setitem(sys.modules, "security", SimpleNamespace(
        image_pins=lambda root: {"runner": "synthetic"},
    ))
    # A different workspace file can never replace the operator-selected package.
    (research_case / "metric/score.py").write_text("# researcher-controlled workspace\n")
    settings = operatorctl.settings(root, "train", config)
    assert settings.metric_path == trusted
    assert (trusted / "score.py").read_text() == "# approved frozen metric\n"
    with pytest.raises(ValueError, match="trusted operator"):
        operatorctl.settings(root, "train", {**config, "metric": str(research_case / "metric")})


def test_probe_requires_metric_read_access_and_rejects_write_access(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("visibility_probes", CASE / "deploy/probes.py")
    probes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probes)
    tree = ast.parse(probes.RESEARCHER)
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                   and node.name in {"file_readonly", "metric_readonly"}]
    namespace = {"os": os, "errno": errno, "Path": Path}
    code = compile(ast.Module(body=definitions, type_ignores=[]), "synthetic-probe", "exec")
    exec(code, namespace)
    metric = tmp_path / "metric"
    metric.mkdir()
    (metric / "metric.json").write_text(json.dumps({"kind": "command"}))
    (metric / "score.py").write_text("# synthetic source")
    check = namespace["metric_readonly"]
    assert not check(metric)

    def readonly_open(path, flags):
        assert Path(path) == metric / "score.py"
        assert flags == os.O_WRONLY | os.O_APPEND
        raise OSError(errno.EROFS, "read-only mount")

    monkeypatch.setattr(os, "open", readonly_open)
    assert check(metric)
    (metric / "score.py").unlink()
    assert not check(metric)
