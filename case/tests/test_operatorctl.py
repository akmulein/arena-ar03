"""Operator preparation uses synthetic files only; no Docker or closed datasets."""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn
from evaluator.runner import DockerRunner, RunnerError
from evaluator.search import Journal
from evaluator.service import Settings
from evaluator.train import _digest

CASE = Path(__file__).resolve().parents[1]


@pytest.fixture
def operatorctl(monkeypatch):
    monkeypatch.syspath_prepend(str(CASE / "deploy"))
    spec = importlib.util.spec_from_file_location(
        "ar03_operatorctl", CASE / "deploy/operatorctl.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def source_tree(tmp_path, operatorctl, monkeypatch, args):
    project = tmp_path / "source"
    arena = project / "arena"
    case = project / "case"
    for name in ("evaluator", "common", "prompts", "preparations"):
        (arena / name).mkdir(parents=True)
    for name in ("AGENTS.md", "README.md", "pyproject.toml", "uv.lock", ".gitignore"):
        (arena / name).write_text("synthetic open source")
    for name in ("README.md", "pyproject.toml", "uv.lock", ".gitignore"):
        (project / name).write_text("synthetic project metadata")
    (arena / "preparations/README.md").write_text("synthetic preparation catalog")
    for name in (
        "client.py",
        "monitor.py",
        "provenance.json",
        "RESEARCH.md",
        ".gitignore",
        "ways/baseline/solve.py",
        "campaign/campaign.md",
        "campaign/start.md",
        "campaign/preparation.md",
        "campaign/metric-description.json",
        "campaign/preparations/catalog.md",
        "metric/score.py",
    ):
        path = case / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic open code")
    exported = args.resources / "data/arena"
    exported.mkdir(parents=True)
    (exported / "train-100.jsonl").write_text(
        '{"id":"open-page"}\n{"id":"second-page"}\n'
    )
    (exported / "evaluation-ids.json").write_text('["open-page"]')
    (case / "data.py").write_text(
        'def export_dataset(*, split, output, **kwargs):\n'
        '    output.write_text("closed-" + split)\n'
    )
    (case / "_local").mkdir()
    (case / "_local/operator-secret").write_text("must not reach researcher")
    monkeypatch.setattr(operatorctl, "CASE", case)
    monkeypatch.setattr(operatorctl, "ROOT", project)
    monkeypatch.setattr(operatorctl, "ARENA", arena)
    return case


@pytest.fixture
def args(tmp_path):
    resources = tmp_path / "resources"
    (resources / "runs").mkdir(parents=True)
    return argparse.Namespace(
        root=resources / "runs/operator",
        mode="main",
        max_solutions=15,
        finalists=5,
        output_count=1,
        closed_source=resources / "data",
        port=8799,
        resources=resources,
    )


def test_private_reference_dispatches_without_using_train(operatorctl, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        operatorctl, "_reference_private_baseline", lambda *args: calls.append(args), raising=False,
    )
    monkeypatch.setattr(operatorctl, "_reference_baseline",
                        lambda *args: pytest.fail("private reference must not use train"))
    args = argparse.Namespace(reference_split="private", reference_mode="cold")
    config = {"synthetic": True}
    operatorctl.reference_baseline(args, tmp_path, config)
    assert calls == [(args, tmp_path, config)]


@pytest.mark.parametrize("arguments", [
    ["test-check"], ["test-prepare"], ["test-resume"], ["progress", "--execute"],
])
def test_removed_recovery_cli_is_rejected_before_lifecycle(
    operatorctl, monkeypatch, capsys, arguments,
):
    monkeypatch.setattr(sys, "argv", ["operatorctl.py", *arguments])
    monkeypatch.setattr(operatorctl, "lifecycle", lambda *args: pytest.fail(
        "obsolete recovery arguments must not reach operator state",
    ))
    with pytest.raises(SystemExit) as failure:
        operatorctl.main()
    assert failure.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_main_uses_full_train_and_keeps_closed_data_outside_workspace(
    operatorctl, source_tree, args
):
    operatorctl.prepare(args)
    config = json.loads((args.root / "config.json").read_text())
    workspace = args.root / "research-workspace"
    research_case = workspace / "cases/ar-03"
    assert config["mode"] == "main" and config["max_solutions"] == 15
    assert config["finalists"] == 5 and config["output_count"] == 1
    assert config["services"] == {
        "train": "http://127.0.0.1:8800",
        "public": "http://127.0.0.1:8801",
        "private": "http://127.0.0.1:8802",
    }
    assert config["evaluation_ids"] == config["train_ids"] == ["open-page", "second-page"]
    assert json.loads((research_case / "_local/evaluation-ids.json").read_text()) == (
        config["train_ids"]
    )
    assert Path(config["assets"]) == args.resources / "runner-assets"
    assert Journal(args.root / "search/search.sqlite3").status()["proposed"] == 0
    assert not (args.root / "private/security/admission.json").exists()
    assert (args.root / "private").stat().st_mode & 0o777 == 0o700
    assert {path.name for path in (args.root / "private/slots").iterdir()} == {
        f"slot-{index}.lock" for index in range(4)
    }
    assert not (workspace / "private").exists()
    assert not (research_case / "_local/operator-secret").exists()
    assert (research_case / "_local/train.jsonl").read_text() == ""
    assert (args.root / "private/data/train.jsonl").read_text() == (
        args.resources / "data/arena/train-100.jsonl"
    ).read_text()
    artifacts = json.loads((args.root / "private/artifacts.json").read_text())
    assert [source["split"] for source in artifacts["sources"]] == ["train", "public", "private"]
    for split in ("public", "private"):
        assert (args.root / "private/data" / f"{split}.jsonl").read_text() == "closed-" + split
        assert not (research_case / "_local" / f"{split}.jsonl").exists()
    assert Path(artifacts["output_root"]).is_relative_to(args.root / "private")
    version = "ar03-geometry-lossless-v2"
    assert config["processing_version"] == version
    assert "100-100-200" in config["dataset_id"] and version in config["dataset_id"]
    assert f"main-100-100-200-{version}" in config["conditions_id"]
    assert artifacts["sources"][0]["state_dir"] == str(
        args.root / "private/state" / version / operatorctl.EXECUTION_PROFILE / "train-warm-v1"
    )
    assert artifacts["output_root"] == str(
        args.root / "private/visualizations" / version / operatorctl.EXECUTION_PROFILE
    )


def test_prepare_workspace_excludes_finished_campaign_and_grading_readmes(
    operatorctl, source_tree, args,
):
    canary = "SECRET_FINAL_PRIVATE_RESULT"
    project = source_tree.parent
    (project / "README.md").write_text(canary)
    (source_tree / "README.md").write_text(canary)
    (source_tree / "ways/baseline/README.md").write_text(canary)
    for name in (
        "campaign/RESULTS.json", "campaign/board/findings/final.md",
        "campaign/traces/final.json", "campaign/results/test.json",
        "campaign/figures/private.svg", "campaign/ways/S08/solve.py",
        "ways/S08/solve.py",
    ):
        path = source_tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(canary)
    for name in ("results/main-01/RESULTS.md", "results/main-01/traces/final.json",
                 "skill/SKILL.md", "skill/tests/tasks.json"):
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(canary)
    operatorctl.prepare(args)
    workspace = args.root / "research-workspace"
    campaign = workspace / "cases/ar-03/campaigns/main-01"
    assert {str(path.relative_to(campaign)) for path in campaign.rglob("*") if path.is_file()} == {
        "campaign.md", "start.md", "preparation.md", "metric-description.json",
        "preparations/README.md",
    }
    assert not (workspace / "cases/ar-03/ways/S08").exists()
    assert not (workspace / "cases/ar-03/ways/baseline/README.md").exists()
    assert (campaign / "preparations/README.md").read_text() == (
        source_tree / "campaign/preparations/catalog.md"
    ).read_text()
    safe_readme = (source_tree / "RESEARCH.md").read_text()
    assert (workspace / "README.md").read_text() == safe_readme
    assert (workspace / "cases/ar-03/README.md").read_text() == safe_readme
    assert all(canary.encode() not in path.read_bytes()
               for path in workspace.rglob("*") if path.is_file())
    assert (project / "README.md").read_text() == canary


def test_sync_workspace_replaces_both_readmes_with_active_public_instructions(
    operatorctl, source_tree, args, monkeypatch,
):
    (source_tree.parent / "README.md").write_text("SECRET_FINAL_PRIVATE_RESULT")
    (source_tree / "README.md").write_text("SECRET_FINAL_PRIVATE_RESULT")
    operatorctl.prepare(args)
    config = json.loads((args.root / "config.json").read_text())
    calls = []
    monkeypatch.setattr(operatorctl.subprocess, "run", lambda *args, **kwargs: calls.append(
        json.loads(kwargs["input"]),
    ))
    operatorctl.sync_workspace([], {}, config)
    assert calls[-1]["/workspace/README.md"] == operatorctl.active_instructions(config)
    assert calls[-1]["/workspace/cases/ar-03/README.md"] == operatorctl.active_instructions(config)
    assert "SECRET_FINAL_PRIVATE_RESULT" not in json.dumps(calls[-1])
    assert calls[-1]["/workspace/cases/ar-03/campaigns/main-01/preparations/README.md"] == (
        source_tree / "campaign/preparations/catalog.md"
    ).read_text()


def test_train_bind_remains_readable_with_private_operator_umask(operatorctl, source_tree, args):
    previous = os.umask(0o077)
    try:
        operatorctl.prepare(args)
    finally:
        os.umask(previous)
    assert (args.root / "private/data/train.jsonl").stat().st_mode & 0o777 == 0o644
    assert (args.root / "private").stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("mode", [0o444, 0o400, 0o555, 0o644])
def test_macos_workspace_chown_restores_file_modes_on_error(
    operatorctl, tmp_path, monkeypatch, mode
):
    monkeypatch.setattr(operatorctl.platform, "system", lambda: "Darwin")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    path = workspace / "object"
    path.write_text("unchanged object")
    path.chmod(mode)
    with pytest.raises(RuntimeError, match="chown failed"):
        with operatorctl.writable_workspace_files(workspace):
            assert path.stat().st_mode & 0o777 == mode | 0o200
            raise RuntimeError("chown failed")
    assert path.stat().st_mode & 0o777 == mode
    assert path.read_text() == "unchanged object"


def test_workspace_permissions_do_not_follow_symlinks_or_restore_replacements(
    operatorctl, tmp_path, monkeypatch
):
    monkeypatch.setattr(operatorctl.platform, "system", lambda: "Darwin")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "operator-private"
    outside.mkdir()
    secret = outside / "secret"
    secret.write_text("closed")
    secret.chmod(0o400)
    (workspace / "directory-link").symlink_to(outside, target_is_directory=True)
    (workspace / "file-link").symlink_to(secret)
    original = workspace / "object"
    original.write_text("original")
    original.chmod(0o444)
    with operatorctl.writable_workspace_files(workspace):
        assert secret.stat().st_mode & 0o777 == 0o400
        original.rename(workspace / "renamed-object")
        original.write_text("replacement")
        original.chmod(0o640)
    assert secret.stat().st_mode & 0o777 == 0o400
    assert (workspace / "renamed-object").stat().st_mode & 0o777 == 0o444
    assert original.stat().st_mode & 0o777 == 0o640
    with pytest.raises(OSError):
        with operatorctl.writable_workspace_files(workspace / "directory-link"):
            pytest.fail("symlink workspace must be rejected")


def test_containers_up_stops_before_research_when_chown_fails(
    operatorctl, tmp_path, monkeypatch
):
    monkeypatch.setattr(operatorctl.platform, "system", lambda: "Darwin")
    workspace = tmp_path / "research-workspace"
    workspace.mkdir()
    path = workspace / "readonly-object"
    path.write_text("object")
    path.chmod(0o444)
    monkeypatch.setitem(sys.modules, "security", SimpleNamespace(
        image_pins=lambda root: {"researcher": "synthetic-image"},
        SafetyGate=lambda root: SimpleNamespace(revoke=lambda: None),
    ))
    monkeypatch.setattr(operatorctl, "configure_docker", lambda private: None)
    monkeypatch.setattr(operatorctl, "service_environment", lambda: {})
    monkeypatch.setattr(operatorctl, "sync_workspace", lambda *a: pytest.fail("not initialized"))

    def run(argv, **kwargs):
        if argv[:2] == ["docker", "run"]:
            assert path.stat().st_mode & 0o777 == 0o644
            assert argv[argv.index("--network") + 1] == "none"
            assert argv[argv.index("--cap-add") + 1] == "CHOWN"
            raise operatorctl.subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(operatorctl.subprocess, "run", run)
    with pytest.raises(operatorctl.subprocess.CalledProcessError):
        operatorctl.containers(
            argparse.Namespace(command="containers-up"), tmp_path, {"port": 8799}
        )
    assert path.stat().st_mode & 0o777 == 0o444


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_solutions": None},
        {"finalists": None},
        {"output_count": None},
        {"output_count": 3},
        {"closed_source": None},
    ],
)
def test_main_requires_agreed_conditions_before_creating_files(operatorctl, args, overrides):
    args.mode, args.max_solutions, args.finalists, args.output_count = "main", 5, 2, 1
    args.closed_source = Path("unused-closed-source")
    vars(args).update(overrides)
    with pytest.raises(ValueError, match="main"):
        operatorctl.prepare(args)
    assert not args.root.exists()


def test_prepare_preserves_existing_campaign(operatorctl, args):
    args.root.mkdir()
    config = args.root / "config.json"
    config.write_text('{"existing":"campaign"}')
    with pytest.raises(ValueError, match="already prepared"):
        operatorctl.prepare(args)
    assert config.read_text() == '{"existing":"campaign"}'


def test_moving_operator_directory_preserves_campaign_id(
    operatorctl, source_tree, args, monkeypatch
):
    import security

    operatorctl.prepare(args)
    original_id = args.root.name
    destination = args.root.with_name("relocated")
    args.root.rename(destination)
    args.root, args.role = destination, "train"
    configurations = []
    monkeypatch.setattr(
        operatorctl,
        "settings",
        lambda root, split, config: SimpleNamespace(
            usage_dir=None,
            state_dir=root / "private/state/train",
        ),
    )
    monkeypatch.setattr(operatorctl, "make_runner", lambda *args, **kwargs: object())
    monkeypatch.setattr(security, "GuardedHarness", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        operatorctl, "train_app", lambda configured, **kwargs: configurations.append(configured)
    )
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    operatorctl.serve(args)
    assert configurations[0].campaign_id == original_id


@pytest.mark.parametrize("reference_count", [None, 1])
@pytest.mark.parametrize("reference_mode", ["cold", "warm"])
def test_named_reference_keeps_other_series_immutable(
    operatorctl, tmp_path, monkeypatch, reference_count, reference_mode
):
    assert operatorctl.reference_name("a" * 45) == "a" * 45
    with pytest.raises(argparse.ArgumentTypeError):
        operatorctl.reference_name("a" * 46)
    root = tmp_path / "operator"
    old_state = root / "private/state/baseline-reference/configuration.json"
    operatorctl.save(old_state, {"series": "frozen"})
    operatorctl.save(root / "baseline-reference.json", {"series": "result"})
    case = tmp_path / "case"
    baseline = case / "ways/baseline"
    baseline.mkdir(parents=True)
    (baseline / "solve.py").write_text("# synthetic candidate; never executed\n")
    operatorctl.save(case / "campaign/baseline-reference.json", {"series": "result"})
    monkeypatch.setattr(operatorctl, "CASE", case)
    configured = Settings(
        dataset_path=tmp_path / "data.jsonl",
        metric_path=tmp_path / "metric.json",
        state_dir=old_state.parent,
        token="synthetic",
        runner_image="synthetic",
        release_id="synthetic",
        uses_model=False,
    )
    monkeypatch.setattr(operatorctl, "settings", lambda *args: configured)
    monkeypatch.setattr(operatorctl, "configure_docker", lambda *args: None)
    base_runner = DockerRunner(image="synthetic", uses_model=False)
    monkeypatch.setattr(
        operatorctl,
        "make_runner",
        lambda *args: SimpleNamespace(
            default_runner=base_runner,
            registry={"ar03-program": base_runner},
        ),
    )
    closed = []

    class FakeWarmRunner(DockerRunner):
        def __init__(self, original):
            super().__init__(**original.configuration())

        def close(self):
            closed.append(self)
            return 0.01

    monkeypatch.setitem(
        sys.modules,
        "warm_runner",
        SimpleNamespace(WarmDockerRunner=FakeWarmRunner),
    )
    gate_calls = []
    monkeypatch.setitem(
        sys.modules,
        "security",
        SimpleNamespace(
            SafetyGate=lambda *args, **kwargs: SimpleNamespace(
                require_live=lambda: gate_calls.append("require_live")
            ),
            GuardedHarness=lambda runner, gate, **kwargs: runner,
        ),
    )
    identifiers = [f"synthetic-{index}" for index in range(20)]
    selected = identifiers if reference_count is None else identifiers[:reference_count]
    config = {
        "campaign_id": "main-01",
        "dataset_id": "synthetic-train",
        "conditions_id": "synthetic-cpu",
        "evaluation_ids": identifiers,
        "processing_version": "geometry-v2",
    }

    def train_app(configuration, *, solve):
        state = configuration.evaluation.state_dir
        if (state / "configuration.json").exists():
            raise ValueError("train configuration is frozen")
        suffix = "-warm-v1" if reference_mode == "warm" else ""
        assert state == (
            root / f"private/state/geometry-v2/baseline-reference-timing-geometry-v2{suffix}"
        )
        assert configuration.evaluation.dataset_path == configured.dataset_path
        assert configuration.evaluation.metric_path == configured.metric_path
        if reference_mode == "warm":
            assert configuration.example_ids == tuple(selected)
            assert configuration.dataset_index_path == (
                root / "private/cache/geometry-v2/train-index.json"
            )

        def submit(submission, background):
            assert submission.example_ids == selected
            evaluation_id = _digest([submission.candidate.digest(), submission.example_ids])
            operatorctl.save(
                state / "evaluations" / evaluation_id / "record.json",
                {
                    "status": "FINISHED",
                    "example_ids": selected,
                    "params": {"metric_version": "synthetic", "subset_id": "synthetic"},
                    "metrics": {"solver_seconds": 1.0, "wall_seconds": 2.0},
                    "examples": [
                        {
                            "example_id": selected[0],
                            "run_id": "synthetic-run",
                            "resources": {"solver": {"wall_seconds": 0.8}},
                        }
                    ],
                },
            )
            if reference_mode == "warm":
                operatorctl.save(state / "usage/timings/synthetic-run.json", {"ocr": 0.5})
            return SimpleNamespace(body=json.dumps({"evaluation_id": evaluation_id}).encode())

        return SimpleNamespace(
            routes=[
                SimpleNamespace(
                    path="/v1/evaluations",
                    methods={"POST"},
                    endpoint=submit,
                )
            ]
        )

    monkeypatch.setattr(operatorctl, "train_app", train_app)
    args = argparse.Namespace(
        source_ref="synthetic owner request",
        reference_name="timing",
        reference_count=reference_count,
        reference_mode=reference_mode,
    )
    operatorctl.reference_baseline(args, root, config)

    assert gate_calls == ["require_live"]
    assert json.loads(old_state.read_text()) == {"series": "frozen"}
    for directory in (root,):
        assert json.loads((directory / "baseline-reference.json").read_text()) == {
            "series": "result"
        }
        suffix = "-warm-v1" if reference_mode == "warm" else ""
        path = directory / f"baseline-reference-timing-geometry-v2{suffix}.json"
        result = json.loads(path.read_text())
        assert result["pages"] == len(selected)
        assert result["conditions_id"] == config["conditions_id"] + f"-reference-{reference_mode}"
        if reference_mode == "warm":
            assert result["metrics"]["solver_seconds"] == pytest.approx(1.02)
            assert result["session_shutdown_seconds"] == pytest.approx(0.02)
            assert result["stage_timings"] == [
                {
                    "example_id": selected[0],
                    "runner_seconds": 0.8,
                    "seconds": {"ocr": 0.5},
                }
            ]
    assert len(closed) == (2 if reference_mode == "warm" else 0)


@pytest.fixture
def warm_reference(operatorctl, tmp_path, monkeypatch):
    root, case = tmp_path / "operator", tmp_path / "case"
    baseline = case / "ways/baseline"
    baseline.mkdir(parents=True)
    (baseline / "solve.py").write_text("# synthetic; never executed\n")
    monkeypatch.setattr(operatorctl, "CASE", case)
    settings = Settings(
        dataset_path=tmp_path / "data.jsonl",
        metric_path=tmp_path / "metric.json",
        state_dir=root / "unused",
        token="synthetic",
        runner_image="synthetic",
        release_id="synthetic",
        uses_model=False,
    )
    monkeypatch.setattr(operatorctl, "settings", lambda *args: settings)
    monkeypatch.setattr(operatorctl, "configure_docker", lambda *args: None)
    base = DockerRunner(image="synthetic", uses_model=False)
    monkeypatch.setattr(
        operatorctl,
        "make_runner",
        lambda *args: SimpleNamespace(
            default_runner=base,
            registry={"ar03-program": base, "unused": base},
        ),
    )
    state = {
        "active": set(),
        "closed": [],
        "created": [],
        "submissions": 0,
        "fail_close": False,
        "fail_admission": False,
    }

    class FakeWarm(DockerRunner):
        def __init__(self, original):
            super().__init__(**original.configuration())
            state["created"].append(self)

        def close(self):
            if id(self) not in state["active"]:
                return 0.0
            state["active"].remove(id(self))
            state["closed"].append(self)
            if state["fail_close"] and len(state["closed"]) == 1:
                raise RunnerError("synthetic shutdown failure", wall_seconds=1.25)
            return 0.25

    monkeypatch.setitem(sys.modules, "warm_runner", SimpleNamespace(WarmDockerRunner=FakeWarm))
    monkeypatch.setitem(
        sys.modules,
        "security",
        SimpleNamespace(
            SafetyGate=lambda *args, **kwargs: SimpleNamespace(require_live=lambda: None),
            GuardedHarness=lambda runner, gate, **kwargs: runner,
        ),
    )

    def train_app(configuration, *, solve):
        def submit(submission, background):
            evaluation_id = _digest([submission.candidate.digest(), submission.example_ids])
            record_path = configuration.evaluation.state_dir / "evaluations"
            record_path = record_path / evaluation_id / "record.json"
            marker = json.loads(record_path.with_name("warm-session.json").read_text())
            assert marker["status"] == "pending"
            if state["fail_admission"]:
                state["fail_admission"] = False
                raise ValueError("synthetic admission busy")
            state["submissions"] += 1
            state["active"].update(id(item) for item in state["created"][-3:])
            operatorctl.save(
                record_path,
                {
                    "status": "FINISHED",
                    "example_ids": submission.example_ids,
                    "params": {"metric_version": "synthetic", "subset_id": "synthetic"},
                    "metrics": {"solver_seconds": 1.0, "wall_seconds": 2.0, "score": 0.8},
                },
            )
            return SimpleNamespace(body=json.dumps({"evaluation_id": evaluation_id}).encode())

        return SimpleNamespace(
            routes=[
                SimpleNamespace(
                    path="/v1/evaluations",
                    methods={"POST"},
                    endpoint=submit,
                )
            ]
        )

    monkeypatch.setattr(operatorctl, "train_app", train_app)
    args = argparse.Namespace(
        source_ref="synthetic owner request",
        reference_name="optimized",
        reference_count=1,
        reference_mode="warm",
    )
    config = {
        "campaign_id": "synthetic",
        "dataset_id": "synthetic",
        "conditions_id": "synthetic",
        "evaluation_ids": ["one", "two"],
        "processing_version": "geometry-v2",
    }
    return SimpleNamespace(root=root, case=case, state=state, args=args, config=config)


def test_warm_shutdown_failure_cannot_become_cached_success(
    operatorctl,
    warm_reference,
    monkeypatch,
):
    run = warm_reference
    run.state["fail_close"] = True
    with pytest.raises(RunnerError, match="shutdown failure"):
        operatorctl.reference_baseline(run.args, run.root, run.config)
    assert len(run.state["closed"]) == 3
    record_path = next((run.root / "private/state/geometry-v2").glob("*/evaluations/*/record.json"))
    record = json.loads(record_path.read_text())
    assert record["status"] == "FAILED"
    assert "score" not in record["metrics"]
    assert record["session_shutdown_seconds"] == pytest.approx(1.75)
    assert record["metrics"]["solver_seconds"] == pytest.approx(2.75)
    marker = json.loads(record_path.with_name("warm-session.json").read_text())
    assert marker["status"] == "failed"
    with pytest.raises(RuntimeError, match="finalization"):
        operatorctl.reference_baseline(run.args, run.root, run.config)
    assert run.state["submissions"] == 1

    def interrupt(background):
        background.close()
        raise KeyboardInterrupt("synthetic interrupt")

    monkeypatch.setattr(operatorctl.asyncio, "run", interrupt)
    run.args.reference_name = "interrupted"
    run.state["closed"].clear()
    with pytest.raises(KeyboardInterrupt, match="synthetic interrupt"):
        operatorctl.reference_baseline(run.args, run.root, run.config)
    assert len(run.state["closed"]) == 3
    interrupted = next(
        (run.root / "private/state/geometry-v2").glob(
            "*interrupted*/evaluations/*/warm-session.json"
        )
    )
    assert json.loads(interrupted.read_text())["status"] == "failed"


def test_warm_cached_success_keeps_finalization_cost_once(operatorctl, warm_reference):
    run = warm_reference
    run.state["fail_admission"] = True
    with pytest.raises(ValueError, match="admission busy"):
        operatorctl.reference_baseline(run.args, run.root, run.config)
    operatorctl.reference_baseline(run.args, run.root, run.config)
    result_path = run.root / "baseline-reference-optimized-geometry-v2-warm-v1.json"
    first = json.loads(result_path.read_text())
    operatorctl.reference_baseline(run.args, run.root, run.config)
    second = json.loads(result_path.read_text())
    assert first["metrics"] == second["metrics"]
    assert second["session_shutdown_seconds"] == pytest.approx(0.75)
    assert second["metrics"]["solver_seconds"] == pytest.approx(1.75)
    assert run.state["submissions"] == 1
    record_path = next((run.root / "private/state/geometry-v2").glob("*/evaluations/*/record.json"))
    marker = json.loads(record_path.with_name("warm-session.json").read_text())
    assert marker["status"] == "complete"
    marker["status"] = "pending"
    record_path.with_name("warm-session.json").write_text(json.dumps(marker))
    with pytest.raises(RuntimeError, match="finalization"):
        operatorctl.reference_baseline(run.args, run.root, run.config)
    assert run.state["submissions"] == 1


def test_dataset_epoch_isolates_reference_cache_and_result_files(operatorctl, warm_reference):
    run = warm_reference
    operatorctl.reference_baseline(run.args, run.root, run.config)
    old_result = run.root / "baseline-reference-optimized-geometry-v2-warm-v1.json"
    saved = old_result.read_bytes()
    run.config.update(
        processing_version="geometry-v3", dataset_id="synthetic-v3", conditions_id="synthetic-v3"
    )
    operatorctl.reference_baseline(run.args, run.root, run.config)
    assert run.state["submissions"] == 2
    assert old_result.read_bytes() == saved
    new_result = run.root / "baseline-reference-optimized-geometry-v3-warm-v1.json"
    assert json.loads(new_result.read_text())["dataset_id"] == "synthetic-v3"
    assert list((run.root / "private/state/geometry-v3").glob("*/evaluations/*/record.json"))
    operatorctl.reference_baseline(run.args, run.root, run.config)
    assert run.state["submissions"] == 2


def test_state_root_requires_version_and_bounds_namespace(operatorctl, tmp_path):
    assert operatorctl.state_root(tmp_path, {"processing_version": "geometry-v2"}) == (
        tmp_path / "private/state/geometry-v2"
    )
    for version in (None, "../outside", "/absolute", "", 42):
        with pytest.raises(ValueError, match="processing version"):
            operatorctl.state_root(tmp_path, {"processing_version": version})


def test_sync_workspace_removes_stale_baseline_and_publishes_matching_version(
    operatorctl, tmp_path, monkeypatch
):
    root = tmp_path / "operator"
    config = {
        "root": str(root),
        "mode": "main",
        "max_solutions": 4,
        "finalists": None,
        "output_count": None,
        "services": {"train": "local"},
        "dataset_id": "dataset-v2",
        "conditions_id": "conditions-v2",
        "processing_version": "geometry-v2",
    }
    operatorctl.save(
        root / "baseline-reference.json",
        {
            "dataset_id": "old-dataset",
            "conditions_id": "old-conditions",
        },
    )
    calls = []
    monkeypatch.setattr(
        operatorctl.subprocess,
        "run",
        lambda *args, **kwargs: calls.append(json.loads(kwargs["input"])),
    )
    operatorctl.sync_workspace([], {}, config)
    target = "/workspace/cases/ar-03/campaigns/main-01/baseline-reference.json"
    assert calls[-1][target] is None
    current = {"dataset_id": "dataset-v2", "conditions_id": "conditions-v2"}
    operatorctl.save(root / "baseline-reference-geometry-v2.json", current)
    operatorctl.sync_workspace([], {}, config)
    assert json.loads(calls[-1][target]) == current


@pytest.fixture
def prepared_v2_package(operatorctl, tmp_path, monkeypatch):
    import dataset
    from dataset import storage
    from dataset.config import PROCESSING_VERSION, SPLITS

    prepare = SimpleNamespace(dataset_is_complete=lambda root, seed: True)
    monkeypatch.setattr(dataset, "prepare", prepare, raising=False)
    monkeypatch.setitem(sys.modules, "dataset.prepare", prepare)
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(setNumThreads=lambda count: None))

    spec = importlib.util.spec_from_file_location("runtime_bootstrap", CASE / "deploy/bootstrap.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    resources = tmp_path / "resources"
    root = resources / "data"
    case = tmp_path / "case"
    (case / "dataset").mkdir(parents=True)
    recipe = {"processing_version": PROCESSING_VERSION}
    for split, size in SPLITS.items():
        for manifest in (root / split / "manifest.jsonl", root / f"subsets/{split}-{size}.jsonl"):
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text('{"id":"synthetic-page"}\n')
        recipe[split] = {
            "source_manifest_sha256": storage.sha256_file(root / split / "manifest.jsonl"),
            "manifest_sha256": storage.sha256_file(root / f"subsets/{split}-{size}.jsonl"),
        }
    operatorctl.save(case / "dataset/selection.json", recipe)
    operatorctl.save(
        root / "subsets/arena-subsets-audit.json",
        {
            "processing_version": PROCESSING_VERSION,
        },
    )
    (root / "arena").mkdir()
    (root / "arena/train-100.jsonl").write_text('{"id":"synthetic-page"}\n')
    checked = []
    monkeypatch.setattr(module, "CASE", case)
    monkeypatch.setattr(
        module,
        "exporter",
        lambda: SimpleNamespace(
            existing_audit=lambda audit, manifest, split: checked.append(split)
        ),
    )
    return SimpleNamespace(
        module=module,
        resources=resources,
        root=root,
        case=case,
        checked=checked,
        prepare=prepare,
        recipe=recipe,
    )


def test_bootstrap_reuses_complete_v2_package_without_rebuilding(prepared_v2_package):
    package = prepared_v2_package
    before = {path: path.read_bytes() for path in package.resources.rglob("*") if path.is_file()}
    package.module.prepare_data(package.resources)
    assert package.checked == ["train", "public", "private"]
    assert before == {
        path: path.read_bytes() for path in package.resources.rglob("*") if path.is_file()
    }


@pytest.mark.parametrize("missing", ["source", "export", "selection-version", "audit-version"])
def test_bootstrap_requires_complete_current_package(prepared_v2_package, monkeypatch, missing):
    package = prepared_v2_package
    if missing == "source":
        monkeypatch.setattr(package.prepare, "dataset_is_complete", lambda root, seed: False)
    elif missing == "export":
        (package.root / "arena/train-100.jsonl").unlink()
    elif missing == "selection-version":
        package.recipe.pop("processing_version")
        (package.case / "dataset/selection.json").write_text(json.dumps(package.recipe))
    else:
        (package.root / "subsets/arena-subsets-audit.json").write_text("{}")
    with pytest.raises(ValueError, match="prepared.*ar03-geometry-lossless-v2"):
        package.module.prepare_data(package.resources)


def test_bootstrap_compact_bundle_uses_operator_source_recipe(prepared_v2_package):
    package = prepared_v2_package
    operator_recipe = json.loads((package.case / "dataset/selection.json").read_text())
    # The compact bundle has the same active pages and a smaller source population.
    previous_source = json.loads(json.dumps(operator_recipe))
    for split in ("train", "public", "private"):
        previous_source[split]["source_manifest_sha256"] = "0" * 64
    package.module.prepare_data(package.resources)
    (package.case / "dataset/selection.json").write_text(json.dumps(previous_source))
    (package.root / "selection.json").write_text(json.dumps(operator_recipe))
    package.module.prepare_data(package.resources)
    assert package.checked == ["train", "public", "private"] * 2
    operator_recipe["private"]["manifest_sha256"] = "f" * 64
    (package.root / "selection.json").write_text(json.dumps(operator_recipe))
    with pytest.raises(ValueError, match="repository frozen selection"):
        package.module.prepare_data(package.resources)


def test_baseline_documentation_does_not_change_candidate_digest(operatorctl, source_tree):
    baseline = source_tree / "ways/baseline"
    original = operatorctl.pack_baseline("baseline-reference")
    (baseline / "README.md").write_text("public documentation, not candidate code")
    with_readme = operatorctl.pack_baseline("baseline-reference")
    assert original.digest() == with_readme.digest()
    assert "README.md" not in with_readme.files
