"""Synthetic transport checks for a persistent program; no Docker or model calls."""

import importlib
import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from evaluator.reliability import empty_usage
from evaluator.runner import DockerRunner, RunnerError

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"


@pytest.fixture
def warm(monkeypatch):
    monkeypatch.syspath_prepend(str(DEPLOY))
    return importlib.import_module("warm_runner")


def fake_docker(monkeypatch, warm, program, *, started=None):
    commands, removals = [], []
    real_popen = subprocess.Popen

    def start(command, **kwargs):
        commands.append(command)
        process = real_popen([sys.executable, "-u", "-c", program], **kwargs)
        if started is not None:
            started.set()
        return process

    def remove(command, **kwargs):
        removals.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(warm.subprocess, "Popen", start)
    monkeypatch.setattr(warm.subprocess, "run", remove)
    return commands, removals


def original(tmp_path, **kwargs):
    assets = tmp_path / "assets"
    assets.mkdir(exist_ok=True)
    return DockerRunner(
        "synthetic-image", assets_dir=assets, uses_model=False,
        memory="6g", cpus="2", tmpfs_size="512m", **kwargs,
    )


def test_one_hardened_worker_reuses_process_without_replaying_answers(tmp_path, monkeypatch, warm):
    program = (
        "import json,sys\n"
        "count=0\n"
        "for line in sys.stdin:\n"
        " count+=1\n"
        " task=json.loads(line)\n"
        " print(json.dumps({'answer':json.dumps([count, task['input']])}),flush=True)\n"
    )
    commands, removals = fake_docker(monkeypatch, warm, program)
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    runner = warm.WarmDockerRunner(original(tmp_path))
    first = runner(candidate, "first\nстрока")
    second = runner(candidate, "second")
    assert json.loads(first.answer) == [1, "first\nстрока"]
    assert json.loads(second.answer) == [2, "second"]
    assert first.usage == second.usage == empty_usage()
    assert first.run_id != second.run_id
    assert first.wall_seconds > 0 and second.wall_seconds > 0
    assert runner.configuration()["execution_mode"] == "warm-program-v1"
    assert len(commands) == 1
    command = commands[0]
    for flag in ("--rm", "--interactive", "--init", "--read-only"):
        assert flag in command
    for flag, value in (("--user", "10001:10001"), ("--cap-drop", "ALL"),
                        ("--network", "none"), ("--cpus", "2"), ("--memory", "6g"),
                        ("--security-opt", "no-new-privileges"), ("--entrypoint", "python")):
        assert command[command.index(flag) + 1] == value
    assert command[-5:] == ["synthetic-image", "-I", "-u", "/candidate/solve.py", "--serve"]
    assert any("dst=/candidate,readonly" in value for value in command)
    assert any("dst=/assets,readonly" in value for value in command)
    assert runner.close() >= 0
    assert runner.close() == 0
    assert not removals
    with pytest.raises(RunnerError, match="closed"):
        runner(candidate, "third")


def test_stage_timings_stay_separate_from_metric_answer_and_follow_run_id(
    tmp_path, monkeypatch, warm
):
    fake_docker(monkeypatch, warm, (
        "import json,sys\n"
        "count=0\n"
        "for line in sys.stdin:\n"
        " count+=1\n"
        " print(json.dumps({'answer':'unchanged','timings':{'ocr':count/4}}),flush=True)\n"
    ))
    usage = tmp_path / "usage"
    runner = warm.WarmDockerRunner(original(tmp_path, usage_dir=usage))
    try:
        first = runner(tmp_path, "one")
        second = runner(tmp_path, "two")
    finally:
        runner.close()
    assert first.answer == second.answer == "unchanged"
    assert json.loads((usage / "timings" / f"{first.run_id}.json").read_text()) == {"ocr": 0.25}
    assert json.loads((usage / "timings" / f"{second.run_id}.json").read_text()) == {"ocr": 0.5}


@pytest.mark.parametrize("program", [
    "import sys; sys.stdin.readline(); raise SystemExit(3)",
    "import sys; sys.stdin.readline(); print('not-json',flush=True)",
    "import sys; sys.stdin.readline(); print('{\"answer\":\"x\"}\\nextra',flush=True)",
    "import sys; sys.stdin.readline(); print('x'*1048577,flush=True)",
    "import sys,time; sys.stdin.readline(); time.sleep(2)",
])
def test_bad_response_closes_session_without_retry(tmp_path, monkeypatch, warm, program):
    commands, removals = fake_docker(monkeypatch, warm, program)
    runner = warm.WarmDockerRunner(original(tmp_path, timeout=0.4))
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    with pytest.raises(RunnerError) as caught:
        runner(candidate, "only attempt")
    assert caught.value.usage == empty_usage()
    assert caught.value.wall_seconds is not None and caught.value.wall_seconds >= 0
    assert len(commands) == 1
    assert removals
    assert runner.close() == 0


@pytest.mark.parametrize("change", ["candidate", "parameters"])
def test_worker_cannot_switch_snapshot_or_parameters(tmp_path, monkeypatch, warm, change):
    program = (
        "import sys\n"
        "for line in sys.stdin: print('{\"answer\":\"ok\"}',flush=True)\n"
    )
    commands, _ = fake_docker(monkeypatch, warm, program)
    runner = warm.WarmDockerRunner(original(tmp_path))
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    runner(candidate, "one")
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(RunnerError, match="session"):
        runner(other if change == "candidate" else candidate, "two",
               parameters={"changed": True} if change == "parameters" else None)
    assert len(commands) == 1
    assert runner.close() == 0


def test_oversized_input_is_rejected_before_start(tmp_path, monkeypatch, warm):
    commands, _ = fake_docker(monkeypatch, warm, "raise AssertionError('must not run')")
    runner = warm.WarmDockerRunner(original(tmp_path))
    with pytest.raises(RunnerError, match="input limit"):
        runner(tmp_path, "x" * (8 * 1024 * 1024))
    assert commands == []


@pytest.mark.parametrize("kwargs", [{"uses_model": True}, {"supports_build": True}])
def test_model_and_build_runners_cannot_enter_warm_mode(warm, kwargs):
    with pytest.raises(ValueError, match="model-free"):
        warm.WarmDockerRunner(DockerRunner("synthetic-image", **kwargs))


def test_close_cancels_inflight_request_without_waiting_for_inference_timeout(
    tmp_path, monkeypatch, warm
):
    started = threading.Event()
    program = "import sys,time; sys.stdin.readline(); time.sleep(30)"
    _, removals = fake_docker(monkeypatch, warm, program, started=started)
    runner = warm.WarmDockerRunner(original(tmp_path, timeout=10))
    errors = []

    def run():
        try:
            runner(tmp_path, "one")
        except RunnerError as error:
            errors.append(error)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    assert started.wait(2)
    assert runner.close() >= 0
    worker.join(2)
    assert not worker.is_alive()
    assert len(errors) == 1
    assert removals
    assert runner.close() == 0


def test_close_during_process_creation_cannot_leave_a_late_worker(tmp_path, monkeypatch, warm):
    entered, release = threading.Event(), threading.Event()
    commands, removals = fake_docker(
        monkeypatch, warm, "import sys,time; sys.stdin.readline(); time.sleep(30)"
    )
    start = warm.subprocess.Popen

    def delayed_start(*args, **kwargs):
        entered.set()
        assert release.wait(2)
        return start(*args, **kwargs)

    monkeypatch.setattr(warm.subprocess, "Popen", delayed_start)
    runner = warm.WarmDockerRunner(original(tmp_path, timeout=10))
    errors = []

    def run():
        try:
            runner(tmp_path, "one")
        except RunnerError as error:
            errors.append(error)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    assert entered.wait(2)
    assert runner.close() == 0
    release.set()
    worker.join(2)
    assert not worker.is_alive()
    assert len(errors) == 1 and "closed" in str(errors[0])
    assert len(commands) == 1 and removals
