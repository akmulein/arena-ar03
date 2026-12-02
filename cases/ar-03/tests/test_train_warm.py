"""Per-evaluation train sessions use synthetic runners and a deterministic metric."""

import base64
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from evaluator.reliability import empty_usage
from evaluator.runner import DockerRunner, HarnessRunner, RunnerError, SolveResult
from evaluator.service import Settings
from evaluator.train import TrainSettings, create_app
from fastapi.testclient import TestClient

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"


@pytest.fixture
def system(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEPLOY))
    security = importlib.import_module("security")
    warm = importlib.import_module("warm_runner")
    monkeypatch.setattr(security, "validate_runner", lambda *a, **k: None)
    sessions = []
    behavior = {"close_error": False, "solve_error": False, "revoked": False}

    class SyntheticWarm(DockerRunner):
        def __init__(self, original):
            super().__init__(**original.configuration())
            self.calls = []
            self.closed = False
            sessions.append(self)

        def __call__(self, candidate, text, *, parameters=None):
            assert not self.closed
            self.calls.append((candidate, text))
            if behavior["solve_error"]:
                raise RunnerError("synthetic solve failed", usage=empty_usage(), wall_seconds=.2)
            return SolveResult("answer", empty_usage(), 1.0)

        def close(self):
            assert not self.closed
            self.closed = True
            if behavior["close_error"]:
                raise RunnerError("synthetic close failed", usage=empty_usage(), wall_seconds=.5)
            return .25

    monkeypatch.setattr(warm, "WarmDockerRunner", SyntheticWarm)

    def gate_state():
        if behavior["revoked"]:
            raise ValueError("revoked")
        return {}

    gate = SimpleNamespace(root=tmp_path, _state=gate_state, revoke=lambda: None)
    original = DockerRunner("synthetic", uses_model=False)
    guarded = security.GuardedHarness(
        HarnessRunner(original, {"program": original}), gate, warm_evaluations=True,
    )
    dataset = tmp_path / "train.jsonl"
    dataset.write_text("\n".join(json.dumps({
        "id": f"p{i}", "input": f"page{i}", "reference": "reference",
    }) for i in range(2)))
    score = tmp_path / "score.py"
    score.write_text('print(\'{"score": 1.0}\')')
    metric = tmp_path / "metric.json"
    metric.write_text(json.dumps({
        "kind": "command", "version": "synthetic", "direction": "maximize",
        "command": {"argv": [sys.executable, str(score)], "uses_model": False},
    }))
    configured = TrainSettings(Settings(
        dataset_path=dataset, metric_path=metric, state_dir=tmp_path / "state",
        token="synthetic", runner_image="synthetic", release_id="synthetic", uses_model=False,
    ), "campaign", "ar03", "dataset", "train-warm-v1", tracking=False)
    client = TestClient(create_app(configured, solve=guarded),
                        headers={"Authorization": "Bearer synthetic"})
    return SimpleNamespace(client=client, sessions=sessions, behavior=behavior,
                           runner=guarded, settings=configured, security=security)


def submit(system, name, ids=None):
    body = {"candidate": {"id": name, "files": {
        "solve.py": base64.b64encode(name.encode()).decode(),
    }}, "example_ids": ids}
    response = system.client.post("/v1/evaluations", json=body)
    assert response.status_code == 202, response.text
    return system.client.get("/v1/evaluations/" + response.json()["evaluation_id"]).json()


def test_each_evaluation_reuses_one_worker_then_destroys_it(system):
    record = submit(system, "one")
    assert record["status"] == "FINISHED"
    assert len(system.sessions) == 1
    assert [text for _, text in system.sessions[0].calls] == ["page0", "page1"]
    assert system.sessions[0].closed
    assert record["evaluation_session_finalized"] is True
    assert record["metrics"]["solver_seconds"] == pytest.approx(2.25)
    another = submit(system, "two")
    assert another["status"] == "FINISHED"
    assert len(system.sessions) == 2
    assert all(session.closed for session in system.sessions)
    # The shared prototype remains unused and cannot run outside an evaluation.
    with pytest.raises(RunnerError, match="evaluation session"):
        system.runner(Path("unused"), "page")


@pytest.mark.parametrize("failure", ["close_error", "solve_error", "revoked"])
def test_failures_close_worker_and_cannot_publish_a_successful_score(system, failure):
    system.behavior[failure] = True
    record = submit(system, "one")
    assert record["status"] == "FAILED"
    assert "score" not in record["metrics"]
    assert len(system.sessions) == 1 and system.sessions[0].closed
    assert record["evaluation_session_finalized"] is (failure != "close_error")
    if failure == "close_error":
        assert record["metrics"]["solver_seconds"] >= 2.5
        assert not record["metrics"]["solver_resources_complete"]


def test_cold_harness_keeps_existing_behavior_and_distinct_provenance(system):
    original = system.runner.default_runner
    cold = system.security.GuardedHarness(HarnessRunner(original, {}), system.runner.gate)
    assert getattr(cold, "evaluation_session", None) is None
    assert cold.provenance()["default"].get("execution_mode") is None
    assert system.runner.provenance()["default"]["execution_mode"] == "warm-program-v1"
    assert cold.provenance()["digest"] != system.runner.provenance()["digest"]


def test_interrupted_cleanup_is_not_recovered_as_finished(system):
    from evaluator.checkpoints import read_document

    record = submit(system, "one")
    path = (system.settings.evaluation.state_dir / "evaluations"
            / record["evaluation_id"] / "record.json")
    data = read_document(path)
    data.update(status="RUNNING", evaluation_session_finalized=False)
    path.write_text(json.dumps(data))
    create_app(system.settings, solve=system.runner)
    recovered = read_document(path)
    assert recovered["status"] == "FAILED"
    assert "score" not in recovered["metrics"]
    assert not recovered["metrics"]["solver_resources_complete"]


def test_real_warm_transport_exits_after_each_scope_including_interrupt(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.syspath_prepend(str(DEPLOY))
    security = importlib.import_module("security")
    warm = importlib.import_module("warm_runner")
    monkeypatch.setattr(security, "validate_runner", lambda *a, **k: None)
    processes = []
    original_popen = subprocess.Popen
    program = (
        "import json,sys\ncount=0\nfor line in sys.stdin:\n"
        " count+=1\n print(json.dumps({'answer':str(count)}),flush=True)\n"
    )

    def start(command, **kwargs):
        assert command[:2] == ["docker", "run"]
        process = original_popen([sys.executable, "-u", "-c", program], **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(warm.subprocess, "Popen", start)
    original = DockerRunner("synthetic", uses_model=False)
    gate = SimpleNamespace(root=tmp_path, _state=lambda: {}, revoke=lambda: None)
    runner = security.GuardedHarness(HarnessRunner(original, {}), gate, warm_evaluations=True)
    with runner.evaluation_session() as first:
        assert first(tmp_path, "one").answer == "1"
        assert first(tmp_path, "two").answer == "2"
    assert len(processes) == 1 and processes[0].poll() == 0
    with runner.evaluation_session() as second:
        assert second(tmp_path, "three").answer == "1"
    assert len(processes) == 2 and processes[1].poll() == 0
    with pytest.raises(KeyboardInterrupt):
        with runner.evaluation_session() as interrupted:
            assert interrupted(tmp_path, "four").answer == "1"
            raise KeyboardInterrupt("synthetic cancellation")
    assert len(processes) == 3 and all(process.poll() == 0 for process in processes)


def test_cached_evaluation_keeps_teardown_cost_once_without_starting_a_worker(system):
    first = submit(system, "one")
    response = system.client.post("/v1/evaluations", json={
        "candidate": {"id": "one", "files": {
            "solve.py": base64.b64encode(b"one").decode(),
        }}, "example_ids": None,
    })
    assert response.status_code == 200
    assert response.json()["evaluation_id"] == first["evaluation_id"]
    again = system.client.get("/v1/evaluations/" + first["evaluation_id"]).json()
    assert again["metrics"] == first["metrics"]
    assert len(system.sessions) == 1 and system.sessions[0].closed
