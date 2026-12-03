"""Private candidate crashes use the unchanged metric; infrastructure stays fail-closed."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
from evaluator.reliability import empty_usage
from evaluator.runner import DockerRunner, HarnessRunner, RunnerError

CASE = Path(__file__).resolve().parents[1]


@pytest.fixture
def security(monkeypatch):
    monkeypatch.syspath_prepend(str(CASE / "deploy"))
    spec = importlib.util.spec_from_file_location("zero_security", CASE / "deploy/security.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "validate_runner", lambda *args, **kwargs: None)
    return module


@pytest.mark.parametrize(("exit_code", "zero"), [(1, True), (125, False), (None, False)])
def test_only_measured_program_exit_is_zeroed(security, monkeypatch, tmp_path, exit_code, zero):
    error = RunnerError("runner failed", usage=empty_usage(), wall_seconds=2.5,
                        run_id="00000000-0000-0000-0000-000000000001", exit_code=exit_code)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(DockerRunner, "__call__", fail)
    gate = SimpleNamespace(root=tmp_path, _state=lambda: {}, revoke=lambda: None)
    original = HarnessRunner(DockerRunner("synthetic", uses_model=False), {})
    wrapped = security.GuardedHarness(original, gate, zero_candidate_errors=True)
    if not zero:
        with pytest.raises(RunnerError) as raised:
            wrapped(tmp_path, "task")
        assert raised.value is error
        return
    result = wrapped(tmp_path, "task")
    assert result.wall_seconds == 2.5 and result.usage == empty_usage()
    assert result.run_id == error.run_id
    spec = importlib.util.spec_from_file_location("zero_metric", CASE / "metric/score.py")
    metric = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metric)
    measured = metric.evaluate_payload({"example": {"reference": '{"tables":[]}'},
                                       "answer": result.answer})
    assert measured["score"] == 0
    assert measured["statistics"]["recognition_error"] is True
    assert measured["statistics"]["quality"]["valid"] is False


def test_unmeasured_failure_and_revocation_are_not_zeroed(security, monkeypatch, tmp_path):
    error = RunnerError("runner failed", exit_code=1)
    monkeypatch.setattr(DockerRunner, "__call__", lambda *a, **k: (_ for _ in ()).throw(error))
    gate = SimpleNamespace(root=tmp_path, _state=lambda: {}, revoke=lambda: None)
    original = HarnessRunner(DockerRunner("synthetic", uses_model=False), {})
    wrapped = security.GuardedHarness(original, gate, zero_candidate_errors=True)
    with pytest.raises(RunnerError) as raised:
        wrapped(tmp_path, "task")
    assert raised.value is error
    gate._state = lambda: (_ for _ in ()).throw(ValueError("revoked"))
    with pytest.raises(RunnerError, match="security verification required"):
        wrapped(tmp_path, "task")
