"""Native continuation retains model-free recovery costs and completed answers."""

import base64
import json
import shutil
import sys
from collections import Counter
from uuid import uuid4

import pytest
from evaluator.checkpoints import read_document
from evaluator.reliability import empty_usage
from evaluator.runner import SolveResult
from evaluator.service import Settings, create_app
from evaluator.usage import create_usage
from fastapi.testclient import TestClient


@pytest.fixture
def paused_model_free_run(tmp_path, monkeypatch):
    """Seed a paused native checkpoint with saved answers and an earlier failed attempt."""
    monkeypatch.setattr("evaluator.checkpoints.os.fsync", lambda descriptor: None)
    dataset = tmp_path / "data.jsonl"
    order = ["first", "bad", "last"]
    dataset.write_text("\n".join(
        json.dumps({"id": page, "input": page}) for page in order
    ))
    metric_script = tmp_path / "metric.py"
    metric_script.write_text("print('{\"score\": 1}')\n")
    metric = tmp_path / "metric.json"
    metric.write_text(json.dumps({"kind": "command", "version": "synthetic-v1", "command": {
        "argv": [sys.executable, str(metric_script)], "uses_model": False,
    }}))
    settings = Settings(
        dataset_path=dataset, metric_path=metric, state_dir=tmp_path / "state",
        token="synthetic", runner_image="synthetic-fixed-image", release_id="synthetic-fixed",
        finalists=5, output_count=1, uses_model=False, execution_slots=4,
    )
    body = {"candidates": [{"id": f"S{number:02}", "files": {
        "solve.py": base64.b64encode(f"# frozen candidate {number}\n".encode()).decode(),
    }} for number in range(1, 6)]}
    solves, judges = [], []

    def solve(candidate, task):
        solves.append((candidate.name, task))
        answer = json.dumps({"error": "candidate_process_exit_1"}) if (
            candidate.name == "S01" and task == "bad"
        ) else f"{candidate.name}:{task}"
        return SolveResult(answer, empty_usage(), {
            "first": 2.0, "bad": 4.0, "last": 1.0,
        }[task], str(uuid4()))

    def judge(metric, example, answer, complete, **kwargs):
        judges.append((example.id, answer))
        return {"score": 0.0 if answer.startswith("{") else (
            0.75 if example.id == "first" else 1.0
        )}

    monkeypatch.setattr("evaluator.service.evaluate_answer", judge)
    app = create_app(settings, solve=solve)
    api = TestClient(app, headers={"Authorization": "Bearer synthetic"})
    assert api.post("/v1/evaluations", json=body).status_code == 202
    record_path = next(settings.state_dir.glob("*/record.json"))
    record = json.loads(record_path.read_text())
    assert record["status"] == "complete"
    prepared = {}
    details = record_path.parent / "details"
    for candidate in record["candidates"]:
        identifier = candidate["id"]
        document = read_document(details / f"{identifier}.json")
        prepared[identifier] = {
            "candidate_id": identifier, "examples": document["examples"][:2],
        }
    run_id = str(uuid4())
    failure = {
        "example_id": "bad", "failure": "solver_failure", "error_type": "RunnerError",
        "run_id": run_id, "resources_complete": False,
        "resources": {
            "solver": {"usage": empty_usage(), "wall_seconds": 3.0, "run_id": run_id},
            "judge": {"usage": empty_usage(), "wall_seconds": 0.0},
        },
    }
    prepared["S01"]["interrupted_attempts"] = [failure]
    # Rebuild a partial checkpoint; the native immutable stage store still contains later pages.
    shutil.rmtree(details)
    details.mkdir()
    for identifier, document in prepared.items():
        (details / f"{identifier}.json").write_text(json.dumps(document))
    record["status"] = "paused"
    record["pause"] = {
        "batch_digest": record["batch_digest"], "reason": "synthetic operator recovery",
        "checkpoints": {identifier: {
            "examples": len(document["examples"]),
            "interrupted_attempts": len(document.get("interrupted_attempts", [])),
            "aggregation_complete": False,
        } for identifier, document in prepared.items()},
    }
    record_path.write_text(json.dumps(record))
    solves.clear()
    judges.clear()
    return settings, app, api, body, record_path, prepared, failure, solves, judges


def test_native_resume_keeps_ledgerless_attempt_cost_once_and_reuses_answers(paused_model_free_run):
    settings, app, api, body, record_path, before, failure, solves, judges = paused_model_free_run
    usage = settings.state_dir / "usage"
    assert not list(usage.glob("*.json"))
    original = {path: path.read_bytes() for path in settings.state_dir.rglob("*.json")}
    assert app.state.resume_private("synthetic preflight", check_only=True) == {
        "status": "resume_ready", "saved_answers": 10, "completed_examples": 10,
    }
    assert solves == judges == []
    assert {path: path.read_bytes() for path in settings.state_dir.rglob("*.json")} == original
    assert app.state.resume_private("synthetic continuation") == {"status": "complete"}
    assert Counter(solves) == Counter((f"S{number:02}", "last") for number in range(1, 6))
    assert Counter(judges) == Counter(("last", f"S{number:02}:last") for number in range(1, 6))
    record = json.loads(record_path.read_text())
    for key in ("batch_digest", "candidates", "provenance", "release_id"):
        assert record[key] == json.loads(original[record_path])[key]
    for score in record["scores"]:
        identifier = score["candidate_id"]
        document = read_document(record_path.parent / "details" / f"{identifier}.json")
        assert document["examples"][:2] == before[identifier]["examples"]
        assert [row["example_id"] for row in document["examples"]] == ["first", "bad", "last"]
        assert score["solver_seconds"] == pytest.approx(10.0 if identifier == "S01" else 7.0)
        assert score["solver_tokens"] == score["solver_unreported_attempts"] == 0
        assert score["judge_tokens"] == score["judge_unreported_attempts"] == 0
        assert score["score"] == pytest.approx((0.75 + (0 if identifier == "S01" else 1) + 1) / 3)
        expected_attempts = [failure] if identifier == "S01" else []
        assert document.get("interrupted_attempts", []) == expected_attempts
    saved_solves, saved_judges = solves.copy(), judges.copy()
    assert api.post("/v1/evaluations", json=body).json() == {"status": "complete"}
    with pytest.raises(ValueError, match="failed or paused"):
        app.state.resume_private("do not execute completed answers twice")
    assert solves == saved_solves and judges == saved_judges
    assert not list(usage.glob("*.json"))


@pytest.mark.parametrize("damage", ["noncanonical_id", "model_usage", "model_call",
                                     "open_ledger", "completed_run_collision"])
def test_native_resume_rejects_untrusted_ledgerless_attempt_before_work(
    paused_model_free_run, damage,
):
    settings, app, _, _, record_path, _, _, solves, judges = paused_model_free_run
    details = record_path.parent / "details/S01.json"
    document = read_document(details)
    attempt = document["interrupted_attempts"][0]
    if damage == "noncanonical_id":
        attempt["run_id"] = attempt["resources"]["solver"]["run_id"] = "not-a-canonical-uuid"
    elif damage == "model_usage":
        attempt["resources"]["solver"]["usage"] = {
            **empty_usage(), "total_tokens": 1, "prompt_tokens": 1, "attempts": 1,
        }
    elif damage == "model_call":
        attempt["calls"] = [{"span_type": "LLM", "status": "ERROR"}]
    elif damage == "open_ledger":
        create_usage(settings.state_dir / "usage", attempt["run_id"])
    else:
        attempt["run_id"] = attempt["resources"]["solver"]["run_id"] = document[
            "examples"
        ][0]["resources"]["solver"]["run_id"]
    details.write_text(json.dumps(document))
    before = {path: path.read_bytes() for path in settings.state_dir.rglob("*.json")}
    with pytest.raises((ValueError, RuntimeError)):
        app.state.resume_private("reject damaged recovery", check_only=True)
    assert solves == judges == []
    assert {path: path.read_bytes() for path in settings.state_dir.rglob("*.json")} == before
