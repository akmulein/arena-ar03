"""Private baseline reference is separate from the frozen finalist evaluation."""

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from evaluator import service
from evaluator.checkpoints import read_document
from evaluator.reliability import empty_usage
from evaluator.runner import DockerRunner, HarnessRunner, RunnerError, SolveResult
from evaluator.search import Journal
from evaluator.service import Settings
from fastapi import HTTPException

CASE = Path(__file__).resolve().parents[1]


@pytest.fixture
def private_reference(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CASE / "deploy"))
    spec = importlib.util.spec_from_file_location(
        "private_reference_operatorctl", CASE / "deploy/operatorctl.py",
    )
    operator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(operator)
    import security

    root, case = tmp_path / "operator", tmp_path / "synthetic-case"
    baseline = case / "ways/baseline"
    baseline.mkdir(parents=True)
    frozen_script = b"# original synthetic baseline; never executed\n"
    (baseline / "solve.py").write_bytes(frozen_script)
    monkeypatch.setattr(operator, "CASE", case)
    config = {
        "campaign_id": "main-01", "dataset_id": "synthetic-fixed-dataset",
        "conditions_id": "synthetic-fixed-conditions", "processing_version": "geometry-v2",
        "resource_profile": "synthetic-cold-profile", "split_sizes": {"private": 3},
        "finalists": 5, "output_count": 1, "max_solutions": 15,
        "evaluation_ids": ["train-page-that-must-not-be-used"],
    }
    original_state = operator.state_root(root, config) / "private-cold-v1"
    final_record = original_state / "frozen-dataset/record.json"
    final_record.parent.mkdir(parents=True)
    final_record.write_text(json.dumps({
        "status": "complete", "batch_digest": "f" * 64,
        "candidates": [{"id": f"S{number:02}"} for number in range(1, 6)],
        "scores": [{"candidate_id": "S01", "score": 0.5}], "winners": ["S01"],
    }))
    final_details = final_record.parent / "details/S01.json"
    final_details.parent.mkdir()
    final_details.write_text('{"candidate_id":"S01","examples":[]}')
    finalists = root / "private/finalists.json"
    finalists.write_text('{"synthetic":"frozen finalist selection"}')
    journal_path = root / "search/search.sqlite3"
    Journal.create(journal_path, max_solutions=15)
    with sqlite3.connect(journal_path) as connection:
        connection.execute("UPDATE campaign SET finalization = ?", (json.dumps({
            "batch_digest": "f" * 64, "finalized_at": "2026-01-01T00:00:00+00:00",
        }),))
    preserved = {path: path.read_bytes() for path in (
        final_record, final_details, finalists, journal_path,
    )}
    dataset = root / "private/data/private.jsonl"
    dataset.parent.mkdir()
    dataset.write_text("\n".join(json.dumps({
        "id": f"page-{number}", "input": f"synthetic-page-{number}",
    }) for number in range(3)))
    metric = root / "private/metric.json"
    script = root / "private/synthetic_metric.py"
    script.write_text(
        "import json, sys\n"
        "payload = json.load(sys.stdin)\n"
        "answer = json.loads(payload['answer'])\n"
        "print(json.dumps({'score': 0.0 if answer.get('error') else 1.0}))\n"
    )
    metric.write_text(json.dumps({"kind": "command", "version": "synthetic-v1", "command": {
        "argv": [sys.executable, str(script)], "uses_model": False,
    }}))
    slots = root / "private/slots"
    slots.mkdir()
    for number in range(4):
        (slots / f"slot-{number}.lock").touch()
    configured = Settings(
        dataset_path=dataset, metric_path=metric, state_dir=original_state,
        token="synthetic-private", runner_image="synthetic-pinned-image",
        release_id=config["conditions_id"] + "-private-cold-v1", uses_model=False,
        finalists=5, output_count=1, execution_slots=4, slot_dir=slots,
        runner_cpus="2", runner_memory="2g", runner_tmpfs_size="512m", runner_timeout=600,
        search_mode="campaign", search_journal=journal_path, search_max_solutions=15,
    )
    requested, made, solved, judged, gates, guarded = [], [], [], [], [], []
    evaluate_answer = service.evaluate_answer

    def judge(*args, **kwargs):
        judged.append(args[1].id)
        return evaluate_answer(*args, **kwargs)

    def settings(run_root, split, run_config):
        assert run_root == root and run_config == config
        requested.append(split)
        return configured

    def make_runner(selected, usage_dir):
        made.append(selected)
        runner = DockerRunner(
            image=selected.runner_image, uses_model=False, cpus=selected.runner_cpus,
            memory=selected.runner_memory, usage_dir=usage_dir,
        )
        return HarnessRunner(runner, {"ar03-program": runner})

    class Gate:
        def __init__(self, run_root, *, loaded_config):
            assert run_root == root and loaded_config == config
            self.root = run_root
            gates.append(self)

        def require_live(self):
            return {"authorized": False}

        def _state(self):
            return {"authorized": False}

        def revoke(self):
            pytest.fail("synthetic admission must remain valid")

    original_guard = security.GuardedHarness

    def guarded_runner(original, gate, **kwargs):
        guarded.append(kwargs)
        return original_guard(original, gate, **kwargs)

    def solve(self, candidate, task, *, parameters=None):
        assert (candidate / "solve.py").read_bytes() == frozen_script
        solved.append((candidate.name, task))
        if task == "synthetic-page-1":
            raise RunnerError("synthetic candidate crash", usage=empty_usage(),
                              wall_seconds=0.25, run_id=str(uuid4()), exit_code=1)
        return SolveResult(json.dumps({"prediction": "synthetic"}), empty_usage(),
                           0.25, str(uuid4()))

    monkeypatch.setattr(operator, "settings", settings)
    monkeypatch.setattr(operator, "make_runner", make_runner)
    monkeypatch.setattr(operator, "configure_docker", lambda private: None)
    monkeypatch.setattr(operator, "operator_monitor", lambda: SimpleNamespace(
        _bar=lambda completed, total: "[synthetic]",
        _closed_counters=lambda path, total: (0, False, None, None),
    ))
    monkeypatch.setattr(operator, "Journal", lambda *args, **kwargs: pytest.fail(
        "baseline reference must not access the campaign journal",
    ))
    monkeypatch.setattr(security, "SafetyGate", Gate)
    monkeypatch.setattr(security, "validate_runner", lambda *args, **kwargs: None)
    monkeypatch.setattr(security, "GuardedHarness", guarded_runner)
    monkeypatch.setattr(DockerRunner, "__call__", solve)
    monkeypatch.setattr(service, "evaluate_answer", judge)
    args = SimpleNamespace(
        reference_split="private", reference_mode="cold", reference_count=None,
        reference_name="private-fixed", source_ref="synthetic human baseline instruction",
    )
    return SimpleNamespace(
        operator=operator, root=root, config=config, args=args, configured=configured,
        preserved=preserved, solved=solved, judged=judged, requested=requested, made=made,
        gates=gates, guarded=guarded, baseline=baseline,
    )


def test_private_baseline_uses_all_pages_separate_state_and_cached_answers(private_reference):
    run = private_reference
    run.operator.reference_baseline(run.args, run.root, run.config)
    state_id = run.operator.reference_state_name(
        run.args.reference_name, "cold", run.config,
    ) + "-private-cold-v1"
    state = run.operator.state_root(run.root, run.config) / state_id
    result_path = run.root / "private" / f"{state_id}.json"
    result = json.loads(result_path.read_text())
    assert result["status"] == "complete"
    assert result["split"] == "private" and result["pages"] == 3
    assert result["counts_toward_proposal_budget"] is False
    assert result["source_ref"] == run.args.source_ref
    assert result["metrics"]["score"] == pytest.approx(2 / 3)
    assert result["metrics"]["solver_seconds"] == pytest.approx(0.75)
    assert result["metrics"]["solver_tokens"] == result["metrics"]["judge_tokens"] == 0
    assert run.requested == ["private"]
    assert len(run.made) == len(run.gates) == 1
    configured = run.made[0]
    assert configured.state_dir == state and state.is_relative_to(run.root / "private")
    assert configured.dataset_path == run.configured.dataset_path
    assert configured.finalists == configured.output_count == 1
    assert configured.execution_slots == 4
    assert configured.runner_cpus == "2" and configured.runner_memory == "2g"
    assert configured.runner_timeout == run.configured.runner_timeout
    assert configured.runner_tmpfs_size == run.configured.runner_tmpfs_size
    assert configured.release_id == run.configured.release_id + "-baseline-reference"
    assert configured.search_mode == "standalone"
    assert configured.search_journal is configured.search_max_solutions is None
    assert configured.search_stop_path is None
    assert run.guarded == [{"zero_candidate_errors": True}]
    assert sorted(run.solved) == [
        ("baseline-reference", f"synthetic-page-{number}") for number in range(3)
    ]
    assert sorted(run.judged) == [f"page-{number}" for number in range(3)]
    record_path = next(state.glob("*/record.json"))
    record = json.loads(record_path.read_text())
    assert record["status"] == "complete" and len(record["candidates"]) == 1
    candidate = record["candidates"][0]
    assert candidate["id"] == "baseline-reference"
    detail = read_document(record_path.parent / "details/baseline-reference.json")
    assert [row["example_id"] for row in detail["examples"]] == [
        f"page-{number}" for number in range(3)
    ]
    assert detail["examples"][1]["score"] == 0
    assert json.loads(detail["examples"][1]["answer"])["error"] == "candidate_process_exit_1"
    assert {path: path.read_bytes() for path in run.preserved} == run.preserved
    assert not (run.root / result_path.name).exists()
    assert not (run.baseline.parents[1] / "campaigns").exists()
    saved_solves = run.solved.copy()
    saved_judges = run.judged.copy()
    frozen_records = {path: path.read_bytes() for path in state.rglob("*.json")}
    run.operator.reference_baseline(run.args, run.root, run.config)
    assert run.solved == saved_solves and run.judged == saved_judges
    assert {path: path.read_bytes() for path in state.rglob("*.json")} == frozen_records
    assert {path: path.read_bytes() for path in run.preserved} == run.preserved


@pytest.mark.parametrize("override", [
    {"reference_mode": "warm"}, {"reference_mode": "invalid"},
    {"reference_count": 0}, {"reference_count": 1}, {"reference_count": -1},
    {"reference_count": False}, {"source_ref": None}, {"source_ref": ""},
])
def test_private_baseline_rejects_unapproved_or_partial_run_before_runner(
    private_reference, monkeypatch, override,
):
    run = private_reference
    args = SimpleNamespace(**{**vars(run.args), **override})
    monkeypatch.setattr(run.operator, "configure_docker", lambda *args: pytest.fail(
        "invalid private reference must be rejected before Docker configuration",
    ))
    with pytest.raises(ValueError):
        run.operator.reference_baseline(args, run.root, run.config)
    assert run.made == run.solved == run.gates == []
    assert {path: path.read_bytes() for path in run.preserved} == run.preserved


def test_changed_baseline_cannot_replace_cached_reference(private_reference):
    run = private_reference
    result = run.operator.reference_baseline(run.args, run.root, run.config)
    record_path = Path(result["record"])
    before = {path: path.read_bytes() for path in record_path.parent.rglob("*.json")}
    saved_solves, saved_judges = run.solved.copy(), run.judged.copy()
    (run.baseline / "solve.py").write_text("# different baseline; must not replace original\n")
    with pytest.raises(HTTPException) as rejected:
        run.operator.reference_baseline(run.args, run.root, run.config)
    assert rejected.value.status_code == 409
    assert run.solved == saved_solves and run.judged == saved_judges
    assert {path: path.read_bytes() for path in record_path.parent.rglob("*.json")} == before


def test_monitor_load_failure_does_not_start_private_reference(private_reference, monkeypatch):
    run = private_reference

    def fail_monitor():
        raise OSError("synthetic monitor unavailable")

    monkeypatch.setattr(run.operator, "operator_monitor", fail_monitor)
    with pytest.raises(OSError, match="synthetic monitor unavailable"):
        run.operator.reference_baseline(run.args, run.root, run.config)
    assert run.solved == run.judged == []
    assert {path: path.read_bytes() for path in run.preserved} == run.preserved
