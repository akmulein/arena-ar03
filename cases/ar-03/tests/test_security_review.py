"""Synthetic admission and isolation regressions; no model execution."""

import importlib
import json
import os
import threading
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi import HTTPException

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"


@pytest.fixture
def security(monkeypatch):
    monkeypatch.syspath_prepend(str(DEPLOY))
    monkeypatch.delenv("AR03_BOOT_FINGERPRINT", raising=False)
    return importlib.import_module("security")


@pytest.fixture
def trusted_tree(tmp_path, security, monkeypatch):
    repo = tmp_path / "arena"
    deploy = repo / "cases/ar-03/deploy"
    for name in (
        "cases/ar-03/deploy/security.py",
        "cases/ar-03/monitor.py",
        "cases/ar-03/operator_artifacts.py",
        "evaluator/runner.py",
        "evaluator/execution.py",
        "runner/main.py",
        "pyproject.toml",
        "uv.lock",
    ):
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# original trusted source\n")
    root = tmp_path / "operator/runs/test"
    (root / "private/metric").mkdir(parents=True)
    (root / "private/metric/score.py").write_text("# frozen metric\n")
    (root / "config.json").write_text('{"services":{"train":"local"}}\n')
    monkeypatch.setattr(security, "DEPLOY", deploy)
    return root, deploy / "security.py"


def test_changed_config_requires_restart_even_after_restore(security, trusted_tree):
    root, _ = trusted_tree
    gate = security.SafetyGate(root)
    path = root / "config.json"
    original, metadata = path.read_bytes(), path.stat()
    path.write_bytes(original + b" ")
    with pytest.raises(HTTPException, match="restart required"):
        gate.verify()
    path.write_bytes(original)
    os.utime(path, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
    with pytest.raises(HTTPException, match="restart required"):
        gate.verify()


def test_changed_trusted_code_cannot_be_reverified(security, trusted_tree):
    root, source = trusted_tree
    gate = security.SafetyGate(root)
    source.write_text("# changed trusted source\n")
    with pytest.raises(HTTPException, match="restart required"):
        gate.verify()


def test_new_control_cannot_authorize_old_backend(security, trusted_tree):
    root, source = trusted_tree
    original = security.SafetyGate(root)
    source.write_text("# newer operator source\n")
    replacement = security.SafetyGate(root)
    (root / "private/processes.json").write_text(
        json.dumps(
            [
                {
                    "role": "train",
                    "pid": 123,
                    "started_at": "old-process",
                    "startup_fingerprint": original.startup_fingerprint,
                }
            ]
        )
    )
    with pytest.raises(HTTPException, match="restart required"):
        replacement.verify()


def test_container_restart_changes_identity_without_changing_id(security):
    row = {
        "Id": "same-id",
        "Image": "same-image",
        "Config": {},
        "HostConfig": {},
        "NetworkSettings": {"Networks": {}},
        "Mounts": [],
        "State": {"StartedAt": "first"},
    }
    first = security.digest(security.runtime_signature(row))
    row["State"]["StartedAt"] = "second"
    assert first != security.digest(security.runtime_signature(row))


def test_pid_reuse_with_different_start_time_is_rejected(security, trusted_tree, monkeypatch):
    root, _ = trusted_tree
    (root / "private/processes.json").write_text(
        json.dumps(
            [
                {
                    "role": "train",
                    "pid": 123,
                    "started_at": "first",
                    "startup_fingerprint": "same-code",
                }
            ]
        )
    )
    monkeypatch.setattr(
        security,
        "process_started_at",
        lambda pid: "second",
    )
    with pytest.raises(ValueError, match="start time"):
        security.operator_processes(root, "same-code")


@pytest.fixture
def model_assets(tmp_path, security):
    root = tmp_path / "runner-assets"
    for name in security.APPROVED_MODEL_FILES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic model placeholder")
    return root


def test_approved_eight_model_files_use_tiny_ocr(security, model_assets):
    assert len(security.APPROVED_MODEL_FILES) == 8
    assert "models/PP-OCRv6_tiny_rec/inference.pdiparams" in security.APPROVED_MODEL_FILES
    assert not any("PP-OCRv6_small_rec" in name for name in security.APPROVED_MODEL_FILES)
    security.validate_assets(model_assets)


def test_extra_asset_file_blocks_validation(security, model_assets):
    (model_assets / "models/notes.txt").write_text("unexpected")
    with pytest.raises(ValueError, match="approved model files"):
        security.validate_assets(model_assets)


def test_missing_asset_file_blocks_validation(security, model_assets):
    (model_assets / sorted(security.APPROVED_MODEL_FILES)[0]).unlink()
    with pytest.raises(ValueError, match="approved model files"):
        security.validate_assets(model_assets)


def test_warm_runner_requires_explicit_profile_and_preserves_limits(
    security, model_assets, monkeypatch
):
    from evaluator.runner import DockerRunner, RunnerError
    from warm_runner import WarmDockerRunner

    monkeypatch.setattr(security, "image_pins", lambda root: {"runner": "synthetic"})
    original = DockerRunner(
        image="synthetic", uses_model=False, assets_dir=model_assets,
        memory="6g", cpus="6", tmpfs_size="512m",
    )
    warm = WarmDockerRunner(original)
    with pytest.raises(RunnerError, match="unsafe"):
        security.validate_runner(warm)
    security.validate_runner(warm, allow_warm=True)
    security.validate_runner(replace(original, cpus="2", memory="2g"))
    security.validate_runner(original, warm_profile=True)
    with pytest.raises(RunnerError, match="unsafe"):
        security.validate_runner(WarmDockerRunner(replace(original, cpus="4")), allow_warm=True)


@pytest.fixture
def admission(security, trusted_tree, monkeypatch):
    root, _ = trusted_tree
    gate = security.SafetyGate(root)
    calls = []
    current = {"fingerprint": "verified-instance"}

    def snapshot(*, full=True):
        calls.append(full)
        return current["fingerprint"], {}

    monkeypatch.setattr(gate, "snapshot", snapshot)
    monkeypatch.setattr(security, "owned_runners", lambda root: [])
    security.atomic_json(gate.admission, {
        "startup_fingerprint": gate.startup_fingerprint,
        "fingerprint": current["fingerprint"], "authorized": False,
    })
    return gate, current, calls


def test_single_admission_requires_operator_and_allows_results_after_pause(admission):
    gate, _, calls = admission
    with pytest.raises(HTTPException, match="not authorized"):
        gate.require_permission()
    with pytest.raises(HTTPException, match="not authorized"):
        gate.require_permission(full=False, allow_paused=True)
    gate.authorize("synthetic operator command")
    assert gate.status() == {"verified": True, "authorized": True}
    gate.pause()
    assert gate.status() == {"verified": True, "authorized": False}
    gate.require_permission(full=False, allow_paused=True)
    assert True in calls and False in calls


def test_status_during_verification_returns_closed_without_waiting(admission):
    gate, _, _ = admission
    completed = threading.Event()
    result = []

    def probe_status():
        result.append(gate.status())
        completed.set()

    with gate.lock:
        probe = threading.Thread(target=probe_status, daemon=True)
        probe.start()
        responded = completed.wait(1)
    probe.join(timeout=1)
    assert responded, "verification probe must not wait for the verification lock"
    assert result == [{"verified": False, "authorized": False}]


def test_light_monitor_revokes_changes_and_rejects_publication(admission):
    gate, current, calls = admission
    gate.authorize("synthetic operator command")
    calls.clear()
    current["fingerprint"] = "restarted-component"
    gate.refresh()
    assert calls == [False]
    assert not gate.admission.exists()
    with pytest.raises(HTTPException, match="verification required"):
        gate.require_permission(full=False, allow_paused=True)


def test_invalid_admission_and_monitor_error_fail_closed(admission, monkeypatch):
    gate, _, _ = admission
    gate.admission.write_text("not json")
    assert gate.status() == {"verified": False, "authorized": False}
    assert not gate.admission.exists()
    gate.admission.parent.mkdir(parents=True, exist_ok=True)
    gate.admission.write_text('{"authorized": true}')
    monkeypatch.setattr(gate, "snapshot", lambda **kwargs: (_ for _ in ()).throw(OSError()))
    gate.refresh()
    assert not gate.admission.exists()


def test_pages_never_run_full_infrastructure_checks(security, admission, tmp_path, monkeypatch):
    from evaluator.reliability import empty_usage
    from evaluator.runner import DockerRunner, HarnessRunner, RunnerError, SolveResult

    gate, _, calls = admission
    gate.authorize("synthetic operator command")
    calls.clear()
    monkeypatch.setattr(security, "validate_runner", lambda *args, **kwargs: None)
    monkeypatch.setattr(DockerRunner, "__call__", lambda *args, **kwargs: SolveResult(
        "synthetic answer", empty_usage(), 0.1,
    ))
    original = HarnessRunner(DockerRunner(image="synthetic", uses_model=False), {})
    runner = security.GuardedHarness(original, gate)
    for _ in range(2):
        assert runner(tmp_path, "synthetic input").answer == "synthetic answer"
    assert calls == []
    gate.revoke()
    with pytest.raises(RunnerError, match="verification required"):
        runner(tmp_path, "synthetic input")


def test_backend_admission_runs_full_check_before_evaluation(security, admission):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    gate, current, calls = admission
    gate.authorize("synthetic operator command")
    app = FastAPI()
    started = []

    @app.post("/v1/evaluations")
    def evaluate():
        started.append(True)
        return {"status": "accepted"}

    calls.clear()
    with TestClient(security.GuardedService(app, gate)) as client:
        assert client.post("/v1/evaluations").status_code == 200
        assert calls == [True]
        current["fingerprint"] = "changed"
        assert client.post("/v1/evaluations").status_code == 423
        assert len(started) == 1
