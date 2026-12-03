"""The defense skill uses S08 and checks actual output, not an agent's assertion."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "case"
SKILL = ROOT / "skill"


@pytest.fixture
def skill():
    path = SKILL / "scripts/recognize.py"
    spec = importlib.util.spec_from_file_location("ar03_table_skill", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def answer():
    return {"prediction": {"tables": [{
        "bbox": [0, 0, 10, 10], "rows": 1, "cols": 1,
        "cells": [{"r0": 0, "r1": 0, "c0": 0, "c1": 0, "text": "42"}],
    }]}, "detections": [], "error": None}


def test_skill_invokes_frozen_s08_and_persists_its_actual_answer(skill, tmp_path):
    image, output = tmp_path / "page.webp", tmp_path / "result.json"
    image.write_bytes(b"synthetic image bytes")
    calls = []

    def runner(candidate, task, *, parameters):
        calls.append((candidate, json.loads(task), parameters))
        return SimpleNamespace(answer=json.dumps(answer()), wall_seconds=1.25)

    result = skill.recognize(image, output, runner=runner)
    assert calls == [(CASE / "ways/S08", {
        "version": "ar03-page-v1", "image_base64": "c3ludGhldGljIGltYWdlIGJ5dGVz",
    }, {})]
    assert json.loads(output.read_text()) == answer()
    assert result["tables"] == 1 and result["runner_seconds"] == 1.25


@pytest.mark.parametrize("change", ["error", "overlap", "hole", "empty"])
def test_verifier_rejects_failed_or_broken_table_results(skill, change):
    value = answer()
    table = value["prediction"]["tables"][0]
    if change == "error":
        value["error"] = "recognizer failed"
    elif change == "overlap":
        table["cells"] *= 2
    elif change == "hole":
        table["cols"] = 2
    else:
        value["prediction"]["tables"] = []
    with pytest.raises(ValueError):
        skill.check_answer(value, require_tables=True)


def test_verifier_uses_existing_metric_and_real_reference(skill):
    value = answer()
    reference = json.dumps(value["prediction"])
    measured = skill.verify(value, reference=reference)
    assert measured["valid"] is True and measured["tables"] == 1
    assert measured["teds"] == 1.0
    value["prediction"]["tables"][0]["cells"][0]["text"] = "wrong"
    assert skill.verify(value, reference=reference)["teds"] < 1.0


def test_oversized_input_does_not_reach_runner(skill, tmp_path):
    image = tmp_path / "too-big.webp"
    image.write_bytes(b"x" * 400_000)
    with pytest.raises(ValueError, match="input"):
        skill.recognize(image, tmp_path / "result.json", runner=lambda *a, **k: pytest.fail())


def test_failed_candidate_cannot_create_verified_artifact(skill, tmp_path):
    image, output = tmp_path / "page.webp", tmp_path / "result.json"
    image.write_bytes(b"synthetic")
    value = answer()
    value["error"] = "failed"
    with pytest.raises(ValueError):
        skill.recognize(image, output, runner=lambda *a, **k: SimpleNamespace(
            answer=json.dumps(value), wall_seconds=1.0,
        ))
    assert not output.exists()


def test_verifier_checks_the_real_image_bounds(skill):
    with pytest.raises(ValueError, match="outside"):
        skill.verify(answer(), image_size=(9, 9))


@pytest.fixture
def saved_demo(tmp_path, monkeypatch, skill):
    path = SKILL / "scripts/demo.py"
    spec = importlib.util.spec_from_file_location("ar03_demo", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "DEMO", tmp_path)
    tasks, sessions = [], []
    output = tmp_path / "artifacts"
    for image_id in ("first", "second"):
        request = f"Recognize and verify {image_id}"
        tasks.append({"image_id": image_id, "image": f"{image_id}.png", "request": request})
        module.save(output / "answers" / f"{image_id}.json", answer())
        measured = skill.verify(answer(), require_tables=True)
        module.save(output / "checks" / f"{image_id}.json", measured)
        messages: list[dict[str, Any]] = [{"role": "user", "content": request}]
        for name, args, result in (
            ("skill_view", {"name": "ar03-tables"}, {"content": "the real skill"}),
            ("ar03_recognize", {"image_id": image_id}, {"tables": 1}),
            ("ar03_verify", {"image_id": image_id}, measured),
        ):
            messages.extend([
                {"role": "assistant", "tool_calls": [{"id": name, "function": {
                    "name": name, "arguments": json.dumps(args),
                }}]},
                {"role": "tool", "tool_call_id": name, "content": json.dumps(result)},
            ])
        sessions.append({"messages": messages})
    module.save(tmp_path / "tasks.json", {"tasks": tasks})
    module.save(output / "sessions.json", sessions)
    module.save(output / "summary.json", {"status": "complete"})
    monkeypatch.setattr(module, "verification", lambda task, destination: skill.verify(
        json.loads((destination / "answers" / f"{task['image_id']}.json").read_text()),
        require_tables=True,
    ))
    return module, output


def test_saved_demo_requires_actual_native_calls_and_rechecks_artifacts(saved_demo):
    module, output = saved_demo
    assert module.check_saved(output)["status"] == "verified"
    source = output / "answers/first.json"
    value = json.loads(source.read_text())
    value["prediction"]["tables"][0]["cells"][0]["text"] = ""
    module.save(source, value)
    with pytest.raises(ValueError, match="verification"):
        module.check_saved(output)


def test_saved_demo_rejects_missing_skill_invocation_even_with_valid_outputs(saved_demo):
    module, output = saved_demo
    path = output / "sessions.json"
    sessions = json.loads(path.read_text())
    sessions[0]["messages"] = sessions[0]["messages"][:1] + sessions[0]["messages"][3:]
    module.save(path, sessions)
    with pytest.raises(ValueError, match="missing actual tool call: skill_view"):
        module.check_saved(output)


def test_bundled_demo_verifies_actual_files_and_native_traces_without_live_models():
    spec = importlib.util.spec_from_file_location("ar03_bundled_demo", SKILL / "scripts/demo.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.check_saved(ROOT / "results/demo")
    assert result["status"] == "verified"
    assert [(task["image_id"], task["tables"], task["cells"]) for task in result["tasks"]] == [
        ("PMC4967509_3", 2, 92), ("PMC4608101_2", 1, 112),
    ]


def test_saved_demo_cli_locates_inputs_and_results_outside_repo_cwd(tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", str(SKILL / "scripts/demo.py"), "--check-saved"],
        cwd=tmp_path, text=True, capture_output=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "verified"
