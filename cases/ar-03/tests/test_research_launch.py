"""Research LLM credentials belong only to the trusted Hermes process."""

import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

CASE = Path(__file__).resolve().parents[1]


@pytest.fixture
def operator(monkeypatch):
    monkeypatch.syspath_prepend(str(CASE / "deploy"))
    spec = importlib.util.spec_from_file_location(
        "research_launch_operator", CASE / "deploy/operatorctl.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_service_environment_omits_research_credentials(operator, monkeypatch):
    monkeypatch.setenv("AR03_LLM_API_KEY", "dummy-research-key")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-other-key")
    monkeypatch.setenv("AR03_LLM_INTERFACE", "en0")
    env = operator.service_environment()
    assert "AR03_LLM_API_KEY" not in env
    assert "OPENAI_API_KEY" not in env
    assert "AR03_LLM_INTERFACE" not in env


def test_llm_check_launches_only_trusted_process(operator, monkeypatch, tmp_path):
    root = tmp_path / "runs/campaign"
    python = tmp_path / "researcher-runtime/hermes/.venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setenv("AR03_LLM_API_KEY", "dummy-research-key")
    calls = []
    monkeypatch.setattr(
        operator.subprocess, "run", lambda argv, **kwargs: calls.append((argv, kwargs))
    )
    operator.launch_researcher(root, "check")
    argv, kwargs = calls[0]
    assert argv[0] == str(python)
    assert "check" in argv and str(root) in argv
    assert "dummy-research-key" not in " ".join(argv)
    assert kwargs["env"]["AR03_LLM_API_KEY"] == "dummy-research-key"
    assert "OPENAI_API_KEY" not in kwargs["env"]
    assert "docker" not in argv


def test_project_dotenv_key_is_given_only_to_trusted_llm(operator, monkeypatch, tmp_path):
    monkeypatch.setattr(operator, "ARENA", tmp_path)
    monkeypatch.delenv("AR03_LLM_API_KEY", raising=False)
    (tmp_path / ".env").write_text(
        'AR03_LLM_API_KEY="synthetic-dotenv-key"\nAR03_LLM_INTERFACE=en0\n'
        'OTHER_SECRET=not-for-children\n'
    )
    root = tmp_path / "runs/campaign"
    python = tmp_path / "researcher-runtime/hermes/.venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    calls = []
    monkeypatch.setattr(
        operator.subprocess, "run", lambda argv, **kwargs: calls.append(kwargs["env"])
    )
    operator.launch_researcher(root, "check")
    assert calls[0]["AR03_LLM_API_KEY"] == "synthetic-dotenv-key"
    assert calls[0]["AR03_LLM_INTERFACE"] == "en0"
    assert "OTHER_SECRET" not in calls[0]
    assert "AR03_LLM_API_KEY" not in operator.os.environ
    assert "AR03_LLM_API_KEY" not in operator.service_environment()
    assert "AR03_LLM_INTERFACE" not in operator.service_environment()


def test_explicit_environment_overrides_project_dotenv(operator, monkeypatch, tmp_path):
    monkeypatch.setattr(operator, "ARENA", tmp_path)
    monkeypatch.setenv("AR03_LLM_API_KEY", "explicit-key")
    (tmp_path / ".env").write_text("AR03_LLM_API_KEY=file-key\n")
    assert operator.research_key() == "explicit-key"


def test_finalized_campaign_is_not_reset_or_started(operator, monkeypatch, tmp_path):
    monkeypatch.setattr(
        operator,
        "Journal",
        lambda path: SimpleNamespace(
            status=lambda: {
                "finalization": {"frozen": True},
                "remaining_proposals": 0,
            }
        ),
    )
    monkeypatch.setattr(operator, "start_services", lambda *args: pytest.fail("must not start"))
    with pytest.raises(ValueError, match="finalized"):
        operator.run_campaign(argparse.Namespace(source_ref="owner"), tmp_path, {})


def test_research_image_and_compose_have_no_codex_auth_dependency():
    dockerfile = (CASE / "deploy/container.Dockerfile").read_text().lower()
    compose = (CASE / "deploy/compose.yaml").read_text().lower()
    assert "codex" not in dockerfile
    assert "codex" not in compose


def test_active_prompt_is_self_contained(operator):
    config = {"mode": "main", "max_solutions": 15, "finalists": 5, "output_count": 1,
              "services": {"train": "local", "public": "local", "private": "local"},
              "dataset_id": "fixed", "conditions_id": "fixed-conditions"}
    prompt = operator.active_instructions(config)
    assert (CASE / "campaigns/main-01/start.md").read_text() in prompt
    assert "Сначала прочитай" not in prompt
    assert "Не ищи private API" in prompt
    assert "Не передавай --example-id" in prompt
    assert "Не обращайся к интернету" in prompt


def test_fresh_context_only_reaches_research_run(operator, monkeypatch, tmp_path):
    root = tmp_path / "runs/campaign"
    python = tmp_path / "researcher-runtime/hermes/.venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setenv("AR03_LLM_API_KEY", "synthetic-key")
    monkeypatch.setenv("AR03_FRESH_CONTEXT", "1")
    calls = []
    monkeypatch.setattr(operator.subprocess, "run", lambda *a, **kw: calls.append(kw["env"]))
    operator.launch_researcher(root, "run")
    operator.launch_researcher(root, "check")
    assert calls[0]["AR03_FRESH_CONTEXT"] == "1"
    assert "AR03_FRESH_CONTEXT" not in calls[1]
    assert "AR03_FRESH_CONTEXT" not in operator.service_environment()
