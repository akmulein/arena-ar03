"""The hand-in layout must work through its documented entry points."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run_script(path, *arguments, cwd):
    environment = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.run(
        [sys.executable, "-B", str(ROOT / path), *arguments],
        cwd=cwd, env=environment, capture_output=True, text=True, timeout=30,
    )


def test_operator_cli_can_load_from_outside_the_checkout(tmp_path):
    result = run_script("case/deploy/operatorctl.py", "--help", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "bootstrap" in result.stdout and "reference" in result.stdout


def test_recorded_skill_demo_can_be_verified_without_docker_or_key(tmp_path):
    result = run_script("skill/scripts/demo.py", "--check-saved", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    checked = json.loads(result.stdout)
    assert checked["status"] == "verified"
    assert [(row["tables"], row["cells"]) for row in checked["tasks"]] == [(2, 92), (1, 112)]


def test_arena_is_importable_as_an_installed_dependency():
    result = subprocess.run(
        [sys.executable, "-I", "-c", "import evaluator; print(evaluator.__file__)"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()).resolve() == ROOT / "arena/evaluator/__init__.py"


def test_researcher_image_uses_locked_python_environment():
    dockerfile = (ROOT / "case/deploy/container.Dockerfile").read_text()
    assert "uv sync --frozen --no-dev --no-install-project" in dockerfile
    assert "PATH=/opt/arena/.venv/bin:$PATH" in dockerfile


def test_researcher_proxy_has_no_external_allowlist():
    config = (ROOT / "case/deploy/squid.conf").read_text()
    assert "http_access deny all" in config
    assert not any(line.startswith("http_access allow ") for line in config.splitlines())


@pytest.mark.parametrize("dockerfile,allowed", [
    ("arena/Dockerfile", {
        "pyproject.toml", "uv.lock", "arena/evaluator/example.py", "arena/runner/main.py",
        "arena/common/policy.md", "arena/prompts/start.md", "arena/AGENTS.md",
        "arena/integrations/hermes/runtime.py", "arena/cases/template/README.md",
    }),
    ("case/deploy/container.Dockerfile", {
        "pyproject.toml", "uv.lock", "arena/evaluator/example.py", "arena/common/policy.md",
        "arena/prompts/start.md", "arena/AGENTS.md", "case/deploy/network-guard.sh",
        "case/deploy/squid.conf", "case/deploy/relay.py",
    }),
    ("case/harness/Dockerfile", {
        "arena/runner/main.py", "case/harness/requirements-linux-cpu.txt",
        "case/harness/constraints-linux-cpu.txt",
    }),
])
def test_build_contexts_exclude_submission_results_solutions_and_keys(
    tmp_path, dockerfile, allowed,
):
    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("Docker is needed only for the tiny build-context probe")
    if subprocess.run([docker, "info"], capture_output=True, timeout=15).returncode:
        pytest.skip("Docker is needed only for the tiny build-context probe")
    forbidden = {
        "README.md", ".env", "docs/solution.md", "skill/SKILL.md",
        "results/main-01/results.json", "case/ways/S08/solve.py", "case/dataset/private.jsonl",
        "arena/evaluator/operator.env", "arena/evaluator/secret-config.json",
        "arena/evaluator/private/answer.json", "arena/.git/config",
    }
    context = tmp_path / "context"
    for name in allowed | forbidden:
        path = context / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic")
    probe = context / dockerfile
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text("FROM scratch\nCOPY . /\n")
    shutil.copyfile(ROOT / (dockerfile + ".dockerignore"), Path(str(probe) + ".dockerignore"))
    output = tmp_path / "output"
    result = subprocess.run([
        docker, "buildx", "build", "--progress=quiet", "--file", str(probe),
        "--output", f"type=local,dest={output}", str(context),
    ], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert all((output / name).is_file() for name in allowed)
    assert not any((output / name).exists() for name in forbidden)
