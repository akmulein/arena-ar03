import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HERMES = Path("arena/integrations/hermes")


def test_generic_image_uses_common_entrypoint_and_no_case_sources():
    dockerfile = (ROOT / HERMES / "Dockerfile").read_text()
    assert "cases/" not in dockerfile
    assert "integrations/hermes/config.yaml /opt/arena/integrations/hermes/" in dockerfile
    assert "COPY arena/integrations/hermes/source-cache/ /opt/hermes-source-cache/" in dockerfile
    assert 'ENTRYPOINT ["python", "-m", "integrations.hermes.researcher"]' in dockerfile
    assert "uv sync --frozen --no-dev --extra tracking" in dockerfile


def test_generic_hermes_build_context_excludes_all_cases_and_private_materials(tmp_path):
    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("Docker BuildKit is required to inspect the build context")
    for arguments in (("buildx", "version"), ("info", "--format", "{{.ServerVersion}}")):
        if subprocess.run([docker, *arguments], capture_output=True).returncode:
            pytest.skip("Docker BuildKit is required to inspect the build context")
    included = {
        "pyproject.toml", "uv.lock", "arena/evaluator/source.py", "arena/runner/main.py",
        "arena/integrations/hermes/runtime.py", "arena/integrations/hermes/config.yaml",
        "arena/integrations/hermes/source-cache/source.tar", "arena/integrations/hermes/install.sh",
    }
    excluded = {
        "arena/cases/template/README.md", "case/ways/S08/solve.py", "results/main-01/results.json",
        "case/dataset/train.jsonl", "skill/SKILL.md", "arena/integrations/docker/monitor.py",
        "arena/integrations/hermes/.env", "arena/integrations/hermes/access-token.txt",
        "arena/integrations/hermes/source-cache/operator.env",
        "arena/integrations/hermes/source-cache/private/data.json",
        "arena/integrations/hermes/source-cache/.git/config", "archive/report.md",
    }
    context = tmp_path / "context"
    for name in included | excluded:
        path = context / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic")
    dockerfile = context / HERMES / "Dockerfile"
    dockerfile.write_text("FROM scratch\nCOPY . /\n")
    shutil.copyfile(ROOT / HERMES / "Dockerfile.dockerignore", dockerfile.with_suffix(
        ".dockerignore"
    ))
    output = tmp_path / "output"
    result = subprocess.run([
        docker, "buildx", "build", "--progress=quiet", "--file", str(dockerfile),
        "--output", f"type=local,dest={output}", str(context),
    ], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert all((output / name).is_file() for name in included)
    assert not any((output / name).exists() for name in excluded)
