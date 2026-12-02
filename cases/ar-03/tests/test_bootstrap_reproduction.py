"""Fresh setup resolves a small frozen release and the host's native CPU platform."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

CASE = Path(__file__).resolve().parents[1]


@pytest.fixture
def bootstrap(monkeypatch):
    monkeypatch.syspath_prepend(str(CASE / "deploy"))
    spec = importlib.util.spec_from_file_location("repro_bootstrap", CASE / "deploy/bootstrap.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("remote", [
    "https://github.com/example/ar03.git", "git@github.com:example/ar03.git",
])
def test_dataset_release_uses_clone_origin_without_tokens(bootstrap, monkeypatch, remote):
    monkeypatch.setattr(bootstrap.subprocess, "check_output", lambda *args, **kw: remote + "\n")
    assert bootstrap.dataset_release_url() == (
        "https://github.com/example/ar03/releases/download/ar03-dataset-v2/"
        "ar03-data-100-100-200-v2.tar.gz"
    )


def test_existing_data_never_downloads_or_installs_again(bootstrap, tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(bootstrap, "download_file", lambda *args: pytest.fail("no download"))
    bootstrap.install_prepared_data(SimpleNamespace(), tmp_path)


@pytest.mark.parametrize(("machine", "arch"), [("arm64", "arm64"), ("x86_64", "amd64")])
def test_image_inspection_requires_native_linux_architecture(
    bootstrap, monkeypatch, machine, arch
):
    monkeypatch.setattr(bootstrap.platform, "machine", lambda: machine)
    record = {"Os": "linux", "Architecture": arch, "Id": "synthetic-id"}
    monkeypatch.setattr(bootstrap.subprocess, "run", lambda *a, **kw: SimpleNamespace(
        returncode=0, stdout=json.dumps([record])))
    assert bootstrap.inspect_image("synthetic") == "synthetic-id"
    record["Architecture"] = "amd64" if arch == "arm64" else "arm64"
    with pytest.raises(ValueError, match="native"):
        bootstrap.inspect_image("synthetic")


def test_operator_finds_linux_docker_desktop_socket(bootstrap, monkeypatch, tmp_path):
    import operatorctl

    monkeypatch.setenv("DOCKER_HOST", "")
    monkeypatch.setenv("DOCKER_CONFIG", "")
    home = tmp_path / "home"
    address = home / ".docker/desktop/docker.sock"
    address.parent.mkdir(parents=True)
    address.touch()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(Path, "is_socket", lambda path: path == address)
    operatorctl.configure_docker(tmp_path / "private")
    assert operatorctl.os.environ["DOCKER_HOST"] == "unix://" + str(address)
