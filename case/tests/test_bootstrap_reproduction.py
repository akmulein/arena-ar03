"""Closed data requires a local operator archive; CPU images remain reproducible."""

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


def test_missing_closed_data_requires_operator_archive_without_network(
    bootstrap, monkeypatch, tmp_path,
):
    monkeypatch.setattr(bootstrap, "download_file", lambda *args: pytest.fail("no data download"))
    with pytest.raises(ValueError, match="--dataset-archive"):
        bootstrap.install_prepared_data(SimpleNamespace(), tmp_path)
    assert not (tmp_path / "data").exists()


def test_explicit_local_operator_archive_is_forwarded_without_network(
    bootstrap, monkeypatch, tmp_path,
):
    import dataset.bundle

    archive = tmp_path / "closed-data.tar.gz"
    archive.write_bytes(b"synthetic archive")
    calls = []
    monkeypatch.setattr(bootstrap, "download_file", lambda *args: pytest.fail("no data download"))
    monkeypatch.setattr(dataset.bundle, "install_dataset", lambda *args, **kwargs:
                        calls.append((args, kwargs)))
    bootstrap.install_prepared_data(SimpleNamespace(dataset_archive=archive), tmp_path / "operator")
    assert calls == [((archive, tmp_path / "operator/data"), {
        "expected_selection": CASE / "dataset/selection.json",
    })]


def test_operator_archive_inside_source_tree_is_rejected(bootstrap, monkeypatch, tmp_path):
    monkeypatch.setattr(bootstrap, "ROOT", tmp_path)
    archive = tmp_path / "accidental-release.tar.gz"
    with pytest.raises(ValueError, match="outside"):
        bootstrap.install_prepared_data(SimpleNamespace(dataset_archive=archive), tmp_path / "op")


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
