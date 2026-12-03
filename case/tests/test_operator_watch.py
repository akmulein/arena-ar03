"""The operator dashboard starts/stops without running a researcher or models."""

import importlib.util
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

CASE = Path(__file__).resolve().parents[1]


@pytest.fixture
def operator(monkeypatch):
    monkeypatch.syspath_prepend(str(CASE / "deploy"))
    spec = importlib.util.spec_from_file_location(
        "watch_operatorctl", CASE / "deploy/operatorctl.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dashboard_is_joined_and_final_snapshot_saved_on_error(operator, monkeypatch, tmp_path):
    started = threading.Event()
    finished = threading.Event()
    saved = []

    def watch(root, *, interval, stop_event, stream):
        started.set()
        stop_event.wait(5)
        finished.set()

    monitor = SimpleNamespace(
        watch_operator=watch,
        operator_snapshot=lambda root: {"state": "final"},
        save_operator_artifacts=lambda result, path: saved.append((result, path)),
        render_operator=lambda result: "finished",
    )
    monkeypatch.setattr(operator, "operator_monitor", lambda: monitor)
    with pytest.raises(RuntimeError, match="synthetic"):
        with operator.campaign_progress(tmp_path):
            assert started.wait(5)
            raise RuntimeError("synthetic")
    assert finished.is_set()
    assert saved == [({"state": "final"}, tmp_path / "private/progress")]


def test_progress_command_reads_operator_snapshot_without_backend_or_llm(
    operator, monkeypatch, tmp_path, capsys
):
    saved = []
    monitor = SimpleNamespace(
        operator_snapshot=lambda root: {"only": "counters"},
        save_operator_artifacts=lambda result, path: saved.append(path),
        render_operator=lambda result: "S01 train [###] 100/100",
    )
    monkeypatch.setattr(operator, "operator_monitor", lambda: monitor)
    operator.show_progress(SimpleNamespace(watch=False, interval=5, json=False), tmp_path)
    assert "S01 train" in capsys.readouterr().out
    assert saved == [tmp_path / "private/progress"]
