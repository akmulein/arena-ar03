"""The execution policy and cache namespace are split-specific."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

CASE = Path(__file__).resolve().parents[1]


@pytest.fixture
def operator(monkeypatch):
    monkeypatch.syspath_prepend(str(CASE / "deploy"))
    spec = importlib.util.spec_from_file_location(
        "execution_operator", CASE / "deploy/operatorctl.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(
        sys.modules,
        "security",
        SimpleNamespace(
            image_pins=lambda root: {"runner": "synthetic"},
        ),
    )
    return module


@pytest.mark.parametrize(
    ("split", "mode"), [("train", "warm"), ("public", "cold"), ("private", "cold")]
)
def test_conditions_state_and_runner_mode(operator, tmp_path, split, mode):
    root = tmp_path / "campaign"
    (root / "private/metric").mkdir(parents=True)
    (root / f"private/{split}-token").write_text("synthetic")
    config = {
        "processing_version": "dataset-v2",
        "conditions_id": "fixed-conditions",
        "train_data": str(root / "private/data/train.jsonl"),
        "metric": str(root / "private/metric"),
        "assets": str(tmp_path / "assets"),
        "finalists": 1,
        "output_count": 1,
        "max_solutions": 4,
    }
    settings = operator.settings(root, split, config)
    assert settings.release_id == f"fixed-conditions-{split}-{mode}-v1"
    assert settings.state_dir == root / f"private/state/dataset-v2/{split}-{mode}-v1"
    assert settings.uses_model is False
    assert settings.runner_network == "none"
    assert (settings.runner_cpus, settings.runner_memory, settings.execution_slots) == (
        ("6", "6g", 1) if split == "train" else ("2", "2g", 4)
    )
