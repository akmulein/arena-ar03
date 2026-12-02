import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from evaluator import dataset_index
from evaluator.service import Settings
from evaluator.train import TrainSettings, create_app


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.write_bytes(b"\n" + b"\r\n\n".join(
        json.dumps(row, ensure_ascii=False).encode() for row in rows
    ) + b"\n")


def test_cached_subset_reads_only_selected_rows_and_preserves_order(tmp_path, monkeypatch):
    source, index = tmp_path / "data.jsonl", tmp_path / "cache/index.json"
    rows = [{"id": name, "input": f"данные-{name}", "reference": "secret-content"}
            for name in ("first", "second", "third")]
    write_rows(source, rows)
    result = dataset_index.load_indexed_examples(source, index, ("third", "first"))
    assert [row.id for row in result] == ["third", "first"]
    assert [row.input for row in result] == ["данные-third", "данные-first"]
    assert "secret-content" not in index.read_text()
    assert "данные" not in index.read_text()

    def unexpected_scan(*args):
        pytest.fail("an unchanged dataset must reuse its byte-offset index")

    monkeypatch.setattr(dataset_index, "_build_index", unexpected_scan)
    monkeypatch.setattr(Path, "read_bytes", unexpected_scan)
    selected = dataset_index.load_indexed_examples(source, index, ("second",))
    assert selected[0].input == "данные-second"
    with pytest.raises(ValueError, match="unknown"):
        dataset_index.load_indexed_examples(source, index, ("missing",))


def test_source_change_and_corrupt_cache_are_rebuilt(tmp_path):
    source, index = tmp_path / "data.jsonl", tmp_path / "cache/index.json"
    write_rows(source, [{"id": "a", "input": "old"}, {"id": "b", "input": "other"}])
    dataset_index.load_indexed_examples(source, index, ("a",))
    write_rows(source, [{"id": "a", "input": "new value"}, {"id": "b", "input": "other"}])
    assert dataset_index.load_indexed_examples(source, index, ("a",))[0].input == "new value"
    index.write_text("not json")
    assert dataset_index.load_indexed_examples(source, index, ("a",))[0].input == "new value"
    cache = json.loads(index.read_text())
    cache["entries"]["a"] = cache["entries"]["b"]
    index.write_text(json.dumps(cache))
    assert dataset_index.load_indexed_examples(source, index, ("a",))[0].id == "a"


@pytest.mark.parametrize("rows", [
    [{"id": "a", "input": "ok"}, {"id": "a", "input": "duplicate"}],
    [{"id": "a", "input": "ok"}, {"id": " ", "input": "blank id"}],
    [{"id": "a", "input": "ok"}, {"id": "invalid", "unexpected": "field"}],
])
def test_index_build_rejects_invalid_unselected_rows(tmp_path, rows):
    source = tmp_path / "data.jsonl"
    write_rows(source, rows)
    with pytest.raises(ValueError):
        dataset_index.load_indexed_examples(source, tmp_path / "index.json", ("a",))


def test_selection_validation_and_concurrent_initial_build(tmp_path):
    source, index = tmp_path / "data.jsonl", tmp_path / "cache/index.json"
    write_rows(source, [{"id": "a", "input": "one", "reference": "r"},
                        {"id": "b", "input": "two", "reference": "r"}])
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(
            lambda _: dataset_index.load_indexed_examples(source, index, ("b", "a")),
            range(4),
        ))
    assert all([example.id for example in result] == ["b", "a"] for result in results)
    for selected in (("missing",), ("a", "a"), (" ",)):
        with pytest.raises(ValueError):
            dataset_index.load_indexed_examples(source, index, selected)
    with pytest.raises(ValueError):
        dataset_index.load_indexed_examples(source, index, "ab")
    with pytest.raises(ValueError, match="separate"):
        dataset_index.load_indexed_examples(source, source, ("a",))


def test_selected_train_configuration_freezes_only_requested_examples(tmp_path):
    source = tmp_path / "data.jsonl"
    write_rows(source, [{"id": "a", "input": "one", "reference": "r"},
                        {"id": "b", "input": "two", "reference": "r"}])
    metric = tmp_path / "metric.json"
    metric.write_text(json.dumps({
        "version": "synthetic", "instruction": "synthetic", "criteria": [
            {"id": "quality", "question": "synthetic", "weight": 1},
        ],
    }))
    settings = Settings(
        dataset_path=source, metric_path=metric, state_dir=tmp_path / "state",
        token="synthetic", runner_image="synthetic", model="synthetic",
        model_base_url="http://model.invalid/v1", release_id="synthetic",
    )
    create_app(TrainSettings(
        settings, "synthetic", "synthetic", "synthetic", "synthetic", tracking=False,
        example_ids=("b",), dataset_index_path=tmp_path / "cache/index.json",
    ), solve=lambda *args: pytest.fail("startup must not execute the solver"))
    configuration = json.loads((settings.state_dir / "configuration.json").read_text())
    assert configuration["dataset"] == [{"id": "b", "input": "two", "reference": "r"}]
    legacy = replace(settings, state_dir=tmp_path / "legacy")
    create_app(TrainSettings(
        legacy, "synthetic", "synthetic", "synthetic", "synthetic", tracking=False,
    ), solve=lambda *args: pytest.fail("startup must not execute the solver"))
    previous = json.loads((legacy.state_dir / "configuration.json").read_text())
    assert [row["id"] for row in previous["dataset"]] == ["a", "b"]
