"""Operator-only counters and curves use synthetic checkpoints, never models."""

import csv
import importlib.util
import io
import json
from pathlib import Path

from evaluator.checkpoints import write_example, write_metadata
from evaluator.search import Journal
from evaluator.train import _digest

SPEC = importlib.util.spec_from_file_location(
    "operator_monitor", Path(__file__).parents[1] / "monitor.py",
)
monitor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(monitor)


def prepared(tmp_path):
    root = tmp_path / "campaign"
    (root / "search").mkdir(parents=True)
    journal = Journal.create(root / "search/search.sqlite3", max_solutions=2)
    config = {
        "dataset_id": "synthetic", "conditions_id": "conditions",
        "processing_version": "version", "evaluation_ids": ["a", "b"],
        "train_ids": ["a", "b"], "split_sizes": {"train": 2, "public": 2, "private": 3},
        "finalists": 1, "output_count": 1,
    }
    (root / "config.json").write_text(json.dumps(config))
    source = tmp_path / "candidate"
    source.mkdir()
    (source / "solve.py").write_text("print('synthetic')\n")
    candidate = journal.propose(None, source, hypothesis="test", change="test")
    return root, journal, config, candidate


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_rows_use_all_registered_versions_and_preserve_zero_pending(tmp_path):
    root, _, _, _ = prepared(tmp_path)
    result = monitor.operator_snapshot(root)
    assert result["summary"]["proposed_candidates"] == 1
    assert result["summary"]["max_solutions"] == 2
    assert [(row["solution_id"], row["split"], row["completed_pages"])
            for row in result["rows"]] == [("S01", "train", 0), ("S01", "public", 0),
                                           ("S01", "private", 0)]
    assert result["rows"][2]["status"] == "selection_pending"


def test_train_metadata_reports_completed_pages_without_hydrating_answers(tmp_path):
    root, journal, config, candidate = prepared(tmp_path)
    comparison = {
        "split": "train", "dataset_id": "synthetic",
        "subset_id": _digest(config["evaluation_ids"]),
        "conditions_id": "conditions-train-warm-v1",
    }
    journal.begin("measurement", candidate["candidate_id"], **comparison)
    save(root / "private/bindings/measurement.json", {
        "candidate_id": candidate["candidate_id"], "evaluation_id": "evaluation",
    })
    record = root / "private/state/version/train-warm-v1/evaluations/evaluation/record.json"
    save(record, {"checkpoint_format": "arena.examples.v1", "metadata": {
        "status": "RUNNING", "start_time_ns": 1_000_000_000,
        "progress": {"completed_examples": 1, "total_examples": 2},
    }})
    result = monitor.operator_snapshot(root, now_ns=5_000_000_000)
    row = result["rows"][0]
    assert row["completed_pages"] == 1 and row["total_pages"] == 2
    assert row["elapsed_seconds"] == 4 and row["remaining_seconds"] == 4


def test_public_private_checkpoints_do_not_leak_payloads_or_scores(tmp_path):
    root, journal, _, candidate = prepared(tmp_path)
    identifier, digest = candidate["candidate_id"], candidate["digest"]
    state = root / "private/state/version"
    journal.begin("public-measurement", identifier, split="public", dataset_id="synthetic",
                  subset_id="public-fixed", conditions_id="conditions-public-cold-v1")
    for split, total in (("public", 2), ("private", 3)):
        directory = state / f"{split}-cold-v1/dataset"
        if split == "public":
            directory /= "public"
            run = directory / "batch"
            details = directory / "candidate-results" / digest / "details.json"
        else:
            run = directory
            details = run / "details" / f"{identifier}.json"
            save(root / "private/finalists.json", {"candidates": [{"id": identifier}]})
        save(run / "record.json", {
            "release_id": f"conditions-{split}-cold-v1", "status": "running",
            "candidates": [{"id": identifier, "digest": digest}],
            "scores": [{"candidate_id": identifier, "score": "SECRET_PRIVATE_SCORE"}],
        })
        write_metadata(details, {"candidate_id": identifier},
                       example_ids=[f"SECRET_PAGE_{index}" for index in range(total)])
        write_example(details, 0, {"example_id": "SECRET_PAGE_0", "status": "solving"})
        active = monitor.operator_snapshot(root)
        assert next(row for row in active["rows"] if row["split"] == split)["completed_pages"] == 0
        write_example(details, 0, {"example_id": "SECRET_PAGE_0", "status": "solved",
                                   "answer": "SECRET_ANSWER", "score": "SECRET_PAGE_SCORE"})
        write_example(details, 0, {"example_id": "SECRET_PAGE_0", "answer": "SECRET_ANSWER",
                                   "score": "SECRET_PAGE_SCORE"})
    result = monitor.operator_snapshot(root)
    assert [row["completed_pages"] for row in result["rows"]] == [0, 1, 1]
    assert "SECRET" not in json.dumps(result)
    rendered = monitor.render_operator(result)
    assert "S01" in rendered and "train" in rendered and "public" in rendered and "test" in rendered
    output = root / "private/progress"
    monitor.save_operator_artifacts(result, output)
    assert "SECRET" not in (output / "operator.json").read_text()


def test_curve_csv_preserves_regressions_and_missing_values(tmp_path):
    root, journal, _, candidate = prepared(tmp_path)
    first = candidate["candidate_id"]
    second_source = tmp_path / "second"
    second_source.mkdir()
    (second_source / "solve.py").write_text("print('another')\n")
    second = journal.propose(None, second_source, hypothesis="test", change="test")["candidate_id"]
    for identifier, score in ((first, 0.8), (second, 0.6)):
        journal.begin(identifier, identifier, split="public", dataset_id="synthetic",
                      subset_id="public-fixed", conditions_id="conditions-public-cold-v1")
        journal.finish(identifier, score=score)
    result = monitor.operator_snapshot(root)
    public = result["curves"]["public"]
    assert public["curve"]["auc"] == 1.6
    output = root / "private/progress"
    monitor.save_operator_artifacts(result, output)
    text = (output / "public/curve.csv").read_text()
    assert "delta_previous_score" in text and "-0.2" in text
    assert "0.6" in text and "0.8" in text


def test_train_diagnostic_subset_does_not_complete_required_full_train(tmp_path):
    root, journal, _, candidate = prepared(tmp_path)
    journal.begin("diagnostic", candidate["candidate_id"], split="train", dataset_id="synthetic",
                  subset_id="different-subset", conditions_id="conditions-train-warm-v1")
    row = monitor.operator_snapshot(root)["rows"][0]
    assert row["status"] == "pending" and row["completed_pages"] == 0


def test_private_finished_candidate_is_complete_before_other_finalists(tmp_path):
    root, _, _, candidate = prepared(tmp_path)
    identifier = candidate["candidate_id"]
    run = root / "private/state/version/private-cold-v1/dataset"
    save(root / "private/finalists.json", {"candidates": [{"id": identifier}]})
    save(run / "record.json", {
        "release_id": "conditions-private-cold-v1", "status": "running",
        "candidates": [{"id": identifier, "digest": candidate["digest"]}],
    })
    details = run / "details" / f"{identifier}.json"
    write_metadata(details, {"candidate_id": identifier,
                             "aggregation": {"status": "complete", "score": "SECRET_SCORE"}},
                   example_ids=["SECRET_PAGE_A", "SECRET_PAGE_B", "SECRET_PAGE_C"])
    result = monitor.operator_snapshot(root)
    row = result["rows"][2]
    assert row["status"] == "complete" and row["completed_pages"] == row["total_pages"] == 3
    assert "SECRET" not in json.dumps(result)


def test_unmeasured_csv_keeps_score_delta_and_auc_blank(tmp_path):
    root, _, _, _ = prepared(tmp_path)
    curve = monitor.operator_snapshot(root)["curves"]["public"]["curve"]
    rows = list(csv.DictReader(io.StringIO(monitor.curve_csv(curve))))
    assert rows[0]["score"] == rows[0]["delta_previous_score"] == rows[0]["public_auc"] == ""
    assert rows[0]["best_so_far"] == rows[0]["covered_best"] == ""
