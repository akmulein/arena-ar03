"""The submitted campaign is readable and internally consistent without inference."""

import csv
import json
from pathlib import Path

import pytest

CASE = Path(__file__).resolve().parents[1]
ROOT = CASE.parent
CAMPAIGN = ROOT / "results/main-01"


def test_grading_readme_is_not_baked_into_researcher_images():
    for path in (ROOT / "arena/Dockerfile", CASE / "deploy/container.Dockerfile"):
        dockerfile = path.read_text()
        assert "COPY README.md" not in dockerfile
        assert "COPY arena/prompts/start.md ./README.md" in dockerfile


def test_final_results_and_csv_preserve_scores_and_missing_evaluations():
    results = json.loads((CAMPAIGN / "results.json").read_text())
    assert results["campaign"]["status"] == "complete"
    assert results["campaign"]["winner"] == "S08"
    solutions = results["solutions"]
    assert [row["solution_id"] for row in solutions] == [f"S{i:02}" for i in range(1, 16)]
    selected = {row["solution_id"] for row in solutions if row["private"] is not None}
    assert selected == {"S02", "S07", "S08", "S09", "S13"}
    with (CAMPAIGN / "results.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 16
    by_id = {row["solution_id"]: row for row in rows}
    for solution in solutions:
        exported = by_id[solution["solution_id"]]
        for split in ("train", "public", "private"):
            measured = solution[split]
            if measured is None:
                assert exported[f"{split}_teds"] == ""
            else:
                assert float(exported[f"{split}_teds"]) == pytest.approx(
                    measured["score"], abs=1e-14,
                )
    baseline = results["baseline"]["private"]["score"]
    assert float(by_id["Baseline"]["private_teds"]) == pytest.approx(baseline, abs=1e-14)
    best = next(row for row in solutions if row["solution_id"] == "S08")
    assert best["private"]["score"] > baseline
    assert float(by_id["S08"]["private_delta_pp"]) == pytest.approx(
        100 * (best["private"]["score"] - baseline), abs=1e-12,
    )


def test_finished_campaign_has_code_reviews_traces_and_ready_figures():
    for identifier in (f"S{i:02}" for i in range(1, 16)):
        assert (CASE / "ways" / identifier / "solve.py").is_file()
        assert (CASE / "ways" / identifier / "solution.json").is_file()
    assert (CAMPAIGN / "RESULTS.md").is_file()
    assert (CAMPAIGN / "board/reviews/review-S08.md").is_file()
    assert (CAMPAIGN / "traces/index.json").is_file()
    for name in ("evolution", "auc", "private-comparison", "lineage", "quality"):
        path = CAMPAIGN / "figures" / f"{name}.svg"
        assert path.is_file() and "<svg" in path.read_text()


def test_released_results_contain_aggregates_not_private_examples():
    results = json.loads((CAMPAIGN / "results.json").read_text())

    def check(value):
        if isinstance(value, dict):
            assert not {"input", "reference", "image_base64", "answer", "examples"} & value.keys()
            for item in value.values():
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        elif isinstance(value, str):
            assert "/Users/" not in value and "AR-3-operator" not in value

    check(results)
    assert all(row["quality"]["pages"] == 200 for row in results["private_comparison"])


def test_project_readmes_follow_track_b_template():
    expected = {
        "README.md", "case/README.md", "case/dataset/README.md",
        "case/ways/baseline/README.md", "skill/scripts/README.md", "skill/tests/README.md",
    }
    actual = {"README.md"} if (ROOT / "README.md").is_file() else set()
    for directory in ("case", "docs", "results", "skill", "tests"):
        actual.update(
            path.relative_to(ROOT).as_posix()
            for path in (ROOT / directory).rglob("README.md")
            if not any(part.startswith(".") for part in path.relative_to(ROOT).parts)
        )
    assert actual == expected
