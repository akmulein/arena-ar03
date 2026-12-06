"""Publication figures and the nine-page gallery must match stored evidence."""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "results/main-01"


def read_json(path):
    return json.loads(path.read_text())


def test_campaign_figures_reproducible(tmp_path):
    result = read_json(CAMPAIGN / "results.json")
    rows = result["solutions"]
    best = []
    for row in rows:
        score = row["public"]["score"]
        best.append(max(best[-1], score) if best else score)
    assert sum(best) == pytest.approx(result["public_auc"]["recorded"])
    assert sum(best[1:]) == pytest.approx(result["public_auc"]["excluding_baseline_S01"])
    assert best[7:] == [rows[7]["public"]["score"]] * 8
    subprocess.run([sys.executable, str(ROOT / "case/plot_campaign.py"),
                    "--output", str(tmp_path)], check=True)
    for name in ("evolution.svg", "lineage.svg"):
        path = tmp_path / name
        ElementTree.parse(path)
        assert path.read_bytes() == (CAMPAIGN / "figures" / name).read_bytes()


def test_registration_trace_labels():
    history = read_json(CAMPAIGN / "history.json")
    svg = (CAMPAIGN / "figures/lineage.svg").read_text()
    refs = re.findall(r"Трейс (\d+):(\d+)", svg)
    assert len(refs) == len(history["candidates"]) == 15
    for candidate, (session, line) in zip(history["candidates"], refs, strict=True):
        path = CAMPAIGN / "traces" / f"session-{session}/part-001.jsonl"
        record = json.loads(path.read_text().splitlines()[int(line) - 1])
        assert record["role"] == "tool"
        assert candidate["digest"] in record["content"]


def test_nine_demo_pages_and_report_assets():
    gallery = ROOT / "results/demo/gallery-extended"
    selection = read_json(gallery / "selection.json")
    run = gallery / "evaluation"
    metrics = read_json(run / "metrics.json")
    provenance = read_json(gallery / "references/provenance.json")
    assert len(selection["pages"]) == len(metrics["pages"]) == 9
    assert selection["outside_campaign_documents"] is True
    assert metrics["aggregate"]["statistics"]["pages"] == 9
    assert metrics["aggregate"]["score"] == pytest.approx(0.8207259903145858)
    for page, row in zip(selection["pages"], metrics["pages"], strict=True):
        assert page == row["image_id"]
        for path, expected in (
            (gallery / "inputs" / f"{page}.jpg", provenance[page]["image_sha256"]),
            (gallery / "references" / f"{page}.json", provenance[page]["reference_sha256"]),
            (run / "answers" / f"{page}.json", row["answer_sha256"]),
        ):
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
        assert (run / "figures" / f"{page}-prediction.png").is_file()
        assert list((run / "figures").glob(f"{page}-table-*.svg"))
    assert (run / "report.html").is_file()
    assert (run / "report.md").is_file()
    assert all("runner_seconds" not in row for row in metrics["pages"])
    assert "runner_seconds" not in (run / "metrics.csv").read_text().splitlines()[0]
    assert "private_runner_seconds_per_page" not in (CAMPAIGN / "results.csv").read_text().splitlines()[0]
