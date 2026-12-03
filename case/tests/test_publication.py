"""Synthetic publication checks; no operator data, Docker or model execution."""

import argparse
import importlib.util
import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"


@pytest.fixture
def publication():
    spec = importlib.util.spec_from_file_location("ar03_publication", DEPLOY / "publication.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def campaign(tmp_path, publication, monkeypatch):
    root, case = tmp_path / "operator", tmp_path / "case"
    (root / "private").mkdir(parents=True)
    case.mkdir()
    workspace = root / "research-workspace/cases/ar-03"
    workspace.mkdir(parents=True)
    config = {key: "synthetic" for key in (
        "campaign_id", "mode", "dataset_id", "conditions_id",
    )}
    config.update(max_solutions=4, finalists=1, output_count=1)
    (root / "config.json").write_text(json.dumps(config))
    history = {
        "schema_version": 1, "campaign": {
            "running": [], "stopped": True, "finalization": None, "remaining_proposals": 0,
        }, "candidates": [], "measurements": [],
    }
    monkeypatch.setattr(publication, "CASE", case)
    monkeypatch.setattr(
        publication, "Journal", lambda path: SimpleNamespace(export=lambda: history),
    )
    monkeypatch.setattr(publication, "publish_graphs", lambda *args: None)
    args = argparse.Namespace(root=root, output=case / "publication", skill=None)
    return SimpleNamespace(root=root, case=case, workspace=workspace, args=args)


def test_workspace_export_preserves_sources_notes_and_skill(publication, campaign):
    run = campaign
    source = run.workspace / "ways/draft/solve.py"
    source.parent.mkdir(parents=True)
    source.write_text("print('разрешённый код')\n")
    source.chmod(0o755)
    notes = run.workspace / "campaigns/main/board/findings.md"
    notes.parent.mkdir(parents=True)
    notes.write_text("# Открытые train-наблюдения\n")
    skill = run.workspace / "skills/example"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("# Разрешённый Skill\n")
    run.args.skill = skill

    publication.export_campaign(run.args)

    exported = run.args.output / "drafts/draft/solve.py"
    assert exported.read_bytes() == source.read_bytes()
    assert exported.stat().st_mode & 0o777 == 0o755
    assert (run.args.output / "research/main/board/findings.md").read_bytes() == notes.read_bytes()
    assert (run.args.output / "skill/SKILL.md").read_bytes() == (skill / "SKILL.md").read_bytes()


def test_symlinked_workspace_parent_cannot_publish_outside_source(publication, campaign, tmp_path):
    run = campaign
    outside = tmp_path / "outside"
    source = outside / "ar-03/ways/leak.py"
    source.parent.mkdir(parents=True)
    source.write_text("outside content must stay outside\n")
    run.workspace.rmdir()
    run.workspace.parent.rmdir()
    (run.root / "research-workspace/cases").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="source|workspace|symlink"):
        publication.export_campaign(run.args)
    assert not run.args.output.exists()


@pytest.mark.parametrize("kind", ["file", "directory", "board"])
def test_symlinks_in_sources_are_rejected(publication, campaign, tmp_path, kind):
    run = campaign
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "source.py").write_text("outside\n")
    ways = run.workspace / "ways"
    ways.mkdir()
    if kind == "file":
        (ways / "leak.py").symlink_to(outside / "source.py")
    elif kind == "directory":
        (ways / "leak").symlink_to(outside, target_is_directory=True)
    else:
        campaigns = run.workspace / "campaigns"
        campaigns.mkdir()
        (outside / "board").mkdir()
        (outside / "board/notes.md").write_text("outside notes\n")
        (campaigns / "leak").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="source|workspace|symlink"):
        publication.export_campaign(run.args)
    assert not run.args.output.exists()


def test_swap_after_validation_copies_open_inode_not_replacement(
    publication, campaign, tmp_path, monkeypatch
):
    run = campaign
    source = run.workspace / "ways/solve.py"
    source.parent.mkdir()
    source.write_text("allowed original\n")
    outside = tmp_path / "outside.py"
    outside.write_text("closed outside\n")
    swapped, source_fds = [], set()
    real_read_text, real_open, real_fstat = Path.read_text, os.open, os.fstat

    def swap():
        if not swapped:
            source.unlink()
            source.symlink_to(outside)
            swapped.append(True)

    def read_text(path, *args, **kwargs):
        value = real_read_text(path, *args, **kwargs)
        if path == source:
            swap()
        return value

    def open_source(path, flags, *args, **kwargs):
        descriptor = real_open(path, flags, *args, **kwargs)
        if path == "solve.py" and not flags & os.O_DIRECTORY:
            source_fds.add(descriptor)
        return descriptor

    def fstat(descriptor):
        info = real_fstat(descriptor)
        if descriptor in source_fds and stat.S_ISREG(info.st_mode):
            swap()
        return info

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(os, "open", open_source)
    monkeypatch.setattr(os, "fstat", fstat)
    publication.export_campaign(run.args)
    assert swapped
    assert (run.args.output / "drafts/solve.py").read_text() == "allowed original\n"


def test_swapped_workspace_name_keeps_pinned_source_root(
    publication, campaign, tmp_path, monkeypatch
):
    run = campaign
    source = run.workspace / "ways/solve.py"
    source.parent.mkdir()
    source.write_text("allowed workspace\n")
    outside = tmp_path / "outside"
    (outside / "ways").mkdir(parents=True)
    (outside / "ways/solve.py").write_text("outside workspace\n")
    swapped, real_open = [], os.open

    def open_directory(path, flags, *args, **kwargs):
        descriptor = real_open(path, flags, *args, **kwargs)
        if path == "ar-03" and flags & os.O_DIRECTORY and not swapped:
            run.workspace.rename(run.workspace.with_name("original"))
            run.workspace.symlink_to(outside, target_is_directory=True)
            swapped.append(True)
        return descriptor

    monkeypatch.setattr(os, "open", open_directory)
    publication.export_campaign(run.args)
    assert swapped
    assert (run.args.output / "drafts/solve.py").read_text() == "allowed workspace\n"


@pytest.mark.parametrize("kind", ["outside", "symlink-parent", "traversal"])
def test_skill_must_stay_inside_pinned_workspace(publication, campaign, tmp_path, kind):
    outside = tmp_path / "outside"
    (outside / "example").mkdir(parents=True)
    (outside / "example/SKILL.md").write_text("outside\n")
    if kind == "outside":
        campaign.args.skill = outside / "example"
    elif kind == "symlink-parent":
        (campaign.workspace / "skills").symlink_to(outside, target_is_directory=True)
        campaign.args.skill = campaign.workspace / "skills/example"
    else:
        campaign.args.skill = campaign.workspace / "skills/../example"
    with pytest.raises(ValueError, match="source|workspace|symlink"):
        publication.export_campaign(campaign.args)
    assert not campaign.args.output.exists()


@pytest.mark.parametrize("contents", ["not-json", '{"authorized":true}'])
def test_admission_blocks_active_or_invalid_publication(publication, campaign, contents):
    admission = campaign.root / "private/security/admission.json"
    admission.parent.mkdir()
    admission.write_text(contents)
    with pytest.raises(ValueError):
        publication.export_campaign(campaign.args)
    assert not campaign.args.output.exists()
