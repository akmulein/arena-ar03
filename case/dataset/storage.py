"""Read the frozen manifests and cached official filelists."""

import hashlib
import json
import tarfile
from pathlib import Path

from dataset.config import ROOT


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_filelist(official_split: str, root: Path = ROOT) -> set[str]:
    with tarfile.open(root / "raw/filelists.tar.gz") as archive:
        member = archive.extractfile(f"{official_split}_filelist.txt")
        if member is None:
            raise ValueError(f"Filelist missing for split: {official_split}")
        with member:
            return {Path(line.decode("utf-8").strip()).stem for line in member}


def read_manifest(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]
