"""Operator-only resource preparation; never starts services or a campaign."""

import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx

CASE = Path(__file__).resolve().parents[1]
ARENA = CASE.parents[1]
MODELS = (
    (
        "DocLayout-YOLO",
        "juliozhao/DocLayout-YOLO-DocStructBench",
        "8c3299a30b8ff29a1503c4431b035b93220f7b11",
    ),
    ("SLANet_plus", "PaddlePaddle/SLANet_plus", "bae6e5f8c3c4e7da0c0b7639fdf3228fe76184e2"),
    (
        "PP-OCRv6_tiny_rec",
        "PaddlePaddle/PP-OCRv6_tiny_rec",
        "0736086f72f666350ebcdc0c3a504eeac89cdfad",
    ),
)


def external_resources(path):
    path = Path(path).resolve()
    if path.is_relative_to(ARENA) or ARENA.is_relative_to(path):
        raise ValueError("operator resources must be outside the source repository")
    return path


def exporter():
    spec = importlib.util.spec_from_file_location("ar03_data_export", CASE / "data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_data(resources):
    """Reuse the complete frozen dataset; rebuilding is a separate operator action."""
    os.environ["AR03_RESOURCES"] = str(resources)
    sys.path[:0] = [str(CASE), str(CASE / "ways/baseline/runtime")]
    from dataset import prepare, storage
    from dataset.config import PROCESSING_VERSION, SPLITS

    root = resources / "data"
    directory = root / "subsets"
    exported = root / "arena"
    required = (
        f"prepared {PROCESSING_VERSION} dataset "
        f"({SPLITS['train']} train / {SPLITS['public']} public / {SPLITS['private']} private) "
        "is required; rebuild and activate it as the operator before bootstrapping"
    )
    expected_selection = CASE / "dataset/selection.json"
    selection = root / "selection.json"
    if not selection.exists():
        selection = expected_selection
    audit = directory / "arena-subsets-audit.json"
    train = exported / f"train-{SPLITS['train']}.jsonl"
    manifests = [
        path
        for split, size in SPLITS.items()
        for path in (root / split / "manifest.jsonl", directory / f"{split}-{size}.jsonl")
    ]
    required_files = [selection, audit, train, *manifests]
    if not all(path.is_file() for path in required_files):
        raise ValueError(required)
    recipe = json.loads(selection.read_text())
    expected = json.loads(expected_selection.read_text())
    if (
        recipe.get("processing_version") != PROCESSING_VERSION
        or expected.get("processing_version") != PROCESSING_VERSION
        or json.loads(audit.read_text()).get("processing_version") != PROCESSING_VERSION
        or not prepare.dataset_is_complete(root, 42)
    ):
        raise ValueError(required)
    for split, size in SPLITS.items():
        frozen = recipe[split]
        if frozen["manifest_sha256"] != expected[split]["manifest_sha256"]:
            raise ValueError("prepared subset differs from the repository frozen selection")
        if storage.sha256_file(root / split / "manifest.jsonl") != frozen["source_manifest_sha256"]:
            raise ValueError("prepared source population differs from the frozen selection")
        manifest = directory / f"{split}-{size}.jsonl"
        if storage.sha256_file(manifest) != frozen["manifest_sha256"]:
            raise ValueError("prepared subset differs from the frozen selection")
    data_export = exporter()
    for split, size in SPLITS.items():
        data_export.existing_audit(audit, directory / f"{split}-{size}.jsonl", split)


def download_file(url, destination):
    if destination.is_symlink():
        raise ValueError("model source must not be a symlink")
    if destination.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response:
            response.raise_for_status()
            with temporary.open("xb") as stream:
                for chunk in response.iter_bytes():
                    stream.write(chunk)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def dataset_release_url():
    """A clone uses its own repository's fixed, public dataset release."""
    try:
        remote = subprocess.check_output(
            ["git", "-C", str(ARENA), "config", "--get", "remote.origin.url"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except subprocess.CalledProcessError:
        remote = ""
    match = re.fullmatch(r"(?:https://github\.com/|git@github\.com:)([\w.-]+/[\w.-]+)/?", remote)
    if not match:
        raise ValueError("use --dataset-url or --dataset-archive for the frozen 400-page release")
    repository = match[1].rstrip("/").removesuffix(".git")
    return (f"https://github.com/{repository}/releases/download/ar03-dataset-v2/"
            "ar03-data-100-100-200-v2.tar.gz")


def install_prepared_data(args, resources):
    if (resources / "data").exists():
        return
    sys.path[:0] = [str(CASE), str(CASE / "ways/baseline/runtime")]
    from dataset.bundle import install_dataset

    archive = getattr(args, "dataset_archive", None)
    if archive is None:
        url = getattr(args, "dataset_url", None) or dataset_release_url()
        archive = resources / "downloads/ar03-data-100-100-200-v2.tar.gz"
        download_file(url, archive)
    install_dataset(archive, resources / "data", expected_selection=CASE / "dataset/selection.json")


def native_architecture():
    architecture = {"aarch64": "arm64", "arm64": "arm64",
                    "x86_64": "amd64", "amd64": "amd64"}.get(platform.machine().lower())
    if architecture is None:
        raise ValueError("AR-03 requires an ARM64 or AMD64 host")
    return architecture


def prepare_models(resources):
    from security import APPROVED_MODEL_FILES, validate_assets

    assets = resources / "runner-assets"
    if assets.exists():
        validate_assets(assets)
        return
    for directory, repository, revision in MODELS:
        prefix = "models/" + directory + "/"
        for name in sorted(APPROVED_MODEL_FILES):
            if name.startswith(prefix):
                download_file(
                    f"https://huggingface.co/{repository}/resolve/{revision}/{name[len(prefix) :]}",
                    resources / name,
                )
    with tempfile.TemporaryDirectory(prefix=".runner-assets-", dir=resources) as temporary:
        staged = Path(temporary) / "assets"
        for name in sorted(APPROVED_MODEL_FILES):
            target = staged / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(resources / name, target)
        validate_assets(staged)
        staged.rename(assets)


def inspect_image(reference):
    result = subprocess.run(
        ["docker", "image", "inspect", reference], capture_output=True, text=True, check=False
    )
    if result.returncode:
        return None
    record = json.loads(result.stdout)[0]
    if record["Os"] != "linux" or record["Architecture"] != native_architecture():
        raise ValueError("AR-03 images must use native Linux ARM64 or AMD64")
    return record["Id"]


def prepare_research_python(compose, environment, resources):
    """Install only NumPy into the researcher workspace, offline."""
    execute = compose + ["exec", "-T", "--user", "10001:10001", "researcher"]
    probe = (
        "import sys; sys.path.insert(0,'/workspace/.research-packages'); "
        "import numpy; assert numpy.__version__=='2.3.5'"
    )
    present = subprocess.run(
        execute + ["/opt/arena/.venv/bin/python", "-I", "-c", probe],
        env=environment,
        capture_output=True,
        check=False,
    )
    if present.returncode == 0:
        return
    metadata = httpx.get("https://pypi.org/pypi/numpy/2.3.5/json", timeout=30)
    metadata.raise_for_status()
    wheel = next(
        row
        for row in metadata.json()["urls"]
        if "-cp313-cp313-manylinux" in row["filename"]
        and row["filename"].endswith(
            "aarch64.whl" if native_architecture() == "arm64" else "x86_64.whl"
        )
    )
    cached = resources / "research-wheels" / wheel["filename"]
    download_file(wheel["url"], cached)
    writer = (
        "import sys; from pathlib import Path; "
        "p=Path('/workspace/.research-wheels')/sys.argv[1]; "
        "p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(sys.stdin.buffer.read())"
    )
    with cached.open("rb") as stream:
        subprocess.run(
            execute + ["python", "-I", "-c", writer, wheel["filename"]],
            stdin=stream,
            env=environment,
            check=True,
        )
    subprocess.run(
        execute
        + [
            "/usr/local/bin/python",
            "-m",
            "pip",
            "install",
            "--no-index",
            "--no-deps",
            "--no-cache-dir",
            "--no-compile",
            "--target",
            "/workspace/.research-packages",
            "/workspace/.research-wheels/" + wheel["filename"],
        ],
        env=environment,
        check=True,
    )


def prepare_images(resources):
    from security import PINS

    sys.path.insert(0, str(CASE))
    from operatorctl import configure_docker

    configure_docker(resources / "build")
    path = resources / "images.json"
    images = json.loads(path.read_text()) if path.exists() else dict(PINS)
    architecture = native_architecture()
    for name, dockerfile in (
        ("researcher", "deploy/container.Dockerfile"),
        ("runner", "harness/Dockerfile"),
    ):
        installed = inspect_image(images[name])
        if installed is None:
            tag = f"arena-ar03-{name}:{architecture}-reproduced"
            subprocess.run(
                [
                    "docker",
                    "build",
                    "--platform",
                    "linux/" + architecture,
                    "-t",
                    tag,
                    "-f",
                    str(CASE / dockerfile),
                    str(ARENA),
                ],
                check=True,
            )
            installed = inspect_image(tag)
        if installed is None:
            raise ValueError("built image is unavailable")
        images[name] = installed
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(images, indent=2) + "\n")
    temporary.chmod(0o600)
    temporary.replace(path)


def prepare_researcher(resources):
    """Install Arena's pinned Hermes client outside the repository and workspaces."""
    from integrations.hermes.runtime import REVISION
    from operatorctl import service_environment

    source = resources / "researcher-runtime/hermes"
    environment = service_environment()
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        subprocess.run(
            [
                "git",
                "clone",
                "--no-checkout",
                "--filter=blob:none",
                "https://github.com/NousResearch/hermes-agent.git",
                str(source),
            ],
            env=environment,
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(source), "fetch", "--depth", "1", "origin", REVISION],
            env=environment,
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(source), "checkout", "--detach", REVISION],
            env=environment,
            check=True,
        )
    installed = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], env=environment, text=True
    ).strip()
    if installed != REVISION:
        raise ValueError("researcher runtime revision differs from Arena's pinned Hermes")
    subprocess.run(
        [
            "uv",
            "sync",
            "--frozen",
            "--python",
            "3.14",
            "--no-dev",
            "--extra",
            "ddgs",
            "--project",
            str(source),
        ],
        env=environment,
        check=True,
    )

    # Match the stock Hermes image: Hermes dependencies take precedence, with
    # Arena's frozen environment supplying missing packages on the same Python.
    arena_environment = resources / "researcher-runtime/arena-venv"
    subprocess.run(
        ["uv", "sync", "--frozen", "--python", "3.14", "--no-dev", "--project", str(ARENA)],
        env={**environment, "UV_PROJECT_ENVIRONMENT": str(arena_environment)},
        check=True,
    )
    dependencies = subprocess.check_output(
        [
            str(arena_environment / "bin/python"),
            "-c",
            "import site; print(site.getsitepackages()[0])",
        ],
        env=environment,
        text=True,
    ).strip()
    subprocess.run(
        [
            str(source / ".venv/bin/python"),
            "-c",
            "import site,sys; from pathlib import Path; "
            "Path(site.getsitepackages()[0], 'arena.pth').write_text(sys.argv[1]+chr(10))",
            dependencies,
        ],
        env=environment,
        check=True,
    )


def bootstrap(args):
    resources = external_resources(args.resources)
    resources.mkdir(parents=True, exist_ok=True, mode=0o700)
    steps = {
        "data": prepare_data,
        "models": prepare_models,
        "images": prepare_images,
        "researcher": prepare_researcher,
    }
    selected = list(steps) if args.step == "all" else [args.step]
    for step in selected:
        print(f"Preparing operator resources: {step}", file=sys.stderr, flush=True)
        if step == "data":
            install_prepared_data(args, resources)
        steps[step](resources)
    print(json.dumps({"prepared_steps": selected, "campaign_started": False}))
