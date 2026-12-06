"""Operator-only setup and lifecycle; never starts evolution automatically."""

import argparse
import asyncio
import errno
import fcntl
import importlib.util
import json
import math
import os
import platform
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import httpx

CASE = Path(__file__).resolve().parents[1]
ROOT = CASE.parent
ARENA = ROOT / "arena"
sys.path.insert(0, str(ARENA))
sys.path.insert(0, str(CASE))
sys.path.insert(0, str(Path(__file__).parent))

from evaluator.execution import make_runner  # noqa: E402
from evaluator.runner import HarnessRunner  # noqa: E402
from evaluator.search import Journal  # noqa: E402
from evaluator.service import Settings, create_app  # noqa: E402
from evaluator.train import TrainSettings  # noqa: E402
from evaluator.train import create_app as train_app  # noqa: E402
from warm_runner import (  # noqa: E402
    EXECUTION_PROFILE,
    PAGE_INDEPENDENCE,
    RESOURCE_PROFILES,
    evaluation_conditions,
    evaluation_mode,
)

from dataset.config import PROCESSING_VERSION, SPLITS  # noqa: E402


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def state_root(root, config):
    """Keep evaluation state bound to an explicit dataset version."""
    base = Path(root) / "private/state"
    version = config.get("processing_version")
    if not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", version):
        raise ValueError("processing version must be a plain namespace")
    result = base / version
    if profile := config.get("resource_profile"):
        if not isinstance(profile, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", profile
        ):
            raise ValueError("resource profile must be a plain namespace")
        result /= profile
    return result


def reference_state_name(name, mode, config):
    result = "baseline-reference" + ("-" + reference_name(name) if name else "")
    state_root(Path("."), config)
    version = config["processing_version"]
    result += "-" + version
    if profile := config.get("resource_profile"):
        result += "-" + profile
    return result + ("-warm-v1" if mode == "warm" else "")


def validate_preparation(args):
    if (
        args.mode != "main"
        or not args.max_solutions
        or args.max_solutions < 1
        or not args.finalists
        or not 1 <= args.finalists <= args.max_solutions
        or not args.output_count
        or not 1 <= args.output_count <= args.finalists
        or args.closed_source is None
    ):
        raise ValueError("main requires agreed limit/K/N and operator-supplied closed source")


def prepare_workspace(root):
    workspace = root / "research-workspace"
    workspace.mkdir()
    for name in ("evaluator", "common", "prompts"):
        shutil.copytree(
            ARENA / name, workspace / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
    for name in ("AGENTS.md", "pyproject.toml", "uv.lock", ".gitignore"):
        shutil.copyfile(ARENA / name, workspace / name)
    shutil.copyfile(CASE / "RESEARCH.md", workspace / "README.md")
    (workspace / "preparations").mkdir()
    shutil.copyfile(ARENA / "preparations/README.md", workspace / "preparations/README.md")
    research_case = workspace / "cases/ar-03"
    research_case.mkdir(parents=True)
    for name in ("client.py", "monitor.py", "provenance.json", "RESEARCH.md"):
        shutil.copyfile(CASE / name, research_case / name)
    shutil.copytree(
        CASE / "ways/baseline",
        research_case / "ways/baseline",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "README.md"),
    )
    campaign = research_case / "campaigns/main-01"
    campaign.mkdir(parents=True)
    for name in ("campaign.md", "start.md", "preparation.md", "metric-description.json"):
        shutil.copyfile(CASE / "campaign" / name, campaign / name)
    shutil.copytree(
        CASE / "campaign/preparations", campaign / "preparations",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_local"),
    )
    (campaign / "preparations/catalog.md").rename(campaign / "preparations/README.md")
    shutil.copyfile(CASE / "RESEARCH.md", research_case / "README.md")
    (research_case / "_local").mkdir()
    (research_case / "metric").mkdir()
    (research_case / "_local/train.jsonl").touch()
    shutil.copyfile(CASE / ".gitignore", research_case / ".gitignore")
    return research_case


def prepare_datasets(args, root, research_case):
    private = root / "private"
    (private / "data").mkdir()
    exported = args.resources / "data/arena"
    train_file = exported / f"train-{SPLITS['train']}.jsonl"
    shutil.copyfile(train_file, private / "data/train.jsonl")
    (private / "data/train.jsonl").chmod(0o644)
    train_rows = [json.loads(line) for line in train_file.read_text().splitlines()]
    identifiers = [row["id"] for row in train_rows]
    selected = identifiers
    save(research_case / "_local/evaluation-ids.json", selected)
    services = {"train": f"http://127.0.0.1:{args.port + 1}"}
    spec = importlib.util.spec_from_file_location("ar03_export", CASE / "data.py")
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    for split in ("public", "private"):
        exporter.export_dataset(
            root=args.closed_source,
            manifest=args.closed_source / "subsets" / f"{split}-{SPLITS[split]}.jsonl",
            split=split,
            output=private / "data" / f"{split}.jsonl",
            audit=args.closed_source / "subsets/arena-subsets-audit.json",
            operator=True,
        )
        services[split] = f"http://127.0.0.1:{args.port + (2 if split == 'public' else 3)}"
    return identifiers, selected, services


def prepare_tokens(root):
    private = root / "private"
    for name in ("admin", "train", "public", "private"):
        (private / f"{name}-token").write_text(secrets.token_hex(32))
        (private / f"{name}-token").chmod(0o600)
    (root / "research-token").write_text(secrets.token_hex(32))
    (root / "research-token").chmod(0o644)


def save_configuration(args, root, identifiers, selected, services):
    private = root / "private"
    metric = private / "metric"
    sizes = "-".join(str(count) for count in SPLITS.values())
    architecture = {"aarch64": "arm64", "arm64": "arm64",
                    "x86_64": "amd64", "amd64": "amd64"}.get(platform.machine().lower())
    if architecture is None:
        raise ValueError("AR-03 requires an ARM64 or AMD64 host")
    config = {
        "root": str(root),
        "campaign_id": root.name,
        "mode": args.mode,
        "max_solutions": args.max_solutions,
        "finalists": args.finalists,
        "output_count": args.output_count,
        "port": args.port,
        "services": services,
        "monitor": str(CASE / "monitor.py"),
        "image": f"arena-ar03-runner:{architecture}-cpu-v1",
        "runner_architecture": architecture,
        "resource_profile": EXECUTION_PROFILE,
        "split_sizes": dict(SPLITS),
        "assets": str(args.resources / "runner-assets"),
        "metric": str(metric),
        "processing_version": PROCESSING_VERSION,
        "dataset_id": f"ar03-fixed-{sizes}-{PROCESSING_VERSION}",
        "conditions_id": (
            f"ar03-teds-v1-docker-{architecture}-cpu-main-{sizes}-{PROCESSING_VERSION}"
            f"-{EXECUTION_PROFILE}"
        ),
        "train_data": str(private / "data/train.jsonl"),
        "train_ids": identifiers,
        "evaluation_ids": selected,
    }
    save(root / "config.json", config)
    sources = [
        {
            "split": split,
            "state_dir": str(state_root(root, config) / f"{split}-{evaluation_mode(split)}-v1"),
            "dataset_path": config["train_data"]
            if split == "train"
            else str(private / "data" / f"{split}.jsonl"),
        }
        for split in services
    ]
    save(
        private / "artifacts.json",
        {
            "output_root": str(private / "visualizations" / PROCESSING_VERSION / EXECUTION_PROFILE),
            "metric_runtime": str(metric / "runtime"),
            "sources": sources,
        },
    )


def prepare(args):
    from bootstrap import external_resources

    validate_preparation(args)
    args.resources = external_resources(args.resources)
    root = args.root.resolve()
    if root.parent != args.resources / "runs":
        raise ValueError("campaign root must be <resources>/runs/<campaign>")
    root.mkdir(parents=True, exist_ok=True)
    if (root / "config.json").exists():
        raise ValueError("operator root already prepared; do not replace campaign state")
    (root / "private").mkdir(mode=0o700)
    (root / "private/slots").mkdir(mode=0o700)
    for index in range(max(profile["execution_slots"] for profile in RESOURCE_PROFILES.values())):
        (root / "private/slots" / f"slot-{index}.lock").touch(mode=0o600)
    research_case = prepare_workspace(root)
    identifiers, selected, services = prepare_datasets(args, root, research_case)
    prepare_tokens(root)
    (root / "search").mkdir()
    Journal.create(root / "search/search.sqlite3", max_solutions=args.max_solutions)
    shutil.copytree(
        CASE / "metric",
        root / "private/metric",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    save_configuration(args, root, identifiers, selected, services)
    print(json.dumps({"prepared": True, "mode": args.mode, "authorized": False}))


def settings(root, split, config=None):
    from security import image_pins

    images = image_pins(root)
    if config is None:
        config = json.loads((root / "config.json").read_text())
    private = root / "private"
    profile = RESOURCE_PROFILES[evaluation_mode(split)]
    if Path(config["metric"]).resolve() != private / "metric":
        raise ValueError("metric must remain in the trusted operator directory")
    if Path(config["train_data"]).resolve() != private / "data/train.jsonl":
        raise ValueError("train must use the prepared operator dataset")
    return Settings(
        dataset_path=Path(config["train_data"])
        if split == "train"
        else private / "data" / f"{split}.jsonl",
        metric_path=Path(config["metric"]),
        state_dir=state_root(root, config) / f"{split}-{evaluation_mode(split)}-v1",
        token=(private / f"{split}-token").read_text().strip(),
        runner_image=images["runner"],
        release_id=evaluation_conditions(config, split),
        uses_model=False,
        split="public" if split == "public" else "private",
        finalists=config["finalists"] or 1,
        output_count=config["output_count"] or 1,
        assets_dir=Path(config["assets"]),
        runner_memory=profile["memory"],
        runner_cpus=profile["cpus"],
        runner_tmpfs_size="512m",
        runner_timeout=600,
        harnesses={
            "ar03-program": {"image": images["runner"], "uses_model": False, "network": "none"}
        },
        search_mode="campaign",
        search_journal=root / "search/search.sqlite3",
        search_max_solutions=config["max_solutions"],
        search_stop_path=private / "search-control/stop.json",
        execution_slots=profile["execution_slots"],
        slot_dir=private / "slots",
        case_id="ar-03",
    )


def serve(args):
    import uvicorn

    sys.path.insert(0, str(Path(__file__).parent))
    from security import GuardedHarness, GuardedService, SafetyGate

    root = args.root.resolve()
    config = json.loads((root / "config.json").read_text())
    if args.role == "control":
        sys.path.insert(0, str(Path(__file__).parent))
        from control import create_app as control_app

        app, port = control_app(root), config["port"]
    else:
        gate = SafetyGate(root, loaded_config=config)
        configured = settings(root, args.role, config)
        runner = GuardedHarness(
            make_runner(
                configured, configured.usage_dir or configured.state_dir.resolve() / "usage"
            ),
            gate,
            warm_evaluations=args.role == "train",
            zero_candidate_errors=args.role == "private",
        )
        app = (
            train_app(
                TrainSettings(
                    configured,
                    config.get("campaign_id", root.name),
                    "ar-03",
                    config["dataset_id"],
                    evaluation_conditions(config, "train"),
                    tracking=False,
                ),
                solve=runner,
            )
            if args.role == "train"
            else create_app(configured, solve=runner)
        )
        app = GuardedService(app, gate)
        port = int(config["services"][args.role].rsplit(":", 1)[1])
    uvicorn.run(app, host="127.0.0.1", port=port, access_log=False)


def configure_docker(private):
    """Use only a local daemon and omit host proxy credentials from Docker config."""
    sockets = (
        Path.home() / ".docker/desktop/docker.sock",
        Path.home() / ".docker/run/docker.sock",
        Path("/var/run/docker.sock"),
    )
    daemon = next((path for path in sockets if path.exists() and path.is_socket()), None)
    if daemon is None:
        raise ValueError("a local Docker daemon socket is required; no native fallback")
    docker_config = private / "docker-config"
    docker_config.mkdir(mode=0o700, parents=True, exist_ok=True)
    plugins = Path("/Applications/Docker.app/Contents/Resources/cli-plugins")
    options = {"cliPluginsExtraDirs": [str(plugins)]} if plugins.is_dir() else {}
    (docker_config / "config.json").write_text(json.dumps(options) + "\n")
    for name in ("DOCKER_CONTEXT", "DOCKER_TLS", "DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH"):
        os.environ.pop(name, None)
    os.environ.update(DOCKER_CONFIG=str(docker_config), DOCKER_HOST=f"unix://{daemon}")


def active_instructions(config):
    return (
        "# Условия активной кампании\n\n"
        f"Режим: {config['mode']}; лимит предложений: {config['max_solutions']}; "
        f"активные API split: {', '.join(config['services'])}. "
        f"K={config['finalists']}, N={config['output_count']}. "
        f"Каждого кандидата оценивай на всех {SPLITS['train']} train-страницах "
        f"и всех {SPLITS['public']} public-страницах.\n\n"
        "Score=mean(page TEDS), maximize, [0,1]. "
        f"Dataset: {config['dataset_id']}; "
        f"условия: {config['conditions_id']}. "
        "Данные фиксированы в пределах версии. "
        "Кандидаты исполняются только штатным DockerRunner на CPU. "
        "Текущая OCR-модель — PP-OCRv6_tiny_rec. "
        "Метрика/веса неизменны; обучение запрещено. Замена моделей/существенные "
        "зависимости требуют согласования. Код используемой метрики доступен только для чтения "
        "в cases/ar-03/metric; оценщик использует защищённый операторский пакет. "
        "Агенты могут свободно обмениваться доступным train-кодом, трейсами и выводами. "
        "Штатные агенты Arena/Hermes используют DeepSeek-V4.1-Flash-1017; "
        "их shell и файловые инструменты работают только внутри researcher. "
        "Train оценивается в Warm, public/private — в Cold. "
        "Публикация результатов public — только общий TEDS; private — только статус. "
        "Результаты и журнал изменяет только операторский API.\n\n"
        f"{PAGE_INDEPENDENCE}.\n\n"
        + (CASE / "campaign/start.md").read_text()
    )


def sync_workspace(compose, environment, config):
    instructions = active_instructions(config)
    files = {
        "/workspace/README.md": instructions,
        "/workspace/cases/ar-03/campaigns/active/campaign.md": instructions,
        "/workspace/preparations/README.md": (ARENA / "preparations/README.md").read_text(),
        "/workspace/cases/ar-03/README.md": instructions,
        "/workspace/cases/ar-03/client.py": (CASE / "client.py").read_text(),
        "/workspace/cases/ar-03/provenance.json": (CASE / "provenance.json").read_text(),
        "/workspace/cases/ar-03/RESEARCH.md": (CASE / "RESEARCH.md").read_text(),
        "/workspace/cases/ar-03/campaigns/main-01/campaign.md": (
            CASE / "campaign/campaign.md"
        ).read_text(),
        "/workspace/cases/ar-03/campaigns/main-01/start.md": (
            CASE / "campaign/start.md"
        ).read_text(),
    }
    for name in (
        "preparation.md",
        "metric-description.json",
    ):
        files["/workspace/cases/ar-03/campaigns/main-01/" + name] = (
            CASE / "campaign" / name
        ).read_text()
    files["/workspace/cases/ar-03/campaigns/main-01/preparations/README.md"] = (
        CASE / "campaign/preparations/catalog.md"
    ).read_text()
    reference_target = "/workspace/cases/ar-03/campaigns/main-01/baseline-reference.json"
    files[reference_target] = None
    if config.get("root"):
        reference = Path(config["root"]) / (reference_state_name(None, "cold", config) + ".json")
        if reference.is_file():
            value = json.loads(reference.read_text())
            if value.get("dataset_id") == config.get("dataset_id") and value.get(
                "conditions_id"
            ) == config.get("conditions_id"):
                files[reference_target] = reference.read_text()
    writer = (
        "import json,sys; from pathlib import Path; "
        "values=json.load(sys.stdin); "
        "[(Path(k).parent.mkdir(parents=True,exist_ok=True),"
        "Path(k).write_text(v) if v is not None else Path(k).unlink(missing_ok=True)) "
        "for k,v in values.items()]"
    )
    subprocess.run(
        compose + ["exec", "-T", "--user", "10001:10001", "researcher", "python", "-c", writer],
        input=json.dumps(files),
        text=True,
        env=environment,
        check=True,
    )


def snapshot_workspace(compose, environment):
    """Give native delegated worktrees a current public-only base commit."""
    script = r"""
import subprocess
from pathlib import Path
root=Path('/workspace')
def git(*args):
    return subprocess.run(['git','--git-dir=/workspace/.git','--work-tree=/workspace',
                           '-c','core.hooksPath=/dev/null','-c','core.fsmonitor=false',*args],cwd=root,check=True,stdout=subprocess.DEVNULL,text=True)
git('config','--global','--add','safe.directory','/workspace')
git('config','user.name','Arena researcher')
git('config','user.email','arena@localhost')
exclude=root/'.git/info/exclude'
with exclude.open('a') as f:f.write('\n.research-packages/\n.research-wheels/\n.worktrees/\n')
git('rm','--cached','-r','--ignore-unmatch','.')
allowed=['evaluator','common','prompts','preparations','README.md','AGENTS.md',
         'pyproject.toml','uv.lock','.gitignore','cases/ar-03/client.py',
         'cases/ar-03/monitor.py','cases/ar-03/provenance.json','cases/ar-03/RESEARCH.md',
         'cases/ar-03/README.md','cases/ar-03/ways/baseline','cases/ar-03/metric',
         'cases/ar-03/campaigns/active','cases/ar-03/campaigns/main-01/start.md',
         'cases/ar-03/campaigns/main-01/campaign.md',
         'cases/ar-03/campaigns/main-01/preparation.md',
         'cases/ar-03/campaigns/main-01/preparations',
         'cases/ar-03/campaigns/main-01/metric-description.json']
allowed=[name for name in allowed if (root/name).exists()]
git('add','--',*allowed)
changed=subprocess.run(['git','--git-dir=/workspace/.git','--work-tree=/workspace',
                        'diff','--cached','--quiet'],cwd=root).returncode
if changed:git('commit','-m','Prepare public research workspace')
"""
    subprocess.run(
        compose
        + ["exec", "-T", "--user", "10001:10001", "researcher", "python", "-I", "-c", script],
        env=environment,
        check=True,
    )


@contextmanager
def writable_workspace_files(workspace):
    """Docker Desktop needs owner-write for chown of macOS read-only files."""
    if platform.system() != "Darwin":
        yield
        return
    root_fd = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    changed = set()

    def owner_write(enabled):
        # Reopen safely on restoration: Git may contain more objects than the fd limit.
        for _, _, names, directory_fd in os.fwalk(".", dir_fd=root_fd, follow_symlinks=False):
            for name in names:
                try:
                    if not stat.S_ISREG(os.stat(
                        name, dir_fd=directory_fd, follow_symlinks=False,
                    ).st_mode):
                        continue
                    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                                 dir_fd=directory_fd)
                except OSError as error:
                    if error.errno in (errno.ENOENT, errno.ELOOP):
                        continue
                    raise
                try:
                    metadata = os.fstat(fd)
                    if not stat.S_ISREG(metadata.st_mode):
                        continue
                    identity = (metadata.st_dev, metadata.st_ino)
                    mode = stat.S_IMODE(metadata.st_mode)
                    if enabled and not mode & stat.S_IWUSR:
                        changed.add(identity)
                        os.fchmod(fd, mode | stat.S_IWUSR)
                    elif not enabled and identity in changed and mode & stat.S_IWUSR:
                        os.fchmod(fd, mode & ~stat.S_IWUSR)
                finally:
                    os.close(fd)

    try:
        owner_write(True)
        yield
    finally:
        try:
            owner_write(False)
        finally:
            os.close(root_fd)


def containers(args, root, config):
    from security import SafetyGate, image_pins

    images = image_pins(root)
    configure_docker(root / "private")
    environment = {
        **service_environment(),
        "AR03_OPERATOR_ROOT": str(root),
        "AR03_OPERATOR_PORT": str(config["port"]),
        "AR03_RESEARCHER_IMAGE": images["researcher"],
    }
    compose = ["docker", "compose", "-p", "ar03-isolated", "-f", str(CASE / "deploy/compose.yaml")]
    if args.command == "containers-up":
        SafetyGate(root).revoke()
        subprocess.run(compose + ["up", "-d"], env=environment, check=True)
        with writable_workspace_files(root / "research-workspace"):
            subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "--user",
                    "0",
                    "--cap-drop",
                    "ALL",
                    "--cap-add",
                    "CHOWN",
                    "--entrypoint",
                    "chown",
                    "--volume",
                    str(root / "research-workspace") + ":/workspace",
                    images["researcher"],
                    "-R",
                    "10001:10001",
                    "/workspace",
                ],
                env=environment,
                check=True,
            )
        subprocess.run(
            compose
            + [
                "exec",
                "-T",
                "--user",
                "10001:10001",
                "researcher",
                "git",
                "init",
                "-q",
                "/workspace",
            ],
            env=environment,
            check=True,
        )
        from bootstrap import prepare_research_python

        prepare_research_python(compose, environment, root.parents[1])
        sync_workspace(compose, environment, config)
        snapshot_workspace(compose, environment)
    elif args.command == "containers-down":
        SafetyGate(root).revoke()
        subprocess.run(compose + ["down"], env=environment, check=True)


def stop_services(root):
    from security import SafetyGate

    config = json.loads((root / "config.json").read_text())
    for measurement in Journal(root / "search/search.sqlite3").status()["running"]:
        binding = json.loads((root / "private/bindings" / f"{measurement}.json").read_text())
        expected = binding.get("expected_evaluation_id")
        if binding["status"] == "retryable" and binding["split"] == "train" and expected:
            path = state_root(root, config) / "train-warm-v1/evaluations" / expected / "record.json"
            if not path.exists():
                continue
            record = json.loads(path.read_text())
            if record.get("metadata", record)["status"] in ("FINISHED", "FAILED"):
                continue
        raise ValueError("wait for accepted evaluations before stopping services")
    SafetyGate(root).revoke()
    processes = root / "private/processes.json"
    if processes.exists():
        for item in json.loads(processes.read_text()):
            try:
                command = subprocess.check_output(
                    ["ps", "-p", str(item["pid"]), "-o", "command="], text=True
                )
                if str(root) in command and (
                    "operatorctl.py" in command or "operator_artifacts.py" in command
                ):
                    os.kill(item["pid"], signal.SIGTERM)
            except (ProcessLookupError, subprocess.CalledProcessError):
                pass
        processes.unlink()
    print('{"services_stopped":true}')


def wait_for_services(config):
    deadline = time.monotonic() + 20
    with httpx.Client(trust_env=False, timeout=1) as client:
        for endpoint in [*config["services"].values(), f"http://127.0.0.1:{config['port']}"]:
            while True:
                try:
                    if client.get(endpoint + "/healthz").is_success:
                        break
                except httpx.HTTPError:
                    pass
                if time.monotonic() > deadline:
                    raise RuntimeError("service startup failed; inspect private logs")
                time.sleep(0.2)


def start_services(root, config):
    from security import SafetyGate, process_started_at, startup_fingerprint

    private = root / "private"
    processes = private / "processes.json"
    if processes.exists():
        raise ValueError("process record exists; stop old services first")
    SafetyGate(root).revoke()
    configure_docker(private)
    started = []
    environment = {
        **service_environment(),
        "PYTHONPATH": str(ARENA),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    fingerprint = startup_fingerprint(root)
    environment["AR03_BOOT_FINGERPRINT"] = fingerprint
    for key in ("MLFLOW_TRACKING_URI", "ARENA_OPERATOR_MLFLOW_TRACKING_URI"):
        environment.pop(key, None)
    for role in [*config["services"], "control", "artifacts"]:
        if role == "artifacts":
            command = [
                sys.executable,
                "-B",
                str(CASE / "operator_artifacts.py"),
                "--config",
                str(private / "artifacts.json"),
                "watch",
            ]
        else:
            command = [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "serve",
                "--root",
                str(root),
                "--role",
                role,
            ]
        with (private / f"{role}.log").open("ab") as log:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
                env=environment,
            )
        started.append(
            {
                "role": role,
                "pid": process.pid,
                "started_at": process_started_at(process.pid),
                "startup_fingerprint": fingerprint,
            }
        )
    save(processes, started)
    wait_for_services(config)
    print(
        json.dumps(
            {
                "started": [p["role"] for p in started],
                "evolution_authorized": False,
            }
        )
    )


def request_operator_action(args, root, config):
    administrative = args.command in ("stop", "verify", "authorize", "pause")
    secret = root / "private/admin-token" if administrative else root / "research-token"
    if args.command in ("stop", "authorize") and not args.source_ref:
        raise ValueError("human instruction reference is required")
    body = None
    endpoint = "/progress"
    if administrative:
        endpoint = "/admin/" + args.command
        body = {"source_ref": args.source_ref, "reason": args.reason}
    with httpx.Client(trust_env=False, timeout=60) as client:
        result = client.request(
            "POST" if administrative else "GET",
            f"http://127.0.0.1:{config['port']}" + endpoint,
            json=body,
            headers={"Authorization": "Bearer " + secret.read_text().strip()},
        )
        result.raise_for_status()
        value = result.json()
        print(json.dumps(value, ensure_ascii=False))
        return value


def service_environment():
    return {
        key: value
        for key, value in os.environ.items()
        if key not in {
            "AR03_LLM_API_KEY", "OPENAI_API_KEY", "AR03_LLM_INTERFACE", "AR03_FRESH_CONTEXT",
        }
    }


def research_key():
    from dotenv import dotenv_values

    key = os.environ.get("AR03_LLM_API_KEY") or dotenv_values(
        ROOT / ".env", interpolate=False
    ).get("AR03_LLM_API_KEY")
    if not key:
        raise ValueError("Fill AR03_LLM_API_KEY in the project's .env file")
    return key


def launch_researcher(root, command):
    from dotenv import dotenv_values

    key = research_key() if command != "traces" else None
    runtime = root.parents[1] / "researcher-runtime/hermes"
    python = runtime / ".venv/bin/python"
    if not python.is_file():
        raise ValueError("prepare the researcher runtime: bootstrap --step researcher")
    environment = service_environment()
    environment.update(
        PYTHONPATH=str(ARENA) + os.pathsep + str(runtime),
        PYTHONDONTWRITEBYTECODE="1",
        HERMES_HOME=str(root / "private/researcher-home"),
    )
    if command == "run" and os.environ.get("AR03_FRESH_CONTEXT") == "1":
        environment["AR03_FRESH_CONTEXT"] = "1"
    if key is not None:
        environment["AR03_LLM_API_KEY"] = key
        interface = os.environ.get(
            "AR03_LLM_INTERFACE",
            dotenv_values(ROOT / ".env", interpolate=False).get("AR03_LLM_INTERFACE") or "",
        )
        if interface:
            environment["AR03_LLM_INTERFACE"] = interface
    subprocess.run(
        [str(python), "-B", str(CASE / "deploy/researcher.py"), command, "--root", str(root)],
        cwd=ROOT,
        env=environment,
        check=True,
    )


def operator_monitor():
    spec = importlib.util.spec_from_file_location("ar03_operator_monitor", CASE / "monitor.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def show_progress(args, root):
    monitor = operator_monitor()
    if args.watch:
        monitor.watch_operator(root, interval=args.interval)
        return
    result = monitor.operator_snapshot(root)
    monitor.save_operator_artifacts(result, root / "private/progress")
    print(json.dumps(result, ensure_ascii=False) if args.json else monitor.render_operator(result))


@contextmanager
def campaign_progress(root):
    monitor = operator_monitor()
    stopping = threading.Event()
    worker = threading.Thread(
        target=monitor.watch_operator, args=(root,),
        kwargs={"interval": 5, "stop_event": stopping, "stream": sys.stderr}, daemon=True,
    )
    worker.start()
    try:
        yield
    finally:
        stopping.set()
        worker.join()
        result = monitor.operator_snapshot(root)
        monitor.save_operator_artifacts(result, root / "private/progress")
        print(monitor.render_operator(result), file=sys.stderr)


def run_campaign(args, root, config):
    if not args.source_ref:
        raise ValueError("run requires the source reference of the human launch command")
    status = Journal(root / "search/search.sqlite3").status()
    if status.get("finalization"):
        raise ValueError("campaign is already finalized; its budget and journal cannot be reset")
    research_key()
    if not (root / "private/processes.json").exists():
        start_services(root, config)
    action = argparse.Namespace(**{**vars(args), "command": "containers-up"})
    containers(action, root, config)
    for command in ("verify", "authorize"):
        request_operator_action(
            argparse.Namespace(**{**vars(args), "command": command}), root, config
        )
    try:
        with campaign_progress(root):
            launch_researcher(root, "run")
    finally:
        request_operator_action(
            argparse.Namespace(**{**vars(args), "command": "pause"}),
            root,
            config,
        )


def reference_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,44}", value):
        raise argparse.ArgumentTypeError("reference name must use 1-45 letters, digits, _ or -")
    return value


def reference_baseline(args, root, config):
    """Serialize named warm sessions, including their shared resource accounting."""
    if getattr(args, "reference_split", "train") == "private":
        return _reference_private_baseline(args, root, config)
    if getattr(args, "reference_mode", "cold") != "warm":
        return _reference_baseline(args, root, config)
    name = getattr(args, "reference_name", None)
    if not name:
        raise ValueError("warm reference requires a separate --reference-name")
    state = state_root(root, config) / reference_state_name(name, "warm", config)
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (state / "reference.lock").open("a+b") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("this warm reference is already running") from None
        return _reference_baseline(args, root, config)


def pack_baseline(identifier):
    """Keep public documentation out of the frozen baseline candidate package."""
    from evaluator.client import pack_candidate

    candidate = pack_candidate(identifier, CASE / "ways/baseline")
    return type(candidate)(
        id=candidate.id,
        files={name: value for name, value in candidate.files.items() if name != "README.md"},
        executable_files=[name for name in candidate.executable_files if name != "README.md"],
    )


def _reference_private_baseline(args, root, config):
    """Compare the original baseline on the complete test outside the search journal."""
    from evaluator.contracts import Submission
    from evaluator.service import _write_json
    from fastapi import BackgroundTasks
    from security import GuardedHarness, SafetyGate

    if not args.source_ref:
        raise ValueError("private reference requires the human instruction source")
    if getattr(args, "reference_mode", "cold") != "cold":
        raise ValueError("private reference requires cold mode")
    if getattr(args, "reference_count", None) is not None:
        raise ValueError("private reference uses the full private split; omit --reference-count")
    state_id = reference_state_name(getattr(args, "reference_name", None), "cold", config)
    state_id += "-private-cold-v1"
    configured = replace(
        settings(root, "private", config),
        state_dir=state_root(root, config) / state_id,
        release_id=evaluation_conditions(config, "private") + "-baseline-reference",
        finalists=1, output_count=1,
        search_mode="standalone", search_journal=None,
        search_max_solutions=None, search_stop_path=None,
    )
    configure_docker(root / "private")
    gate = SafetyGate(root, loaded_config=config)
    gate.require_live()
    runner = GuardedHarness(make_runner(configured, configured.state_dir / "usage"), gate,
                            zero_candidate_errors=True)
    app = create_app(configured, solve=runner)
    candidate = pack_baseline("baseline-reference")
    monitor = operator_monitor()
    total = sum(bool(line.strip()) for line in configured.dataset_path.read_bytes().splitlines())
    background = BackgroundTasks()
    endpoint = next(route.endpoint for route in app.routes
                    if route.path == "/v1/evaluations" and "POST" in route.methods)
    endpoint(Submission(candidates=[candidate]), background)
    record_path = next(configured.state_dir.glob("*/record.json"))
    details = record_path.parent / "details/baseline-reference.json"
    stopping = threading.Event()

    def show():
        record = json.loads(record_path.read_text())
        completed, _, _, _ = monitor._closed_counters(details, total)
        print(f"baseline test {monitor._bar(completed, total)} {completed}/{total} "
              f"{record['status']}", file=sys.stderr, flush=True)

    def watch():
        while not stopping.is_set():
            try:
                show()
            except (OSError, ValueError, KeyError):
                print("Baseline progress temporarily unavailable", file=sys.stderr, flush=True)
            if stopping.wait(5):
                break

    print(json.dumps({"private_baseline_record": str(record_path), "pages": total}), flush=True)
    worker = threading.Thread(target=watch, daemon=True)
    worker.start()
    try:
        asyncio.run(background())
    finally:
        stopping.set()
        worker.join()
    show()
    record = json.loads(record_path.read_text())
    if record["status"] != "complete":
        raise RuntimeError("private baseline reference failed; retain its existing checkpoint")
    result = {
        "kind": "baseline_reference", "split": "private", "status": record["status"],
        "counts_toward_proposal_budget": False,
        "candidate_digest": candidate.digest(), "pages": total,
        "dataset_id": config["dataset_id"],
        "conditions_id": evaluation_conditions(config, "private"),
        "metric_version": record["provenance"]["metric"]["version"],
        "execution_slots": configured.execution_slots,
        "runner_cpus": configured.runner_cpus, "runner_memory": configured.runner_memory,
        "source_ref": args.source_ref, "record": str(record_path), "metrics": record["scores"][0],
    }
    destination = root / "private" / f"{state_id}.json"
    _write_json(destination, result)
    print(json.dumps({**result, "result": str(destination)}), flush=True)
    return result


def _close_reference_sessions(sessions):
    """Attempt every cleanup and retain trusted timing even when cleanup fails."""
    seconds, errors = 0.0, []
    for session in sessions:
        started = time.monotonic()
        try:
            duration = session.close()
            if (
                isinstance(duration, bool)
                or not isinstance(duration, int | float)
                or not math.isfinite(duration)
                or duration < 0
            ):
                raise ValueError("invalid warm session shutdown time")
        except BaseException as error:
            measured = time.monotonic() - started
            duration = getattr(error, "wall_seconds", None)
            if (
                isinstance(duration, bool)
                or not isinstance(duration, int | float)
                or not math.isfinite(duration)
                or duration < 0
            ):
                duration = measured
            else:
                duration = max(duration, measured)
            errors.append(error)
        seconds += duration
    return seconds, errors


def _cached_warm_reference(record_path, marker_path, evaluation_id):
    from evaluator.checkpoints import read_document

    # No admitted record means no answer could have been produced. An interrupted
    # pre-admission attempt can be retried without creating a second answer.
    if not record_path.exists():
        return False
    try:
        marker = json.loads(marker_path.read_text())
        record = read_document(record_path)
        duration = marker.get("session_shutdown_seconds")
        valid = (
            not isinstance(duration, bool)
            and isinstance(duration, int | float)
            and math.isfinite(duration)
            and duration >= 0
            and marker.get("evaluation_id") == evaluation_id
            and marker.get("status") == "complete"
            and record.get("status") == "FINISHED"
            and record.get("warm_session_finalization") == "complete"
            and marker.get("session_shutdown_seconds") == record.get("session_shutdown_seconds")
        )
    except (OSError, ValueError, AttributeError):
        valid = False
    if not valid:
        raise RuntimeError("warm reference finalization is incomplete or failed; retain its state")
    return True


def _finalize_warm_reference(
    record_path,
    marker_path,
    evaluation_id,
    shutdown_seconds,
    body_error,
    cleanup_errors,
):
    from evaluator.checkpoints import read_document
    from evaluator.train import _save

    if not record_path.exists():
        # Admission failed before the evaluator created a record or ran a solver.
        marker_path.unlink(missing_ok=True)
        return
    errors = ([body_error] if body_error is not None else []) + cleanup_errors
    marker = {
        "evaluation_id": evaluation_id,
        "status": "failed" if errors else "pending",
        "session_shutdown_seconds": shutdown_seconds,
        "errors": [type(error).__name__ for error in errors],
    }
    # A failed cleanup must remain visible even if updating the record fails.
    _save(marker_path, marker)
    record = read_document(record_path)
    failed = bool(errors) or record["status"] != "FINISHED"
    status = "failed" if failed else "complete"
    total = record.get("session_shutdown_seconds", 0.0) + shutdown_seconds
    record["session_shutdown_seconds"] = total
    record["warm_session_finalization"] = status
    record["metrics"]["solver_seconds"] += shutdown_seconds
    record["metrics"]["wall_seconds"] += shutdown_seconds
    if failed:
        record["status"] = "FAILED"
        record["metrics"].pop("score", None)
        record.setdefault(
            "error",
            {
                "type": "WarmSessionFinalizationError",
                "message": "warm session finalization failed",
            },
        )
    _save(record_path, record)
    # Commit success only after both teardown and its resource record are durable.
    _save(marker_path, {**marker, "status": status, "session_shutdown_seconds": total})


def _reference_baseline(args, root, config):
    """An operator-authorized reference run, outside the proposal journal."""
    invocation_started = time.monotonic()
    from evaluator.checkpoints import read_document
    from evaluator.train import TrainSubmission, _digest, _save
    from fastapi import BackgroundTasks
    from security import GuardedHarness, SafetyGate

    if not args.source_ref:
        raise ValueError("reference requires the human instruction source")
    name = getattr(args, "reference_name", None)
    if name:
        reference_name(name)
    reference_id = "baseline-reference" + ("-" + name if name else "")
    mode = getattr(args, "reference_mode", "cold")
    if mode not in ("cold", "warm") or mode == "warm" and not name:
        raise ValueError("warm reference requires a separate --reference-name")
    state_id = reference_state_name(name, mode, config)
    conditions_id = config["conditions_id"] + f"-reference-{mode}"
    example_ids = config["evaluation_ids"]
    if count := getattr(args, "reference_count", None):
        if not name or not 1 <= count <= len(example_ids):
            raise ValueError("reference count needs a name and must be within the prepared subset")
        example_ids = example_ids[:count]
    elif count is not None:
        raise ValueError("reference count must be positive")
    configure_docker(root / "private")
    gate = SafetyGate(root, loaded_config=config)
    gate.require_live()
    configured = replace(
        settings(root, "train", config),
        runner_cpus=RESOURCE_PROFILES[mode]["cpus"],
        runner_memory=RESOURCE_PROFILES[mode]["memory"],
        execution_slots=RESOURCE_PROFILES[mode]["execution_slots"],
        state_dir=state_root(root, config) / state_id,
        release_id=conditions_id,
        search_mode="standalone",
        search_journal=None,
        search_max_solutions=None,
        search_stop_path=None,
    )
    dataset_id = config["dataset_id"]
    index_path = root / "private/cache" / config["processing_version"] / "train-index.json"
    original = make_runner(configured, configured.state_dir / "usage")
    sessions = []
    body_error, body_traceback, finalization_error = None, None, None
    fresh_warm = False
    try:
        selection = {}
        if mode == "warm":
            from warm_runner import WarmDockerRunner

            default = WarmDockerRunner(original.default_runner)
            sessions.append(default)
            registry = {}
            for key, value in original.registry.items():
                registry[key] = WarmDockerRunner(value)
                sessions.append(registry[key])
            original = HarnessRunner(default, registry)
            selection = {
                "example_ids": tuple(example_ids),
                "dataset_index_path": index_path,
            }
        runner = (
            GuardedHarness(original, gate, allow_warm=True)
            if mode == "warm"
            else GuardedHarness(original, gate)
        )
        app = train_app(
            TrainSettings(
                configured,
                config.get("campaign_id", root.name),
                "ar-03",
                dataset_id,
                conditions_id,
                tracking=False,
                **selection,
            ),
            solve=runner,
        )
        candidate = pack_baseline(reference_id)
        submission = TrainSubmission(candidate=candidate, example_ids=example_ids)
        evaluation_id = _digest([candidate.digest(), example_ids])
        record_path = configured.state_dir / "evaluations" / evaluation_id / "record.json"
        marker_path = record_path.with_name("warm-session.json")
        cached = mode == "warm" and _cached_warm_reference(
            record_path,
            marker_path,
            evaluation_id,
        )
        if cached:
            response = {"evaluation_id": evaluation_id}
        else:
            if mode == "warm":
                _save(
                    marker_path,
                    {
                        "evaluation_id": evaluation_id,
                        "status": "pending",
                        "session_shutdown_seconds": 0.0,
                    },
                )
                fresh_warm = True
            background = BackgroundTasks()
            endpoint = next(
                route.endpoint
                for route in app.routes
                if route.path == "/v1/evaluations" and "POST" in route.methods
            )
            response = json.loads(endpoint(submission, background).body)
            if mode == "warm" and response.get("evaluation_id") != evaluation_id:
                raise RuntimeError("warm reference evaluation identity changed")
        print(json.dumps({"reference_started": response["evaluation_id"]}), flush=True)
        if not cached:
            asyncio.run(background())
    except BaseException as error:
        body_error, body_traceback = error, error.__traceback__
    finally:
        shutdown_seconds, cleanup_errors = _close_reference_sessions(sessions)
        if fresh_warm:
            try:
                _finalize_warm_reference(
                    record_path,
                    marker_path,
                    evaluation_id,
                    shutdown_seconds,
                    body_error,
                    cleanup_errors,
                )
            except BaseException as error:
                finalization_error = error
    if body_error is not None:
        if cleanup_errors:
            body_error.add_note("Warm cleanup also failed; finalization did not complete.")
        if finalization_error is not None:
            body_error.add_note("Warm session resource finalization could not be fully saved.")
        raise body_error.with_traceback(body_traceback)
    if cleanup_errors:
        if finalization_error is not None:
            cleanup_errors[0].add_note("Warm session finalization could not be saved.")
        raise cleanup_errors[0]
    if finalization_error is not None:
        raise finalization_error
    record_path = configured.state_dir / "evaluations" / response["evaluation_id"] / "record.json"
    record = read_document(record_path)
    if record["status"] != "FINISHED":
        raise RuntimeError("baseline reference failed; retain its existing checkpoint")
    metrics = dict(record["metrics"])
    result = {
        "kind": "baseline_reference",
        "counts_toward_proposal_budget": False,
        "candidate_digest": candidate.digest(),
        "evaluation_id": response["evaluation_id"],
        "pages": len(record["example_ids"]),
        "status": record["status"],
        "metric_version": record["params"]["metric_version"],
        "dataset_id": dataset_id,
        "subset_id": record["params"]["subset_id"],
        "conditions_id": conditions_id,
        "device": "cpu",
        "metrics": metrics,
        "source_ref": args.source_ref,
        "execution_slots": configured.execution_slots,
        "runner_cpus": configured.runner_cpus,
        "runner_memory": configured.runner_memory,
        "invocation_seconds": time.monotonic() - invocation_started,
    }
    if mode == "warm":
        result.update(
            execution_mode="warm-program-v1",
            session_shutdown_seconds=record.get("session_shutdown_seconds", 0.0),
            invocation_seconds=time.monotonic() - invocation_started,
        )
        stage_timings = []
        for row in record.get("examples", []):
            path = configured.state_dir / "usage/timings" / f"{row.get('run_id')}.json"
            if path.is_file():
                stage_timings.append(
                    {
                        "example_id": row["example_id"],
                        "runner_seconds": row["resources"]["solver"]["wall_seconds"],
                        "seconds": json.loads(path.read_text()),
                    }
                )
        if stage_timings:
            result["stage_timings"] = stage_timings
    save(root / f"{state_id}.json", result)
    print(json.dumps(result), flush=True)


def lifecycle(args):
    root = args.root.resolve()
    config = json.loads((root / "config.json").read_text())
    if args.command in ("arm", "research", "authorize"):
        raise ValueError("separate authorization/launch is disabled; use run --source-ref ...")
    if args.command == "reference":
        reference_baseline(args, root, config)
    elif args.command == "run":
        run_campaign(args, root, config)
    elif args.command in ("containers-up", "containers-down"):
        containers(args, root, config)
    elif args.command in ("llm-check", "traces"):
        launch_researcher(root, "check" if args.command == "llm-check" else "traces")
    elif args.command == "progress":
        show_progress(args, root)
    elif args.command == "start":
        start_services(root, config)
    elif args.command == "services-down":
        stop_services(root)
    else:
        request_operator_action(args, root, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "bootstrap",
            "export",
            "reference",
            "prepare",
            "serve",
            "start",
            "run",
            "verify",
            "pause",
            "stop",
            "services-down",
            "progress",
            "containers-up",
            "containers-down",
            "llm-check",
            "traces",
            "pack-data",
        ),
    )
    parser.add_argument("--root", type=Path, help="Default: <resources>/runs/main-01")
    parser.add_argument("--mode", choices=("main",), default="main")
    parser.add_argument("--max-solutions", type=int, default=15)
    parser.add_argument("--finalists", type=int, default=5)
    parser.add_argument("--output-count", type=int, default=1)
    parser.add_argument("--closed-source", type=Path)
    parser.add_argument(
        "--resources",
        type=Path,
        default=Path(
            os.environ.get("AR03_RESOURCES", str(ROOT.parent / f"{ROOT.name}-operator"))
        ),
        help="External operator resources: data/arena and runner-assets",
    )
    parser.add_argument("--port", type=int, default=8799)
    parser.add_argument("--role", choices=("train", "public", "private", "control"))
    parser.add_argument("--reason", default="Operator requested stop")
    parser.add_argument("--source-ref")
    parser.add_argument("--watch", action="store_true", help="Watch operator-only page progress")
    parser.add_argument("--interval", type=float, default=5, help="Progress refresh seconds")
    parser.add_argument("--json", action="store_true", help="Print operator progress JSON")
    parser.add_argument("--include-originals", action="store_true",
                        help="Include selected JPEG/annotations in the private operator archive")
    parser.add_argument("--dataset-archive", type=Path,
                        help="Local private operator archive, kept outside the repository")
    parser.add_argument(
        "--reference-name",
        type=reference_name,
        help="Separate reference state and result name, e.g. timing-10; keep named runs immutable",
    )
    parser.add_argument(
        "--reference-count",
        type=int,
        help="Evaluate exactly this many first prepared train IDs; requires --reference-name",
    )
    parser.add_argument(
        "--reference-split",
        choices=("train", "private"),
        default="train",
        help="Private: original baseline on the full closed test, cold only",
    )
    parser.add_argument(
        "--reference-mode",
        choices=("cold", "warm"),
        default="cold",
        help="Warm: one isolated program process for a named train series; separate conditions",
    )
    parser.add_argument(
        "--step", choices=("data", "models", "images", "researcher", "all"), default="all"
    )
    parser.add_argument(
        "--output", type=Path, help="Publication directory (export) or dataset archive (pack-data)"
    )
    parser.add_argument("--skill", type=Path, help="Existing operator-approved Skill directory")
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be finite and positive")
    if args.root is None:
        args.root = args.resources / "runs/main-01"
    if args.command == "bootstrap":
        from bootstrap import bootstrap

        bootstrap(args)
    elif args.command == "pack-data":
        sys.path.insert(0, str(CASE / "ways/baseline/runtime"))
        from dataset.bundle import pack_dataset

        destination = args.output or (
            args.resources / "distribution/ar03-operator-data-100-100-200-v2.tar.gz"
        )
        if destination.resolve().is_relative_to(ROOT):
            raise ValueError("dataset archives must stay outside the source repository")
        print(json.dumps(pack_dataset(
            args.resources / "data", destination, include_originals=args.include_originals,
        ), ensure_ascii=False))
    elif args.command == "export":
        from publication import export_campaign

        export_campaign(args)
    elif args.command == "prepare":
        prepare(args)
    elif args.command == "serve":
        serve(args)
    else:
        lifecycle(args)


if __name__ == "__main__":
    main()
