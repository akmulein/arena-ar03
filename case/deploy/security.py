"""Host-side, instance-bound safety gate for the existing Arena services."""

import hashlib
import json
import math
import os
import shlex
import subprocess
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from evaluator.reliability import empty_usage, validate_timing
from evaluator.runner import DockerRunner, HarnessRunner, RunnerError, SolveResult
from fastapi import HTTPException
from fastapi.responses import JSONResponse
from probes import RESEARCHER

DEPLOY = Path(__file__).resolve().parent
PINS = json.loads((DEPLOY / "images.json").read_text())
SERVICES = ("researcher", "network-guard", "api-relay", "egress-proxy")
CANDIDATE_ERROR_ANSWER = json.dumps({
    "prediction": {}, "detections": [], "error": "candidate_process_exit_1",
}, separators=(",", ":"))
APPROVED_MODEL_FILES = frozenset(
    {
        "models/DocLayout-YOLO/doclayout_yolo_docstructbench_imgsz1024.pt",
        "models/SLANet_plus/config.json",
        "models/SLANet_plus/inference.json",
        "models/SLANet_plus/inference.pdiparams",
        "models/SLANet_plus/inference.yml",
        "models/PP-OCRv6_tiny_rec/inference.json",
        "models/PP-OCRv6_tiny_rec/inference.pdiparams",
        "models/PP-OCRv6_tiny_rec/inference.yml",
    }
)


def image_pins(root):
    """Local immutable image identities, written only by operator bootstrap."""
    path = Path(root).resolve().parents[1] / "images.json" if root else DEPLOY / "images.json"
    images = json.loads(path.read_text()) if path.exists() else PINS
    if set(images) != {"researcher", "runner"} or any(
        not isinstance(value, str)
        or not value.startswith("sha256:")
        or len(value) != 71
        or any(char not in "0123456789abcdef" for char in value[7:])
        for value in images.values()
    ):
        raise ValueError("operator image pins must contain immutable local image IDs")
    return images


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + str(threading.get_ident()) + ".pending")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.chmod(0o600)
    temporary.replace(path)


def file_signature(path):
    st = path.stat()
    return [st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_mode, st.st_uid]


def validate_assets(directory):
    directory = Path(directory)
    entries = list(directory.rglob("*"))
    files = {path.relative_to(directory).as_posix() for path in entries if path.is_file()}
    if (
        directory.is_symlink()
        or not directory.is_dir()
        or {path.name for path in directory.iterdir()} != {"models"}
        or files != APPROVED_MODEL_FILES
        or any(path.is_symlink() for path in entries)
        or any(not path.is_dir() and not path.is_file() for path in entries)
    ):
        raise ValueError("runner assets must contain exactly the approved model files, no symlinks")


def startup_files(root):
    repo = DEPLOY.parents[1]
    paths = {
        path
        for path in DEPLOY.iterdir()
        if path.is_file()
        and path.suffix in (".py", ".yaml", ".sh", ".json", ".conf", ".Dockerfile", ".dockerignore")
    }
    for directory in (repo / "arena/evaluator", repo / "arena/runner"):
        paths.update(directory.rglob("*.py"))
    paths.update(
        DEPLOY.parent / name for name in ("monitor.py", "operator_artifacts.py")
    )
    paths.update((repo / "pyproject.toml", repo / "uv.lock", root / "config.json"))
    local_images = root.parents[1] / "images.json"
    if local_images.exists():
        paths.add(local_images)
    paths.update(path for path in (root / "private/metric").rglob("*") if path.is_file())
    return {str(path): file_signature(path) for path in sorted(paths)}


def startup_fingerprint(root):
    return digest(startup_files(Path(root)))


def process_started_at(pid):
    environment = dict(os.environ, LC_ALL="C", TZ="UTC")
    started = subprocess.check_output(
        ["ps", "-p", str(pid), "-o", "lstart="], env=environment, text=True
    ).strip()
    if not started:
        raise ValueError("operator process is unavailable")
    return started


def operator_processes(root, fingerprint, *, full=True):
    processes = json.loads((root / "private/processes.json").read_text())
    if not processes:
        raise ValueError("operator processes are not registered")
    for process in processes:
        if process.get("startup_fingerprint") != fingerprint:
            raise ValueError("operator process uses an old configuration or trusted code")
        if full:
            if process_started_at(process["pid"]) != process.get("started_at"):
                raise ValueError("operator process start time changed")
        else:
            os.kill(process["pid"], 0)
    return processes


def clean_source(source):
    return source.removeprefix("/host_mnt")


def runtime_signature(row):
    result = {key: row[key] for key in ("Id", "Image", "Config", "HostConfig", "NetworkSettings")}
    result["Mounts"] = sorted(row["Mounts"], key=lambda mount: mount["Destination"])
    result["StartedAt"] = row["State"]["StartedAt"]
    result["Running"] = row["State"].get("Running", False)
    result["Paused"] = row["State"].get("Paused", False)
    for network in result["NetworkSettings"]["Networks"].values():
        for key in ("Aliases", "DNSNames"):
            if isinstance(network.get(key), list):
                network[key] = sorted(network[key])
    return result


def docker(*arguments, timeout=10):
    environment = dict(os.environ)
    for key in ("DOCKER_CONTEXT", "DOCKER_TLS", "DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH"):
        environment.pop(key, None)
    if not environment.get("DOCKER_HOST", "").startswith("unix://"):
        raise ValueError("local Docker configuration is required")
    return subprocess.check_output(
        ["docker", *arguments], env=environment, text=True, timeout=timeout
    )


def owned_runners(root):
    names = docker("ps", "-q", "--filter", "name=arena-runner-").split()
    if not names:
        return []
    records = json.loads(docker("inspect", *names))
    state = root / "private/state"
    return [
        row
        for row in records
        if any(
            m["Destination"] == "/candidate"
            and Path(clean_source(m["Source"])).is_relative_to(state)
            for m in row["Mounts"]
        )
    ]


def researcher_checks(record, root):
    host, config = record["HostConfig"], record["Config"]
    mounts = {
        m["Destination"]: (clean_source(m["Source"]), m["RW"])
        for m in record["Mounts"]
        if m["Type"] == "bind"
    }
    expected = {
        "/workspace": (str(root / "research-workspace"), True),
        "/search": (str(root / "search"), False),
        "/run/secrets/submit-token": (str(root / "research-token"), False),
        "/workspace/cases/ar-03/_local/train.jsonl": (
            str(root / "private/data/train.jsonl"),
            False,
        ),
        "/workspace/cases/ar-03/metric": (str(root / "private/metric"), False),
    }
    volumes = [m for m in record["Mounts"] if m["Type"] == "volume"]
    return (
        record["State"]["Running"]
        and not record["State"]["Paused"]
        and record["Image"] == image_pins(root)["researcher"]
        and config["User"] == "10001:10001"
        and host["ReadonlyRootfs"]
        and not host["Privileged"]
        and host["CapDrop"] == ["ALL"]
        and not host["CapAdd"]
        and "no-new-privileges" in " ".join(host["SecurityOpt"])
        and host["PidMode"] != "host"
        and host["IpcMode"] != "host"
        and host["NetworkMode"].startswith("container:")
        and mounts == expected
        and not volumes
    )


def validate_runner(runner, root=None, *, allow_warm=False, warm_profile=False):
    from warm_runner import RESOURCE_PROFILES

    profile = RESOURCE_PROFILES["warm" if allow_warm or warm_profile else "cold"]
    allowed_types = (DockerRunner,)
    if allow_warm:
        from warm_runner import WarmDockerRunner

        allowed_types += (WarmDockerRunner,)
    if (
        type(runner) not in allowed_types
        or runner.image != image_pins(root)["runner"]
        or runner.network != "none"
        or runner.uses_model
        or runner.supports_build
        or runner.supports_asset_selection
        or runner.build_output_dir is not None
        or runner.tmpfs_exec
        or runner.memory != profile["memory"]
        or runner.cpus != profile["cpus"]
        or runner.pids_limit != 128
        or runner.tmpfs_size != "512m"
    ):
        raise RunnerError("unsafe runner configuration; no native fallback")
    if root is not None and runner.assets_dir != root.parents[1] / "runner-assets":
        raise RunnerError("runner assets must be the approved model-only directory")
    validate_assets(runner.assets_dir)


def sidecar_checks(name, row):
    host = row["HostConfig"]
    caps = {
        "network-guard": ["NET_ADMIN"],
        "api-relay": [],
        "egress-proxy": ["SETUID", "SETGID", "CHOWN", "DAC_OVERRIDE"],
    }
    networks = {"ar03-isolated_research"}
    if name != "network-guard":
        networks.add("ar03-isolated_outbound")
    return (
        host["ReadonlyRootfs"]
        and host["CapDrop"] == ["ALL"]
        and sorted(cap.removeprefix("CAP_") for cap in host["CapAdd"] or []) == sorted(caps[name])
        and "no-new-privileges" in " ".join(host["SecurityOpt"])
        and host["PidMode"] != "host"
        and host["IpcMode"] != "host"
        and not row["Mounts"]
        and set(row["NetworkSettings"]["Networks"]) == networks
    )


def firewall_normalized(text):
    rules = []
    for line in text.splitlines():
        tokens = shlex.split(line)
        normalized = []
        index = 0
        while index < len(tokens):
            if tokens[index] == "-m" and tokens[index + 1] in ("tcp", "udp"):
                index += 2
            elif tokens[index] == "--reject-with":
                index += 2
            else:
                normalized.append(",".join(sorted(tokens[index].split(","))).removesuffix("/32"))
                index += 1
        rules.append(normalized)
    return rules


FIREWALL = """-P OUTPUT DROP
-A OUTPUT -d 127.0.0.11 -j REJECT
-A OUTPUT -p udp --dport 53 -j REJECT
-A OUTPUT -p tcp --dport 53 -j REJECT
-A OUTPUT -o lo -j ACCEPT
-A OUTPUT -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT
-A OUTPUT -d 172.29.83.20 -p tcp --dport 8080 -j ACCEPT
-A OUTPUT -d 172.29.83.30 -p tcp --dport 3128 -j ACCEPT
-P OUTPUT DROP
-A OUTPUT -o lo -j ACCEPT
"""


class SafetyGate:
    def __init__(self, root, loaded_config=None):
        self.root = Path(root).resolve()
        self.private = self.root / "private"
        self.admission = self.private / "security/admission.json"
        self.lock = threading.RLock()
        self.startup_fingerprint = startup_fingerprint(self.root)
        self.loaded_config = loaded_config

    def revoke(self):
        with self.lock:
            existed = self.admission.exists()
            self.admission.unlink(missing_ok=True)
        if existed:
            try:
                for row in owned_runners(self.root):
                    docker("rm", "--force", row["Id"])
            except Exception:
                pass  # Admission and result publication remain blocked if Docker is unavailable.

    def snapshot(self, *, full=True):
        current = startup_fingerprint(self.root)
        expected = os.environ.get("AR03_BOOT_FINGERPRINT", self.startup_fingerprint)
        config = json.loads((self.root / "config.json").read_text())
        if (
            current != self.startup_fingerprint or expected != current
            or self.loaded_config is not None and self.loaded_config != config
        ):
            raise HTTPException(423, "operator restart required")
        try:
            processes = operator_processes(self.root, current, full=full)
        except (OSError, ValueError, subprocess.SubprocessError):
            raise HTTPException(423, "operator restart required") from None
        names = ["ar03-isolated-" + name + "-1" for name in SERVICES]
        records = json.loads(docker("inspect", *names))
        by_name = dict(zip(SERVICES, records, strict=True))
        if any(not row["State"]["Running"] or row["State"]["Paused"] for row in records):
            raise ValueError("infrastructure component is unavailable")
        assets = Path(config["assets"])
        if full:
            images = image_pins(self.root)
            if not researcher_checks(by_name["researcher"], self.root):
                raise ValueError("unsafe researcher configuration")
            for name, row in by_name.items():
                if row["Image"] != images["researcher"] or row["HostConfig"]["Privileged"] or (
                    name != "researcher" and not sidecar_checks(name, row)
                ):
                    raise ValueError("unsafe sidecar configuration: " + name)
            if by_name["researcher"]["HostConfig"]["NetworkMode"] != (
                "container:" + by_name["network-guard"]["Id"]
            ):
                raise ValueError("researcher is outside its network guard")
            fw = docker("exec", names[1], "sh", "-c", "iptables -S OUTPUT && ip6tables -S OUTPUT")
            if firewall_normalized(fw) != firewall_normalized(FIREWALL):
                raise ValueError("network policy differs from the approved configuration")
            if (
                Path(config["metric"]).resolve() != self.private / "metric"
                or Path(config["train_data"]).resolve() != self.private / "data/train.jsonl"
                or assets != self.root.parents[1] / "runner-assets"
            ):
                raise ValueError("datasets, metric and assets must stay in operator directories")
            for split, endpoint in config["services"].items():
                offset = {"train": 1, "public": 2, "private": 3}[split]
                if endpoint != f"http://127.0.0.1:{config['port'] + offset}":
                    raise ValueError("evaluation must use the configured local Arena service")
            validate_assets(assets)
            runner_image = json.loads(docker("image", "inspect", images["runner"]))[0]
            if runner_image["Id"] != images["runner"]:
                raise ValueError("runner image is unavailable")
        state = {
            "startup_fingerprint": current,
            "containers": [runtime_signature(row) for row in records],
            "processes": processes,
            "resources": {str(path): file_signature(path) for path in assets.rglob("*")},
            "datasets": {str(path): file_signature(path)
                         for path in (self.private / "data").glob("*.jsonl")},
        }
        return digest(state), by_name

    def _state(self):
        state = json.loads(self.admission.read_text())
        if (
            state.get("startup_fingerprint") != self.startup_fingerprint
            or not isinstance(state.get("fingerprint"), str)
            or type(state.get("authorized")) is not bool
        ):
            raise ValueError("invalid infrastructure admission")
        return state

    def require_live(self, *, full=True):
        with self.lock:
            try:
                state = self._state()
                actual, _ = self.snapshot(full=full)
                if state["fingerprint"] != actual:
                    raise ValueError("infrastructure changed")
                return state
            except Exception:
                self.revoke()
                raise HTTPException(423, "security verification required") from None

    def require_permission(self, *, full=True, allow_paused=False):
        state = self.require_live(full=full)
        if not state["authorized"] and not (allow_paused and state.get("source_ref")):
            raise HTTPException(423, "evolution is not authorized")
        return state

    def refresh(self):
        try:
            self.require_live(full=False)
        except HTTPException:
            pass

    def status(self):
        # Verification probes call /status while verify holds this lock.
        if not self.lock.acquire(blocking=False):
            return {"verified": False, "authorized": False}
        try:
            self.refresh()
            try:
                state = self._state()
                return {"verified": True, "authorized": state["authorized"]}
            except Exception:
                return {"verified": False, "authorized": False}
        finally:
            self.lock.release()

    def authorize(self, source_ref):
        if not source_ref:
            raise HTTPException(422, "human permission reference required")
        with self.lock:
            state = self.require_live()
            atomic_json(self.admission, {**state, "authorized": True, "source_ref": source_ref})
        return self.status()

    def pause(self):
        with self.lock:
            self.refresh()
            if self.admission.exists():
                atomic_json(self.admission, {**self._state(), "authorized": False})
        return self.status()

    def verify(self):
        with self.lock:
            self.revoke()
            before, _ = self.snapshot()
            output = docker(
                "exec", "ar03-isolated-researcher-1", "/opt/arena/.venv/bin/python", "-I", "-c",
                RESEARCHER, timeout=30,
            )
            checks = json.loads(output)
            after, _ = self.snapshot(full=False)
            if not checks or not all(value is True for value in checks.values()) or before != after:
                raise HTTPException(423, "researcher isolation failed or infrastructure changed")
            atomic_json(self.admission, {
                "startup_fingerprint": self.startup_fingerprint, "fingerprint": after,
                "authorized": False, "checked_at": datetime.now(UTC).isoformat(),
            })
            return {"passed": len(checks), "total": len(checks), "authorized": False}


class GuardedHarness(HarnessRunner):
    def __init__(self, original, gate, *, allow_warm=False, warm_evaluations=False,
                 zero_candidate_errors=False):
        if warm_evaluations and allow_warm:
            raise ValueError("evaluation sessions require cold runner prototypes")
        validate_runner(original.default_runner, gate.root, allow_warm=allow_warm,
                        warm_profile=warm_evaluations)
        for runner in original.registry.values():
            validate_runner(runner, gate.root, allow_warm=allow_warm,
                            warm_profile=warm_evaluations)
        super().__init__(original.default_runner, dict(original.registry))
        self.gate = gate
        self.warm_evaluations = warm_evaluations
        self.zero_candidate_errors = zero_candidate_errors
        if warm_evaluations:
            self.evaluation_session = self._evaluation_session

    def provenance(self):
        result = super().provenance()
        if self.warm_evaluations:
            configuration = {key: value for key, value in result.items() if key != "digest"}
            configuration["default"]["execution_mode"] = "warm-program-v1"
            for runner in configuration["registry"].values():
                runner["execution_mode"] = "warm-program-v1"
            return {**configuration, "digest": digest(configuration)}
        return result

    @contextmanager
    def _evaluation_session(self):
        from warm_runner import WarmDockerRunner

        sessions = {}
        scope = None

        def create(original):
            key = id(original)
            if key not in sessions:
                sessions[key] = WarmDockerRunner(original)
            return sessions[key]

        try:
            original = HarnessRunner(create(self.default_runner), {
                name: create(runner) for name, runner in self.registry.items()
            })
            scope = GuardedHarness(original, self.gate, allow_warm=True)
            scope.evaluation_finalized = False
            yield scope
        finally:
            seconds, errors = 0.0, []
            for session in sessions.values():
                started = time.monotonic()
                try:
                    duration = validate_timing(session.close(), "session teardown", allow_zero=True)
                except BaseException as error:
                    duration = getattr(error, "wall_seconds", None)
                    if (
                        isinstance(duration, bool) or not isinstance(duration, int | float)
                        or not math.isfinite(duration) or duration < 0
                    ):
                        duration = time.monotonic() - started
                    errors.append(error)
                seconds += duration
            if scope is not None:
                scope.evaluation_finalized = not errors
                scope.evaluation_resources = {"solver": {
                    "usage": empty_usage(), "wall_seconds": seconds,
                    "wall_seconds_complete": not errors,
                }}
            if errors:
                raise errors[0]

    def __call__(self, candidate_dir, input_text):
        if self.warm_evaluations:
            raise RunnerError("warm train runner requires an evaluation session")
        # Revocation cancels accepted work without inspecting Docker on every page.
        try:
            self.gate._state()
        except Exception:
            self.gate.revoke()
            raise RunnerError("security verification required") from None
        try:
            return super().__call__(candidate_dir, input_text)
        except RunnerError as error:
            # A pinned model-free program exited unsuccessfully. Docker setup,
            # transport, timeout, admission and unknown-accounting failures still abort.
            if not self.zero_candidate_errors or error.exit_code != 1 or (
                error.usage != empty_usage() or not isinstance(error.run_id, str)
                or isinstance(error.wall_seconds, bool)
                or not isinstance(error.wall_seconds, int | float)
                or not math.isfinite(error.wall_seconds) or error.wall_seconds < 0
            ):
                raise
            self.gate._state()
            return SolveResult(CANDIDATE_ERROR_ANSWER, error.usage,
                               error.wall_seconds, error.run_id)


class GuardedService:
    def __init__(self, app, gate):
        self.app, self.gate = app, gate

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "POST":
            try:
                self.gate.require_permission()
            except HTTPException as error:
                await JSONResponse({"detail": error.detail}, status_code=error.status_code)(
                    scope, receive, send
                )
                return
        await self.app(scope, receive, send)
