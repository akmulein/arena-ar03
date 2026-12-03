"""Opt-in, model-free train sessions; cold and closed-split runners stay unchanged."""

import json
import os
import selectors
import subprocess
import threading
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from evaluator.reliability import empty_usage
from evaluator.runner import (
    MAX_OUTPUT_BYTES,
    MAX_TASK_BYTES,
    DockerRunner,
    RunnerError,
    SolveResult,
)

EXECUTION_PROFILE = "m5-warm6x1-cold2x4-mem6g2g-v1"
RESOURCE_PROFILES = {
    "warm": {"cpus": "6", "memory": "6g", "execution_slots": 1},
    "cold": {"cpus": "2", "memory": "2g", "execution_slots": 4},
}

PAGE_INDEPENDENCE = (
    "Каждая страница должна обрабатываться независимо. Между страницами разрешено сохранять "
    "загруженные модели, неизменяемые конфигурации и технические кеши, не содержащие "
    "информации об обработанных примерах. Запрещено накапливать информацию о предыдущих "
    "страницах, включая изображения, результаты распознавания и статистику, а также "
    "адаптировать параметры или веса моделей на основании предыдущих примеров в рамках "
    "оценивания"
)


def evaluation_mode(split: str) -> str:
    if split not in {"train", "public", "private"}:
        raise ValueError("unknown evaluation split")
    return "warm" if split == "train" else "cold"


def evaluation_conditions(config: dict, split: str) -> str:
    return config["conditions_id"] + f"-{split}-{evaluation_mode(split)}-v1"


@dataclass
class _Session:
    process: subprocess.Popen[bytes] | None = None
    candidate: Path | None = None
    parameters: bytes | None = None
    name: str | None = None
    run_id: str | None = None
    closed: bool = False


class WarmDockerRunner(DockerRunner):
    """Keep one immutable candidate's Python process alive for an explicit train series.

    The first request pays container startup and lazy model initialization. Each
    request gets its own measured result; shared teardown is measured by close().
    """

    _session: _Session
    _lock: threading.Lock
    _cleanup_lock: threading.RLock

    def __init__(self, original: DockerRunner) -> None:
        if (
            type(original) is not DockerRunner
            or original.uses_model
            or original.network != "none"
            or original.supports_build
            or original.supports_asset_selection
            or original.build_output_dir is not None
            or original.tmpfs_exec
        ):
            raise ValueError("warm sessions support only isolated, model-free program runners")
        super().__init__(
            **{field.name: getattr(original, field.name) for field in fields(original)}
        )
        object.__setattr__(self, "_session", _Session())
        object.__setattr__(self, "_lock", threading.Lock())
        object.__setattr__(self, "_cleanup_lock", threading.RLock())

    def configuration(self) -> dict[str, Any]:
        return {**super().configuration(), "execution_mode": "warm-program-v1"}

    def __call__(
        self,
        candidate_dir: Path,
        input_text: str,
        *,
        parameters: dict[str, Any] | None = None,
    ) -> SolveResult:
        started = time.monotonic()
        run_id = str(uuid.uuid4())
        process = None
        with self._lock:
            try:
                if self._session.closed:
                    raise RunnerError("warm session is closed")
                if not isinstance(input_text, str):
                    raise RunnerError("invalid warm runner input")
                self.validate_assets(parameters)
                self.validate_preparation(candidate_dir, parameters)
                normalized = json.dumps(
                    parameters or {},
                    sort_keys=True,
                    allow_nan=False,
                    separators=(",", ":"),
                ).encode()
                task = (
                    json.dumps(
                        {
                            "input": input_text,
                            "assets_dir": "/assets",
                            "parameters": parameters or {},
                        },
                        allow_nan=False,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ).encode()
                    + b"\n"
                )
                if len(task) > MAX_TASK_BYTES:
                    raise RunnerError("warm runner input limit exceeded")
                candidate = candidate_dir.resolve(strict=True)
                state = self._session
                if state.process is None:
                    process = self._start(candidate, normalized, run_id)
                elif state.candidate != candidate or state.parameters != normalized:
                    raise RunnerError("warm session cannot switch candidate or parameters")
                else:
                    process = state.process
                raw = self._exchange_line(process, task, started + self.timeout)
                response = json.loads(raw)
                if not isinstance(response, dict) or not isinstance(response.get("answer"), str):
                    raise RunnerError("invalid warm runner response")
                # Optional candidate telemetry is separate from trusted resource accounting.
                if self.usage_dir is not None and isinstance(response.get("timings"), dict):
                    directory = self.usage_dir / "timings"
                    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
                    (directory / f"{run_id}.json").write_text(
                        json.dumps(response["timings"], allow_nan=False) + "\n"
                    )
                return SolveResult(
                    response["answer"],
                    empty_usage(),
                    time.monotonic() - started,
                    run_id,
                )
            except BaseException as error:
                self._abort()
                if isinstance(error, (KeyboardInterrupt, SystemExit)):
                    raise
                message = str(error) if isinstance(error, RunnerError) else "warm runner failed"
                raise RunnerError(
                    message,
                    usage=empty_usage(),
                    wall_seconds=time.monotonic() - started,
                    run_id=run_id,
                ) from None
            finally:
                if self._session.closed and process is not None:
                    self._close_pipes(process)

    def _start(
        self,
        candidate: Path,
        parameters: bytes,
        run_id: str,
    ) -> subprocess.Popen[bytes]:
        state = self._session
        state.candidate, state.parameters, state.run_id = candidate, parameters, run_id
        state.name = f"arena-runner-{run_id}"
        command = [
            "docker",
            "run",
            "--name",
            state.name,
            "--rm",
            "--interactive",
            "--init",
            "--user",
            "10001:10001",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            str(self.pids_limit),
            "--memory",
            self.memory,
            "--cpus",
            self.cpus,
            "--network",
            "none",
            "--log-driver",
            "none",
            "--workdir",
            "/tmp",
            "--tmpfs",
            f"/tmp:rw,noexec,nosuid,nodev,size={self.tmpfs_size},uid=10001,gid=10001",
            "--mount",
            self._mount(candidate, "/candidate"),
        ]
        if self.assets_dir is not None:
            command.extend(["--mount", self._mount(self.assets_dir, "/assets")])
        command.extend(
            [
                "--entrypoint",
                "python",
                self.image,
                "-I",
                "-u",
                "/candidate/solve.py",
                "--serve",
            ]
        )
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        with self._cleanup_lock:
            if state.closed:
                self._stop(process, state.name)
                self._close_pipes(process)
                raise RunnerError("warm session closed during startup")
            state.process = process
        assert process.stdin is not None and process.stdout is not None
        os.set_blocking(process.stdin.fileno(), False)
        os.set_blocking(process.stdout.fileno(), False)
        return process

    @staticmethod
    def _exchange_line(process: subprocess.Popen[bytes], task: bytes, deadline: float) -> bytes:
        assert process.stdin is not None and process.stdout is not None
        output = bytearray()
        sent = 0
        payload = memoryview(task)
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            if selector.select(0):
                raise RunnerError("unsolicited output or exited warm session")
            selector.register(process.stdin, selectors.EVENT_WRITE)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RunnerError("warm runner timed out")
                for key, _ in selector.select(remaining):
                    if key.fileobj is process.stdin:
                        try:
                            count = os.write(key.fd, payload[sent : sent + 65536])
                        except BlockingIOError:
                            continue
                        if not count:
                            raise RunnerError("warm runner input closed")
                        sent += count
                        if sent == len(task):
                            selector.unregister(process.stdin)
                    else:
                        try:
                            chunk = os.read(key.fd, 65536)
                        except BlockingIOError:
                            continue
                        if not chunk:
                            raise RunnerError("warm runner exited without a complete answer")
                        output.extend(chunk)
                        if len(output) > MAX_OUTPUT_BYTES:
                            raise RunnerError("warm runner output limit exceeded")
                        if b"\n" not in output:
                            continue
                        line, extra = output.split(b"\n", 1)
                        if extra or sent != len(task):
                            raise RunnerError("unsolicited warm runner output")
                        if process.poll() is not None:
                            raise RunnerError("warm runner exited during the session")
                        return bytes(line)

    def close(self) -> float:
        """Close stdin, await normal exit and return separately measured teardown time."""
        # Cancellation must not wait behind a request's inference timeout.
        if not self._lock.acquire(blocking=False):
            started = time.monotonic()
            stopped = self._abort(close_pipes=False)
            return time.monotonic() - started if stopped else 0.0
        try:
            with self._cleanup_lock:
                state = self._session
                if state.closed:
                    return 0.0
                started = time.monotonic()
                process = state.process
                if process is None:
                    state.closed = True
                    return 0.0
                try:
                    assert process.stdin is not None and process.stdout is not None
                    process.stdin.close()
                    status = process.wait(timeout=min(5.0, self.timeout))
                    # A response belongs to one request, never to shutdown or a later request.
                    trailing = os.read(process.stdout.fileno(), MAX_OUTPUT_BYTES + 1)
                    if status != 0 or trailing:
                        raise RunnerError("warm runner failed during shutdown")
                    process.stdout.close()
                    state.process, state.closed = None, True
                    return time.monotonic() - started
                except BaseException as error:
                    self._abort()
                    if isinstance(error, (KeyboardInterrupt, SystemExit)):
                        raise
                    raise RunnerError(
                        "warm runner shutdown failed",
                        usage=empty_usage(),
                        wall_seconds=time.monotonic() - started,
                        run_id=state.run_id,
                    ) from None
        finally:
            self._lock.release()

    def _abort(self, *, close_pipes: bool = True) -> bool:
        with self._cleanup_lock:
            state = self._session
            state.closed = True
            process, state.process = state.process, None
            if process is None:
                return False
            assert state.name is not None
            self._stop(process, state.name)
            if close_pipes:
                self._close_pipes(process)
            return True

    @staticmethod
    def _close_pipes(process: subprocess.Popen[bytes]) -> None:
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                with suppress(OSError):
                    stream.close()
