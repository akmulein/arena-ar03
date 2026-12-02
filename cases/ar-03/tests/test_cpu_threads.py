"""Native model thread limits follow the existing Docker CPU quota."""

import importlib.util
from pathlib import Path

import pytest

RUNTIME = Path(__file__).parents[1] / "ways/baseline/runtime/ar03_solver/runtime.py"


@pytest.mark.parametrize(("quota", "threads"), [
    ("600000 100000", 6), ("200000 100000", 2), ("max 100000", 2), ("invalid", 2),
])
def test_cpu_threads_follow_container_quota(monkeypatch, quota, threads):
    monkeypatch.setattr(Path, "read_text", lambda *args, **kwargs: quota)
    spec = importlib.util.spec_from_file_location("resource_runtime", RUNTIME)
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    assert runtime.CPU_THREADS == threads
    for name in ("PADDLE_PDX_CPU_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    runtime.configure_cpu_threads()
    assert runtime.os.environ["PADDLE_PDX_CPU_NUM_THREADS"] == str(threads)
