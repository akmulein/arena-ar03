"""CPU settings shared by all model backends, following the container quota."""

import os
from pathlib import Path


def _cpu_threads():
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max" and int(quota) > 0 and int(period) > 0:
            return max(1, int(quota) // int(period))
    except (OSError, ValueError):
        pass
    return 2


CPU_THREADS = _cpu_threads()


def configure_cpu_threads():
    """Set native-library limits before importing NumPy, OpenCV or Paddle."""
    for name in (
        "PADDLE_PDX_CPU_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        os.environ[name] = str(CPU_THREADS)
