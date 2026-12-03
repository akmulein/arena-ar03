"""Arena program adapter. The recognition algorithm lives in ar03_solver."""

import base64
import binascii
import contextlib
import ctypes
import json
import os
import sys
import time
from pathlib import Path

MAX_INPUT_CHARS = 500_000
MAX_OUTPUT_BYTES = 1024 * 1024
MAX_TASK_BYTES = 8 * 1024 * 1024
RUNTIME = Path(__file__).resolve().parent / "runtime"
sys.path.insert(0, str(RUNTIME))

# Package initialization sets native CPU limits before importing NumPy/OpenCV.
from ar03_solver.runtime import configure_cpu_threads  # noqa: E402

configure_cpu_threads()


def decode_input(value: str) -> bytes:
    if not isinstance(value, str) or len(value) > MAX_INPUT_CHARS:
        raise ValueError("invalid AR03 input length")
    envelope = json.loads(value)
    if not isinstance(envelope, dict) or envelope.get("version") != "ar03-page-v1":
        raise ValueError("unsupported AR03 input version")
    try:
        encoded = base64.b64decode(envelope["image_base64"], validate=True)
    except (KeyError, ValueError, TypeError, binascii.Error) as error:
        raise ValueError("invalid encoded image") from error
    if not encoded:
        raise ValueError("empty encoded image")
    return encoded


def solve_request(task: dict, *, solver=None) -> dict:
    started = stage = time.perf_counter()
    encoded = decode_input(task["input"])
    if task.get("parameters", {}):
        raise ValueError("baseline has no candidate-controlled parameters")
    timings = {"input_decode": time.perf_counter() - stage}
    stage = time.perf_counter()
    import cv2
    import numpy as np

    if solver is None:
        from ar03_solver.baseline.pipeline import solve

        solver = solve
    timings["imports"] = time.perf_counter() - stage
    stage = time.perf_counter()
    image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError("cannot decode input image")
    timings["image_decode"] = time.perf_counter() - stage
    detections = []
    try:
        prediction = solver(image, detections=detections, timings=timings)
        error = None
    except (RuntimeError, ValueError) as failure:
        prediction = {"tables": []}
        error = str(failure)
    stage = time.perf_counter()
    answer = json.dumps({"prediction": prediction, "detections": detections, "error": error},
                        ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    timings["serialize"] = time.perf_counter() - stage
    timings["total"] = time.perf_counter() - started
    result = {"answer": answer, "timings": timings}
    # Match the stock runner's final ASCII-escaped envelope, not only the inner JSON.
    if len(json.dumps(result).encode()) + 1 > MAX_OUTPUT_BYTES:
        raise ValueError("answer exceeds Arena stdout limit")
    return result


@contextlib.contextmanager
def diagnostics_to_stderr():
    """Protect JSON stdout from both Python and native model-library messages."""
    sys.stdout.flush()
    saved = os.dup(1)
    library = ctypes.CDLL(None)
    library.fflush.argtypes = [ctypes.c_void_p]
    library.fflush.restype = ctypes.c_int
    try:
        os.dup2(2, 1)
        yield
    finally:
        try:
            sys.stdout.flush()
            library.fflush(None)
        finally:
            os.dup2(saved, 1)
            os.close(saved)


def respond(raw, *, solver=None):
    if len(raw) > MAX_TASK_BYTES:
        raise ValueError("task exceeds Arena stdin limit")
    task = json.loads(raw)
    if not isinstance(task, dict):
        raise ValueError("task must be a JSON object")
    with diagnostics_to_stderr():
        result = solve_request(task, solver=solver)
    encoded = json.dumps(
        result, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    ).encode()
    if len(encoded) + 1 > MAX_OUTPUT_BYTES:
        raise ValueError("answer exceeds Arena stdout limit")
    return encoded + b"\n"


def serve(source, output, *, solver=None):
    """Serve a bounded JSON request per line while retaining loaded models."""
    while raw := source.readline(MAX_TASK_BYTES + 2):
        if raw.endswith(b"\n"):
            raw = raw[:-1]
        output.write(respond(raw, solver=solver))
        output.flush()


def main() -> None:
    if sys.argv[1:] == ["--serve"]:
        serve(sys.stdin.buffer, sys.stdout.buffer)
    elif sys.argv[1:]:
        raise ValueError("only --serve is supported")
    else:
        raw = sys.stdin.buffer.read(MAX_TASK_BYTES + 1)
        sys.stdout.buffer.write(respond(raw))
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
