import base64
import importlib.util
import io
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

CASE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("ar03_solve", CASE / "ways/baseline/solve.py")
assert SPEC and SPEC.loader
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def task():
    image = np.full((32, 40, 3), 255, dtype=np.uint8)
    ok, encoded = cv2.imencode(".webp", image, [cv2.IMWRITE_WEBP_QUALITY, 101])
    assert ok
    return {"input": json.dumps({
        "version": "ar03-page-v1", "image_base64": base64.b64encode(encoded).decode(),
    })}


def test_image_and_raw_detections_survive_transport():
    def solve(image, *, detections, timings):
        assert image.shape == (32, 40, 3)
        detections.append({"bbox": [1, 2, 30, 31]})
        return {"tables": []}

    response = runner.solve_request(task(), solver=solve)
    result = json.loads(response["answer"])
    assert result == {"prediction": {"tables": []},
                      "detections": [{"bbox": [1, 2, 30, 31]}], "error": None}
    assert all(value >= 0 for value in response["timings"].values())
    assert response["timings"]["total"] >= sum(
        value for name, value in response["timings"].items() if name != "total"
    )


def test_original_recognition_error_policy():
    def recognition_failure(image, *, detections, timings):
        detections.append({"bbox": [1, 2, 30, 31]})
        raise RuntimeError("synthetic recognition failure")

    result = json.loads(runner.solve_request(task(), solver=recognition_failure)["answer"])
    assert result["prediction"] == {"tables": []}
    assert result["detections"]
    assert result["error"] == "synthetic recognition failure"

    def infrastructure_failure(image, *, detections, timings):
        raise FileNotFoundError("synthetic missing weights")

    with pytest.raises(FileNotFoundError):
        runner.solve_request(task(), solver=infrastructure_failure)


@pytest.mark.parametrize("value", ["x" * 500001, '{"version":"wrong"}', "{}"])
def test_bad_input_is_not_a_successful_empty_prediction(value):
    with pytest.raises(ValueError):
        runner.decode_input(value)


def test_common_namespace_is_private_to_solver():
    source = CASE / "ways/baseline/runtime/ar03_solver"
    for path in source.rglob("*.py"):
        text = path.read_text()
        assert "from common." not in text
        assert "from baseline." not in text


def test_decode_stays_in_memory(monkeypatch):
    def unexpected_file_read(*args):
        pytest.fail("encoded page must be decoded without a temporary image file")

    monkeypatch.setattr(cv2, "imread", unexpected_file_read)
    runner.solve_request(task(), solver=lambda image, **kwargs: {"tables": []})


def test_cpu_math_threads_match_container_quota():
    from ar03_solver.runtime import CPU_THREADS

    runner.configure_cpu_threads()
    for name in ("PADDLE_PDX_CPU_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "OPENBLAS_NUM_THREADS"):
        assert os.environ[name] == str(CPU_THREADS)


def test_stream_worker_serves_multiple_pages_without_resetting_process_state():
    requests = b"\n".join(json.dumps(task()).encode() for _ in range(2)) + b"\n"
    output = io.BytesIO()
    calls = []

    def solve(image, *, detections, timings):
        calls.append(image.shape)
        detections.append({"bbox": [0, 0, len(calls), 1]})
        return {"tables": []}

    runner.serve(io.BytesIO(requests), output, solver=solve)
    responses = [json.loads(line) for line in output.getvalue().splitlines()]
    assert len(calls) == len(responses) == 2
    assert [json.loads(item["answer"])["detections"][0]["bbox"][2]
            for item in responses] == [1, 2]


def test_stream_worker_stops_on_invalid_request():
    output = io.BytesIO()
    with pytest.raises(ValueError):
        runner.serve(io.BytesIO(b'not-json\n' + json.dumps(task()).encode() + b'\n'), output)
    assert output.getvalue() == b""
