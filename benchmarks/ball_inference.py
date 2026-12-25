"""Run the pinned YOLO11n export at three resolutions. Requires onnx 1.17."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from strikevision.workflows import detect_frames

MODEL_SHA = "7d8fd1717d9d5bbab6986cd134afb620649c7a394303d55b1e09fc00804cc5c1"
SIZES = (640, 960, 1280)


def constants(size):
    # YOLO11n uses three grids. Each row is ordered from left to right.
    grids, strides = [], []
    for stride in (8, 16, 32):
        n = size // stride
        y, x = np.indices((n, n), dtype=np.float32)
        grids.append(np.stack([x, y]).reshape(1, 2, -1) + 0.5)
        strides.append(np.full((1, n * n), stride, np.float32))
    n = size // 32  # Attention operates on the coarsest feature map.
    anchors = np.concatenate(grids, axis=2)
    count = anchors.shape[2]
    attn = "/model.10/m/m.0/attn/"
    head = "/model.23/"
    return {
        attn + "Constant_output_0": np.array([1, 2, 128, n * n], np.int64),
        attn + "Constant_3_output_0": np.array([1, 128, n, n], np.int64),
        head + "dfl/Constant_output_0": np.array([1, 4, 16, count], np.int64),
        head + "dfl/Constant_1_output_0": np.array([1, 4, count], np.int64),
        head + "Constant_9_output_0": anchors,
        head + "Constant_10_output_0": anchors,
        head + "Constant_12_output_0": np.concatenate(strides, axis=1),
    }


def resize_export(model, size, target):
    import onnx
    from onnx import numpy_helper

    graph_model = onnx.load(model)
    graph = graph_model.graph
    tensors = {t.name: t for t in graph.initializer}
    updated = constants(size)
    for key, original in constants(640).items():
        np.testing.assert_array_equal(numpy_helper.to_array(tensors[key]), original)
        tensors[key].CopyFrom(numpy_helper.from_array(updated[key], key))
    for dim in graph.input[0].type.tensor_type.shape.dim[2:]:
        dim.dim_value = size
    graph.output[0].type.tensor_type.shape.dim[2].dim_value = 21 * (size // 32) ** 2
    del graph.value_info[:]
    onnx.checker.check_model(graph_model, full_check=True)
    onnx.save(graph_model, target)


@lru_cache(maxsize=1)
def setup(model, size):
    import cv2

    from strikevision.detection.ball import BallDetector

    cv2.setNumThreads(4)
    detector = BallDetector(model, size=size)
    for _ in range(3):
        detector.detect(np.zeros((1080, 1920, 3), np.uint8))
    expected = (1, 84, 21 * (size // 32) ** 2)
    if detector.net.forward().shape != expected:
        raise ValueError(f"Expected {expected}")
    return detector


def infer(rgb, model, size):
    detector = setup(model, size)
    start = perf_counter()
    balls = detector.detect(rgb)
    elapsed = (perf_counter() - start) * 1000
    return {"ms": round(elapsed, 3), "centers": [b.center for b in balls]}


def run(video, model, output):
    from strikevision.ingestion.video import read_frames

    if hashlib.sha256(model.read_bytes()).hexdigest() != MODEL_SHA:
        raise ValueError("Use the original YOLO11n export from README.md")
    with video.open("rb") as source:
        video_sha = hashlib.file_digest(source, "sha256").hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        for size in SIZES:
            path = model
            if size != 640:
                path = Path(tmp) / "scaled.onnx"
                resize_export(model, size, path)
            results = []
            for frame, _, row in detect_frames(
                read_frames(video), infer, path, size, debug=None
            ):
                if row is None or frame.index != len(results):
                    raise ValueError("Missing or corrupt frame")
                results.append(row)
            report = {
                "video_sha256": video_sha,
                "model_sha256": MODEL_SHA,
                "size": size,
                "frames": results,
            }
            (output / f"{size}.json").write_text(json.dumps(report) + "\n")
            print(size, len(results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=Path("debug/yolo11n.onnx"))
    args = parser.parse_args()
    run(args.video, args.model, args.output)
