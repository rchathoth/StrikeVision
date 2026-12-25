# StrikeVision

Offline soccer shooting analytics in Python. Inspect a recording or estimate the goal opening from a photo or stationary clip.

With Python 3.12+ and uv, run from this directory

```sh
uv sync --locked
uv run strikevision inspect session.mov --debug debug/session
uv run pytest
```

In the prepared workspace, use `.venv/bin/strikevision` directly. Omit `--debug` for JSON on stdout only. Choose a fresh output directory for each debug run. It receives the report, per-frame CSV, a frame interval plot when intervals exist, and an upright silent MP4 with frame numbers, source timestamps and warnings. The preview uses constant playback cadence. Use source timestamps for measurements. Failed runs may leave partial debug files.

## Reading the report

- Dimensions refer to decoded pixels before display rotation. The Python iterator `strikevision.ingestion.video.read_frames(path)` yields RGB arrays and exact timestamp fractions in seconds. Call it again for another pass. Right-angle rotation is supported. Mirrored display transforms are untested.
- Effective FPS uses the elapsed time between the first and last decoded frames. The 30 and 60 FPS checks are strict averages. A possible gap means an interval exceeded 1.5 nominal frames. Variable-rate recordings may trigger this warning.
- Normal playback speed is assumed. Add `--slow-motion` for retimed exports. Capture FPS checks then return null because playback timestamps cannot establish physical timing.
- Camera tags are optional. Corrupt frames are flagged when reported by the decoder. Fatal decode errors exit with code 1. Successful inspection can still report unsuitable footage.
- Tests use synthetic recordings. Field validation and shot metrics remain ahead. See the [product spec](docs/product.md) and [codebase architecture](docs/architecture.md).

## Find a goal in a photograph

```sh
.venv/bin/strikevision goal field.jpg --debug debug/field
```

Use a fresh debug directory. Choose `--method lsd` (default), `hough` or `both`. Omit `--debug` for JSON alone.

| Debug file | What to check |
|---|---|
| `segments.png` | Raw LSD segments in cyan and Hough segments in orange |
| `merged.png` | Supported crossbars in orange and posts in cyan |
| `candidates.png` | Remaining proposals in orange and the selected one in green |
| `opening.png` | Final opening with yellow corner markers |
| `goal.json` | The same report printed to stdout |
| `diagnostics.json` | Line counts, initial proposals, support, fitted edges, extension lengths, rejection reasons and ranking scores |

Coordinates run clockwise from the upper left in upright pixels after EXIF rotation. Ambiguous and missing detections have a null opening. A fence or doorway can still pass the geometric checks. Lower corners estimate the visible post ends and can be wrong when a post is obscured. The algorithm cannot verify the actual goal dimensions or which side of the net faces the camera.

## Find a goal in a stationary recording

```sh
.venv/bin/strikevision goal-video session.mov --samples 10 --debug debug/goal-session
```

Record one angle per file, with the full goal in view. The command samples up to ten evenly spaced frames by default. It returns a median opening only when at least three frames and a strict majority of all samples agree. The JSON includes per-frame detections, zero-based agreeing frame numbers and the largest corner deviation in pixels. A null detection marks a corrupt sample.

- `unstable` means the observations conflict or drift. This can come from camera movement or the detector switching targets.
- `insufficient_evidence` means too few usable frames agree.
- `ambiguous` and `not_found` indicate that no sampled frame produced a single candidate, with or without competing proposals respectively.

Debug output includes `goal.json`, one `frame-<index>.png` per sample with any proposal in orange, and `consensus.png` with the median in green when available. Repeated detections can agree on a wrong object. Review the overlay before using it for calibration.

## Reproduce the development benchmark

```sh
.venv/bin/python benchmarks/evaluate.py debug/full-size debug/goal-review-new
```

The five original images live locally in `debug/full-size/` as `1.jpg` through `5.jpg`. They are excluded from Git. [The manifest](benchmarks/goals.json) records the source links, credit, hashes, sizes, manually estimated inner corners and predictions from the earlier segment-merging detector. The script verifies the files and compares each method at original resolution. It writes `comparison.jpg` (LSD only, yellow reference markers), `diagnostics.json` (LSD only) and `metrics.json` (all methods). Choose an unused output directory.

Coverage counts returned candidates. Errors use Euclidean distances between corresponding corners only for returned candidates. The normalized error divides each image's mean by its mean labeled post height. Resized LSD checks map corners back to native pixels and are reported separately. These five front-diagonal product photos informed tuning. Their results cannot establish accuracy on independent footage.

## Detect balls in a photo or video

The baseline uses OpenCV DNN with a local 640 × 640 COCO YOLO11n ONNX export. Download the [tested weights](https://huggingface.co/webnn/yolo11n) once if missing. They stay outside version control. Review the model license before distribution.

```sh
mkdir -p debug
curl -fL https://huggingface.co/webnn/yolo11n/resolve/main/onnx/yolo11n.onnx -o debug/yolo11n.onnx
echo '7d8fd1717d9d5bbab6986cd134afb620649c7a394303d55b1e09fc00804cc5c1  debug/yolo11n.onnx' | shasum -a 256 -c -
```

```sh
.venv/bin/strikevision ball photo.jpg --debug debug/photo-review
.venv/bin/strikevision ball-video session.mov > debug/balls.jsonl
```

Both commands accept `--model` for a compatible raw COCO export and `--confidence` for the score threshold (default 0.25). The sports ball class includes other sports. Small or blurred balls may be missed. No tracking or shot selection runs here.

Video emits one JSON object per decoded frame with source time in seconds, flags, upright dimensions and zero or more candidates. Corrupt frames skip inference. Each candidate has an orange bounding box, a red center and, when supported, a green fitted circle in the optional debug PNG. A null `diameter_px` means the center comes from the box. Check `measurement` for the reason. Video debug saves a full-resolution PNG for every frame with candidates, so use short clips for review.
