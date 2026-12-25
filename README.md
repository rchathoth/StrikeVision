# StrikeVision

Offline soccer shooting analytics in Python. Inspect a recording, locate a goal opening or detect balls in photos and video.

With Python 3.12+ and uv, run from this directory

```sh
uv sync --locked
uv run strikevision inspect session.mov --debug debug/session
uv run pytest
```

After setup, you can also use `.venv/bin/strikevision` directly. Omit `--debug` for JSON on stdout only. Choose a fresh output directory for each debug run. It receives the report, per-frame CSV, a frame interval plot when intervals exist, and an upright silent MP4 with frame numbers, source timestamps and warnings. The preview uses constant playback cadence. Use source timestamps for measurements. Failed runs may leave partial debug files.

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

## Free-kick resolution benchmark

The [reference labels](benchmarks/free_kick.json) cover one [Pexels training shot](https://www.pexels.com/video/a-child-kicking-ball-towards-goal-post-8940724/) at 1920 × 1080, 25 FPS. Centers are visually reviewed estimates from unannotated footage. Blur and partial occlusion limit their precision. Frames 0–91 contain the ball, frame 92 is clipped and excluded, and frames 93–177 count toward false positives. This is a development case outside the 30 FPS target.

The nearest candidate within 10 source pixels counts once. Other candidates count as false positives. A visible ball without a match counts as a miss. Match counts were unchanged at 5 and 20 pixels. Error averages cover matched centers only. One warm CPU run per size used OpenCV 4.14, four threads, YOLO11n and a score threshold of 0.25. Times include preprocessing, inference and refinement, excluding decoding, process transfers and warmup.

| Input | Precision | Recall | False positives | Setup 0–60 | Approach/contact 61–68 | Flight 69–91 | Longest gap | Mean error | Mean ms/frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 80.0% | 30.4% | 7 | 9/61 | 0/8 | 19/23 | 48 | 1.85 px | 41.3 |
| 960 | 78.2% | 93.5% | 24 | 61/61 | 6/8 | 19/23 | 3 | 1.12 px | 81.4 |
| 1280 | 64.5% | 96.7% | 49 | 61/61 | 8/8 | 20/23 | 3 | 1.06 px | 144.4 |

For this shot 960 gives a useful balance. Most gains occur before flight. All three sizes miss the center at frame 89 where the crossbar obscures part of the ball. The CLI default remains 640.

To reproduce, use the pinned weights above and the exact source file in the labels. The benchmark temporarily rebuilds the fixed attention shapes and detection grids for larger inputs. The scorer can also run on saved JSON alone.

```sh
uv run --with onnx==1.17.0 python benchmarks/ball_inference.py training.mp4 debug/free-kick-benchmark
.venv/bin/python benchmarks/evaluate_ball.py debug/free-kick-benchmark --tolerance 10
```

## Track one ball

The experimental tracker uses the 960 export. The original photo and video detectors still default to 640. If the 960 export is missing, build it once from the pinned 640 file above using the benchmark helper.

```sh
uv run --with onnx==1.17.0 python -c 'from pathlib import Path; from benchmarks.ball_inference import resize_export; resize_export(Path("debug/yolo11n.onnx"),960,Path("debug/yolo11n-960.onnx"))'
.venv/bin/strikevision track-ball session.mov > debug/track.jsonl
```

Pass `--no-crops` to disable local retries. To use the original model, supply both `--size 640` and `--model debug/yolo11n.onnx`. Each JSON line includes the source index, timing, flags, track ID, crop attempt and a point. Three consecutive full-frame matches confirm a new track. The first two frames are buffered and released in order. Weak starts can be lost. The tracker follows only one hypothesis at a time.

A constant-acceleration Kalman filter uses elapsed seconds, position and apparent size to associate candidates. A confirmed track can retry a missing or elongated proposal on a smaller window at 0.10 confidence. Only `full` and `crop` points carry a YOLO observation. The tracker emits `missing` when it has no usable position. Predictions expire after 140 ms without an observation and can drift rapidly, especially near collisions. Missing or non-increasing timestamps break the track.

Two optional refinements run by default after forward association. Neither feeds its results back into the detector or extends track lifetime.

- `foreground` indicates a single plausible moving region near the forecast, found by subtracting a locally aligned grayscale reference. It is a motion cue and can confuse other moving objects with the ball. Use `--no-background` to disable it.
- `bidirectional` indicates a time-weighted blend of forward and backward Kalman estimates. The reverse pass uses three to six subsequent detector observations. It leaves unbracketed or inconsistent forecasts as `predicted`. Use `--no-bidirectional` for forward-only processing.
- Both refinements preserve the original forecast in `forward_center`. Neither supplies a diameter or detector score.

For moving balls without a circle fit, `transverse_width_px` estimates width perpendicular to image velocity from paired edges. Keep it separate from `observation.diameter_px` until validation against known diameters. Avoid using it for physical depth or speed.

### Development results on the same training shot

| 960 pipeline | Measured hits / 92 | False positives | Flight hits / 23 | Mean matched error |
|---|---:|---:|---:|---:|
| Detector | 86 | 24 | 19 | 1.12 px |
| Tracking without crops | 86 | 0 | 19 | 1.12 px |
| Tracking with crops | 89 | 0 | 20 | 1.10 px |

The crop recovered frames 67–69. With crops disabled for comparison, backward tracking reduced mean prediction error on those three frames from 13.3 to 5.0 px. With crops enabled, the reverse pass left those observations unchanged.

Forward predictions on frames 89–91 had errors of 4.9, 16.8 and 47.6 px. No later observations were available for reverse tracking. Background subtraction recovered foreground centers on frames 90 and 91 with errors of 2.3 and 1.8 px. Frame 89 remained a prediction. The scorer reports the 89 detector matches separately from 91 matches including foreground (`including_foreground`).

This clip informed tuning. Evaluate on separate sessions before generalizing. To score a track JSONL with the same frame order and dimensions, run `.venv/bin/python benchmarks/evaluate_ball.py debug/free-kick-benchmark/track-refined.jsonl`. The scorer excludes predictions from measured hits and reports prediction errors separately. Track JSONL does not contain a source checksum, so use only the labeled clip.
