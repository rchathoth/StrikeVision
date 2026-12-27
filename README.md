# StrikeVision

Offline soccer shooting analytics in Python. Analyze a stationary-ball session, review individual shots and summarize results. The pipeline is experimental and has not been validated on representative field recordings.

With Python 3.12+ and uv, run from this directory

```sh
uv sync --locked
uv run strikevision inspect session.mov --debug debug/session
uv run pytest
```

After setup, you can also use `.venv/bin/strikevision` directly. Omit `--debug` for JSON on stdout only. Choose a fresh output directory for each debug run. It receives the report, per-frame CSV, a frame interval plot when intervals exist, and an upright silent MP4 with frame numbers, source timestamps and warnings. The preview uses constant playback cadence. Use source timestamps for measurements. Failed runs may leave partial debug files.

## Analyze a session

Use a fixed camera with one shooter, a stationary ball and the entire empty target goal visible. Follow [ball tracking setup](#track-one-ball) for the local 960 ONNX export. Choose a fresh debug directory.

```sh
.venv/bin/strikevision analyze session.mov --debug debug/analysis
```

Analysis writes version 1.1 JSON. The `AnalysisReport` model can also read version 1.0 reports. The debug directory also contains `analysis.json`, a silent annotated `review.mp4`, `diagnostics.png`, calibration diagnostics under `camera/`, the raw `track.jsonl` and unfiltered `shots.json`. Omit `--debug` for JSON only. To rerun analysis without video inference, use the same recording's track and camera report.

```sh
.venv/bin/strikevision analyze debug/analysis/track.jsonl --calibration debug/analysis/camera/calibration.json
```

- `shots` contains estimates, source timing, contact bounds, measured segment limits, trajectory samples and reasons for unavailable results. Indices are zero-based. Distances use metres, times use seconds and speeds use metres per second. `speed_interval_s` shows the interval used for average speed. An incomplete path can yield a speed without a known outcome.
- `summary` includes counts, conversion, coverage, speeds, distances, flight times, curvature, placement and origin heatmaps, foot comparisons, consistency and conversion by speed and distance. Check each valid count. An unknown outcome contributes to the shot count and reduces coverage.
- `calibration` preserves the original goal solution. By default `joint` also tries refinement from distinct setups. Use `--no-joint` for the goal-only solution. The defaults are a 7.32 × 2.44 m opening and 0.22 m ball. Set `--goal-width-m`, `--goal-height-m` and `--ball-diameter-m` for other equipment. A saved calibration supplies its own goal dimensions.
- Normal playback is assumed. For a **uniform** retime, supply capture seconds per playback second. A 120 FPS recording exported at 30 FPS with every frame retained uses `--capture-time-scale 0.25`. The same option works on `inspect`, `track-ball`, `segment-shots` and `analyze`. Saved tracks and landmarks retain the source clock. Supply the same scale when replaying them. Shot times and trajectory samples use the scaled clock.
- When the original clock is unknown or the speed varies within an export, pass `--slow-motion` to `analyze` or `inspect`. Launch detection then uses playback time and may miss events. Playback FPS alone cannot distinguish a retimed export from a normal recording.
- Below 30 fps or with `--slow-motion`, keep the segment for review and withhold the gated shot metrics. Peak speed and curvature require at least 60 fps. RPM and spin axis stay unavailable pending independent validation.
- Inspect `timing_status`, `frame_issues` and `warnings` before interpreting coverage. Shots report measured counts, contact brackets, available distance uncertainty or pixel sensitivity, and placement and flight-time error bounds. These are provisional model estimates. Advanced metric denominators count eligible shots at 60 FPS or above. Conversion coverage always uses all retained shots.
- Without usable calibration the engine can still identify shots and assess foot evidence. A saved track alone carries no camera geometry. Match all sidecar files to the same frames, orientation and clock. Matching dimensions cannot verify recording identity.

### Optional kicking foot and retrieval checks

Install the optional pose dependencies using uv. Download the local Pose Landmarker Lite model once. The pose extra uses the existing headless OpenCV installation. Use `uv sync --locked --extra pose` when resyncing an environment that needs this extra.

```sh
uv sync --locked --extra pose
mkdir -p debug
curl -fL https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task -o debug/pose_landmarker_lite.task
echo '59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a  debug/pose_landmarker_lite.task' | shasum -a 256 -c -
.venv/bin/strikevision analyze session.mov --pose-model debug/pose_landmarker_lite.task --debug debug/with-pose
```

Only contact windows run pose inference. Missing or ambiguous evidence leaves the foot unknown. Runtime pose failures appear in `warnings`. Use `--poses debug/with-pose/poses.jsonl` instead of `--pose-model` to replay saved observations. Each line contains a frame index, source timestamp, dimensions and optional anatomical ankle, toe and wrist landmarks in upright pixels with visibility scores. See [PoseFrame](src/strikevision/foot.py). Strong evidence of a hand carrying the ball removes that candidate from the summary and preserves its original ID in `retrieval_ids`. Without pose observations a quick pickup can trigger a false shot.

For a reproducible run without a recording or model weights, see [synthetic session replay and evaluation](benchmarks/analytics.md). The [architecture guide](docs/architecture.md) explains the estimators and their limits.

## Reading the inspection report

- Top-level dimensions refer to decoded pixels before display rotation. The Python iterator `strikevision.ingestion.video.read_frames(path)` yields RGB arrays and exact timestamp fractions in seconds. Call it again for another pass. Right-angle rotation is supported. Mirrored display transforms are untested.
- Effective FPS uses the elapsed time between the first and last decoded frames. The 30 and 60 FPS checks are strict averages. The decoder compares each interval against nearby timestamps. It distinguishes recurring variable cadence from isolated long intervals flagged as `possible_gap`. `effective_fps` describes playback and `effective_capture_fps` uses the supplied scale when known.
- Normal playback speed is assumed. Add `--slow-motion` for retimed exports. Capture FPS checks then return null because playback timestamps cannot establish physical timing.
- Inspection keeps raw tags in `camera`. For iPhone recordings, `physical_focal_length_mm` comes from the lens model and `focal_length_35mm_equivalent_mm` comes from the QuickTime equivalent focal length tag. Each field is null if its value is missing or invalid.
- Report version 1.2 adds `intrinsics`. When `status` is `estimated`, its width, height and 3 × 3 camera matrix use upright pixels, matching goal and ball detections. When `status` is `unavailable`, the matrix is null and `reason` explains why.
- Corrupt frames are flagged. An undecodable packet marks a boundary at the next decoded frame or the last frame of a truncated stream. Unsupported rotation, an empty stream or an unrecoverable decoding error can still stop inspection. Inspection requires fixed geometry. Analysis splits on geometry changes and disables the shared calibration and video overlay for mixed geometry. Successful inspection can still report unsuitable footage.
- Tests use synthetic recordings. Field validation remains open. See the [product spec](docs/product.md) and [codebase architecture](docs/architecture.md).

## Initial camera intrinsics

For square pixels, `inspect` estimates focal length in pixels as the 35mm-equivalent focal length times the frame diagonal in pixels divided by the diagonal of a 36 × 24 mm frame. For example, 14 mm equivalent at 1920 × 1080 gives the following rounded `intrinsics.matrix`.

```json
[[712.81, 0, 960], [0, 712.81, 540], [0, 0, 1]]
```

Use this matrix as a starting point for pose estimation. It assumes a centered principal point, zero skew and matching diagonal fields of view. Cropping, stabilization and lens distortion can affect the projection. Physical focal length alone cannot determine pixel scale without the active sensor dimensions.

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

## Estimate a stationary camera pose

```sh
.venv/bin/strikevision calibrate session.mov --debug debug/calibration
```

Use a fixed view from the field with the entire opening visible. This combines the initial camera matrix with the median corners from `goal-video`. The default opening measures 7.32 × 2.44 m. Set `--goal-width-m` and `--goal-height-m` for other sizes. The same `--samples` and `--method` options apply as for goal detection.

- `solution.status = estimated` gives the camera center in `solution.pose.position_m` and its viewing direction in `forward`. The origin is the midpoint of the goal line. Facing the goal, positive X points right, positive Y points up and positive Z points behind the goal. A position of `[3, 1.4, -9]` means 3 m right of center, 1.4 m above the ground and 9 m in front of the goal plane.
- `ambiguous` returns two competing poses in `solution.alternatives` and leaves `solution.pose` null. This can happen when looking almost straight at the goal.
- `unavailable` leaves the pose null. Check `solution.reason`, `goal_status` and `intrinsics` for missing inputs or rejected geometry.

When metadata is missing or the pose fails physical checks, `calibrate` can recover focal length from an oblique opening with adequate perspective. Check `intrinsics.method` for `goal_geometry`. Weak perspective can leave focal length unresolved. The joint solver can then use additional stationary placements. During video analysis, local samples check for camera changes during each shot. A shot spanning incompatible views loses its physical estimates. Saved tracks alone cannot recheck the view.

The debug directory includes `calibration.json` and the goal detection artifacts. Check the opening in `consensus.png` when present. A low `reprojection_rmse_px` means the pose fits the four observed corners. Incorrect goal dimensions, focal length, lens distortion or a false detection can still bias the result. Field accuracy remains unverified.

## Measure shooting distance

```sh
.venv/bin/strikevision distance session.mov --debug debug/distance
```

Use a stationary recording with one ball resting on level ground and the full goal visible. Use the local YOLO model described below. Pass `--model debug/yolo11n-960.onnx --size 960` to use the larger export. Calibration options match `calibrate`. The default size 5 ball diameter is 0.22 m. Override it with `--ball-diameter-m`.

By default this command reports **the first stable ball placement**. Use [shot segmentation](#segment-stationary-ball-kicks) to check for a subsequent kick or identify multiple shots. Check the frame range and upright median center under `stationary_ball`. The debug folder includes `distance.json`, `calibration.json` and goal diagnostics.

- `shot.origin_m` is the ground point directly under the ball, in goal-relative XYZ metres.
- `shot.distance_m` is the ground distance to the goal-line midpoint, including lateral offset.
- `shot.pixel_sensitivity_m` estimates the largest local change in ground position per pixel of ball-center error at a fixed pose. Camera calibration errors can be much larger.
- If the geometry is ambiguous, no stable ball is observed or the ray misses the playable side of the pitch, check `shot.reason` and the calibration report. A null distance must be excluded from statistics.

The [penalty photo benchmark](benchmarks/distance.md) separates geometry checks from detector coverage. Physical accuracy still needs validation across measured shooting positions.

### Calibrate jointly from stationary placements

```sh
.venv/bin/strikevision distance session.mov --joint --model debug/yolo11n-960.onnx --size 960 --debug debug/joint
```

Use one fixed view and the same ball across the file. Leave the ball still for at least a second at each distinct position. Vary depth and lateral position. A single placement works when the video has a usable focal tag, a consistent goal opening and a repeatable ball silhouette. If the ball is tiny, try `--tile-size 720` to retry missed frames in overlapping native crops. This adds inference time. Lowering `--confidence` also increases the risk of false detections.

- `calibration` and `calibration.json` retain the goal-only estimate. The optional `joint` result lives in `distance.json`. Its pose, focal matrix and first radial distortion coefficient describe one camera for the whole recording.
- `joint.observations` lists distinct stable windows. Each accepted diameter comes from a majority of consistent ellipse or circle fits. The solver estimates each ball's ground position alongside camera pose. `joint.shots` follows observation order on a successful fit. If a single conflicting placement can be isolated, `joint.rejected_observations` lists its zero-based index and its distance stays unavailable. These are placements, with no kick detection.
- `shot` gives the first result. If no reliable diameter exists, it falls back to the original goal-only ray when possible and `joint.reason` explains why. A contradictory fit or excessive uncertainty withholds the affected result. Check status before using distances.
- `distance_std_m` estimates local uncertainty including pose, lens parameters and a shared diameter perturbation. `joint.confidence` is a provisional 0–1 score based on the largest distance uncertainty and fit residuals. It has no calibrated probability interpretation. The estimate assumes correct equipment dimensions, a flat pitch and a fixed view. The model cannot correct moving stabilization crops, zoom or lens changes.

Across [seven synthetic runs](benchmarks/distance.md#projected-sphere-benchmark) with the same camera and four placements, the joint fit averaged 3.5 cm short with 3.8 cm mean absolute error. These runs used crop retries and a reduced detection threshold. They do not establish field accuracy. [Measured recording protocol](benchmarks/distance.md#measured-iphone-recordings) describes how to score independent footage.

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

Video emits one JSON object per decoded frame with source time in seconds, flags, upright dimensions and zero or more candidates. Corrupt frames skip inference. Each candidate has an orange bounding box, a red center and, when supported, a green circle showing the measured diameter in the optional debug PNG. For an ellipse, this is the diameter of a circle with the same area. A null `diameter_px` can accompany a usable box or fitted center. Only accepted circle and ellipse sizes constrain physical depth. Check `measurement` for the reason. Video debug saves a full-resolution PNG for every frame with candidates, so use short clips for review.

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

Pass `--no-crops` to disable local retries. To use the original model, supply both `--size 640` and `--model debug/yolo11n.onnx`. Each JSON line includes the source index, timing, flags, track ID, crop attempt and a point. Three consecutive detections confirm a new track. For small balls, `--tile-size 720` on video input to `track-ball`, `segment-shots` or `analyze` retries full-frame misses in overlapping native tiles before confirmation. These detections use source coordinates and carry `crop` provenance. This can be expensive in empty scenes. The first two frames are buffered and released in order. Weak starts can be lost. The tracker follows only one hypothesis at a time.

A constant-acceleration Kalman filter uses elapsed seconds, position and apparent size to associate candidates. A confirmed track can retry a missing or elongated proposal on a smaller window at 0.10 confidence. Only `full` and `crop` points carry a YOLO observation. The tracker emits `missing` when it has no usable position. Predictions expire after 140 ms without an observation and can drift rapidly, especially near collisions. Missing or non-increasing timestamps break the track.

Two optional refinements run by default after forward association. Neither feeds its results back into the detector or extends track lifetime.

- `foreground` indicates a single plausible moving region near the forecast, found by subtracting a locally aligned grayscale reference. It is a motion cue and can confuse other moving objects with the ball. Use `--no-background` to disable it.
- `bidirectional` indicates a time-weighted blend of forward and backward Kalman estimates. The reverse pass uses three to six subsequent detector observations. It leaves unbracketed or inconsistent forecasts as `predicted`. Use `--no-bidirectional` for forward-only processing.
- Both refinements preserve the original forecast in `forward_center`. Neither supplies a diameter or detector score.

For moving balls without a silhouette fit, `transverse_width_px` estimates width perpendicular to image velocity from paired edges. Keep it separate from `observation.diameter_px` until validation against known diameters. Avoid using it for physical depth or speed.

### Development results on the same training shot

| 960 pipeline | Measured hits / 92 | False positives | Flight hits / 23 | Mean matched error |
|---|---:|---:|---:|---:|
| Detector | 86 | 24 | 19 | 1.12 px |
| Tracking without crops | 86 | 0 | 19 | 1.12 px |
| Tracking with crops | 89 | 0 | 20 | 1.10 px |

The crop recovered frames 67–69. With crops disabled for comparison, backward tracking reduced mean prediction error on those three frames from 13.3 to 5.0 px. With crops enabled, the reverse pass left those observations unchanged.

Forward predictions on frames 89–91 had errors of 4.9, 16.8 and 47.6 px. No later observations were available for reverse tracking. Background subtraction recovered foreground centers on frames 90 and 91 with errors of 2.3 and 1.8 px. Frame 89 remained a prediction. The scorer reports the 89 detector matches separately from 91 matches including foreground (`including_foreground`).

This clip informed tuning. Evaluate on separate sessions before generalizing. To score a track JSONL with the same frame order and dimensions, run `.venv/bin/python benchmarks/evaluate_ball.py debug/free-kick-benchmark/track-refined.jsonl`. The scorer excludes predictions from measured hits and reports prediction errors separately. Track JSONL does not contain a source checksum, so use only the labeled clip.

## Segment stationary-ball kicks

Run the tracker and segmenter together, or reuse the JSONL from `track-ball` to skip video inference. Video inputs accept the same tracking options and model as `track-ball`.

```sh
.venv/bin/strikevision segment-shots session.mov > debug/shots.json
.venv/bin/strikevision segment-shots debug/track.jsonl > debug/shots.json
```

The version 1.0 report contains `frame_count` and an ordered `shots` list. An empty list means no kick met the evidence thresholds. Frame indices are zero-based and inclusive. Times are in source seconds multiplied by the supplied capture scale, defaulting to one.

- `setup` describes the stable window before launch. `origin_px` is its median ball center in upright image pixels. Repeat kicks from the same location count separately.
- `contact_s` is the midpoint between `last_rest_s` and `first_motion_s`. Check the interval width for gaps around contact. `confirmed_frame` is the later frame that supplied enough evidence to accept the launch.
- `observations` contains only measured full-frame and crop detections from first motion through `last_observed_frame`. Missing frame numbers are gaps. Use `review_end_frame` to inspect up to half a second of additional source footage, including possible rebounds.
- `end_reason` records a return to rest, track loss, a discontinuity, the four-second limit or end of input. These boundaries do not establish flight time, goal-line crossing or outcome.

This experimental detector assumes a fixed view and a stationary ball. Fast retrieval can resemble a kick. Slow image motion, camera movement or loss of the track around contact can hide one. Player pose and calibration are independent of this command.

### Reproduce the segmentation check

With the local `debug/football.jpg` texture and 960 model, choose an unused MOV path and run

```sh
.venv/bin/python benchmarks/render_shots.py debug/two-kicks.mov
.venv/bin/strikevision segment-shots debug/two-kicks.mov
```

The 120-frame synthetic recording has two ground launches at 60 fps. Both were detected at the reference first-motion frames 24 and 84. The last measurements were frames 36 and 104, before the rendered ball disappeared after frames 47 and 107. On the saved 25 fps training track (`debug/free-kick-benchmark/track-refined.jsonl`), the detector missed the single kick. The ball center drifted by about 51 px before contact with an apparent diameter of about 18 px, so the setup no longer qualified as stationary. These development cases do not establish field accuracy.
