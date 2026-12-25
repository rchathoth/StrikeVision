# StrikeVision architecture

The CLI selects a workflow. Workflows control decoding, inference and optional review artifacts. Detectors return observations in upright image pixels. Downstream analysis can use the same records without running the CLI.

## Where to make changes

| Module under `src/strikevision/` | Responsibility |
|---|---|
| `cli.py` | Five Typer commands, options, JSON output and user-facing errors |
| `ingestion/__init__.py` | Load EXIF-oriented RGB photos for both detectors and the benchmark |
| `ingestion/video.py` | Select the video stream, preserve source timing, check geometry and sample frames |
| `workflows/__init__.py` | Send upright frames to one reusable worker per recording and skip inference on corrupt frames |
| `workflows/inspection.py` | Collect metadata, timing issues and frame-rate checks |
| `workflows/goal.py` | Detect a photo opening or combine sparse video observations |
| `workflows/ball.py` | Detect balls in a photo or stream observations for every video frame |
| `detection/` | Goal geometry, video consensus, YOLO inference and circle fitting |
| `schemas.py` | Method choices, Pydantic reports and corner ordering |
| `visualization.py` | Inspection preview, CSV, interval plot, detector overlays and debug reports |

For Python callers migrating from the previous layout, import report models from `strikevision.schemas`, `inspect_video_goal` from `strikevision.workflows.goal` and `debug_writer` from `strikevision.visualization`. For direct stream access, use `with open_video(path) as (source, stream)` from `strikevision.ingestion.video`. The documented `strikevision.ingestion.video.read_frames` iterator is unchanged.

## Media handling

Photo workflows run OpenCV directly. Video workflows decode with PyAV in the parent process and import OpenCV in a spawned worker to isolate their FFmpeg libraries on macOS. Keep those imports local. The ball worker loads weights once per recording.

Inspection and goal sampling reject changes in decoded dimensions or orientation. Inspection and ball detection retain timing flags from consecutive frames. Goal sampling counts decoded frames on the first pass and converts only selected frames to RGB on the second. Comparing sparse timestamps as consecutive frames would create false gap warnings.

## Goal detection

1. `goal.py` extracts native and half-scale segments. Combined mode groups the pooled segments and the LSD subset separately because Hough fragments can change which lines merge.
2. `edges.py` first looks for grayscale gradients of consistent polarity. Unsigned coverage also uses blue to separate shaded posts from grass. Missing upper sections require continuous gradient evidence.
3. `refine.py` finds parallel edges enclosing a uniform strip and fits the inside edge with deterministic RANSAC and least squares. Unreliable fits keep the initial line. Edge and color evidence extend posts to their visible ends. The top corners come from intersections.
4. `goal.py` requires 80% support per boundary. Quality weights the weakest support at 80% and the fraction of paired edges at 20%, with a penalty for divergent posts. Proposals below 0.60 are rejected. After deduplication, quality multiplies a score of 60% relative area and 40% centrality. A gap below 0.05 means ambiguous. These experimental scores have no probability interpretation.
5. `consensus.py` compares the largest corresponding corner separation with 5.5% of the smaller mean post height, using a three-pixel floor. A strict majority of all samples and at least three frames must agree. A competing cluster or sustained drift can invalidate the result.

## Ball detection

`detection/ball.py` letterboxes upright RGB, selects COCO sports ball predictions, maps boxes back to source pixels and suppresses duplicates. For sufficiently large, round, unclipped boxes it samples color gradients along 96 rays at half-pixel intervals. Iterative least squares rejects outliers. A fit needs support in all eight sectors. Confidence describes the detector alone. Evaluate center error, diameter error and measurement coverage separately by apparent size.

## Ball tracking

`workflows/tracking.py` runs forward association and local crop retries in the inference worker. `tracking/ball.py` confirms three consecutive matches and forecasts through short gaps. `detection/background.py` retains the last observed grayscale frame, compensates local translation and filters changed regions by size, shape and distance. It only supplements existing predictions. Large view changes and ambiguous regions can defeat this step.

After confirmation, `tracking/backward.py` buffers short runs of estimates and up to six later observations. It runs the same Kalman filter on negated timestamps in reverse order. Fusion requires agreement between forecasts, continuous timing and compatible scale. A newly confirmed ID immediately after a gap requires tighter agreement at the first missing sample. Original IDs and detector observations stay intact. Predictions and motion cues never initialize a track.

## Verification and extension

`tests/test_video.py` covers ingestion and inspection. `tests/test_goal.py` exercises both goal commands, refinement and consensus. `tests/test_ball.py` covers inference and measurement with synthetic inputs. The [development benchmark](../README.md#reproduce-the-development-benchmark) uses the labeled photos independently of pytest. Keep recordings, model weights and generated outputs outside the package.

Add a component when its implementation lands. Keep calibration, tracking, shot segmentation and physics independent of the CLI and debug output. The [product plan](product.md) describes how future components fit together.
