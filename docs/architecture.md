# StrikeVision architecture

The CLI selects a workflow. Workflows control decoding, inference and optional review artifacts. Detectors return observations in upright image pixels. Downstream analysis can use the same records without running the CLI.

## Where to make changes

| Module under `src/strikevision/` | Responsibility |
|---|---|
| `cli.py` | Typer commands, options, JSON output and user-facing errors |
| `ingestion/__init__.py` | Load EXIF-oriented RGB photos for both detectors and the benchmark |
| `ingestion/video.py` | Select the video stream, preserve source timing, check geometry and sample frames |
| `ingestion/camera.py` | Combine PyAV camera tags with QuickTime lens metadata and parse focal lengths in millimetres |
| `calibration/intrinsics.py` | Estimate the initial pinhole camera matrix in upright detector pixels |
| `calibration/pose.py` | Solve planar camera pose, check physical plausibility and compare reprojection errors |
| `calibration/distance.py` | Intersect a resting ball's center ray with the plane at its radius and measure the ground distance |
| `calibration/joint.py` | Fit shared pose, effective focal scale, radial distortion and resting ball positions with local uncertainty |
| `workflows/distance.py` | Find the first stable single-ball window or distinct placements across a fixed session |
| `workflows/calibration.py` | Combine video intrinsics, stationary goal consensus and pose estimation |
| `workflows/__init__.py` | Send upright frames to one reusable worker per recording and skip inference on corrupt frames |
| `workflows/inspection.py` | Collect metadata, timing issues and frame-rate checks |
| `workflows/goal.py` | Detect a photo opening or combine sparse video observations |
| `workflows/ball.py` | Detect balls in a photo or stream observations for every video frame |
| `detection/` | Goal geometry, video consensus, YOLO inference and ball silhouette fitting |
| `tracking/` and `workflows/tracking.py` | Confirm one ball track and preserve observation sources through gaps |
| `segmentation/` | Detect departures from rest and build timed shot events from tracked frames |
| `workflows/shots.py` | Stream saved tracking JSONL or run tracking directly on video |
| `schemas.py` | Method choices, Pydantic reports and corner ordering |
| `visualization.py` | Inspection preview, CSV, interval plot, detector overlays and debug reports |

For Python callers migrating from the previous layout, import report models from `strikevision.schemas`, `inspect_video_goal` from `strikevision.workflows.goal` and `debug_writer` from `strikevision.visualization`. For direct stream access, use `with open_video(path) as (source, stream)` from `strikevision.ingestion.video`. The documented `strikevision.ingestion.video.read_frames` iterator is unchanged.

## Media handling

Use `read_camera_metadata(path, source, stream)` inside `open_video` to read camera information without decoding frames. The reader matches the selected stream ID to the QuickTime track header and reads the track's `meta/keys` and `meta/ilst` tables through a read-only memory map. Track-specific camera values take precedence over file-level tags.

Photo workflows run OpenCV directly. Video workflows decode with PyAV in the parent process and import OpenCV in a spawned worker to isolate their FFmpeg libraries on macOS. Keep those imports local. The ball worker loads weights once per recording.

Inspection and goal sampling reject changes in decoded dimensions or orientation. Inspection and ball detection retain timing flags from consecutive frames. Goal sampling counts decoded frames on the first pass and converts only selected frames to RGB on the second. Comparing sparse timestamps as consecutive frames would create false gap warnings.

## Initial intrinsics

`estimate_intrinsics` takes decoded dimensions, the 35mm-equivalent focal length, display rotation and sample aspect ratio. For pixel width divided by height `s`, compute `fy = equivalent_mm × hypot(width × s, height) / hypot(36, 24)` and `fx = fy / s`. An unspecified ratio defaults to one. Quarter turns swap the focal axes and dimensions. The principal point is half the upright width and height.

The inspection workflow computes this estimate once per recording. Check `intrinsics.status` before using `np.asarray(intrinsics.matrix)` with upright observations. The estimate uses metadata alone. It does not measure lens distortion, validate the effective crop or recover camera pose. Tests in `tests/test_intrinsics.py` cover projection, scaling, rotation and invalid inputs.

## Goal detection

1. `goal.py` extracts native and half-scale segments. Combined mode groups the pooled segments and the LSD subset separately because Hough fragments can change which lines merge.
2. `edges.py` first looks for grayscale gradients of consistent polarity. Unsigned coverage also uses blue to separate shaded posts from grass. Missing upper sections require continuous gradient evidence.
3. `refine.py` finds parallel edges enclosing a uniform strip and fits the inside edge with deterministic RANSAC and least squares. Unreliable fits keep the initial line. Edge and color evidence extend posts to their visible ends. The top corners come from intersections. After ranking, remeasure the selected lines at the actual integer sample coordinates with interpolated gradient peaks. For paired posts, check the half-contrast crossing inside the tube at five offsets and require at least four consistent transitions. Keep the proposal if a corner would move more than two pixels or geometry becomes invalid.
4. `goal.py` requires 80% support per boundary. Quality weights the weakest support at 80% and the fraction of paired edges at 20%, with a penalty for divergent posts. Proposals below 0.60 are rejected. After deduplication, quality multiplies a score of 60% relative area and 40% centrality. A gap below 0.05 means ambiguous. These experimental scores have no probability interpretation.
5. `consensus.py` compares the largest corresponding corner separation with 5.5% of the smaller mean post height, using a three-pixel floor. A strict majority of all samples and at least three frames must agree. A competing cluster or sustained drift can invalidate the result.

## Camera pose

`calibrate_video` reads the first decoded frame for geometry and reuses the stationary goal workflow. It runs `estimate_pose(opening, intrinsics)` in a spawned worker. Python callers with existing upright observations can call the solver directly in an OpenCV process. Both inputs must describe the same upright frame.

The four opening corners run TL, TR, BR, BL from the shooter's perspective. The goal-line midpoint is the origin. To keep OpenCV's rotation right-handed, transform a StrikeVision world point to camera coordinates as `rotation_cv @ [X, -Y, Z] + translation_cv_m`. The returned camera center and unit viewing direction already use StrikeVision's upward-positive Y. Translation is the goal origin in camera coordinates.

OpenCV `solvePnPGeneric` with `SOLVEPNP_IPPE` returns two planar hypotheses. The baseline assumes zero residual distortion. Discard solutions below or on the ground, behind or on the goal plane, or with any corner behind the camera. Compute RMS Euclidean pixel error across all four corners. If both errors are at most 3 px, differ by at most 1 px and the positions differ by more than 0.10 m, retain both alternatives without selecting a pose. Otherwise refine the best solution with `solvePnPRefineLM` at fixed intrinsics, keeping only a physical improvement. Reject final errors above 3 px. These thresholds are provisional.

`tests/test_pose.py` uses independent projections with known positions, rotation, noise and custom goal sizes. `tests/test_video.py` also exercises calibration from an encoded rotated video with synthetic QuickTime metadata.

## Shooting distance

The default `shooting_distance` runs calibration first and skips inference when no pose is selected. It consumes the same upright `BallFrame` observations as `ball-video`. The first accepted window contains at least five consecutive samples over at least 150 ms. Frame flags, invalid timing, missed or competing observations, clipped balls and elongated boxes reset the window. Center spread must be within the larger of two pixels and 10% of the median box width. Width variation must stay within the larger of three pixels and 20%. These provisional tests can mistake very slow movement or a static false detection for a ball at rest.

`estimate_distance` takes the median center in upright pixels. Invert K, apply the transpose of the OpenCV rotation and flip the Y axis to get the world ray. From camera center C and ray d, solve `t = (radius - C_y) / d_y`. The ground origin is the X and Z of `C + t d` at zero height. Return `hypot(X, Z)`. Withhold estimates if a one-pixel change could cross the horizon, the intersection is behind the camera or the ground point is at or behind the goal plane. The largest singular value of the ground-position Jacobian describes sensitivity to ball-center errors with pose held fixed.

### Optional joint calibration

`distance --joint` scans all frames. Require three or more fitted silhouettes and a strict majority within a stable window, with diameter range at most the larger of 1 px or 5% of the median. Retain the median fitted diameter and center. Center-only windows can use the camera constrained by other placements. Group overlapping windows, reject sustained drift and count returns within half a diameter (minimum 4 px) only once. The optional tile retry uses the requested confidence threshold and suppresses duplicate centers across overlaps.

`joint_calibration` tries the accepted goal pose or both IPPE alternatives. SciPy bounded least squares fits camera center, rotation vector, a common focal multiplier, radial coefficient k1 and an X,Z pair for each resting ball. The goal and ball dimensions remain fixed. For a sphere of radius r at camera coordinates X,Y,Z, write D = Z² − r². The normalized silhouette center is (XZ/D, YZ/D). The equal-area diameter in pixels is 2r √(fx fy / D) (1 + (X² + Y²)/D)^(1/4). Apply the normalized radial map p ↦ p (1 + k1 ‖p‖²) to corners and centers. Adjust apparent diameters by the square root of the local area scale. This approximation assumes small silhouettes and moderate ellipticity.

Provisional standard deviations are 0.8 px per corner coordinate combined in quadrature with RMS jitter among agreeing frames, 0.65 px per fitted center coordinate (1.5 px for box centers) and the larger of 0.6 px or 2.5% per diameter. The focal multiplier has prior 1 ± 0.06 and bounds 0.8–1.25. The k1 prior is 0 ± 0.04 with bounds ±0.15. These priors limit drift when focal length and distance are weakly identifiable. A value near the prior with little uncertainty reduction provides little independent lens information.

Reject bound hits, nonphysical solutions, goal RMS above 3 px, normalized residuals above 3.5 and distinct solutions within two units of half the squared normalized error. A rank-deficient fit yields no result. Estimate joint covariance from the Jacobian including priors, inflated by reduced chi-square when above one. Propagate it to distance using the unit X,Z vector. Withhold distances if the standard deviation exceeds both 1 m and 15% of range, or if the two-standard-deviation Z interval reaches the goal plane. The confidence score is 1 / (1 + (largest distance standard deviation / 0.5 m)² + excess reduced chi-square above one). Neither this heuristic nor the local linear approximation accounts for systematic diameter bias, inaccurate equipment dimensions or camera motion.

## Ball detection

`detection/ball.py` letterboxes upright RGB, selects COCO sports ball predictions, maps boxes back to source pixels and suppresses duplicates. For sufficiently large, round, unclipped boxes, sample 96 radial profiles in native pixels. When ball and background differ in chroma, subtract brightness and project onto the color difference between the central disk and the outer ring. Interpolate transition points on a quarter-pixel grid. Estimate shadow attenuation from nearby and distant background brightness. Fit an ellipse with iterative outlier rejection and return the geometric mean of its axis lengths as the equal-area diameter (`measurement="ellipse"`). Reject implausible axis ratios, center shifts and sizes.

If the ellipse fit lacks support, the gradient-based circle fit samples half-pixel intervals. Interpolate gradient peaks, initialize from well-separated three-point circles and vote once per ray across all strong peaks. Revisit peaks near the winning circle and refine geometric radial error with iterative outlier rejection. Both methods require support in all eight sectors. Stationary observations expose `ellipse_count` and `circle_count` separately. Confidence describes the detector alone. Evaluate center error, diameter error and measurement coverage separately by apparent size.

## Ball tracking

`workflows/tracking.py` runs forward association and local crop retries in the inference worker. `tracking/ball.py` confirms three consecutive matches and forecasts through short gaps. `detection/background.py` retains the last observed grayscale frame, compensates local translation and filters changed regions by size, shape and distance. It only supplements existing predictions. Large view changes and ambiguous regions can defeat this step.

After confirmation, `tracking/backward.py` buffers short runs of estimates and up to six later observations. It runs the same Kalman filter on negated timestamps in reverse order. Fusion requires agreement between forecasts, continuous timing and compatible scale. A newly confirmed ID immediately after a gap requires tighter agreement at the first missing sample. Original IDs and detector observations stay intact. Predictions and motion cues never initialize a track.

For an already confirmed track near rest, a large residual inside the usual association gate can indicate a sudden velocity change. The filter adds velocity uncertainty propagated from the last measurement to the current position. This lets it follow a launch through short gaps without projecting the initial change as sustained acceleration. The gate, confirmation count and prediction lifetime are unchanged.

## Shot segmentation

`strikevision.segmentation.segment_shots(rows)` consumes an iterable of `TrackedFrame` records once and returns a `ShotReport`. It retains the events and their measured trajectories. All thresholds are provisional.

1. Start fresh on a new ID, missing or non-increasing time, flagged frame, skipped index, geometry change or gap over 140 ms. Only unclipped `full` and `crop` observations can establish rest or motion. Short gaps on the same track widen the contact interval.
2. In `segmentation/contact.py`, require at least five measurements spanning 150 ms. Check size consistency, spread around the median center, drift between early and late samples, and displacement from the first stable window. Use a consistent majority of fitted diameters for scale, falling back to median short box side. Elongated detections can support motion only.
3. A sudden departure starts a candidate. Require at least three moving observations within 200 ms of the last rest sample, over at least 65 ms from rest. Check net motion against total path length and require at least 8.5 apparent diameters per second from rest and 6 per second of further outward progress after the initial step. These are image-space thresholds. A new stationary window must form before another launch.
4. Record measured samples until track loss, discontinuity, another rest, four seconds of motion or end of input. Backdate a stop to the first observation in the settling window. The review range may extend 500 ms beyond the last measurement, stopping before a new launch or a discontinuity. A future trajectory solver must determine physical flight endpoints separately.

See the [segmentation check](../README.md#reproduce-the-segmentation-check) for the synthetic video and limitations of the training track.

## Verification and extension

`tests/test_video.py` covers ingestion and inspection. `tests/test_goal.py` exercises both goal commands, refinement and consensus. `tests/test_ball.py` covers inference and measurement with synthetic inputs. The [development benchmark](../README.md#reproduce-the-development-benchmark) uses the labeled photos independently of pytest. Keep recordings, model weights and generated outputs outside the package.

Add a component when its implementation lands. Keep calibration, tracking, shot segmentation and physics independent of the CLI and debug output. The [product plan](product.md) describes how future components fit together.

## Session analysis

`workflows/analysis.py` joins the segmenter, camera solution and optional player evidence. Call `analyze_shots` for in-memory records or `analyze_source` for video and JSONL. The input track is consumed once. Debug output can store the track for later replay. The report keeps the original IDs after retrieval filtering.

- `foot.py` runs the optional MediaPipe task in a spawned process. It samples the contact neighborhood through 220 ms after the candidate kick. Both feet need visible landmarks, a timed approach and a clear difference between competing swings for attribution. A retrieval requires the same visible wrist next to the ball at rest and moving with it for at least 120 ms, substantial displacement and no competing swing. Missing pose leaves the ball candidate intact.
- Calibration groups repeat placements at one position before fitting, then maps each shot back to the corresponding distance. A conflicting joint fit withholds dependent measurements. Without reliable diameters the goal-only ray remains available. If video goal consensus reports instability, `workflows/local_calibration.py` resamples up to ten frames per shot. Require local agreement at the start of setup, last rest, first motion and final detection. Never pool placements from different views. Sparse samples may miss brief movement.
- `trajectory.py` projects a sphere through the upright camera and fits the first supported path to measured centers and available fitted diameters. It integrates gravity, quadratic drag and a bounded horizontal turning term. A ground model constrains the center to one radius above the pitch. Robust least squares estimates velocity, drag, turn and contact time inside the rest-to-motion bracket. Require six observations spanning at least 150 ms and break on gaps above 80 ms. Inconsistent tails can indicate impact, occlusion or tracking failure. A truncated fit alone cannot establish which occurred.
- A second arc can follow one well-supported ground bounce before the goal. Require consecutive measurements around the bounce, size support on both sides, at least six post-impact diameters, 150 ms of post-impact motion and clear descent followed by a rise. Refit both arcs at a common contact with the pitch, allowing loss of horizontal and vertical speed. Report `bounce_s` only on acceptance and suppress curvature across a bounce. A reversal, a goal-adjacent impact, a gap or a second incompatible collision leaves only the supported initial path.
- Linearized sensitivity combines camera, origin and measurement errors. Deterministic Monte Carlo draws propagate the local correlated uncertainty through nonlinear motion. Per axis, take the larger of twice the local standard deviation and the simulated 95th-percentile absolute error. Reject ill-conditioned solutions, spatial bounds above 2 m or launch velocity uncertainty exceeding 15% of speed. The bounds omit systematic error and are provisional.
- `metrics.py` interpolates a bracketed center crossing in goal-relative XYZ. Require measured support on both sides and evaluate the ball plus uncertainty against both posts and the bar throughout passage. A goal requires the entire ball beyond the plane. A miss requires clear passage outside the same boundary. Unresolved clearance remains unknown. A later rebound cannot undo observed clearance. Frame proximity flags possible contact separately.
- Average speed uses 3D path length over elapsed time through the observed crossing or last supported sample. Flight time is measured only to a supported crossing. Peak uses the largest fitted speed over the same interval. Curvature uses maximum horizontal distance from the chord connecting the fitted endpoints, requiring a resolved turn. A null curvature does not assert a perfectly straight shot. FPS gates use the source index span divided by elapsed shot time.
- `session.py` counts valid values separately for each statistic. Conversion excludes unknown outcomes from its denominator. Placement cells run left to right and bottom to top across a 12 × 4 grid. The upper outer edges are inclusive. Crossings outside the opening remain in the continuous list and the dispersion calculation. Origin cells use floor-based 1 m X,Z coordinates. Speed and distance bins are half-open and 5 units wide. Speed consistency uses population standard deviation and its ratio to the mean. Placement dispersion is RMS distance from the centroid.
- `review.py` writes the diagnostic plot and optional silent video. The video preserves upright orientation and timing relative to the first frame where possible. An absent or reversed timestamp uses an increasing fallback for display only.

See [analytics benchmarks](../benchmarks/analytics.md) for synthetic checks, the experimental temporal classifier and spin observability.
