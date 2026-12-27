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
| `workflows/analysis.py` and `workflows/local_calibration.py` | Join camera, pose, shot and flight evidence, including shot-local view checks |
| `foot.py` | Optional player landmarks, swing attribution and retrieval checks |
| `trajectory.py`, `_flight_model.py` and `_flight_uncertainty.py` | Fit piecewise motion and propagate camera and observation uncertainty |
| `metrics.py`, `session.py` and `review.py` | Geometric decisions, individual and aggregate measurements and diagnostic output |
| `schemas.py` | Method choices, Pydantic reports and corner ordering |
| `visualization.py` | Inspection preview, CSV, interval plot, detector overlays and debug reports |

For Python callers migrating from the previous layout, import report models from `strikevision.schemas`, `inspect_video_goal` from `strikevision.workflows.goal` and `debug_writer` from `strikevision.visualization`. For direct stream access, use `with open_video(path) as (source, stream)` from `strikevision.ingestion.video`. The documented `strikevision.ingestion.video.read_frames` iterator is unchanged.

## Media handling

Use `read_camera_metadata(path, source, stream)` inside `open_video` to read camera information without decoding frames. The reader matches the selected stream ID to the QuickTime track header and reads the track's `meta/keys` and `meta/ilst` tables through a read-only memory map. Track-specific camera values take precedence over file-level tags.

Photo workflows run OpenCV directly. Video workflows decode with PyAV in the parent process and import OpenCV in a spawned worker to isolate their FFmpeg libraries on macOS. Keep those imports local. The ball worker loads weights once per recording.

All video passes use the same presentation-order packet decoder. Invalid packets do not create interpolated frames. A decode failure marks the next available timestamp, or the last available frame at a damaged tail. A bounded neighborhood of four previous and four subsequent PTS intervals distinguishes recurring variable cadence from an isolated gap above 1.5 times the local median. Missing and reversed timestamps break temporal continuity.

Inspection and goal sampling reject changes in decoded dimensions or orientation. Inspection and ball detection retain timing flags from consecutive frames. Goal sampling counts decoded frames on the first pass and converts only selected frames to RGB on the second. Tracking can continue in a new upright geometry after resetting the tracker and background. A mixed-geometry session retains candidate events but loses the shared calibration and fixed-size video overlay.

Raw track and pose timestamps use the decoded clock. Association, reverse prediction, pose window selection, segmentation and reconstruction use source seconds multiplied by the supplied constant capture scale. Segmented events are already scaled. Unknown retiming disables physical metrics and pose-based filtering. A single factor cannot recover a variable playback ramp or restore missing exposures.

## Initial intrinsics

`estimate_intrinsics` takes decoded dimensions, the 35mm-equivalent focal length, display rotation and sample aspect ratio. For pixel width divided by height `s`, compute `fy = equivalent_mm × hypot(width × s, height) / hypot(36, 24)` and `fx = fy / s`. An unspecified ratio defaults to one. Quarter turns swap the focal axes and dimensions. The principal point is half the upright width and height.

The inspection workflow computes this estimate once per recording. Check `intrinsics.status` before using `np.asarray(intrinsics.matrix)` with upright observations. The estimate uses metadata alone. It does not measure lens distortion, validate the effective crop or recover camera pose. Tests in `tests/test_intrinsics.py` cover projection, scaling, rotation and invalid inputs.

## Goal detection

1. `goal.py` extracts native and half-scale segments. Combined mode groups the pooled segments and the LSD subset separately because Hough fragments can change which lines merge.
2. `edges.py` first looks for grayscale gradients of consistent polarity. Unsigned coverage also uses blue to separate shaded posts from grass. Missing upper sections require continuous gradient evidence.
3. `refine.py` finds parallel edges enclosing a uniform strip and fits the inside edge with deterministic RANSAC and least squares. Unreliable fits keep the initial line. Edge and color evidence extend posts to their visible ends. The top corners come from intersections. After ranking, remeasure the selected lines at the actual integer sample coordinates with interpolated gradient peaks. For paired posts, check the half-contrast crossing inside the tube at five offsets and require at least four consistent transitions. Keep the proposal if a corner would move more than two pixels or geometry becomes invalid.
4. `goal.py` requires 80% support per boundary. Quality weights the weakest support at 80% and the fraction of paired edges at 20%, with a penalty for divergent posts. Proposals below 0.60 are rejected. After deduplication, quality multiplies a score of 60% relative area and 40% centrality. A gap below 0.05 means ambiguous. These experimental scores have no probability interpretation.
5. Reject inconsistent frame colors, penalize textured outlines with little paired-edge evidence and check whether a foreground edge cuts across the post feet. A continuous painted stripe can support the foot locations. A red-excess channel retries a grayscale miss on frames with strong red evidence. Remaining ties stay ambiguous.
6. `consensus.py` compares the largest corresponding corner separation with 5.5% of the smaller mean post height, using a three-pixel floor. A strict majority of all samples and at least three frames must agree. A competing cluster, sustained drift or a coherent move and return can invalidate the result. Ambiguity in at least half the samples prevents selecting a target.

## Camera pose

`calibrate_video` reads the first decoded frame for geometry and reuses the stationary goal workflow. It runs `estimate_pose(opening, intrinsics)` in a spawned worker. Python callers with existing upright observations can call the solver directly in an OpenCV process. Both inputs must describe the same upright frame.

If camera metadata cannot supply a physical pose, `goal_intrinsics` initializes a centered pinhole camera from the rectangle homography. Its two metric axes must be orthogonal and equally scaled after unprojection. Refine rotation, translation and focal length together, checking physical pose, rank and the focal sensitivity to corner noise. Reject a relative focal standard deviation above 15%. This assumes the principal point is at the upright image center. Avoid using a weak perspective estimate as an independent lens prior.

The four opening corners run TL, TR, BR, BL from the shooter's perspective. The goal-line midpoint is the origin. To keep OpenCV's rotation right-handed, transform a StrikeVision world point to camera coordinates as `rotation_cv @ [X, -Y, Z] + translation_cv_m`. The returned camera center and unit viewing direction already use StrikeVision's upward-positive Y. Translation is the goal origin in camera coordinates.

OpenCV `solvePnPGeneric` with `SOLVEPNP_IPPE` returns two planar hypotheses. The baseline assumes zero residual distortion. Discard solutions below or on the ground, behind or on the goal plane, or with any corner behind the camera. Compute RMS Euclidean pixel error across all four corners. If both errors are at most 3 px, differ by at most 1 px and the positions differ by more than 0.10 m, retain both alternatives without selecting a pose. Otherwise refine each physical seed with `solvePnPRefineLM` at fixed intrinsics, keep physical improvements and check for competing minima again. Reject final errors above 3 px. These thresholds are provisional.

`tests/test_pose.py` uses independent projections with known positions, rotation, noise and custom goal sizes. `tests/test_video.py` also exercises calibration from an encoded rotated video with synthetic QuickTime metadata.

## Shooting distance

The default `shooting_distance` runs calibration first and skips inference when no pose is selected. It consumes the same upright `BallFrame` observations as `ball-video`. The first accepted window contains at least five consecutive samples over at least 150 ms. Frame flags, invalid timing, missed or competing observations, clipped balls and elongated boxes reset the window. Center spread must be within the larger of two pixels and 10% of the median box width. Width variation must stay within the larger of three pixels and 20%. These provisional tests can mistake very slow movement or a static false detection for a ball at rest.

`estimate_distance` takes the median center in upright pixels. Invert K, apply the transpose of the OpenCV rotation and flip the Y axis to get the world ray. From camera center C and ray d, solve `t = (radius - C_y) / d_y`. The ground origin is the X and Z of `C + t d` at zero height. Return `hypot(X, Z)`. Withhold estimates if a one-pixel change could cross the horizon, the intersection is behind the camera or the ground point is at or behind the goal plane. The largest singular value of the ground-position Jacobian describes sensitivity to ball-center errors with pose held fixed.

### Optional joint calibration

`distance --joint` scans all frames. Require three or more fitted silhouettes and a strict majority within a stable window, with diameter range at most the larger of 1 px or 5% of the median. Retain the median fitted diameter and center. Center-only windows can use the camera constrained by other placements. Group overlapping windows, reject sustained drift and count returns within half a diameter (minimum 4 px) only once. The optional tile retry uses the requested confidence threshold and suppresses duplicate centers across overlaps.

`joint_calibration` tries the accepted goal pose or both IPPE alternatives. SciPy bounded least squares fits camera center, rotation vector, a common focal multiplier, radial coefficient k1 and an X,Z pair for each resting ball. The goal and ball dimensions remain fixed. For a sphere of radius r at camera coordinates X,Y,Z, write D = Z² − r². The normalized silhouette center is (XZ/D, YZ/D). The equal-area diameter in pixels is 2r √(fx fy / D) (1 + (X² + Y²)/D)^(1/4). Apply the normalized radial map p ↦ p (1 + k1 ‖p‖²) to corners and centers. Adjust apparent diameters by the square root of the local area scale. This approximation assumes small silhouettes and moderate ellipticity.

Provisional standard deviations are 0.8 px per corner coordinate combined in quadrature with RMS jitter among agreeing frames, 0.65 px per fitted center coordinate (1.5 px for box centers) and the larger of 0.6 px or 2.5% per diameter. With metadata the focal multiplier has prior 1 ± 0.06 and bounds 0.8–1.25. With missing or rejected focal information, use a free positive focal initialized by the opening, with a rank and relative uncertainty check. If the metadata fit fails or its cost exceeds two, compare a free focal fit. Prefer it for a cost improvement above two or a discrepancy above two combined standard deviations. Apply the free-fit uncertainty gate even if this leaves no camera. Downstream sensitivity calculations never count a focal length derived from the opening as a separate lens measurement. The k1 prior is 0 ± 0.04 with bounds ±0.15. These priors limit drift when focal length and distance are weakly identifiable. A value near the prior with little uncertainty reduction provides little independent lens information.

Reject bound hits, nonphysical solutions, goal RMS above 3 px, normalized residuals above 3.5 and distinct solutions within two units of half the squared normalized error. A rank-deficient fit yields no result. Estimate joint covariance from the Jacobian including priors, inflated by reduced chi-square when above one. Propagate it to distance using the unit X,Z vector. Withhold distances if the standard deviation exceeds both 1 m and 15% of range, or if the two-standard-deviation Z interval reaches the goal plane. The confidence score is 1 / (1 + (largest distance standard deviation / 0.5 m)² + excess reduced chi-square above one). Add one common 2.5% diameter perturbation across placements and the moving ball. Each valid origin carries a private camera and X,Z covariance block and its common-mode sensitivity into the trajectory solver. The serialized report retains the marginal uncertainties. Incorrect equipment dimensions, distortion and moving stabilization crops can still cause systematic errors.

Repeat placements count once. Pool the median center coordinates and diameter of the supporting windows, retaining their frame ranges in `source_windows`. Do not treat intervening frames as rest or increase weight with repeat count. A majority of consistent repeat diameters can reject a bad first reading. Conflicting repeats without a majority contribute center evidence alone. When a joint fit fails with at least four reliable sizes, retry excluding one placement at a time. Accept only a unique successful exclusion and keep the rejected slot unavailable in the original order.

## Ball detection

`detection/ball.py` letterboxes upright RGB, selects COCO sports ball predictions, maps boxes back to source pixels and suppresses duplicates. For sufficiently large, round, unclipped boxes, sample 96 radial profiles in native pixels. When ball and background differ in chroma, subtract brightness and project onto the color difference between the central disk and the outer ring. Interpolate transition points on a quarter-pixel grid. Estimate shadow attenuation from nearby and distant background brightness. Fit an ellipse with iterative outlier rejection and return the geometric mean of its axis lengths as the equal-area diameter (`measurement="ellipse"`). Reject implausible axis ratios, center shifts and sizes.

If the ellipse fit lacks support, the gradient-based circle fit samples half-pixel intervals. Interpolate gradient peaks, initialize from well-separated three-point circles and vote once per ray across all strong peaks. Revisit peaks near the winning circle and refine geometric radial error with iterative outlier rejection. Both methods require support in all eight sectors. For boxes as small as eight pixels, check the contrast distribution around the rim and exterior before using the fit. A soft rim may support the fitted center without a reliable diameter. Stationary observations expose `ellipse_count` and `circle_count` separately. Confidence describes the detector alone. Evaluate center error, diameter error and measurement coverage separately by apparent size.

## Ball tracking

`workflows/tracking.py` runs forward association and local crop retries in the inference worker. `tracking/ball.py` confirms three consecutive matches and forecasts through short gaps. `detection/background.py` retains the last observed grayscale frame, compensates local translation and filters changed regions by size, shape and distance. It only supplements existing predictions. Large view changes and ambiguous regions can defeat this step.

After confirmation, `tracking/backward.py` buffers short runs of estimates and up to six later observations. It runs the same Kalman filter on negated timestamps in reverse order. Fusion requires agreement between forecasts, continuous timing and compatible scale. A newly confirmed ID immediately after a gap requires tighter agreement at the first missing sample. Original IDs and detector observations stay intact. Predictions and motion cues never initialize a track.

When enabled, native tiles retry pre-confirmation misses. All overlapping crops map back into the original frame and coincident detections are suppressed. The tracker compares fitted diameter or short box side, recent longitudinal velocity and lateral residuals. It avoids selecting between similarly supported distinct candidates. Recovery after a direction change can use a second consistent observation to reinitialize velocity. The provisional first point remains an estimate. Predictions do not become measurements.

For an already confirmed track near rest, a large residual inside the usual association gate can indicate a sudden velocity change. The filter adds velocity uncertainty propagated from the last measurement to the current position. This lets it follow a launch through short gaps without projecting the initial change as sustained acceleration. The gate, confirmation count and prediction lifetime are unchanged.

## Shot segmentation

`strikevision.segmentation.segment_shots(rows)` consumes an iterable of `TrackedFrame` records once and returns a `ShotReport`. It retains the events and their measured trajectories. All thresholds are provisional.

1. Start fresh on a new ID, missing or non-increasing time, flagged frame, skipped index, geometry change or gap over 140 ms. Only unclipped `full` and `crop` observations can establish rest or motion. Short gaps on the same track widen the contact interval.
2. In `segmentation/contact.py`, require at least five measurements spanning 150 ms. Check size consistency, spread around the median center, drift between early and late samples, and displacement from the first stable window. Use a consistent majority of fitted diameters for scale, falling back to median short box side. Elongated detections can support motion only.
3. A sudden departure starts a candidate. Require at least three moving observations within 200 ms of the last rest sample, over at least 65 ms from rest. Check net motion against total path length and require at least 8.5 apparent diameters per second from rest and 6 per second of further outward progress after the initial step. These are image-space thresholds. For a gradual onset, compare linear and accelerating departures across recent measured rest brackets. Backdate only if acceleration explains the measurements better than stationary jitter permits. For a confirmed fast launch, use earlier measured displacement only when a linear fit and an independent extrapolation of the confirmed motion both support it. A new stationary window must form before another launch.
4. Record measured samples until track loss, discontinuity, another rest, four seconds of motion or end of input. Backdate a stop to the first observation in the settling window. The review range may extend 500 ms beyond the last measurement, stopping before a new launch or a discontinuity. The trajectory solver determines physical flight endpoints separately.

See the [segmentation check](../README.md#reproduce-the-segmentation-check) for the synthetic video and limitations of the training track.

## Verification and extension

`tests/test_video.py` covers ingestion and inspection. `tests/test_goal.py` exercises both goal commands, refinement and consensus. `tests/test_ball.py` covers inference and measurement with synthetic inputs. The [development benchmark](../README.md#reproduce-the-development-benchmark) uses the labeled photos independently of pytest. Keep recordings, model weights and generated outputs outside the package.

Add a component when its implementation lands. Keep calibration, tracking, shot segmentation and physics independent of the CLI and debug output. The [product plan](product.md) describes how future components fit together.

## Session analysis

`workflows/analysis.py` joins the segmenter, camera solution and optional player evidence. Call `analyze_shots` for in-memory records or `analyze_source` for video and JSONL. The input track is consumed once. Debug output can store the track for later replay. The report keeps the original IDs after retrieval filtering.

- `foot.py` runs the optional MediaPipe task in a spawned process. It samples the contact neighborhood through 220 ms after the candidate kick. Both feet need visible landmarks, consistent ankle-to-toe lengths, a timed approach and a clear difference between competing swings for attribution. A strong swing from one visible foot can veto a hand-carry decision even when attribution remains unknown. A retrieval requires the same visible wrist next to the ball at rest and moving with it for at least 120 ms, substantial displacement and no competing swing. Missing pose leaves the ball candidate intact.
- Calibration groups repeat placements at one position before fitting, then maps each shot back to the corresponding distance. A conflicting joint fit withholds dependent measurements. Without reliable diameters the goal-only ray remains available. For video, `workflows/local_calibration.py` checks up to ten frames per shot, reusing previously sampled detections. Contradictory local views veto a shared camera. Missing local visibility alone leaves an otherwise stable camera intact. For a replacement camera require local agreement at the start of setup, last rest, first motion and final detection. Never pool placements from different views. Sparse samples may miss brief movement.
- `trajectory.py` projects a sphere through the upright camera and fits the first supported path to measured centers and available fitted diameters. It integrates gravity, quadratic drag and a bounded horizontal turning term. A ground model constrains the center to one radius above the pitch. Robust least squares estimates velocity, drag, turn and contact time inside the rest-to-motion bracket. Require six observations spanning at least 150 ms and break on gaps above 80 ms. Inconsistent tails can indicate impact, occlusion or tracking failure. A truncated fit alone cannot establish which occurred.
- A piecewise fit can resolve up to two supported interactions. Fit segments jointly across a common position and impact time, including losses at the pitch or a new velocity at a deflection. Require adjacent measured samples and size support around the change, enough outbound evidence, physical energy loss and constrained uncertainty. A rejected continuation leaves the supported prefix intact. `interactions` reports each inferred contact with incoming velocity and uncertainty. `bounce_s` retains the first pitch bounce. A rear reversal supports a rebound. Motion alone cannot identify the material of a net.
- Linearized sensitivity combines camera, origin and measurement errors. Deterministic nonlinear draws propagate correlated uncertainty through feasible paths. Use the larger of twice the local standard deviation and the simulated 95th-percentile absolute error. Reject ill-conditioned solutions, spatial bounds above 2 m or launch velocity uncertainty exceeding 15% of speed. These provisional bounds have no guarantee of statistical coverage.
- `metrics.py` evaluates the first forward passage without extrapolating through unobserved gaps. At distance d from the plane a sphere of radius r intersects the opening in a disk of radius √(r² − d²). Maximize the swept extent along each boundary during the passage, including position errors. A goal needs whole-ball clearance beyond the plane. A miss needs clear passage outside the same boundary. Unresolved clearance remains unknown. Later reversals preserve confirmed crossings. Post or bar contact stays separate and provisional.
- Placement bounds use the intersection at Z = 0, propagating correlated path perturbations when available and the per-axis envelope otherwise. Flight-time bounds include crossing-time sensitivity and the fitted contact uncertainty inside the measured bracket.
- Average speed uses 3D path length over elapsed time through the observed crossing or last supported sample. Flight time is measured only to a supported crossing. Peak uses the largest fitted speed over the same interval. Curvature uses maximum horizontal distance from the chord connecting the fitted endpoints, requiring a resolved turn. A null curvature does not assert a perfectly straight shot. FPS gates use source frame indices and elapsed capture seconds. A fitted flight uses the interval through the first crossing bracket or last fitted observation, so a high-rate tail cannot unlock peak speed for a low-rate flight.
- `session.py` counts valid values separately for each statistic. Conversion excludes unknown outcomes from its denominator. Coverage retains unknown outcomes. Peak, curvature and spin eligibility uses the 60 FPS gate, including per-foot peak summaries. Invalid intervals and inconsistent peaks are excluded. Placement cells run left to right and bottom to top across a 12 × 4 grid. The upper outer edges are inclusive. Crossings outside the opening remain in the continuous list and the dispersion calculation. Origin cells use floor-based 1 m X,Z coordinates. Speed and distance bins are half-open and 5 units wide. Speed consistency uses population standard deviation and its ratio to the mean. Placement dispersion is RMS distance from the centroid.
- `review.py` writes the diagnostic plot and optional silent video. The video preserves upright orientation and timing relative to the first frame where possible. An absent or reversed timestamp uses an increasing fallback for display only.

See [analytics benchmarks](../benchmarks/analytics.md) for synthetic checks, the experimental temporal classifier and spin observability.
