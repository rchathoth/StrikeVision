# Soccer Shooting Analytics

## Phase 1 — MVP

**Status:** Product scope agreed; technical design in progress. Video ingestion and debugging implemented, pending field validation.

### Product objective

Build a standalone, platform-independent soccer shooting analytics engine that takes recorded footage of a shooting session and returns accurate, structured shot-by-shot and session-level statistics.

The product is a **free-kick and penalty trainer**. It evaluates the physical properties of individual shots without depending on the skill of a goalkeeper.

The long-term product should “just work”: for standard equipment and supported footage, the user should not need to enter shooting distances, player height, camera parameters, or manually calibrate the camera.

### Guiding principles

- Accuracy is the first priority. Optimize processing speed only after the algorithms work well.
- Phase 1 is the backend analytics core, not a production application.
- Process complete recorded sessions offline; use information from the entire video to improve estimates.
- Preserve original spatial and temporal information.
- Prefer automatic calibration and measurement. Return uncertainty or an unavailable result where the evidence is insufficient rather than inventing a statistic.
- Keep modules independent so later features, including rolling-ball shots, do not require a complete rewrite.
- Establish empirical benchmarks with real footage and ground truth. No fixed numerical accuracy or processing-time targets have been committed.

## 1. Confirmed product scope

### 1.1 User experience and architecture

The user records a shooting session on a stationary camera. The engine accepts the footage, identifies individual shots, and returns structured analytics for each shot and the session.

- Standalone Python analytics engine with a platform-independent interface.
- Input: a video file plus optional metadata/configuration.
- Output: structured analytics (JSON-compatible).
- A CLI, basic visualization, or lightweight test interface such as Streamlit or plain HTML/CSS/JS may be used for development and inspection.
- A production API, persistent backend service, polished frontend, mobile application, authentication, and database are not Phase 1 requirements.
- The engine may later be exposed through an API and used by other applications; no mobile technology work is required now.

### 1.2 Supported recording conditions

| Property | Phase 1 requirement |
|---|---|
| Target goal | Analyze one target goal per session. Other goals may be visible. For best results, frame the intended goal so it appears largest and closest to the center. |
| Camera count | One |
| Camera movement | Stationary throughout the session; no zooming or lens switching during a shot |
| Perspective | Flexible positions behind or diagonally behind the shooter; no fixed angle, height, or camera-to-goal distance |
| Visibility | Entire target goal and ball must remain in frame during each analyzed shot |
| Player visibility | Foot visibility around contact is needed only to identify the kicking foot. Otherwise report unknown |
| Frame rate | Minimum 30 FPS; advanced metrics gated at 60 FPS or higher |
| Development footage | Prefer native 120 FPS footage when available |
| Shooting positions | Varying distances and angles; no hardcoded penalty-spot distance |
| Players | One shooter, empty goal; no goalkeeper |
| Shot types | Stationary-ball shots, penalties, free kicks and long-range stationary shots |
| Pitch | Approximately flat ground |
| Default goal | Full size: 7.32 m wide × 2.44 m high |
| Default ball | Size 5: approximately 0.22 m diameter; actual regulation circumference varies slightly |
| Equipment configuration | Optional custom goal width/height and ball diameter; defaults require no user input |
| Calibration | Automatic, using visible geometry and optional metadata |
| Processing | Offline batch analysis |

No rolling balls, volleys, half-volleys, defensive walls, or complex multi-player scenarios are required. If a player's body is not sufficiently visible, the engine should still calculate supported ball analytics. Footage with incomplete or ambiguous evidence should be flagged; an unobserved goal-line crossing must not automatically be counted as a miss.

### 1.3 Individual shot analytics (confirmed)

All ten features are part of the planned MVP, with estimated quantities identified as estimates.

| Feature | Minimum FPS (provisional) | Output / notes |
|---|---:|---|
| Shot distance | 30 | Ground distance from shot origin to goal-line midpoint (m) |
| Average ball speed | 30 | Reconstructed path length divided by elapsed time over the same measurable flight interval (m/s) |
| Peak ball speed | 60 | Highest reliable magnitude of fitted velocity (m/s) |
| Shot outcome | 30 | Goal, miss or unknown based on geometric evidence and the classifier evaluation in §4 |
| Goal placement | 30 | Ball center (X, Y) in metres at goal-plane crossing when observable |
| Ball flight time | 30 | Seconds from kick to goal-plane crossing or another confirmed shot endpoint |
| Ball curvature | 60 | Maximum lateral deviation from the reference flight path (m) |
| Kicking foot | 30 | Left, right or unknown from pose landmarks near contact |
| Estimated spin rate and direction | 60 | Experimental RPM and spin axis, only when independently validated and supported by the reconstruction |

The 60 FPS gates are an initial policy, not a guarantee that a particular metric is reliable. Motion blur, resolution, camera geometry, temporal information, and observation confidence all matter. Thresholds may be revised based on results.

The engine needs shot origin, estimated geometry, and trajectory information internally, even though separate launch angle, maximum height, shot angle, and a visible 3D replay were not selected as MVP product features.

### 1.4 Session analytics (confirmed)

Compute session statistics from shot records. For each metric, report the number of valid observations and the total eligible count. Exclude unavailable values from calculations and return unavailable when the denominator is zero.

| Metric | Definition |
|---|---|
| Outcomes | Count all shots, goals, misses and unknowns separately |
| Conversion | Goals / (goals + misses). Outcome coverage is (goals + misses) / total shots |
| Shot speed | Mean of valid shot-average speeds and maximum of reliable shot peaks |
| Distance | Mean of valid shot distances |
| Placement heatmap | Preserve continuous crossing coordinates. Default to 12 columns × 4 rows across the goal opening |
| Origin heatmap | Group ground positions in 1 m × 1 m cells |
| Foot comparison | Report left and right performance separately. Keep unknown foot attribution separate |
| Spin | Mean and maximum validated RPM |
| Conversion by distance | Group by 5 m intervals and report conversion and coverage per interval |
| Speed consistency | Standard deviation and coefficient of variation of shot-average speeds |
| Placement consistency | Spatial dispersion of valid placements |
| Speed versus accuracy | Conversion and coverage by speed band |

Example: 10 goals, 5 misses and 5 unknowns give 66.7% conversion and 75% outcome coverage.

### 1.5 Explicitly deferred

| Feature | Status |
|---|---|
| Shot quality grading | Desired eventually; Phase 1 returns measurements and estimates only |
| Rolling-ball shots and dribble-to-shot sequences | Future addition; stationary-ball shot detection must not be baked into unrelated modules |
| Airborne shots / volleys / half-volleys | Future |
| Goalkeeper and save analysis | Future; empty goal in Phase 1 |
| Multiple shooters / identity attribution | Future |
| Intelligent replay, automatic clips, slow-motion overlays | Removed from MVP; basic clip extraction may be reconsidered only after core completion |
| Run-up speed (per shot, session average and maximum) | Deferred beyond MVP |
| Coaching / kicking biomechanics | Future (kicking foot remains in the MVP) |
| Historical progress tracking | Future |
| Real-time inference and performance optimization | Future, after accuracy is established |
| Production UI, native mobile app, service deployment | Future |

## 2. Logical engine architecture

Design the engine as a collection of reusable modules. A high-level proposed data flow is:

```text
Video + optional metadata/config
    |
    v
1. Video ingestion and preprocessing
    |
    +-------------------+-------------------+
    v                   v                   v
2. Goal detection   3. Ball detection   4. Player detection / pose
    |                   |                   |
    +--------+----------+-------------------+
             v
       5. Automatic spatial calibration <--> 6. Object tracking
             |
             v
       7. Shot detection and segmentation
             |
             v
       8. 3D trajectory reconstruction
             |
             v
       9. Individual shot analytics
             |
             v
      10. Session analytics and structured output
```

This is a logical decomposition, not yet a fixed implementation or execution order. Offline processing can revisit previous observations, refine calibration, or repeat tracking passes.

### Extensibility: the standardized shot event

Shot identification should be separate from physics and analytics. A stationary-shot detector and future rolling-shot detector should both produce the same logical shot event: a contact time, ball and player observations, shot origin, and post-contact trajectory evidence. The downstream analytics must not assume the ball's pre-contact velocity is always zero. The exact event schema is still open.

## 3. Technical decisions — agreed so far

### Component 1 — Video ingestion and preprocessing

**Status: Initial implementation complete, pending real footage validation.**

#### Responsibilities

- Accept recorded video (initial focus on MP4 and MOV).
- Extract available video and camera metadata, including resolution, duration, timing, format/codec, and camera/lens information when present.
- Validate minimum supported recording conditions as far as the metadata and decoded frames allow.
- Decode frames with their original timestamps and frame identifiers.
- Preserve original image resolution and coordinate system; handle orientation.
- Detect corrupt or invalid frames and flag temporal gaps when possible.
- Provide a stream of frames to downstream components without loading the entire decoded session into memory.
- Support revisiting footage for offline analysis.

#### Chosen direction

- Python as the core language.
- PyAV for timestamp-aware video decoding.
- FFmpeg / FFprobe for inspection and metadata extraction as needed.
- NumPy for image/frame representation.
- OpenCV for image-processing operations where appropriate.

Dependency versions and exact interfaces remain open.

#### Critical requirements

- Use decoded timestamps rather than assuming frame index divided by nominal FPS is always the correct time.
- Preserve native resolution, timestamps, and source video. If downstream models resize images, retain the mapping back to source coordinates.
- Camera metadata is useful when available but cannot be required.
- Normal-speed footage is the default. Slow-motion exports must have a reliable original capture timebase (or supplied information) for physical velocity/timing measurements; otherwise return an appropriate warning or unavailable result.
- No permanent resizing, frame interpolation, artificial sharpening, or automatic stabilization during ingestion.
- Lens distortion correction belongs with calibration, not blind preprocessing.

#### Proposed logical outputs (exact schema undecided)

- Video metadata: dimensions, duration, nominal/effective frame rate, optional camera information, format/codec, source timing status.
- Frame: index, timestamp, image data, coordinate/orientation information, validity flags.

### Component 2 — Goal detection

**Status** — Classical photo localization and stationary video consensus are implemented. See [the architecture](architecture.md) for current behavior. The development set contains five front-diagonal photographs. Field validation remains open.

#### Objective

Locate the four corners of the **goal opening** (not the back of the net or an axis-aligned bounding box) in source-image coordinates:

- Top left.
- Top right.
- Bottom left.
- Bottom right.

These are the geometric observations needed by the calibration module. The goal opening's width and height come from equipment configuration (defaults: full-size goal).

#### Selected approach: A — Classical computer vision

Start with a classical CV detector rather than requiring a custom labeled training dataset or neural network. It is not yet established how well this will generalize. Accuracy must be judged empirically; a neural or hybrid approach may be added if the baseline is inadequate.

The proposed initial workflow:

1. Inspect/sample frames of the stationary-camera video.
2. Extract line segments using the confirmed design below.
3. Identify potential post and crossbar structures.
4. Use line fits/intersections and geometric constraints to infer candidate goal-opening corners, including where posts meet the ground.
5. Reject implausible candidates or inconsistent geometry (field lines, fences, backgrounds, shadows, netting, etc.).
6. Combine consistent detections across multiple frames to reduce noise and temporary occlusion.
7. Return the corner observations with confidence/quality information and an explicit failure state if ambiguous.

The extraction design below is agreed. The initial ranking, corner refinement, aggregation and failure criteria need independent validation.

Because the camera is stationary, goal detection does not need to run on every frame. Multiple independent observations can produce a refined goal estimate and potentially help identify camera movement or inconsistent frames.

#### Target goal selection (confirmed product preference)

Among plausible goals, favor the one that appears largest and closest to the frame center. Use the same target throughout the session. If the choice remains ambiguous, flag it.

Proposed measures are the projected opening area as a fraction of frame area and the distance from the opening center to the frame center normalized by the frame diagonal. Start with 60% relative opening area and 40% centrality, both scored on comparable scales with higher scores preferred. Validate the weights and ambiguity threshold.

Proposed baseline: search for crossbars with two supporting posts, falling back to post pairs with crossbar evidence. Rank plausible structures by geometry, edge support, thickness, ground contact, appearance and consistency across an initial ten evenly spaced frames. Refine upper corners by intersecting fitted inner edges and lower corners from post-ground contact. Reject outliers and flag camera drift.

#### Edge and line extraction (confirmed design, validation pending)

1. **Prepare frames in OpenCV.** Respect video orientation metadata, retain the original color frame and process grayscale at native resolution and half scale. Apply light Gaussian smoothing where needed. Evaluate CLAHE as an optional contrast-enhancement pass. Color may support later ranking. Do not require white posts.
2. **Use LSD as the primary detector.** Run OpenCV's Line Segment Detector with advanced refinement (`LSD_REFINE_ADV`) directly on grayscale images.
3. **Evaluate a secondary detector.** Run Canny followed by the probabilistic Hough transform (`HoughLinesP`) to test recovery of fragmented edges. Benchmark each detector independently and compare with combined candidates before deciding whether to retain both in production.
4. **Consolidate segments.** Map all endpoints back to floating-point source-image coordinates. Remove duplicate observations across scales and detectors. Merge collinear fragments based on orientation, perpendicular separation, endpoint gaps and supporting image gradients. Preserve original segments and their provenance.
5. **Refine lines.** Where enough supporting edge pixels exist, use robust fitting (initially RANSAC) followed by least-squares refinement on inliers for subpixel localization.

Keep distinct inner and outer post and crossbar edges separate during merging. The opening uses the inside edges of both posts and the underside of the crossbar. Locate the lower corners where the posts meet the ground without requiring a painted goal line. Avoid hard filters that assume vertical posts, a horizontal crossbar, equal projected post heights or a fixed image aspect ratio for the opening.

Proposed segment records include ID, frame index, endpoints, length, orientation, detector, scale, gradient strength, fit residual and support ratio. The exact schema and numerical thresholds remain open. Tune on representative footage and compare corner error, coverage and downstream calibration impact.

#### Deferred alternatives

- **B — Learned keypoint detector:** collect diverse goal images, annotate four corners, fine-tune a model, and evaluate generalization.
- **C — Hybrid detector:** learned approximate corner predictions followed by localized classical geometric refinement and temporal aggregation.

Neither approach is required for Phase 1 initially; revisit if measured results justify the added work. The amount of improvement is currently unknown.

#### Proposed output (schema illustrative)

```json
{
  "goal": {
    "corners": {
      "top_left": [421.3, 205.8],
      "top_right": [1042.6, 174.2],
      "bottom_left": [418.1, 487.6],
      "bottom_right": [1048.5, 452.9]
    },
    "width_m": 7.32,
    "height_m": 2.44,
    "confidence": 0.96
  }
}
```

Values above are illustrative, not measured outputs. Goal detection itself does not calculate camera position or shooting distance.

#### Validation direction

For the primary photo benchmark, use documented full-size goals (7.32 × 2.44 m or 24 × 8 ft) photographed from the field, looking into the opening. Include the entire goal, both post bases and the full crossbar. Straight-on and front-diagonal views qualify. Exclude rear views, crops, hidden corners and uncertain sizes from primary results. Record the source and size evidence for each photo.

Use manually labeled goal-opening corners on representative supported footage as evaluation reference points. Test different goal designs, distances, straight-on and diagonal views from behind the shooter, lighting, clutter, and transient occlusions. Evaluate geometric corner error, detection success/coverage, and downstream calibration impact. Manual labels are for development and testing, not a user requirement.

### Detection, tracking and shot segmentation (agreed baseline, validation pending)

- **3. Ball:** Use a pretrained YOLO detector, fine-tuned if needed, to locate the ball. Refine center and diameter on native-resolution crops by subpixel circle fitting to visible boundary points. Keep position when blur or occlusion invalidates diameter. Measure center and diameter errors separately by ball size.
- **4. Player:** Use MediaPipe Pose Landmarker to identify the kicking foot from ankle and toe motion and proximity to the ball near contact. Missing pose must not block ball analytics.
- **6. Tracking:** Use timestamp-aware Kalman prediction and candidate matching with offline forward/backward review. Mark predicted samples separately, reacquire after gaps and split smoothing at kicks and rebounds.
- **7. Shots:** Use a state machine to detect sustained rapid movement from rest. Estimate kick timing from ball acceleration, with foot proximity as optional corroboration. Distinguish retrieval using motion and player context. Keep post-interaction frames for outcome analysis, separate from the flight endpoint. Rearm after the next stationary setup. Test false shots during retrieval, missed kicks, timing error and track loss.

## 4. Calibration and trajectory reconstruction (design agreed, validation pending)

**MVP fallback (Option A).** If calibration fails or is ambiguous, return every independently reliable metric. Mark dependent values unavailable with a reason and unresolved outcomes unknown. Include calibration status and metric coverage. No manual distance entry or mandatory re-recording.

### Automatic spatial calibration and distance estimation

Use metres with the origin at the midpoint of the goal line on the ground. X increases to the shooter's right when facing the goal, Y upward and Z behind the goal. The opening lies at Z = 0, with X from −width/2 to +width/2 and Y from 0 to height.

Calibrate once per stationary setup. Use OpenCV lens correction where supported and initialize camera pose with solvePnP (IPPE) given estimated intrinsics. Compare plausible poses and jointly refine pose and sufficiently constrained intrinsics using SciPy least_squares across the session. Detect camera drift, split affected footage and recalibrate where possible. Support single shots with the same quality gates.

Use known goal dimensions, approximate ball diameter, the ground plane, and optional metadata to recover metric scene geometry. Player height is not a required input.

- Detect the goal opening and infer camera pose/intrinsics when geometric evidence permits.
- A stationary ball provides a ground contact constraint: its center is approximately one ball radius above the ground.
- With camera intrinsics, known ball diameter and observed apparent size can provide a rough depth observation (pinhole approximation: depth ≈ focal length in pixels × ball diameter / observed pixel diameter).
- Visible field markings and additional ball placements may provide optional constraints.
- Jointly fit camera parameters using multiple observations; refine calibration across a session if needed.
- A single view may not uniquely constrain every camera parameter, particularly near front-on/weak-perspective views. Use optional metadata and additional scene geometry where available, identify ambiguity, and avoid unsupported estimates.
- A ground-plane homography is useful for ground positions but must not be applied directly to airborne ball positions.

### Airborne trajectory and spin estimation

Reconstruct the most plausible 3D ball path from the 2D observations using camera calibration, ball image size, known starting position, time, goal-plane observations, and physical constraints. Fit the full flight with weighted nonlinear least squares using timestamped image centers, diameters and their uncertainties. Treat diameter-derived depth as a noisy observation. Use NumPy and SciPy solve_ivp with gravity, drag and constrained Magnus force where supported. Defer wind modeling.

Fit separate motion segments at ground bounces and frame impacts. Handle net interaction separately. Interpolate continuously within segments to estimate crossing time, placement and whole-ball clearance. Propagate measurement and calibration uncertainty using sensitivity analysis and Monte Carlo sampling. Withhold results that change materially across plausible solutions.

Curvature may be used to infer a spin-related aerodynamic force under a physics model (gravity, drag, Magnus effect). Curve alone does not uniquely determine all components of a spin vector or RPM; wind, speed, spin axis, and ball-dependent aerodynamic coefficients matter. Estimate only what is supported and validate it independently. Accurate spin estimation is experimental, even with high frame rates.

### Goal outcome (Components 5, 8 and 9)

Use classical CV for goal localization. Calibrate a fixed goal plane for each stationary setup. Estimate ball depth from apparent diameter with uncertainty, then reconstruct the ball center in goal-relative metres. Optical-axis depth alone cannot determine crossing from a diagonal view.

Start with a geometric baseline and evaluate a small temporal convolutional network (TCN) using approximately one second on either side of goal interaction, without raw video input. Include timestamps, goal corners, ball image position and diameter, reconstructed position, signed plane distance, velocity, acceleration, observation gaps and uncertainty. Train on synthetic trajectories and labeled real shots. Before adopting the TCN, compare it with geometry alone on held-out sessions including rebounds in both directions, side netting and occlusions.

Require evidence that the entire ball crossed through the opening. With positive distance behind the plane, the center must clear it by more than a ball radius. A subsequent rebound does not undo a goal. Record frame contact separately from goal, miss or unknown. Return unknown when evidence cannot resolve the outcome.

## 5. Implementation plan (agreed)

### Stack and deliverables

- Python with uv for dependency management, pytest for tests and Typer for the CLI.
- PyAV and FFmpeg for video, OpenCV for computer vision, YOLO for ball detection and MediaPipe Pose Landmarker for kicking-foot identification.
- NumPy and SciPy for geometry and physics, PyTorch for model training.
- Pydantic schemas for versioned JSON containing shot records, session summaries, calibration status and metric coverage. Provide annotated MP4 and diagnostic plots for debugging.
- Verify model, dataset and dependency licenses before distribution.

### Repository layout

```text
strikevision/
├── src/strikevision/
│   ├── ingestion/
│   ├── detection/
│   ├── calibration/
│   ├── tracking/
│   ├── shots/              # Shot event detection and segmentation
│   ├── reconstruction/
│   ├── analytics/
│   ├── schemas/
│   ├── visualization/
│   ├── workflows/          # End-to-end orchestration
│   └── cli.py
├── tests/
├── docs/
│   ├── architecture.md
│   └── product.md
├── pyproject.toml
└── uv.lock
```

This is the intended capability layout as components are implemented. The current tree is documented in `docs/architecture.md`; do not create empty folders for planned capabilities.

### Build order

1. Project foundation, video ingestion and debugging tools.
2. Goal detection and corner localization.
3. Ball detection and diameter estimation.
4. Camera calibration and distance validation.
5. Ball tracking and shot segmentation.
6. 3D trajectory, speed and placement.
7. Player pose and kicking-foot identification.
8. Goal outcome classification.
9. Session analytics and structured output.
10. Experimental spin estimation and benchmarking.

### Implementation details and validation still open

| Component | Status | Key decisions remaining |
|---|---|---|
| 1. Video ingestion | Design agreed | Exact data types/interfaces, supported formats, orientation/timebase policy, dependency versions, tests |
| 2. Goal detection | Classical baseline implemented | Candidate geometry and ranking, corner refinement, frame sampling/aggregation, confidence/failure criteria, evaluation data |
| 3. Ball detection | YOLO11n and circle fit implemented, field validation pending | YOLO variant and fine-tuning data if needed, center/radius estimation, blur/occlusion, detection confidence |
| 4. Player detection and pose | Baseline agreed | Landmark confidence and kicking-foot attribution thresholds |
| 5. Automatic spatial calibration | Baseline agreed | Lens model, parameter bounds, ambiguity thresholds and validation |
| 6. Object tracking | Baseline agreed | Temporal association, motion prediction, occlusion recovery, smoothing, multi-pass offline refinement |
| 7. Shot detection and segmentation | Baseline agreed | Stationary-ball contact detection, segment boundaries, distinguishing kicks from ball retrieval, future rolling-shot interface |
| 8. 3D trajectory reconstruction | Baseline agreed | Fit weights, collision detection, uncertainty thresholds and spin validation |
| 9. Individual shot analytics | Baseline agreed | Reference flight path, endpoint rules, quality thresholds, TCN evaluation and spin validation |
| 10. Session analytics and output | Baseline agreed | Speed bands, dispersion estimator, heatmap boundary handling and exact JSON schema |
| Cross-cutting | Stack and layout agreed | Version pins, licensing checks, benchmark fixtures, error handling and logging |

### Specific questions for later discussion

- How can we collect representative 30/60/120 FPS videos and establish trustworthy ground truth for distance, speed, placement, timing, and spin?
- What is the observable endpoint of a shot if the ball misses the goal or leaves the frame before the goal plane?
- How should the engine report confidence and coverage per metric and per session?
- Which empirical results should trigger upgrading the classical goal detector to a learned or hybrid approach?
- How should the pipeline be organized so stationary and rolling-shot detectors share the same downstream event interface?

## 6. Validation plan

Build a small reference dataset early. Include measured shooting distances, manually labeled goal corners and ball positions, independently measured speeds and known outcomes including rebounds. Cover different viewing angles, resolutions and 30/60/120 FPS recordings. Test each component independently before integrating it.

No hard accuracy percentages or runtime requirements. Measure errors, coverage, and failure patterns against controlled measurements or manual annotations, report the baseline, and improve from the evidence rather than optimizing for a guessed number.

Use diverse camera positions, field/goal backgrounds, distances, frame rates, resolutions, and lighting conditions. Keep test footage separate from any future training/tuning footage, ideally by recording session or location. For speed, spin, and other physical quantities, distinguish an independent reference measurement from the engine's own estimate.

## 7. Current checkpoint

- [x] Phase 1 product scope and individual shot features agreed.
- [x] Session analytics agreed.
- [x] Standalone engine architecture and recording constraints agreed.
- [x] Accuracy-first, offline processing agreed.
- [x] Component 1 ingestion direction agreed.
- [x] Component 2 initial approach: classical computer vision (A).
- [x] Component 2 edge and line extraction design agreed.
- [x] One target goal per session, prioritizing size and centrality.
- [x] Separate classical goal localization from trajectory-based outcome analysis.
- [x] Detection, tracking and shot segmentation baseline agreed (3, 4, 6, 7).
- [x] Calibration, partial results fallback and trajectory reconstruction agreed (5, 8).
- [x] Shot metrics, session aggregation and output direction agreed (9, 10).
- [x] Stack, repository layout, build order and validation plan agreed.
- [x] Project foundation, video ingestion and debugging tools (synthetic tests).
- [ ] Validate ingestion and goal detection on real shooting sessions.
- [ ] Validate Component 2 ranking, refinement, sampling and failure criteria.
- [ ] Finalize interfaces and assemble the reference dataset.
- [ ] Implement and validate the engine.

This document is a living product and technical decision record. Update confirmed decisions and open questions as the design progresses.
