# Codebase architecture

StrikeVision is organized as a Python package with a thin command-line adapter and reusable processing components. The current tree contains implemented code only; future component folders should be added when their first working implementation lands.

## Current layout

```text
src/strikevision/
├── cli.py                 # CLI parsing and user-facing errors
├── workflows/             # Coordinates end-to-end use cases
│   ├── ball.py            # Photo review and streaming video observations
│   ├── inspection.py      # Current video inspection workflow
│   ├── goal.py            # Load a photo and write optional review images
│   └── goal_video.py      # Sample a video and combine goal observations
├── detection/
│   ├── ball.py            # YOLO inference and circle fitting
│   ├── goal.py            # Extract, validate and rank candidate openings
│   ├── edges.py           # Merge segments and measure edge support
│   ├── refine.py          # Find inside edges, fit lines and follow posts
│   └── consensus.py       # Compare openings across sampled frames
├── ingestion/             # Read source media and preserve source timing/coordinates
├── schemas/               # Stable, JSON-compatible inputs and outputs
└── visualization/         # Debug artifacts for development and validation
```

Tests mirror the package boundaries under `tests/`. Product and design documents live in `docs/`; the root README stays focused on setup and common commands. Generated output belongs outside the package, under a user-selected output directory such as `debug/`.

## Target package as capabilities arrive

```text
src/strikevision/
├── cli.py
├── workflows/
│   ├── inspection.py
│   └── session_analysis.py
├── ingestion/
│   ├── video.py
│   └── metadata.py
├── detection/
│   ├── goal.py
│   ├── ball.py
│   └── player.py
├── calibration/
│   ├── camera.py
│   └── field.py
├── tracking/
│   ├── ball.py
│   └── player.py
├── shots/
│   ├── events.py
│   └── stationary.py
├── reconstruction/
│   └── trajectory.py
├── analytics/
│   ├── shot.py
│   └── session.py
├── schemas/
│   ├── video.py
│   ├── observations.py
│   ├── shot.py
│   └── session.py
└── visualization/
    └── debug.py
```

This is a direction, not a requirement to pre-create empty modules. Add a capability when it has an implementation, and keep its tests beside that capability. The layers have these responsibilities:

- `ingestion` reads frames and metadata without discarding original timestamps, dimensions, or coordinate mappings.
- `detection` produces image-space observations. It does not decide shot physics or session statistics.
- `calibration` maps image observations into a field or camera coordinate system and records quality/uncertainty.
- `tracking` links observations across frames while retaining source-frame references.
- `shots` identifies shot events and segments evidence. Detectors for stationary and future rolling starts should produce the same event contract.
- `reconstruction` estimates trajectories from observations and calibration.
- `analytics` computes individual-shot and session metrics, marking unsupported values unavailable.
- `schemas` holds public interchange models rather than implementation-specific intermediate state.
- `workflows` composes components and owns the order/revisit strategy for offline processing.
- `visualization` is for diagnostics and review, not the source of measurement truth.

Keep dependencies flowing inward from workflows to components. Components should not import the CLI or one another's concrete internals; pass typed records through narrow interfaces. Tests should cover each component in isolation and workflow behavior with synthetic inputs. Keep model weights, downloaded assets, recordings, and generated reports out of `src/`.

## Following a goal through the code

1. `cli.py` parses the command and imports the selected workflow. `workflows/goal.py` applies EXIF orientation to a photo. For video, `ingestion/video.py` counts decoded frames, checks for geometry changes and converts selected frames to upright RGB on a second pass. `workflows/goal_video.py` sends one sample at a time to a reusable worker so OpenCV and PyAV load in separate processes on macOS.
2. `detection/goal.py` extracts native and half-scale segments. `detection/edges.py` merges collinear fragments and measures directional gradients. The blue channel helps where a shaded post has similar luminance to grass. A short lower post can support a missing upper section only when gradients corroborate the proposed extension.
3. `detection/refine.py` searches for parallel edges enclosing a uniform strip, then fits the inside edge using deterministic RANSAC and least squares. An unreliable fit leaves the initial line in place. Post extensions follow edge or color evidence until a gap. The top corners come from intersections. Lower corners are visible endpoint estimates.
4. `detection/goal.py` rejects weak or implausible outlines, including posts with insufficient support near the base. Each boundary needs 80% support. Quality combines the weakest support (80%) with the fraction of paired edges (20%) and penalizes divergent posts. A quality below 0.60 disqualifies a proposal. After grouping similar outlines, quality multiplies a weighted sum of relative area (60%) and centrality (40%). A score gap below 0.05 means ambiguous. These are experimental heuristics, not probabilities.
5. `schemas/goal.py` holds the photo, sample and video contracts. For video, `detection/consensus.py` compares the worst corner separation against 5.5% of the smaller mean post height with a three-pixel floor. A majority cluster needs at least three frames. A repeated alternative cluster or sustained shift can invalidate it. Only sampled goal coordinates inform this check.
6. `tests/test_goal.py` exercises line fitting and the photo CLI. `tests/test_goal_video.py` covers consensus and the video CLI. `tests/test_video.py` covers ingestion. `benchmarks/evaluate.py` uses the manually labeled cases in `benchmarks/goals.json` independently of the test suite. Source images and generated results stay under ignored `debug/`.

## Ball observations

`workflows/ball.py` runs photo inference directly and reuses a spawned worker for video to isolate OpenCV from PyAV. It emits `schemas/ball.py` records in decoding order, including empty frames.

`detection/ball.py` letterboxes upright RGB, selects COCO sports ball predictions, maps boxes back to source pixels and suppresses duplicates. For sufficiently large, round, unclipped boxes it samples color gradients along 96 rays at half-pixel intervals. Iterative least squares rejects outliers. A fit needs support in all eight sectors. Confidence describes the detector alone. All thresholds are experimental. Evaluate center error, diameter error and measurement coverage separately by apparent size on labeled sessions.

When adding files, list every new project file in the handoff and explain its role and how it connects to existing modules.
