# Codebase architecture

StrikeVision is organized as a Python package with a thin command-line adapter and reusable processing components. The current tree contains implemented code only; future component folders should be added when their first working implementation lands.

## Current layout

```text
src/strikevision/
├── cli.py                 # CLI parsing and user-facing errors
├── workflows/             # Coordinates end-to-end use cases
│   ├── inspection.py      # Current video inspection workflow
│   └── goal.py            # Load a photo and write optional review images
├── detection/goal.py      # Extract lines and propose an opening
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

## Following a photo through the code

1. `cli.py` parses the photo path, detector choice and optional debug folder. Each command imports its own workflow on demand to keep OpenCV and PyAV in separate CLI processes on macOS.
2. `workflows/goal.py` applies EXIF orientation and passes the upright RGB array to the detector. It also handles the two optional PNG overlays and JSON file.
3. `detection/goal.py` extracts line segments at full and half resolution. It maps them back to upright pixels, intersects potential crossbars with two posts and groups similar outlines. Relative area contributes 60% of the ranking and centrality contributes 40%. A score gap under 0.05 between the two leading proposals yields an ambiguous result. These thresholds are experimental.
4. `schemas/goal.py` defines the shared result format. The detector returns this record and the original segments to the workflow. Rendering never feeds back into detection.
5. `tests/test_goal.py` runs the installed command on generated scenes in isolated processes. `tests/test_video.py` covers the separate video path.

When adding files, list every new project file in the handoff and explain its role and how it connects to existing modules.
