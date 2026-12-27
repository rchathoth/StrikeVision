# Phase 1 engine progress

Baseline `26c869f` preserves pre-existing work. Commands use `.venv/bin` on PATH. Benchmark scripts live in `benchmarks/`.

| Component / owner | Gap and status | Checks and before → after |
|---|---|---|
| Ingestion, goal, ball, calibration / A | Verified cadence, packet recovery, consensus, drift, small rims, focal constraints, joint outlier handling | `pytest tests/test_{video,goal,ball,pose,intrinsics,distance,joint}.py`. `evaluate_silhouettes.py` clear 8–11 px sizes 3 → 51/64. `evaluate.py` LSD 5/5 retained. `evaluate_calibration.py` corrupted size 0 → 12/16, jitter 4 → 0/4 |
| Tracking, segmentation, pose / B | Verified gap recovery, launch timing, conflicting landmarks and pickup suppression | `pytest tests/test_{tracking,segmentation,foot}.py`. `evaluate_tracking.py --seed 1693` same ID 3483 → 3952/4240. `evaluate_segmentation.py --seed 4823` 76 → 80/90, 9 extra, 14.52 → 10.97 ms MAE |
| Trajectory, outcomes, aggregates / C | Verified correlated uncertainty, impacts, whole-ball passage, eligibility and boundaries | `pytest tests/test_{trajectory,metrics,session}.py benchmarks/test_project_flights.py`. `evaluate_impacts.py --seed 3107` 9 → 17/27 known, no errors |
| Workflows, contracts, docs / lead | Integrated clocks, camera checks, pooled repeats, first-step confirmation, failure reporting and scoring | `pytest -q` 267 → 379 passed. `ruff check .`, `ruff format --check .` clean. `project_flights.py` + `analyze` + `evaluate_analysis.py` seeds 115/2179/4823 matched 54/54, clear outcomes 29 → 36/36. `render_shots.py` + `analyze` 5/5 kicks, 3/3 complete crossings |

Tracks and poses retain raw PTS. Capture scaling precedes temporal processing. ShotEvent uses measured full/crop only. Calibration 1.2 retains upright size and SAR. Joint covariance passes in memory. Analysis 1.1 accepts 1.0. Field error, provisional confidence, classifier training and spin need independent references.
