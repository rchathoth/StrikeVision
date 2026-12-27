# Shot and session development checks

These checks separate video inference, tracking, segmentation and reconstruction. The projected tracks and synthetic video use simplified motion, clean backgrounds or supplied detections. They cannot establish field accuracy.

## Six-shot replay without a recording

Use a fresh directory. No model weights, network access or pose package are needed for this check.

```sh
.venv/bin/python benchmarks/project_flights.py debug/flights --fps 60
.venv/bin/strikevision analyze debug/flights/track.jsonl --calibration debug/flights/calibration.json --poses debug/flights/poses.jsonl --debug debug/flights/review
.venv/bin/python benchmarks/evaluate_analysis.py debug/flights/truth.json debug/flights/review/analysis.json
```

The generator projects a sphere from a known off-axis camera, adds seeded center and diameter errors and supplies synthetic ankle and toe landmarks. It uses an independent integrator but shares the reconstruction model's assumptions about aerodynamic forces. The scorer alone reads the reference labels. Try a different `--seed`, `--noise` in pixels, or `--fps` of 30, 60 or 120.

Each rate produced six matched contacts and no extra shots with the default seed 115 and 0.12 px noise. Both clear goals and both clear misses were classified correctly. Loss before the plane and a shot near the post remained unknown. The landmark rules matched all six scripted swings. This case bypasses both YOLO and MediaPipe inference.

| FPS | Distance MAE (m) | Average speed MAE (m/s) | Peak MAE (m/s) | Flight time MAE (ms) | Placement MAE (m) |
|---:|---:|---:|---:|---:|---:|
| 30 | 0.016 | 0.103 | unavailable | 3.05 | 0.024 |
| 60 | 0.005 | 0.076 | 0.065 | 1.96 | 0.014 |
| 120 | 0.008 | 0.091 | 0.064 | 1.84 | 0.014 |

Distance and average speed covered six shots. The measured path of the truncated shot ends at its last observation. Flight time and placement covered five observed center crossings, including the unresolved post case. Peak speed covered all six at 60 and 120 fps. Only the scripted turning shot had enough evidence for curvature at those rates.

## Encoded video through the detector

Use the local front-view texture `debug/football.jpg` and the 960 export described in the [tracking setup](../README.md#track-one-ball). Choose a fresh MOV path and review directory.

```sh
.venv/bin/python benchmarks/render_shots.py debug/through.mov --through-goal
.venv/bin/strikevision analyze debug/through.mov --debug debug/through-review
```

The renderer writes 60 fps H.264 with known focal metadata. The ball starts 9 m from goal, moves at 18 m/s from frame 24 and reaches Z = 0 at frame 53. On the development Mac the automatic pipeline found a goal, estimated 8.966 m, 17.938 m/s average speed and 0.4998 s to the center crossing. Adding the optional pose model left foot attribution unknown, as expected without a person. Omitting `--through-goal` renders two departures from 15 m followed by track loss. The system found both kicks and withheld both outcomes. The second path supported a speed estimate. The first was too sparse.

## Segmentation stress test

```sh
.venv/bin/python benchmarks/evaluate_segmentation.py
```

Seed 701 exercises 13 scenarios at three frame rates and three ball diameters. The ball-only state machine matched 77 of 90 contacts, with nine extra events across 117 trials. Precision was 89.5%, recall 85.6% and mean absolute timing error 14.8 ms on matched events. The nine false positives were fast pickups. Nine misses were intentional abstentions across flagged decoder gaps and four involved gradual acceleration. These are designed stress cases with arbitrary frequencies. The benchmark does not provide wrist landmarks. Separate tests check retrieval suppression when a visible hand carries the ball.

The saved 25 fps development free-kick track remains a miss. Motion in the image before the kick fails the fixed-camera rest requirements. This clip must stay outside the supported-condition sample.

## Classifier and spin experiments

```sh
uv run --no-sync --with torch==2.16.0 python benchmarks/outcome_tcn.py
.venv/bin/python benchmarks/spin_observability.py
```

The temporal model runs only in the benchmark. It trains on 1,680 synthetic trajectories and tests on 600 from independent simulated camera scenes, all from the same generator. Both classifiers receive simulated positions. The temporal model also receives image measurements, timing, motion and visibility features. Neither run measures the accuracy of the full video pipeline.

| Method | Resolved / 600 | Coverage | Errors among decisions |
|---|---:|---:|---:|
| Geometric crossing rule | 201 | 33.5% | 0 / 201 |
| Temporal convolution, 0.85 threshold | 365 | 60.8% | 7 / 365 |

All seven classifier errors occurred near the frame. The classifier abstained on every rebound. Shared synthetic biases and the absence of held-out field sessions prevent deciding whether it improves real outcomes. The CLI uses geometry.

The spin experiment starts with known 3D velocities and accelerations. For the same synthetic motion, doubling the assumed lift coefficient produced a fit of 300 RPM instead of 600 RPM with the same residual. Short arcs also made axis recovery ill-conditioned. A measured spin reference and validated aerodynamic assumptions are needed before enabling RPM or axis reporting. Curvature alone cannot supply that information.

## Score later recordings

Write one JSON array per recording, with one record per true shot in the source timestamp clock. Include every contact for detection scoring. Use independent measurements where available. Omit unmeasured fields or set them to null. Set outcome explicitly to `unknown` only when the expected behavior is abstention. Use `goal` or `miss` for independently verified outcomes.

```json
[
  {"contact_s": 1.45, "foot": "left", "outcome": "goal", "distance_m": 11, "placement_m": [1.05, 0.8]},
  {"contact_s": 12.17, "outcome": "unknown"}
]
```

```sh
.venv/bin/python benchmarks/evaluate_analysis.py labels.json debug/analysis/analysis.json --tolerance-s 0.08
```

The scorer first maximizes the number of one-to-one time matches, then minimizes their total absolute timing error. Coverage includes unmatched labels. Accuracy and numerical errors use matched, available values. Additional optional fields are `average_speed_mps`, `peak_speed_mps`, `flight_time_s` and `curvature_m`. Compare speed only over equivalent intervals. Placement error is Euclidean distance in the goal plane. Reserve whole sessions and camera setups for evaluation before adjusting thresholds on the others.
