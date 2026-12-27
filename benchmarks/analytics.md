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
| 30 | 0.023 | 0.119 | unavailable | 3.08 | 0.024 |
| 60 | 0.012 | 0.071 | 0.080 | 1.72 | 0.012 |
| 120 | 0.006 | 0.080 | 0.067 | 1.70 | 0.013 |

Per rate, distance and average speed covered six shots. The measured path of the truncated shot ends at its last observation. Flight time and placement covered five observed center crossings, including the unresolved post case. Peak speed covered all six at 60 and 120 fps. Only the scripted turning shot had enough evidence for curvature at those rates. Relative to `26c869f`, aggregate distance MAE increased from 0.010 to 0.014 m and peak MAE increased from 0.064 to 0.073 m/s on this development seed.

### Paired replays with more measurement noise

Run the commands above with `--noise 0.38` and each seed at 30, 60 and 120 fps, keeping each track, camera and pose file fixed between engines. Seed 2179 was used for regression analysis. Seed 4823 was reserved for a separate check of repeat pooling. All comparisons use the same shot scripts. The entries below show MAE and availability before and after, starting from `26c869f`. Peak denominators exclude the six 30 fps shots. The generic scorer also lists these references in its all-label denominator.

| Metric | Seed 2179 | Seed 4823 |
|---|---|---|
| Contact (ms) | 0.915 → 0.240, both 18/18 | 0.566 → 0.191, both 18/18 |
| Distance (m) | 0.042 → 0.042, both 18/18 | 0.040 → 0.021, both 18/18 |
| Average speed (m/s) | 0.286 (14/18) → 0.301 (18/18) | 0.394 (15/18) → 0.345 (18/18) |
| Peak (m/s) | 0.255 (9/12) → 0.241 (12/12) | 0.198 (9/12) → 0.133 (12/12) |
| Flight time (ms) | 5.50 (11/15) → 4.94 (15/15) | 7.03 (12/15) → 8.08 (15/15) |
| Placement (m) | 0.042 (11/15) → 0.037 (15/15) | 0.053 (12/15) → 0.056 (14/15) |
| Correct clear outcomes | 8/12 → 12/12 | 9/12 → 12/12 |

Both versions found all 18 contacts without extras, identified all scripted feet and preserved six expected unknowns per seed. Every returned contact, distance, flight-time and placement interval contained the reference in these replays. These bounds reflect modeled perturbations. Shared simulation assumptions and the small sample preclude any field confidence claim.

## Encoded video through the detector

Use the local front-view texture `debug/football.jpg` and the 960 export described in the [tracking setup](../README.md#track-one-ball). Choose a fresh MOV path and review directory.

```sh
.venv/bin/python benchmarks/render_shots.py debug/through.mov --through-goal
.venv/bin/strikevision analyze debug/through.mov --debug debug/through-review
```

For a retimed export, render with `--fps 120 --playback-fps 30` and pass `--capture-time-scale 0.25` to analysis. Use `--slow-motion` if the factor is unknown. Never infer capture speed from the playback rate alone.

The H.264 fixture has known focal metadata. At 60 fps the ball starts 9 m from goal, moves at 18 m/s from frame 24 and reaches Z = 0 at frame 53. PyAV, the 960 detector and automatic calibration produced these results. The optional pose model on the person-free 60 fps video left foot attribution unknown.

| Capture / playback FPS | Distance (m) | Average (m/s) | Flight (s) | Outcome |
|---|---:|---:|---:|---|
| 30 / 30 | 8.964 | 17.902 | 0.5007 | goal |
| 60 / 60 | 8.966 | 17.934 | 0.4999 | goal |
| 120 / 30 with scale | 8.951 | 17.915 | 0.4996 | goal |

The baseline had no capture-scale option and withheld the retimed result with unknown timing. Its 60 fps speed estimate was 17.938 m/s. Omitting `--through-goal` renders two departures from 15 m followed by track loss. Both versions found both kicks at frames 24 and 84 and withheld both outcomes. The second path supported a speed estimate. The first was too sparse. Across all four videos there were five detected kicks and no extras.

## Component stress tests

```sh
.venv/bin/python benchmarks/evaluate_silhouettes.py
.venv/bin/python benchmarks/evaluate_tracking.py --seed 1693
.venv/bin/python benchmarks/evaluate_segmentation.py --seed 4823
.venv/bin/python benchmarks/evaluate_impacts.py --seed 3107
```

- On clear 8–11 px synthetic balls, diameter coverage rose from 3/64 to 51/64 and center MAE fell from 0.539 to 0.124 px. On 480 deliberately degraded crops, emitted sizes fell from 46 to zero. A usable center can survive size rejection. These tests start from crops and do not measure detector recall.
- Simulated tracking recovered the correct identity in 3,952/4,240 visible frames, up from 3,483. False associations fell from 114 to 41. Near-parallel clutter still accounted for 34 of them. Predicted samples receive no measurement credit.
- Segmentation exercises 13 scenarios at three rates and three diameters. Seeds 701 and 1693 now each match 81/90 contacts, up from 77 and 76. On separate seed 4823 the change was 76 → 80/90, with nine false positives in both versions. Matched timing MAE fell from 14.52 to 10.97 ms. Reference contact fell inside the measured bracket for 68.4% → 87.5% of matches. Nine trials deliberately interrupt the clock near contact. All nine false positives were fast pickups. Providing scripted wrist evidence removed them without losing a matched kick.
- On 36 independent piecewise paths with 0.2 px noise, both engines reconstructed all 36. Mean launch-vector error fell from 0.297 to 0.097 m/s. Geometry resolved 9 → 17 of 27 labeled decisions without errors. Nine deliberate unknowns stayed unknown. Some glancing contacts and side-net cases lack sufficient evidence.

The saved 25 fps development free-kick track remains a miss. Motion in the image before the kick fails the fixed-camera rest requirements. This clip must stay outside the supported-condition sample.

## Classifier and spin experiments

```sh
uv run --no-sync --with torch==2.16.0 python benchmarks/outcome_tcn.py
.venv/bin/python benchmarks/spin_observability.py
```

The temporal model runs only in the benchmark. It trains on 1,680 synthetic trajectories and tests on 600 from independent simulated camera scenes, all from the same generator. Both classifiers receive simulated positions. The temporal model also receives image measurements, timing, motion and visibility features. Neither run measures the accuracy of the full video pipeline.

| Method | Resolved / 600 | Coverage | Errors among decisions |
|---|---:|---:|---:|
| Geometric rule at `26c869f` | 201 | 33.5% | 0 / 201 |
| Geometric crossing rule | 204 | 34.0% | 0 / 204 |
| Temporal convolution, 0.85 threshold | 365 | 60.8% | 7 / 365 |

All seven classifier errors occurred near the frame. The classifier abstained on every rebound. Shared synthetic biases and the absence of held-out field sessions prevent deciding whether it improves real outcomes. The CLI uses geometry.

The spin experiment starts with known 3D velocities and accelerations. For the same synthetic motion, doubling the assumed lift coefficient produced a fit of 300 RPM instead of 600 RPM with the same residual. Short arcs also made axis recovery ill-conditioned. A measured spin reference and validated aerodynamic assumptions are needed before enabling RPM or axis reporting. Curvature alone cannot supply that information.

## Score later recordings

Write one JSON array per recording, with one record per true shot in the same clock as the analysis, including any supplied capture scale. Include every contact for detection scoring. Use independent measurements where available. Omit unmeasured fields or set them to null. Set outcome explicitly to `unknown` only when the expected behavior is abstention. Use `goal` or `miss` for independently verified outcomes.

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
