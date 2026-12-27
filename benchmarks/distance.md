# Stationary-ball distance checks

The [labels](penalties.json) contain the four manually read inside corners, the apparent ball center and the camera evidence for each photo. The reference is reserved for scoring. The estimator gets the opening, estimated intrinsics, ball center, default goal dimensions and a 0.22 m ball diameter. No step of pose estimation or focal selection uses the expected shot distance.

## Reference quality

The [IFAB field specification](https://www.theifab.com/laws/latest/the-field-of-play/) places the mark 11 m from the goal-line midpoint. The [penalty procedure](https://www.theifab.com/laws/latest/the-penalty-kick/) allows some displacement of the ball center. Match photos show an apparent setup or a moment near contact. One image cannot confirm zero velocity, exact placement or field construction accuracy. These checks use a nominal reference. The controlled study explicitly reports the experimental distance.

## Results on real images

| Image | Camera evidence | Manual corners and ball | Default detector results |
|---|---|---|---|
| [FC Osaka vs Tegevajaro Miyazaki](https://commons.wikimedia.org/wiki/File:Penalty_Kick_of_Daigo_Furukawa%28FC_Osaka%291.jpg) | 18.4 mm EXIF × [GE X5 conversion ratio](https://www.easymanua.ls/ge/power-pro-series-x5/manual?p=2), about 101 mm equivalent | 11.00 m, within 0.01 m of nominal | 10.95 m automatic. Manual opening and detected ball gave 10.97 m |
| [Chicago Fire vs Club América](https://commons.wikimedia.org/wiki/File:Chicago_Fire_v._Club_Am%C3%A9rica_2013_29.jpg) | 105 mm equivalent EXIF, edited image | 11.32 m, +0.32 m | Wrong opening rejected, ball found. Manual opening and detected ball gave 11.31 m |
| [Ivory Coast vs Serbia and Montenegro](https://commons.wikimedia.org/wiki/File:Ivory_Coast_penalty.jpg) | 57 mm EXIF at the [FinePix S5500 telephoto endpoint](https://manualzz.com/doc/33789277/fujifilm-finepix-s5100--s5500-digital-camera-service-manual), 370 mm equivalent | 11.48 m, +0.48 m | Goal missed, ball found. With the manual opening and detected ball, 11.49 m |
| [Netherlands vs Finland](https://commons.wikimedia.org/wiki/File:Penalty_Ned-Fin_20251012.jpg) | 25 mm equivalent EXIF | Withheld for high reprojection error | Goal and ball missed |
| [Navia et al. (2019), Figure 1, left](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2019.01438/full) | No usable focal length in the paper figure | Withheld for missing intrinsics | Ambiguous goal, ball found |

With reviewed corners and ball centers, three of five images yielded distances. Their mean absolute difference from 11 m was 0.27 m. Lateral offsets from the goal center were −0.70 m, +0.63 m and +0.22 m respectively. A near-perfect distance can mask a substantial position error.

The detector pass uses native LSD and YOLO11n at 640 with a 0.25 confidence threshold. The reviewed corners isolate geometry from detection. Still frames bypass the video stability checks. Automatic coverage rose from 0/5 at `26c869f` to 1/5, with 0.05 m absolute difference from nominal on that one photo. The samples include goalkeepers, spectators, long lenses and a target sheet, all outside or more challenging than the intended empty-goal setup.

On the Ivory Coast image, 200 independent perturbations of up to one pixel per corner coordinate (uniform, seed 42) all passed pose checks. Estimated distance spanned **10.83–12.37 m** between the fifth and 95th percentiles. This describes sensitivity to the chosen perturbations. It is not a confidence interval.

### Diagnostic for missing or inconsistent focal metadata

For rejected manually labeled views only, the benchmark tries equivalent focal lengths from 10 through 600 mm at 1 mm intervals and selects the accepted pose with the smallest goal-corner RMS error. This diagnostic grid search never uses the ball position. The video workflow instead checks whether the opening or joint fit constrains a free focal length.

- Netherlands vs Finland gave 11.19 m at 57 mm equivalent with 0.24 px RMS error. Its lateral offset was still 1.05 m from center.
- The controlled 11 m setup gave **31.75 m** at 281 mm equivalent despite just 1.02 px RMS error. Its inferred camera position was over 100 m from the goal, incompatible with the published setup. A single near-frontal rectangle can fit well while depth is badly wrong.

### Synthetic checks

The tests project known ball positions and a goal with an independent camera model. The solver recovers exact inputs at 11, 13 and 25 m within numerical tolerance, including lateral displacement, tilt and roll.

A separate local smoke test used four short synthetic clips with a textured ball, fixed virtual camera and known focal length. The default 640 model found no stable ball. At 960, only the 17 m setup yielded a distance (15.87 m). Supplying the projected ball center while retaining detected goal corners yielded 9.49, 11.44, 13.59 and 15.85 m for true 11, 13, 15 and 17 m placements. The inferred camera height in the 11 m scene was 2.59 m versus a true 2.00 m despite 0.29 px reprojection error. These clips share one setup and cannot establish field performance.

## Reproduction

Run the labeled geometry checks without downloading any photos.

```sh
.venv/bin/python benchmarks/evaluate_distance.py
.venv/bin/python -m pytest tests/test_pose.py tests/test_distance.py
```

To also score the detectors, use the full-size source files named in the manifest and the pinned local 640 ONNX model. For the research figure use the unmodified JPEG stream on page 3 of the linked PDF, saved as `study3_0.jpg`. With pypdf this is `PdfReader(path).pages[2].images[0].data`. The script checks file hashes and isolates the left panel before measurement.

```sh
.venv/bin/python benchmarks/evaluate_distance.py --photos debug/penalties
```

## Joint calibration

### Projected sphere benchmark

The [renderer](render_session.py) tests 12 × 12 subpixel rays per ball pixel against a sphere resting on the pitch. It maps a ball photograph onto the visible disk and retains the synthetic shadow. Goal edges use 8 × 8 coverage against the goal plane, removing integer vertex rounding. The renderer writes a 40-frame H.264 4:2:0 MOV and a separate JSON file with distances, silhouette centroids and equal-area diameters measured from the masks before compositing. Only the scorer reads the labels.

Use the local front-view `debug/football.jpg` texture, the 960 ONNX model and unused output paths. The benchmark uses the same crop retry and confidence threshold as the original session. No correction was applied to the estimated distances.

```sh
.venv/bin/python benchmarks/render_session.py debug/projected.mov --legacy-stripes
.venv/bin/strikevision distance debug/projected.mov --joint --tile-size 720 --confidence 0.075 \
  --size 960 --model debug/yolo11n-960.onnx --debug debug/projected-run
.venv/bin/python benchmarks/evaluate_session.py debug/projected-run/distance.json debug/projected.json
```

The perturbation check reuses the measurements from this control.

```sh
.venv/bin/python benchmarks/evaluate_calibration.py debug/projected-run/distance.json debug/projected.json
```

The control retained 4/4 placements at 0.016 m MAE. When one diameter was corrupted in turn, the fit recovered 12/16 placements at 0.031 m MAE, up from 0/16 at `26c869f`. Halving or increasing focal metadata by 50% now yields 0/4 for each case. Previously the two fits returned all four at 5.91 and 6.33 m MAE. The same uncertainty check also sacrifices the one-pixel jitter case, previously 4/4 at 0.499 m MAE, now 0/4. Incorrect equipment remains a source of bias. Perturbing the goal dimensions by 2.5% gave about 0.58 m MAE and changing ball diameter by 2.5% gave about 0.23 m, each with full coverage. The cached 27-camera sweep retained 85/108 at 0.113 m MAE.

The control uses noise seed 42, the original ball orientation, a 1100 px focal length and camera position (6, 2, −23) m. The same corrected MOV went through both estimators. Signed errors use estimate minus reference.

| Reference | Mask diameter | Previous diameter | New diameter | Previous joint distance | New joint distance | New error |
|---:|---:|---:|---:|---:|---:|---:|
| 11 m | 18.62 px | 17.41 px | 18.86 px | 10.602 m | 11.020 m | +2.0 cm |
| 13 m | 22.35 px | 21.56 px | 22.31 px | 12.650 m | 13.007 m | +0.7 cm |
| 15 m | 27.17 px | 27.36 px | 27.41 px | 14.731 m | 14.999 m | −0.1 cm |
| 17 m | 35.73 px | unavailable | 36.20 px | 16.720 m | 16.964 m | −3.6 cm |

The old detector fit three diameters with 0.73 px mean absolute error. The fourth center used the shared camera. The new estimator fit four diameters with 0.25 px mean absolute error and +0.23 px mean bias. The fitted camera height was 1.981 m and effective focal length was 1095.3 px. The control's nearly zero mean distance error includes cancellation. The model's local distance standard deviations were still 0.65–0.93 m. At the standard 0.25 threshold without tile retries, the 640 model found no stable placements and the 960 model found only the 15 and 17 m placements.

| Renderer | Boundary estimator | Mean signed distance error | Mean absolute distance error |
|---|---|---:|---:|
| Legacy sprites | Previous | −43.6 cm | 43.6 cm |
| Legacy sprites | Updated | +2.7 cm | 9.6 cm |
| Projected spheres | Previous | −32.4 cm | 32.4 cm |
| Projected spheres | Updated | −0.2 cm | 1.6 cm |

The renderer change also affects goal sampling, texture placement, shadow edges and video compression. The comparison within each row pair isolates the detector change.

**Repeatability.** Repeat the commands using separate outputs with renderer options `--seed 7`, `--seed 123`, `--seed 2026`, `--rotation 90`, `--rotation 180` and `--rotation 270` individually. Each seed changes the fixed image noise pattern. Each rotation changes the orientation of the texture, leaving the silhouette and camera fixed.

| Run | Signed bias | Mean absolute error |
|---|---:|---:|
| Control | −0.2 cm | 1.6 cm |
| Seed 7 | −1.8 cm | 2.1 cm |
| Seed 123 | −5.5 cm | 5.5 cm |
| Seed 2026 | −2.2 cm | 2.5 cm |
| Rotation 90° | −4.8 cm | 4.8 cm |
| Rotation 180° | −3.0 cm | 3.0 cm |
| Rotation 270° | −7.1 cm | 7.1 cm |

All 28 windows had stable diameter measurements. Pooled distance bias was **−3.5 cm**, mean absolute error was **3.8 cm**, and the largest absolute error was **8.8 cm**. Pooled diameter bias was +0.13 px with 0.19 px mean absolute error. The seven runs share one camera, texture, background and four physical locations. They measure sensitivity to rendering variation. The five penalty photos still yielded no automatic distances or reliable diameter fits. Field accuracy remains unverified.

### Camera geometry sweep

[Run the full grid](sweep_camera.py) with the same local texture and model as above. Use an unused output directory. The second command recomputes the summary and diagnostic fits from saved reports.

```sh
OPENCV_FOR_THREADS_NUM=3 .venv/bin/python benchmarks/sweep_camera.py debug/camera-sweep --jobs 2
.venv/bin/python benchmarks/sweep_camera.py debug/camera-sweep --rescore
```

The 27 cameras lie at a fixed horizontal radius of 30 m from the goal midpoint so the 11, 13, 15 and 17 m placements all fit in every view. The camera looks at the center of the opening. Azimuth starts straight on and increases toward positive X. Tilt follows height. Each session uses the same 1280 × 800 pinhole image, texture, seed 42, H.264 settings and exact equivalent focal metadata. Detection uses LSD, YOLO11n at 960, confidence 0.075 and 720 px crop retries. Each session fits its own shared camera. These 108 placements reuse four locations and do not represent independent field trials.

**End-to-end results.** Joint calibration returned 85/108 distances in 22/27 sessions. Nineteen sessions returned all four. Signed bias was +3.1 cm, mean absolute error (MAE) 11.3 cm, RMS error 14.1 cm and 95th percentile absolute error 21.2 cm. On the 73 placements both methods accepted, MAE fell from 61.9 cm with goal-only pose to 9.7 cm with joint calibration. Mean absolute camera height and focal errors across the 22 fitted cameras were 2.4 cm and 0.20%.

| Factor | Value | Accepted | Bias (cm) | MAE (cm) |
|---|---:|---:|---:|---:|
| Height | 0.75 m | 28/36 | +11.4 | 14.5 |
| Height | 2 m | 29/36 | +3.0 | 9.3 |
| Height | 3.5 m | 28/36 | −5.0 | 10.0 |
| Azimuth | 0° | 35/36 | +10.3 | 13.0 |
| Azimuth | 15° | 26/36 | −3.4 | 10.4 |
| Azimuth | 30° | 24/36 | −0.2 | 9.7 |
| Focal length | 800 px | 14/36 | −3.8 | 9.3 |
| Focal length | 950 px | 35/36 | +5.8 | 12.3 |
| Focal length | 1100 px | 36/36 | +3.2 | 11.0 |

Each cell below gives MAE in cm, with the count in parentheses if fewer than four distances were accepted. A dash means the camera had no goal consensus. Selection matters, especially at 800 px.

| Height | Azimuth | 800 px | 950 px | 1100 px |
|---:|---:|---:|---:|---:|
| 0.75 m | 0° | 11.3 | 37.2 | 18.0 |
| 0.75 m | 15° | — | 11.4 | 8.7 |
| 0.75 m | 30° | — | 7.1 | 7.8 |
| 2 m | 0° | 6.5 (3) | 6.9 | 12.7 |
| 2 m | 15° | 14.7 (3) | 8.7 (3) | 6.9 |
| 2 m | 30° | — | 6.1 | 12.5 |
| 3.5 m | 0° | 5.4 | 7.5 | 9.9 |
| 3.5 m | 15° | — | 13.2 | 9.5 |
| 3.5 m | 30° | — | 11.7 | 12.9 |

**Coverage.** Five 800 px sessions lost all 20 placements before ball detection. The goal occupied about 1.08% of the image at 30° and 1.19–1.20% at 15°. The [goal detector](../src/strikevision/detection/goal.py) requires a refined area of at least 1.2%. A separate replay changing only that cutoff to 1.0% produced agreement in all ten goal samples for each of the five failed clips. This checks goal consensus only. False positives on real scenes still need testing. The other three misses lacked a matched stable ball window. No extra windows went unmatched.

**Measurement sensitivity.** The worst case was 11.54 m for the 11 m shot at 0.75 m, 0° and 950 px. Its center was off by 1.32 px and it relied on the other three diameters, all measured large. Across the sweep 67 fitted diameters had 0.18 px MAE. The remaining 18 accepted shots used the shared camera. Each replay below refits the same 85 observations with detected corners, preserving missing diameters. Focal tests change the starting matrix and recompute goal pose before the joint fit. No production settings were tuned.

| Input change | Bias (cm) | MAE (cm) |
|---|---:|---:|
| None | +3.1 | 11.3 |
| Rendered centers | +1.1 | 10.3 |
| Rendered diameters | +1.5 | 5.4 |
| Rendered centers and diameters | −0.6 | 3.2 |
| Focal metadata −5% | −57.7 | 57.7 |
| Focal metadata +5% | +64.5 | 64.5 |

Supplying projected corners and all four supersampled masks to every session gave 1.1 mm MAE on 108/108 placements. This checks the geometry. The focal perturbations show how strongly the fit depends on accurate metadata. The sweep does not simulate stabilization, lens distortion or changes in crop.

The original camera at (6, 2, −23) m is a separate control excluded from every grid total. Clipping the pitch stripes at the near plane prevents background polygons from wrapping across oblique views. That background change yields 3.2 cm MAE at the original camera. The earlier single-camera fixture remains byte-reproducible with `--legacy-stripes` and gave 1.6 cm MAE again.

### Original circular sprite benchmark

The original 11 m fixture and measured goal corners are covered by `tests/test_joint.py`. With the original corners and simulated center, the fixed-pose estimate is 9.49 m. Supplying the simulated 18.36 px diameter gives 10.77 m. This isolates the solver. The original renderer used circular sprites with pinhole diameter, while the joint projection models a sphere. Independent tangent-circle tests check the sphere geometry separately.

The final corner pass lowered native LSD mean corner error from 1.42 to 1.25 px across the same five labeled goal photos. All five returned candidates. At half resolution the mean error mapped back to native size fell from 2.20 to 2.07 px. On the five penalty photos the default detector produced no reliable ball diameters and no fully automatic distances.

For an end-to-end development check, concatenate the four local textured clips in [reference order](synthetic_placements.json) without re-encoding, retaining their 1100 px focal metadata. Each contributes ten frames of one still scene. This is a simulated fixed session. The choice of a 720 px crop retry and a 0.075 detector threshold followed experiments on these clips. The 0.10 threshold missed the 13 m window on its own clip. The relaxed threshold needs independent evaluation.

| Reference | Detected diameter | Goal-only distance | Joint distance | Local standard deviation |
|---:|---:|---:|---:|---:|
| 11 m | 16.99 px | 9.83 m | 10.48 m | 0.59 m |
| 13 m | 20.78 px | 11.80 m | 12.48 m | 0.71 m |
| 15 m | 25.66 px | 13.88 m | 14.58 m | 0.79 m |
| 17 m | 32.09 px | 16.10 m | 16.72 m | 0.88 m |

Both columns use the same detected centers and updated goal corners. Mean absolute error improved from 1.10 m to 0.44 m. All estimates remained short. The rendered target diameters were 18.36, 22.10, 25.99 and 33.18 px before rasterization. The estimated camera height was 2.26 m versus 2.00 m true, and fitted focal length was 1120 px versus 1100 px true. The focal scale standard deviation was still about 5.7% against a 6% prior. This session provides little information to independently determine focal scale.

```sh
.venv/bin/strikevision distance synthetic.mov --joint --tile-size 720 --confidence 0.075 \
  --size 960 --model debug/yolo11n-960.onnx --debug debug/synthetic-session
.venv/bin/python benchmarks/evaluate_session.py debug/synthetic-session/distance.json benchmarks/synthetic_placements.json
```

### Why all four estimates were short

The detector measured every ball smaller than its rendered mask. In this view a smaller apparent diameter puts the ball farther from the camera, toward the goal. Because all placements share the same pose, one biased observation can shift every distance. The fitted optical depths of the four balls exceeded their true values by 0.85–1.06 m. The goal midpoint depth increased by only 0.46 m. The table compares diameters in pixels. Mask diameter is the diameter of a disk with the same area as the pasted pixels.

| Range | Ideal sphere | Circular sprite before rounding | Raster mask | Measured |
|---:|---:|---:|---:|---:|
| 11 m | 18.62 | 18.36 | 18.05 | 16.99 |
| 13 m | 22.35 | 22.10 | 21.88 | 20.78 |
| 15 m | 27.17 | 25.99 | 25.83 | 25.66 |
| 17 m | 35.73 | 33.18 | 32.80 | 32.09 |

Run `.venv/bin/python benchmarks/diagnose_bias.py` to repeat the joint fits using [frozen observations](synthetic_bias.json). Each row starts with the same detected inputs and replaces only the named measurements. Bias means estimated distance minus reference. The fitted camera parameters can change in every row, so differences between rows are conditional and should not be added.

| Inputs replaced | Mean signed error | Mean absolute error | Fitted camera height |
|---|---:|---:|---:|
| None | −0.436 m | 0.436 m | 2.259 m |
| Goal corners | −0.589 m | 0.589 m | 2.262 m |
| Ball centers | −0.434 m | 0.434 m | 2.273 m |
| Diameters from raster masks | −0.068 m | 0.100 m | 2.147 m |
| Diameters before sprite rounding | +0.031 m | 0.071 m | 2.111 m |
| Ideal corners, centers and circular sprite diameters | −0.141 m | 0.141 m | 2.128 m |
| Ideal corners and projected sphere silhouettes | 0.000 m | 0.000 m | 2.000 m |

The goal corners partly offset the size bias in this joint fit, even though they caused a substantial error in the earlier goal-only estimate. The last two rows isolate the renderer mismatch. The sprite uses focal length times diameter divided by depth. A real projected sphere is elliptical off axis. Independent tangent-ray projections recover the known geometry to numerical precision.

**Image controls.** The local replay reproduced all 40 decoded frames pixel for pixel. Each variant reused the original six detection boxes per placement and the same noise seed. Only the resulting median diameters were passed into the fit, keeping original centers and goal corners. The JSON preserves those medians to four decimals so rerunning the geometry does not require the local texture, video or model.

| Source for diameter fitting | Mean signed error |
|---|---:|
| Original textured ball and shadow, raw RGB | −0.230 m |
| RGB through full-resolution YUV 4:4:4 and back | −0.225 m |
| RGB through subsampled YUV 4:2:0 and back | −0.395 m |
| Decoded H.264 | −0.436 m |
| Decoded H.264, shadow removed | −0.374 m |
| Decoded H.264, flat white ball with shadow | −0.092 m |

The color-gradient circle fit is sensitive to texture and reduced color resolution at these sizes. The two smaller balls each lost over a pixel of diameter relative to the mask. Removing the shadow alone left most of the bias. The projected sphere benchmark above supersedes these circular sprites. These observations come from one synthetic setup and do not justify a fixed correction to real footage.

## Measured iPhone recordings

1. Mount the phone on a tripod. Keep the entire opening and pitch around the ball visible. Use one lens and fixed zoom. Save the original MOV with metadata. Record the lens, stabilization mode, resolution and frame rate.
2. Measure the inside opening and ball circumference. Divide circumference by π for the diameter override. Measure the ground distance from the goal-line midpoint to the point directly below the ball center. Record lateral offset and camera height as independent checks when possible.
3. Hold one ball still for at least one second per location. Include different depths and both lateral directions. Use separate files for separate camera positions. Include a near-frontal and an oblique session. Keep some sessions out of tuning.
4. Record the zero-based inclusive frame interval and tape distance for each distinct stationary placement in a JSON array following [the example](synthetic_placements.json). Run detection without those labels. Use the measured equipment options when different from the defaults.
5. Score the saved report. A unique window must fall entirely inside each labeled interval. Count missed and multiply matched intervals, inspect unmatched observations and report coverage alongside signed bias, mean absolute error and RMS error. Compare the errors to the reported standard deviations across independent sessions.

```sh
.venv/bin/strikevision distance session.mov --joint --debug debug/field-session
.venv/bin/python benchmarks/evaluate_session.py debug/field-session/distance.json measurements.json
```

No measured stationary iPhone session was available for this check.

## Fixed versus refined focal length

Run `.venv/bin/python benchmarks/compare_focal.py debug/camera-sweep` after the camera sweep. This writes `focal_comparison.json` with paired results and per-placement errors. Both modes use the same saved observations, optimize radial distortion, pose and resting positions, and return the same 85/108 placements at every tested scale. The fixed model removes the focal variable and its prior. The default model retains a shared focal multiplier with a 6% prior. For each metadata perturbation both fits restart from a recomputed goal pose.

| Metadata error | Fixed bias | Refined bias | Fixed MAE | Refined MAE |
|---:|---:|---:|---:|---:|
| −5% | −59.8 cm | −57.7 cm | 59.8 cm | 57.7 cm |
| −1% | −8.3 cm | −9.1 cm | 12.7 cm | 13.2 cm |
| Exact | +4.6 cm | +3.1 cm | 10.8 cm | 11.3 cm |
| +1% | +17.5 cm | +15.4 cm | 18.0 cm | 16.4 cm |
| +5% | +69.4 cm | +64.5 cm | 69.4 cm | 64.5 cm |

With exact metadata, fixing focal length improved absolute error on 41/85 placements. Fixed and refined 95th percentile errors were 23.2 and 21.2 cm, with maxima of 56.2 and 54.4 cm. Mean reported standard deviations were 47.1 and 90.2 cm. Fixing focal length excludes its uncertainty by assumption. The difference in reported uncertainty exceeds the observed accuracy difference. These repeated synthetic locations do not establish a preferred policy for iPhone recordings.
