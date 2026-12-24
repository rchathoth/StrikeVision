# StrikeVision

Offline soccer shooting analytics in Python. The first milestone inspects the recording before detection or measurement.

With Python 3.12+ and uv, run from this directory

```sh
uv sync --locked
uv run strikevision inspect session.mov --debug debug/session
uv run pytest
```

In the prepared workspace, use `.venv/bin/strikevision` directly. Omit `--debug` for JSON on stdout only. Choose a fresh output directory for each debug run. It receives the report, per-frame CSV, a frame interval plot when intervals exist, and an upright silent MP4 with frame numbers, source timestamps and warnings. The preview uses constant playback cadence. Use source timestamps for measurements. Failed runs may leave partial debug files.

## Reading the report

- Dimensions refer to decoded pixels before display rotation. The Python iterator `strikevision.ingestion.video.read_frames(path)` yields RGB arrays and exact timestamp fractions in seconds. Call it again for another pass. Right-angle rotation is supported. Mirrored display transforms are untested.
- Effective FPS uses the elapsed time between the first and last decoded frames. The 30 and 60 FPS checks are strict averages. A possible gap means an interval exceeded 1.5 nominal frames. Variable-rate recordings may trigger this warning.
- Normal playback speed is assumed. Add `--slow-motion` for retimed exports. Capture FPS checks then return null because playback timestamps cannot establish physical timing.
- Camera tags are optional. Corrupt frames are flagged when reported by the decoder. Fatal decode errors exit with code 1. Successful inspection can still report unsuitable footage.
- Tests use synthetic recordings. Field validation, camera stability checks, goal detection and shot metrics remain ahead. See [Product.MD](Product.MD).
