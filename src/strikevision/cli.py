from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer

from .calibration.distance import BALL_DIAMETER_M
from .calibration.pose import GOAL_HEIGHT_M, GOAL_WIDTH_M
from .schemas import Method

app = typer.Typer(no_args_is_help=True, help="StrikeVision offline soccer video tools.")
GoalMethod = Annotated[str, typer.Option(help="lsd, hough or both")]
TrackingSize = Annotated[
    int, typer.Option(help="Square input matching the model export.")
]
TileSize = Annotated[
    int | None,
    typer.Option(
        min=128,
        help="Retry small-ball acquisition in overlapping tiles of this many source pixels.",
    ),
]
CaptureScale = Annotated[
    float | None,
    typer.Option(
        help="Known capture seconds per playback second (0.25 for 4× slow motion)."
    ),
]
DEFAULT_MODEL = Path("debug/yolo11n.onnx")
DEFAULT_TRACKING_MODEL = Path("debug/yolo11n-960.onnx")
DEFAULT_CONFIDENCE = 0.25


@contextmanager
def errors(operation, *extra):
    try:
        yield
    except (OSError, ValueError, *extra) as exc:
        typer.echo(f"{operation} failed: {exc}", err=True)
        raise typer.Exit(1) from exc


def emit(report, path=None):
    data = report.model_dump_json(indent=2)
    if path:
        path.write_text(data + "\n")
    typer.echo(data)


@app.command()
def inspect(
    video: Path,
    debug: Annotated[
        Path | None,
        typer.Option(help="New directory for preview, timing plot and CSV."),
    ] = None,
    slow_motion: Annotated[
        bool, typer.Option("--slow-motion", help="Mark capture timing as unknown.")
    ] = False,
    capture_time_scale: CaptureScale = None,
):
    """Decode a recording and print a JSON report."""
    import av

    from .workflows.inspection import inspect_video

    with errors("Inspection", av.FFmpegError):
        report = inspect_video(
            video,
            debug=debug,
            slow_motion=slow_motion,
            capture_time_scale=capture_time_scale,
        )
        emit(report, debug / "report.json" if debug else None)


@app.command()
def goal(photo: Path, method: GoalMethod = "lsd", debug: Path | None = None):
    """Find a possible goal opening in a photo."""
    from .workflows.goal import inspect_goal

    with errors("Goal detection"):
        emit(inspect_goal(photo, Method(method), debug))


@app.command()
def goal_video(
    video: Path,
    method: GoalMethod = "lsd",
    samples: Annotated[int, typer.Option(min=3)] = 10,
    debug: Path | None = None,
):
    """Estimate one opening across a stationary recording."""
    import av

    from .workflows.goal import inspect_video_goal

    with errors("Video goal detection", av.FFmpegError):
        if method not in Method:
            raise ValueError("Expected lsd, hough or both")
        emit(inspect_video_goal(video, method, samples, debug))


@app.command()
def calibrate(
    video: Path,
    method: GoalMethod = "lsd",
    samples: Annotated[int, typer.Option(min=3)] = 10,
    goal_width_m: float = GOAL_WIDTH_M,
    goal_height_m: float = GOAL_HEIGHT_M,
    debug: Path | None = None,
):
    """Estimate a stationary camera pose from the goal opening and video metadata."""
    import av

    from .workflows.calibration import calibrate_video

    with errors("Calibration", av.FFmpegError, RuntimeError):
        emit(
            calibrate_video(
                video,
                method=Method(method),
                count=samples,
                goal_width_m=goal_width_m,
                goal_height_m=goal_height_m,
                debug=debug,
            )
        )


@app.command()
def distance(
    video: Path,
    model: Path = DEFAULT_MODEL,
    size: Annotated[
        int, typer.Option(help="Square input size matching the ONNX model.")
    ] = 640,
    confidence: float = DEFAULT_CONFIDENCE,
    method: GoalMethod = "lsd",
    samples: Annotated[int, typer.Option(min=3)] = 10,
    goal_width_m: float = GOAL_WIDTH_M,
    goal_height_m: float = GOAL_HEIGHT_M,
    ball_diameter_m: float = BALL_DIAMETER_M,
    tile_size: Annotated[
        int | None,
        typer.Option(
            min=128, help="Retry missed balls in overlapping crops of this many pixels."
        ),
    ] = None,
    joint: Annotated[
        bool,
        typer.Option(
            "--joint",
            help="Fit the camera and all distinct resting ball placements together.",
        ),
    ] = False,
    debug: Path | None = None,
):
    """Measure the first stationary ball's ground distance to the goal midpoint."""
    import av

    from .workflows.distance import shooting_distance

    with errors("Shooting distance", av.FFmpegError, RuntimeError):
        emit(
            shooting_distance(
                video,
                model,
                size=size,
                confidence=confidence,
                method=Method(method),
                count=samples,
                goal_width_m=goal_width_m,
                goal_height_m=goal_height_m,
                ball_diameter_m=ball_diameter_m,
                joint=joint,
                tile_size=tile_size,
                debug=debug,
            )
        )


@app.command()
def ball(
    photo: Path,
    model: Path = DEFAULT_MODEL,
    confidence: float = DEFAULT_CONFIDENCE,
    debug: Path | None = None,
):
    """Locate sports balls in a photo using a local COCO YOLO model."""
    from .workflows.ball import inspect_ball

    with errors("Ball detection"):
        emit(inspect_ball(photo, model, confidence, debug))


@app.command()
def ball_video(
    video: Path,
    model: Path = DEFAULT_MODEL,
    confidence: float = DEFAULT_CONFIDENCE,
    debug: Path | None = None,
):
    """Emit one JSON line per decoded frame. Debug saves frames with candidates."""
    import av

    from .workflows.ball import video_balls

    with errors("Video ball detection", av.FFmpegError, RuntimeError):
        for report in video_balls(video, model, confidence, debug):
            typer.echo(report.model_dump_json())


@app.command()
def track_ball(
    video: Path,
    model: Path = DEFAULT_TRACKING_MODEL,
    size: TrackingSize = 960,
    crops: bool = True,
    bidirectional: bool = True,
    background: bool = True,
    tile_size: TileSize = None,
    capture_time_scale: CaptureScale = None,
):
    """Track one ball with timestamped observations and short predictions."""
    import av

    from .workflows.shots import validate_time_scale
    from .workflows.tracking import track_video

    with errors("Ball tracking", av.FFmpegError, RuntimeError):
        for report in track_video(
            video,
            model,
            size,
            crops,
            bidirectional=bidirectional,
            background=background,
            capture_time_scale=validate_time_scale(capture_time_scale),
            tile_size=tile_size,
        ):
            typer.echo(report.model_dump_json())


@app.command()
def segment_shots(
    source: Annotated[Path, typer.Argument(help="A video or track-ball .jsonl file.")],
    model: Path = DEFAULT_TRACKING_MODEL,
    size: TrackingSize = 960,
    crops: bool = True,
    bidirectional: bool = True,
    background: bool = True,
    tile_size: TileSize = None,
    capture_time_scale: CaptureScale = None,
):
    """Segment shots and print a JSON report. Tracking options apply to video only."""
    import av

    from .workflows.shots import segment_source

    with errors("Shot segmentation", av.FFmpegError, RuntimeError):
        emit(
            segment_source(
                source,
                model,
                size,
                crops,
                capture_time_scale=capture_time_scale,
                tile_size=tile_size,
                bidirectional=bidirectional,
                background=background,
            )
        )


@app.command()
def analyze(
    source: Annotated[Path, typer.Argument(help="Video or saved track-ball JSONL.")],
    model: Path = DEFAULT_TRACKING_MODEL,
    size: TrackingSize = 960,
    calibration: Annotated[
        Path | None, typer.Option(help="Saved calibration JSON for the same view.")
    ] = None,
    poses: Annotated[
        Path | None,
        typer.Option(help="Timed player landmarks in upright pixels (JSONL)."),
    ] = None,
    pose_model: Annotated[
        Path | None,
        typer.Option(help="Local MediaPipe Pose Landmarker .task for video."),
    ] = None,
    joint: bool = True,
    slow_motion: Annotated[
        bool, typer.Option("--slow-motion", help="Mark capture timing unknown.")
    ] = False,
    goal_width_m: float = GOAL_WIDTH_M,
    goal_height_m: float = GOAL_HEIGHT_M,
    ball_diameter_m: float = BALL_DIAMETER_M,
    debug: Annotated[
        Path | None, typer.Option(help="New review output directory.")
    ] = None,
    tile_size: TileSize = None,
    capture_time_scale: CaptureScale = None,
):
    """Estimate shot measurements and session statistics from a fixed camera."""
    import av

    from .workflows.analysis import analyze_source

    with errors("Session analysis", av.FFmpegError, RuntimeError):
        emit(
            analyze_source(
                source,
                model,
                size=size,
                capture_time_scale=capture_time_scale,
                tile_size=tile_size,
                calibration=calibration,
                poses=poses,
                pose_model=pose_model,
                joint=joint,
                slow_motion=slow_motion,
                goal_width_m=goal_width_m,
                goal_height_m=goal_height_m,
                ball_diameter_m=ball_diameter_m,
                debug=debug,
            )
        )
