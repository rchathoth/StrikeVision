from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer

from .schemas import Method

app = typer.Typer(no_args_is_help=True, help="StrikeVision offline soccer video tools.")
GoalMethod = Annotated[str, typer.Option(help="lsd, hough or both")]
DEFAULT_MODEL = Path("debug/yolo11n.onnx")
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
):
    """Decode a recording and print a JSON report."""
    import av

    from .workflows.inspection import inspect_video

    with errors("Inspection", av.FFmpegError):
        report = inspect_video(video, debug=debug, slow_motion=slow_motion)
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
    model: Path = Path("debug/yolo11n-960.onnx"),
    size: Annotated[
        int, typer.Option(help="Square input matching the model export.")
    ] = 960,
    crops: bool = True,
    bidirectional: bool = True,
    background: bool = True,
):
    """Track one ball with timestamped observations and short predictions."""
    import av

    from .workflows.tracking import track_video

    with errors("Ball tracking", av.FFmpegError, RuntimeError):
        for report in track_video(
            video,
            model,
            size,
            crops,
            bidirectional=bidirectional,
            background=background,
        ):
            typer.echo(report.model_dump_json())
