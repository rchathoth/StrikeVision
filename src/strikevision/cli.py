from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main():
    """StrikeVision offline soccer video tools."""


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

    try:
        report = inspect_video(video, debug=debug, slow_motion=slow_motion)
        data = report.model_dump_json(indent=2)
        if debug:
            (debug / "report.json").write_text(data + "\n")
        typer.echo(data)
    except (av.FFmpegError, OSError, ValueError) as exc:
        typer.echo(f"Inspection failed: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command()
def goal(
    photo: Path,
    method: Annotated[str, typer.Option(help="lsd, hough or both")] = "lsd",
    debug: Path | None = None,
):
    """Find a possible goal opening in a photo."""
    from .workflows.goal import Method, inspect_goal

    try:
        typer.echo(inspect_goal(photo, Method(method), debug).model_dump_json(indent=2))
    except (OSError, ValueError) as exc:
        typer.echo(f"Goal detection failed: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command()
def goal_video(
    video: Path,
    method: Annotated[str, typer.Option(help="lsd, hough or both")] = "lsd",
    samples: Annotated[int, typer.Option(min=3)] = 10,
    debug: Path | None = None,
):
    """Estimate one opening across a stationary recording."""
    import av

    from .workflows.goal_video import inspect_video_goal

    try:
        if method not in {"lsd", "hough", "both"}:
            raise ValueError("Expected lsd, hough or both")
        report = inspect_video_goal(video, method, samples, debug)
        typer.echo(report.model_dump_json(indent=2))
    except (av.FFmpegError, OSError, ValueError) as exc:
        typer.echo(f"Video goal detection failed: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command()
def ball(
    photo: Path,
    model: Path = Path("debug/yolo11n.onnx"),
    confidence: float = 0.25,
    debug: Path | None = None,
):
    """Locate sports balls in a photo using a local COCO YOLO model."""
    from .workflows.ball import inspect_ball

    try:
        typer.echo(
            inspect_ball(photo, model, confidence, debug).model_dump_json(indent=2)
        )
    except (OSError, ValueError) as exc:
        typer.echo(f"Ball detection failed: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command()
def ball_video(
    video: Path,
    model: Path = Path("debug/yolo11n.onnx"),
    confidence: float = 0.25,
    debug: Path | None = None,
):
    """Emit one JSON line per decoded frame. Debug saves frames with candidates."""
    import av

    from .workflows.ball import video_balls

    try:
        for report in video_balls(video, model, confidence, debug):
            typer.echo(report.model_dump_json())
    except (av.FFmpegError, OSError, ValueError, RuntimeError) as exc:
        typer.echo(f"Video ball detection failed: {exc}", err=True)
        raise typer.Exit(1) from exc
