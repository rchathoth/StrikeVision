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
