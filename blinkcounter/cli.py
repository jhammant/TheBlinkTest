"""Command-line interface for TheBlinkTest."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

from blinkcounter.core.models import VideoSource
from blinkcounter.services.landmarker import SetupError, has_mediapipe, load_model, setup_model

warnings.filterwarnings("ignore", message="pkg_resources is deprecated")


def _stride(value: str) -> int:
    stride = int(value)
    if stride < 1:
        raise argparse.ArgumentTypeError("Frame stride must be positive.")
    return stride


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="theblinktest",
        description="Measure and review blink events in video.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser(
        "setup-detailed", help="Download and verify the 3.8 MB local MediaPipe model"
    )
    analyze = commands.add_parser("analyze", help="Search YouTube for a person")
    analyze.add_argument("name", help="Person's name to search for")
    analyze.add_argument("--videos", type=int, default=3, help="Number of videos (default 3)")
    analyze.add_argument(
        "--max-duration", type=int, default=180, help="Max seconds per video (default 180)"
    )

    video = commands.add_parser("video", help="Analyze a local video or YouTube link")
    video.add_argument("path", help="Path to video file or YouTube URL")
    video.add_argument("--events-csv", type=Path, help="Write one row per detected blink")
    video.add_argument("--summary-csv", type=Path, help="Write one row per person")
    video.add_argument("--minutes-csv", type=Path, help="Write rates by person and video minute")

    gui = commands.add_parser("gui", help="Launch the interactive blink reviewer")
    gui.add_argument("sources", nargs="*", help="Local videos or YouTube links to queue")
    gui.add_argument("--demo", action="store_true", help="Try a synthetic example offline")

    for command in (analyze, video):
        command.add_argument(
            "--frame-skip", type=_stride, default=1, help="Process every Nth frame"
        )
    for command in (analyze, video, gui):
        mode = command.add_mutually_exclusive_group()
        mode.add_argument("--high-confidence", action="store_true", help="Use only clear segments")
        mode.add_argument(
            "--detailed", action="store_true", help="Measure both eyelids with local MediaPipe"
        )

    args = parser.parse_args()

    if args.command == "setup-detailed":
        try:
            model = setup_model()
        except SetupError as exc:
            setup.error(str(exc))
        print(f"Verified face model at {model}")
        if not has_mediapipe():
            print("Install the detector with python -m pip install 'theblinktest[detailed]'.")
        return

    if args.command == "gui":
        if args.sources and args.demo:
            gui.error("Choose the demo or provide videos.")
        from blinkcounter.main import main as gui_main

        try:
            sys.exit(
                gui_main(
                    args.sources,
                    demo=args.demo,
                    strict=args.high_confidence,
                    detailed=args.detailed,
                )
            )
        except ModuleNotFoundError as exc:
            if exc.name != "PyQt6":
                raise
            gui.error("Install the desktop app with python -m pip install 'theblinktest[gui]'")

    if args.command == "analyze":
        from blinkcounter.tools.analyze_by_name import main as analyze_main

        arguments = [
            args.name,
            "--videos",
            str(args.videos),
            "--max-duration",
            str(args.max_duration),
            "--frame-skip",
            str(args.frame_skip),
        ]
        if args.high_confidence:
            arguments.append("--high-confidence")
        if args.detailed:
            arguments.append("--detailed")
        analyze_main(arguments)
        return

    from blinkcounter.core.review import ReviewSession, blink_count_text
    from blinkcounter.core.video_analyzer import VideoAnalyzer

    if args.detailed:
        try:
            load_model()
        except SetupError as exc:
            video.error(str(exc))
    path = args.path
    outputs = [p for p in (args.events_csv, args.summary_csv, args.minutes_csv) if p]
    for i, output in enumerate(outputs):
        if output.suffix.lower() != ".csv" or output.resolve() == Path(path).resolve():
            video.error("Choose a separate .csv output file.")
        for previous in outputs[:i]:
            if previous.resolve() == output.resolve() or (
                previous.exists() and output.exists() and output.samefile(previous)
            ):
                video.error("Choose a different file for each CSV export.")
    if VideoSource(path).is_youtube:
        from yt_dlp.utils import DownloadError

        from blinkcounter.services.youtube import download_video

        print("Downloading video…")
        try:
            path = download_video(path)
        except (DownloadError, OSError, ValueError):
            video.error("Could not download the YouTube video. Check the link and connection.")
    elif not Path(path).is_file():
        video.error("Choose an existing local video or a YouTube video link.")

    def progress(value: float, message: str) -> None:
        if sys.stdout.isatty():
            print(f"\r  {value:.0%}", end="", flush=True)

    analyzer = VideoAnalyzer(
        high_confidence=args.high_confidence, frame_skip=args.frame_skip, detailed=args.detailed
    )
    try:
        result = analyzer.analyze(path, progress)
        result.video_source = args.path
        session = ReviewSession(result)
        print(
            f"\n{result.detector}   {result.duration_seconds:.1f} seconds, {result.fps:g} fps, "
            f"{result.frames_processed:,} frames processed at {result.sample_fps:g} samples/s"
        )
        if not session.tracks:
            print("No usable face tracks. Try a clearer view of the eyes.")
        for track in session.tracks:
            rate = f"{track.rate:.1f} blinks/min" if track.rate is not None else "rate unavailable"
            print(
                f"{track.person.label}   {blink_count_text(track.count)}   {rate}   "
                f"{track.person.measured_seconds:.1f} s usable   {track.coverage:.0%} coverage"
            )
            if track.rate_notes:
                print("  " + " ".join(track.rate_notes))
        if args.events_csv:
            session.export(args.events_csv, events=True)
        if args.summary_csv:
            session.export(args.summary_csv, events=False)
        if args.minutes_csv:
            session.export_minutes(args.minutes_csv)
    except (ValueError, OSError) as exc:
        video.error(str(exc))


if __name__ == "__main__":
    main()
