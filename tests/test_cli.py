"""Keep CLI inputs, reports, downloads and optional desktop launch predictable."""

import csv
import sys
from pathlib import Path

import pytest

from blinkcounter import cli
from blinkcounter.core.models import AnalysisResult, BlinkEvent, Person, VideoSource
from blinkcounter.core.video_analyzer import VideoAnalyzer
from blinkcounter.services import youtube


def test_video_outputs_use_measured_seconds_without_risk_inference(tmp_path, monkeypatch, capsys):
    source = tmp_path / "test.avi"
    source.touch()
    events, summary = tmp_path / "events.csv", tmp_path / "totals.csv"
    person = Person(
        "a",
        "Person A",
        total_visible_duration=20,
        analyzable_duration=10,
        blink_events=[BlinkEvent(1, "a", 0.11, 1.1, 1.2)],
    )
    result = AnalysisResult(str(source), 20, 30, 600, [person])
    monkeypatch.setattr(VideoAnalyzer, "analyze", lambda *args: result)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "theblinktest",
            "video",
            str(source),
            "--events-csv",
            str(events),
            "--summary-csv",
            str(summary),
        ],
    )

    cli.main()

    text = capsys.readouterr().out
    assert "1 blink   6.0 blinks/min" in text
    assert "6.0 blinks/min" in text and "10.0 s usable" in text
    assert "50% coverage" in text
    assert "One blink changes this rate by 6.0/min" in text
    assert "psychopathy" not in text.lower()
    with events.open() as handle:
        (event,) = csv.DictReader(handle)
    with summary.open() as handle:
        (row,) = csv.DictReader(handle)
    assert event["Peak frame (0-based)"] == "33" and event["Counted"] == "1"
    assert row["Blinks/Min"] == "6.00"


def test_video_outputs_cannot_overwrite_source(tmp_path, monkeypatch):
    source = tmp_path / "video.mp4"
    source.write_bytes(b"original")
    monkeypatch.setattr(
        sys, "argv", ["theblinktest", "video", str(source), "--events-csv", str(source)]
    )

    with pytest.raises(SystemExit) as exit:
        cli.main()
    assert exit.value.code == 2
    assert source.read_bytes() == b"original"


def test_download_failure_keeps_provider_transcript_out_of_cli(monkeypatch, capsys):
    def fail(url):
        raise youtube.yt_dlp.utils.DownloadError("PROVIDER-TRANSCRIPT")

    monkeypatch.setattr(youtube, "download_video", fail)
    monkeypatch.setattr(sys, "argv", ["theblinktest", "video", "https://youtu.be/abc123"])

    with pytest.raises(SystemExit) as exit:
        cli.main()

    assert exit.value.code == 2
    message = capsys.readouterr().err
    assert "Could not download" in message
    assert "PROVIDER-TRANSCRIPT" not in message


@pytest.mark.parametrize("option", ["--videos", "--max-duration", "--frame-skip"])
def test_invalid_search_settings_rejected_before_network_access(option, monkeypatch):
    from blinkcounter.tools import analyze_by_name

    monkeypatch.setattr(analyze_by_name, "search_youtube", lambda *a, **kw: pytest.fail("searched"))
    monkeypatch.setattr(sys, "argv", ["theblinktest", "analyze", "sample", option, "0"])

    with pytest.raises(SystemExit) as exit:
        cli.main()
    assert exit.value.code == 2


def test_gui_demo_never_downloads_a_model(monkeypatch):
    from blinkcounter import main

    invoked = []
    monkeypatch.setattr(main, "main", lambda paths, **kw: invoked.append((paths, kw)) or 0)
    monkeypatch.setattr(sys, "argv", ["theblinktest", "gui", "--demo"])

    with pytest.raises(SystemExit) as exit:
        cli.main()

    assert exit.value.code == 0
    assert invoked == [([], {"demo": True, "strict": False, "detailed": False})]


def test_gui_without_the_extra_names_the_published_package(monkeypatch, capsys):
    from blinkcounter import main

    def missing(paths, **kwargs):
        raise ModuleNotFoundError("No module named 'PyQt6'", name="PyQt6")

    monkeypatch.setattr(main, "main", missing)
    monkeypatch.setattr(sys, "argv", ["theblinktest", "gui", "--demo"])

    with pytest.raises(SystemExit) as exit:
        cli.main()

    assert exit.value.code == 2
    assert "python -m pip install 'theblinktest[gui]'" in capsys.readouterr().err


def test_detailed_setup_without_the_extra_names_the_published_package(monkeypatch, capsys):
    monkeypatch.setattr(cli, "setup_model", lambda: Path("face.task"))
    monkeypatch.setattr(cli, "has_mediapipe", lambda: False)
    monkeypatch.setattr(sys, "argv", ["theblinktest", "setup-detailed"])

    cli.main()

    assert "python -m pip install 'theblinktest[detailed]'" in capsys.readouterr().out


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/playlist?list=abc",
        "https://www.youtube.com/channel/abc",
        "https://youtu.be/abc/def",
        "https://youtube.com/watch",
    ],
)
def test_no_playlists_or_profiles(url):
    assert not VideoSource(url).is_youtube


@pytest.mark.parametrize(
    "url",
    [
        "https://youtu.be/abc123?t=20",
        "https://m.youtube.com/watch?v=abcd&list=123",
        "https://www.youtube.com/shorts/abcd",
        "https://youtube.com/live/abcd",
    ],
)
def test_watchable_links(url):
    assert VideoSource(url).is_youtube


@pytest.mark.parametrize(
    "link",
    [
        "https://www.youtube.com/watch?v=A12345_b-66&si=tracking",
        "https://youtu.be/A12345_b-66?t=90",
        "https://www.youtube.com/shorts/A12345_b-66",
    ],
)
def test_compact_video_identifiers_omit_sharing_parameters(link):
    assert VideoSource(link).youtube_id == "A12345_b-66"
    assert VideoSource("https://invalid.example/A12345_b-66").youtube_id is None


def test_downloader_cache_never_uses_a_browser_by_default(monkeypatch, tmp_path):
    url = "https://www.youtube.com/watch?v=AbCdEfGhI9_"
    monkeypatch.setattr(youtube, "_CACHE_DIR", tmp_path / "cache")
    monkeypatch.delenv("BLINKCOUNTER_COOKIES_BROWSER", raising=False)
    calls = []

    class FakeDownload:
        def __init__(self, options):
            self.options = options
            calls.append(options)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def extract_info(self, value, *, download):
            assert value == url and download
            source = Path(self.options["outtmpl"] % {"ext": "mp4"})
            source.write_bytes(b"video")
            self.options["progress_hooks"][0]({"status": "finished"})
            self.options["post_hooks"][0](str(source))
            return {}

    monkeypatch.setattr(youtube.yt_dlp, "YoutubeDL", FakeDownload)

    first = youtube.download_video(url)
    second = youtube.download_video("https://youtu.be/AbCdEfGhI9_?t=18")
    copy = Path(youtube.download_video("https://youtube.com/shorts/AbCdEfGhI9_", tmp_path))

    assert len(calls) == 1
    assert calls[0]["noplaylist"] and "cookiesfrombrowser" not in calls[0]
    assert "remote_components" not in calls[0]
    assert first == second
    assert list((tmp_path / "cache").iterdir()) == [Path(first)]
    assert copy.parent == tmp_path and copy.read_bytes() == b"video"
    copy.write_bytes(b"edited")
    assert Path(first).read_bytes() == b"video"


@pytest.mark.parametrize("output", ["empty", "none", "outside", "multiple", "interrupted"])
def test_download_keeps_incomplete_files_out_of_cache(monkeypatch, tmp_path, output):
    cache = tmp_path / "cache"
    existing = tmp_path / "existing.mp4"
    existing.write_bytes(b"keep")
    monkeypatch.setattr(youtube, "_CACHE_DIR", cache)

    class IncompleteDownload:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def extract_info(self, value, *, download):
            path = Path(self.options["outtmpl"] % {"ext": "mp4"})
            path.write_bytes(b"" if output == "empty" else b"partial")
            if output == "interrupted":
                raise youtube.yt_dlp.utils.DownloadError("Interrupted")
            if output != "none":
                self.options["post_hooks"][0](str(existing if output == "outside" else path))
            if output == "multiple":
                self.options["post_hooks"][0](str(path))

    monkeypatch.setattr(youtube.yt_dlp, "YoutubeDL", IncompleteDownload)

    with pytest.raises(youtube.yt_dlp.utils.DownloadError):
        youtube.download_video("https://youtu.be/AbCdEfGhI9_")

    assert not list(cache.iterdir())
    assert existing.read_bytes() == b"keep"
