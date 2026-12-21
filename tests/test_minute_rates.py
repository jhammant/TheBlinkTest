"""A blink belongs to the minute of its onset. Usable seconds can straddle minutes."""

import csv
import sys

import pytest

from blinkcounter import cli
from blinkcounter.core.models import AnalysisResult, BlinkEvent, EyeSample, Person
from blinkcounter.core.review import Decision, ReviewSession
from blinkcounter.core.video_analyzer import VideoAnalyzer


def sample(frame, *, good=True, bright=False):
    return EyeSample(frame, 0.3, good, (0, 0, 80, 24), bright)


def session_for(frames=3650, fps=30.0, step=1):
    samples = [sample(i) for i in range(0, frames, step)]
    person = Person("a", "A", samples=samples, analyzable_duration=frames / fps)
    video = AnalysisResult("=sample", frames / fps, fps, len(samples), [person], frame_step=step)
    return ReviewSession(video)


def test_minute_boundaries_keep_the_whole_event_and_reflect_edits():
    session = session_for()
    person = session.videos[0].persons[0]
    person.blink_events = [BlinkEvent(59.97, "a", 0.12, 60.03, 60.11), BlinkEvent(119, "a", 0.13)]
    (track,) = ReviewSession(session.videos[0]).tracks

    original = track.minutes()
    track.items[0].decision = Decision.EXCLUDE
    track.add(3600)
    edited = track.minutes()

    assert [r.detected for r in original] == [r.detected for r in edited] == [1, 1, 0]
    assert [r.count for r in edited] == [0, 1, 1]
    assert [r.rate for r in edited] == pytest.approx([0, 1, 36])
    assert edited[-1].notes == ("One blink changes this rate by 36.0/min.",)
    assert sum(r.count for r in edited) == track.count


@pytest.mark.parametrize("fps", [25, 30000 / 1001, 60])
@pytest.mark.parametrize("step", [1, 4, 7])
def test_fractional_boundaries_and_last_stride_conserve_usable_time(fps, step):
    frames = int(124.5 * fps)
    (track,) = session_for(frames, fps, step).tracks

    rows = track.minutes()

    assert [r.start for r in rows] == [0, 60, 120]
    assert [r.end for r in rows] == pytest.approx([60, 120, frames / fps])
    assert [r.coverage for r in rows] == pytest.approx([1, 1, 1])
    assert sum(r.usable for r in rows) == pytest.approx(track.person.measured_seconds)
    assert all(r.rate == 0 if track.can_sample_blink else r.rate is None for r in rows)


def test_empty_minute_is_distinct_from_measured_zero_and_very_short_tail(tmp_path):
    session = session_for(frames=3610)
    (track,) = session.tracks
    track.person.samples = [
        sample(i, bright=i < 1800) for i in range(3610) if i < 1800 or i >= 3600
    ]
    target = tmp_path / "minutes.csv"

    session.export_minutes(target)

    with target.open() as handle:
        measured, missing, short = csv.DictReader(handle)
    assert measured["Video Source"] == "'=sample"
    assert measured["Blinks/Min"] == "0.00"
    assert "glare" in measured["Rate notes"]
    assert missing["Total Blinks"] == missing["Blinks/Min"] == ""
    assert missing["Analyzable (s)"] == "0.000"
    assert "No usable" in missing["Rate notes"]
    assert short["Total Blinks"] == "0" and short["Blinks/Min"] == ""
    assert "Less than one second" in short["Rate notes"]
    assert "glare" not in short["Rate notes"]


def test_video_command_exports_minutes_and_summary(tmp_path, monkeypatch):
    session = session_for(frames=3600)
    source = tmp_path / "sample.mp4"
    source.touch()
    summary = tmp_path / "summary.csv"
    minutes = tmp_path / "minutes.csv"
    monkeypatch.setattr(VideoAnalyzer, "analyze", lambda *args: session.videos[0])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "theblinktest",
            "video",
            str(source),
            "--summary-csv",
            str(summary),
            "--minutes-csv",
            str(minutes),
        ],
    )

    cli.main()

    with summary.open() as f, minutes.open() as g:
        (total,) = csv.DictReader(f)
        rows = list(csv.DictReader(g))
    assert len(rows) == 2
    assert sum(float(r["Analyzable (s)"]) for r in rows) == float(total["Analyzable (s)"])
    assert rows[-1]["End (s)"] == "120.000"


@pytest.mark.parametrize("alias", ["same", "hardlink"])
def test_cli_checks_csv_collisions_before_analysis(tmp_path, monkeypatch, alias):
    source = tmp_path / "video.mp4"
    source.touch()
    first = tmp_path / "events.csv"
    first.write_text("original")
    second = first
    if alias == "hardlink":
        second = tmp_path / "minutes.csv"
        second.hardlink_to(first)
    monkeypatch.setattr(VideoAnalyzer, "analyze", lambda *args: pytest.fail("analyzed"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "theblinktest",
            "video",
            str(source),
            "--events-csv",
            str(first),
            "--minutes-csv",
            str(second),
        ],
    )

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 2
    assert first.read_text() == "original"
