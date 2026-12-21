"""A decision changes the reviewed count only. Evidence contains only eye pixels."""

import csv

import cv2
import numpy as np
import pytest

from blinkcounter.core.evidence import eye_sequence, select_samples
from blinkcounter.core.models import AnalysisResult, BlinkEvent, EyeSample, Person, VideoSource
from blinkcounter.core.review import Decision, ReviewSession
from blinkcounter.services.astra import Advice


@pytest.fixture
def session():
    person = Person(
        "a",
        "Person A",
        blink_events=[BlinkEvent(1, "a", 0.11, 1.1, 1.2)],
        samples=[EyeSample(i, 0.15, True, (24, 10, 72, 26)) for i in range(120)],
        total_visible_duration=4,
        analyzable_duration=3,
    )
    return ReviewSession(AnalysisResult("=name.mov", 4, 30, 120, [person]))


def test_manual_changes_have_independent_provenance(session):
    (track,) = session.tracks
    (original,) = track.items

    original.advice = Advice("vision", "Unlikely blink", "The eyes stay open.", ("open",) * 9)
    assert track.count == 1
    assert track.rate == 20
    original.decision = Decision.EXCLUDE
    assert track.count == 0
    item = track.add(80)
    original.decision = Decision.KEEP

    assert item.status == "Added"
    assert item.event.duration_ms is None
    assert track.count == 2
    assert track.rate == 40
    assert track.person.blink_count == 1
    assert track.person.blink_events[0] is original.event


def test_manual_add_requires_sample_and_distinct_frame(session):
    (track,) = session.tracks
    track.add(60)

    for index in (30, 34, 36, 59, 60, 61):
        with pytest.raises(ValueError, match="already covers"):
            track.add(index)
    with pytest.raises(ValueError, match="both eyes"):
        track.add(120)
    track.person.samples[15] = EyeSample(15, 0.3, False, (1, 1, 20, 20))
    with pytest.raises(ValueError, match="both eyes"):
        track.add(15)


def test_export_includes_exclusions_and_no_raw_image_data(session, tmp_path):
    (track,) = session.tracks
    track.items[0].decision = Decision.EXCLUDE
    track.items[0].advice = Advice("test-model", "Unclear", "Cut", ("obscured",) * 9)
    track.add(71)
    paths = [tmp_path / name for name in ("events.csv", "summary.csv")]

    session.export(paths[0], events=True)
    session.export(paths[1], events=False)

    with paths[0].open() as f:
        auto, manual = csv.DictReader(f)
    with paths[1].open() as f:
        (row,) = csv.DictReader(f)
    assert auto["Video Source"] == "'=name.mov"
    assert auto["Peak frame (0-based)"] == "33"
    assert auto["Counted"] == "0"
    assert auto["Duration (ms)"] == "200"
    assert auto["Suggestion"] == "Unclear"
    assert auto["Review model"] == "test-model"
    assert manual["Origin"] == "Manual"
    assert manual["Onset (s)"] == manual["End (s)"] == manual["Duration (ms)"] == ""
    assert manual["Counted"] == "1"
    assert row["Analyzable (s)"] == "3.000"
    assert row["Total Blinks"] == "1"
    assert row["Blinks/Min"] == "20.00"


def test_short_measurement_not_padded_by_low_quality_time(session):
    (track,) = session.tracks
    track.person.analyzable_duration = 0.4
    assert track.rate is None
    assert track.person.measured_seconds == 0.4
    assert track.person.blinks_per_minute == 0


def test_csv_export_cannot_overwrite_original_or_cached_video(session, tmp_path):
    original = tmp_path / "a.mov"
    original.write_bytes(b"video")
    session.videos[0].local_path = str(original)
    alias = tmp_path / "alias.csv"
    alias.hardlink_to(original)

    for destination in (original, alias):
        with pytest.raises(ValueError, match="CSV|csv"):
            session.export(destination, events=True)

    assert original.read_bytes() == b"video"


def test_selected_sequence_contains_eyes_not_surrounding_pixels(session):
    (track,) = session.tracks

    def get_frame(index):
        frame = np.zeros((48, 96, 3), np.uint8)
        frame[:] = (0, 0, 255)
        frame[10:26, 24:72] = (index, 210, 0)
        return frame

    seq = eye_sequence(track, track.items[0].event, get_frame)
    sheet = cv2.imdecode(np.frombuffer(seq.png, np.uint8), cv2.IMREAD_COLOR)

    assert len(seq.frames) == 9
    assert seq.frames == tuple(sorted(set(seq.frames)))
    assert {30, 33, 36} <= set(seq.frames)
    assert seq.frames[0] < 30 and seq.frames[-1] > 36
    assert sheet.shape == (312, 792, 3)
    assert not (sheet[:, :, 2] == 255).any()
    for i, index in enumerate(seq.frames):
        y, x = divmod(i, 3)
        assert sheet[y * 104 + 40, x * 264 + 120].tolist() == [index, 210, 0]


def test_no_contact_sheet_across_tracking_gap(session):
    (track,) = session.tracks
    track.person.samples.pop(31)
    with pytest.raises(ValueError, match="consecutive"):
        select_samples(track, track.items[0].event)


def test_invalid_crops_never_fall_back_to_a_full_frame(session):
    (track,) = session.tracks
    with pytest.raises(ValueError, match="outside"):
        eye_sequence(track, track.items[0].event, lambda i: np.zeros((10, 10, 3), np.uint8))


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com.attacker.example/video",
        "https://youtube.com@unrelated.example/video",
        "https://unrelated.example/?x=youtube.com",
        "file:///youtube.com/watch",
        "https://[",
        "ftp://youtu.be/1234",
        "https://youtu.be/",
    ],
)
def test_only_youtube_video_links_are_downloaded(url):
    assert not VideoSource(url).is_youtube


def test_browser_access_is_opt_in(monkeypatch):
    from blinkcounter.services.youtube import get_cookies_from_browser

    monkeypatch.delenv("BLINKCOUNTER_COOKIES_BROWSER", raising=False)
    assert get_cookies_from_browser() is None
    monkeypatch.setenv("BLINKCOUNTER_COOKIES_BROWSER", "Firefox")
    assert get_cookies_from_browser() == ("firefox",)


def test_flags_are_explanations_not_decisions(session):
    person = session.tracks[0].person
    person.blink_events = [
        BlinkEvent(0.5, "a", 0.05, 0.53, 0.57),
        BlinkEvent(1.0, "a", 0.12, 1.1, 1.2),
        BlinkEvent(2.0, "a", 0.05, 2.2, 2.5),
        BlinkEvent(3.0, "a", 0.05, 3.1, 3.2),
    ]
    person.samples.pop(91)

    (track,) = ReviewSession(session.videos[0]).tracks
    assert [i.flag for i in track.items] == ["Brief dip", "Shallow dip", "Slow return", "Frame gap"]
    assert track.flagged_indices() == [0, 1, 2, 3]
    assert track.count == 4
    track.items[1].decision = Decision.KEEP
    assert track.flagged_indices() == [0, 2, 3]
    assert track.count == 4
