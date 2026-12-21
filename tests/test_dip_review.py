"""Uncounted trace dips are navigation aids with explicit, reversible additions."""

import csv
from dataclasses import replace

import pytest

from blinkcounter.core.evidence import EyeSequence, select_samples
from blinkcounter.core.models import AnalysisResult, BlinkEvent, EyeSample, Person
from blinkcounter.core.review import Decision, ReviewSession
from blinkcounter.services.astra import Advice


@pytest.fixture
def session():
    samples = [EyeSample(i, 0.3, True, (4, 5, 84, 25)) for i in range(120)]
    for i in (2, 30, 31, 49, 50, 60, 64, 92, 118):
        samples[i] = replace(samples[i], ear=0.10)
    person = Person(
        "p",
        "Person A",
        blink_events=[BlinkEvent(0.9, "p", 0.1, 1.0, 1.1)],
        samples=samples,
        total_visible_duration=4,
        analyzable_duration=4,
    )
    return ReviewSession(AnalysisResult("clip.mov", 4, 30, 120, [person]))


def test_dips_have_visible_shoulders_and_never_change_the_measurement(session):
    (track,) = session.tracks
    before = track.minutes()
    track.items[0].decision = Decision.KEEP

    frames = track.dip_frames()
    item = track.inspect_frame(frames[0])

    # Ignore the ends, the detection, a plateau repeat and two close minima.
    assert frames == (49, 60, 92)
    assert item.event.peak == 49 / 30
    assert not item.counted and item.status == "Uncounted"
    assert item not in track.items
    assert track.export_items() == track.items
    assert track.minutes() == before
    assert track.count == track.person.blink_count == 1
    assert 49 in [s.frame for s in select_samples(track, item.event)]


@pytest.mark.parametrize("reason", ["cut", "lost", "rejected", "one-way"])
def test_no_dip_across_shots_gaps_or_a_downward_glance(session, reason):
    (track,) = session.tracks
    samples = track.person.samples
    if reason == "cut":
        track.video.scene_cuts = frozenset({92})
    elif reason == "lost":
        del samples[93]
    elif reason == "rejected":
        samples[91] = replace(samples[91], usable=False)
    else:
        for i in range(93, 109):
            samples[i] = replace(samples[i], ear=0.12)

    assert 92 not in track.dip_frames()


def test_inspection_works_without_a_hint_and_reuses_existing_events(session):
    (track,) = session.tracks
    track.person.samples[79] = replace(track.person.samples[79], usable=False)

    item = track.inspect_frame(80)

    assert 80 not in track.dip_frames()
    assert track.inspect_frame(80) is item
    assert not item.counted
    assert track.inspect_frame(30) is track.items[0]
    assert track.inspect_frame(35) is track.items[0]
    assert track.add(80) is track.inspect_frame(80)
    assert track.count == 2
    for frame in (79, 121):
        with pytest.raises(ValueError, match="both eyes"):
            track.inspect_frame(frame)


@pytest.mark.parametrize(("fps", "step"), [(14.99, 1), (30, 2), (60, 3)])
def test_dips_require_full_sampling(session, fps, step):
    (track,) = session.tracks
    track.video.fps = fps
    track.video.frame_step = step

    assert not track.dip_frames()


def test_model_advice_is_saved_once_and_only_transfers_to_an_exact_addition(session, tmp_path):
    (track,) = session.tracks
    item = track.inspect_frame(92)
    track.inspect_frame(60)
    item.advice = Advice("test-model", "Likely blink", "Reopens", ("open", "closed", "open"))
    item.reviewed_sequence = EyeSequence(b"private", (90, 92, 94))
    path = tmp_path / "events.csv"

    session.export(path, events=True)

    with path.open() as f:
        detected, trace = csv.DictReader(f)
    assert detected["Counted"] == "1"
    assert trace["Origin"] == "Trace" and trace["Decision"] == "Uncounted"
    assert trace["Counted"] == "0" and trace["Peak frame (0-based)"] == "92"
    assert trace["Reviewed frames (0-based)"] == "90 92 94"
    assert trace["Suggestion"] == "Likely blink" and "private" not in path.read_text()
    assert track.count == 1

    nearby = track.add(93)
    assert nearby.advice is None and 92 not in track.dip_frames()
    assert track.export_items() == [track.items[0], item, nearby]
    track.items.remove(nearby)
    added = track.add(92)
    assert added.advice is item.advice and added.reviewed_sequence is item.reviewed_sequence
    assert len(track.export_items()) == 2
    assert track.count == 2 and track.person.blink_count == 1
    assert track.minutes()[0].detected == 1
    assert 92 not in track.dip_frames()
    track.items.remove(added)
    assert track.inspect_frame(92) is item and not item.counted
