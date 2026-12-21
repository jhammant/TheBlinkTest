"""Regression tests for closure timing, quality and the streaming analyzer."""

import math
from concurrent.futures import CancelledError

import cv2
import numpy as np
import pytest

from blinkcounter.core.blink_detector import BlinkStateMachine, bright_eye_patches
from blinkcounter.core.models import Person
from blinkcounter.core.video_analyzer import VideoAnalyzer


def detect(sequence, fps=30):
    machine = BlinkStateMachine("track")
    events = []
    for index, ear in enumerate(sequence):
        event = machine.update(ear, index / fps)
        if event:
            events.append(event)
    return events


@pytest.mark.parametrize("fps", [15, 24, 30, 60, 120])
def test_event_times_are_in_source_seconds(fps):
    length = round(0.2 * fps)
    sequence = [0.32] * fps + [0.12] * length + [0.31]

    (event,) = detect(sequence, fps)

    assert event.timestamp == event.peak == 1
    assert event.end_timestamp == pytest.approx(1 + length / fps)
    assert event.duration_ms == round(1000 * length / fps)


def test_no_double_count_when_reopening_flutters():
    # 0.23 crosses the closing threshold but has not recovered to 82% of 0.30.
    sequence = [0.30] * 20 + [0.13, 0.11, 0.23, 0.12, 0.16, 0.30]

    (event,) = detect(sequence)

    assert event.ear_value == 0.11
    assert event.peak == pytest.approx(21 / 30)
    assert event.duration_ms == 167


def test_distinct_rapid_blinks_are_not_treated_as_landmark_noise():
    events = detect(([0.31] * 7 + [0.08] * 3 + [0.32]) * 8)
    assert len(events) == 8


def test_slow_recovery_and_sustained_closure_are_different():
    assert len(detect([0.30] * 15 + [0.11] * 17 + [0.27])) == 1
    assert not detect([0.30] * 15 + [0.11] * 25 + [0.27])


@pytest.mark.parametrize("bad", [math.nan, 0, -1])
def test_invalid_measurement_ends_cycle(bad):
    assert not detect([0.30] * 10 + [0.11, 0.10, bad, 0.31])


def test_cannot_complete_recovery_across_gap():
    machine = BlinkStateMachine("track")
    for i, ear in enumerate([0.30, 0.13, 0.13]):
        machine.update(ear, i / 30)
    assert machine.update(0.31, 0.35) is None


def test_closed_at_start_is_not_a_blink():
    assert not detect([0.10] * 5 + [0.30] * 10)


@pytest.mark.parametrize("span", [80, 240])
def test_head_motion_is_scaled_by_face_size(span):
    def result(low):
        machine = BlinkStateMachine("track")
        for i, ear in enumerate([0.3, low, low, 0.3]):
            nose = np.array([0, 0 if i < 3 else span * 0.16])
            event = machine.update(ear, i / 30, nose_tip=nose, eye_span=span)
        return event

    assert result(0.11) is not None
    assert result(0.20) is None


def test_cnn_contradiction_still_matters_if_reopening_frame_not_classified():
    machine = BlinkStateMachine("track")
    for i, ear in enumerate([0.30, 0.10, 0.10, 0.30]):
        event = machine.update(ear, i / 30, cnn_closed_prob=0.1 if ear < 0.2 else None)
    assert event is None


def landmarks(ear):
    def eye(x):
        return np.array(
            [
                [x, 30],
                [x + 3, 30 - 5 * ear],
                [x + 7, 30 - 5 * ear],
                [x + 10, 30],
                [x + 7, 30 + 5 * ear],
                [x + 3, 30 + 5 * ear],
            ]
        )

    points = np.zeros((68, 2))
    points[36:42], points[42:48] = eye(20), eye(50)
    points[27], points[30], points[8] = (40, 28), (40, 40), (40, 60)
    return points


@pytest.fixture
def clip(tmp_path):
    # Actual OpenCV encoding and decoding. Replace only the face landmarks.
    path = str(tmp_path / "video.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (80, 64))
    assert writer.isOpened()
    for i in range(121):
        writer.write(np.full((64, 80, 3), i, np.uint8))
    writer.release()
    return path


class Tracker:
    scene_changed = False

    def __init__(self, detect_interval):
        self.person = Person("id", "Track A")

    def process_frame(self, frame, timestamp):
        index = round(timestamp * 30)
        if 60 <= index < 75:
            return []
        points = landmarks(0.11 if 30 <= index < 35 else 0.31)
        eyes = points[36:48].reshape(2, 6, 2)
        return [(self.person, eyes, points)]

    def get_persons(self):
        return [self.person]


@pytest.fixture
def tracked(monkeypatch):
    monkeypatch.setattr("blinkcounter.core.face_tracker.FaceTracker", Tracker)


def test_decoder_counts_only_visible_frames_and_reports_original_time(clip, tracked):
    progress = []

    result = VideoAnalyzer(frame_skip=2).analyze(clip, lambda p, message: progress.append(p))

    assert result.frames_processed == 61
    assert len(result.frame_checksums) == 121  # Playback includes skipped frames.
    assert result.frame_step == 2 and result.sample_fps == 15
    assert result.duration_seconds == pytest.approx(121 / 30)
    (person,) = result.persons
    assert person.blink_count == 1
    assert person.blink_events[0].timestamp == 1.0
    assert person.measured_seconds == pytest.approx(105 / 30)
    assert person.total_visible_duration == person.measured_seconds
    assert progress == sorted(progress)
    assert progress[-1] == 1
    assert progress[-2] > 0.9
    assert not result.irregular_timing


@pytest.mark.parametrize("timing", ["drift", "offset", "missing", "single_outlier"])
def test_decoder_compares_frame_clock_to_available_timestamps(clip, tracked, monkeypatch, timing):
    cap = cv2.VideoCapture(clip)

    class Decoder:
        isOpened = cap.isOpened
        release = cap.release
        read = cap.read

        @staticmethod
        def get(key):
            if key != cv2.CAP_PROP_POS_MSEC:
                return cap.get(key)
            frame = cap.get(cv2.CAP_PROP_POS_FRAMES) - 1
            if timing == "missing" or frame == 120:
                return 0.0
            delay = timing == "drift" and frame >= 60 or timing == "single_outlier" and frame == 60
            return 500 + frame * 1000 / 30 + (200 if delay else 0)

    monkeypatch.setattr(cv2, "VideoCapture", lambda _: Decoder())

    result = VideoAnalyzer(frame_skip=2).analyze(clip)

    assert result.irregular_timing == (timing == "drift")
    assert result.duration_seconds == pytest.approx(121 / 30)
    assert result.persons[0].blink_count == 1


def test_highlights_need_large_patches_over_both_eyes():
    frame = np.full((60, 120, 3), 100, np.uint8)
    box = (10, 10, 110, 50)
    assert not bright_eye_patches(frame, box)
    frame[25:35, 26:38] = 255
    frame[30, 88] = 255
    assert not bright_eye_patches(frame, box)
    frame[25:35, 82:94] = 255
    assert bright_eye_patches(frame, box)
    frame[:] = 255
    assert not bright_eye_patches(frame, box)
    assert not bright_eye_patches(frame, (1, 1, 1, 4))


def test_strict_gate_applies_to_events_as_well_as_rate(clip, tracked, monkeypatch):
    monkeypatch.setattr("blinkcounter.core.video_analyzer.EyeStateClassifier", lambda: None)
    monkeypatch.setattr(
        "blinkcounter.core.video_analyzer.calculate_detection_quality",
        lambda left, *args: 0.28 if left < 0.2 else 1.0,
    )

    strict = VideoAnalyzer(high_confidence=True).analyze(clip).persons[0]
    normal = VideoAnalyzer().analyze(clip).persons[0]

    assert normal.blink_count == 1
    assert strict.blink_count == 0
    assert normal.measured_seconds - strict.measured_seconds == pytest.approx(5 / 30)


@pytest.mark.parametrize(
    ("available", "name"), [(False, "High confidence"), (True, "High confidence + CNN")]
)
def test_strict_result_identifies_the_loaded_classifier(clip, tracked, monkeypatch, available, name):
    class Classifier:
        is_available = available

        @staticmethod
        def predict(crop):
            assert available
            return 0.95

    monkeypatch.setattr("blinkcounter.core.video_analyzer.EyeStateClassifier", Classifier)

    result = VideoAnalyzer(high_confidence=True).analyze(clip)

    assert result.detector == name


def test_context_pass_stays_inside_the_scene_and_respects_classifier(clip, tracked, monkeypatch):
    class OpenEyes:
        is_available = True

        @staticmethod
        def predict(crop):
            return 0.05

    cut = None

    def process(self, frame, timestamp):
        index = round(timestamp * 30)
        self.scene_changed = index == cut
        ear = 0.18 if index < 60 or 85 <= index < 89 else 0.32
        points = landmarks(ear)
        return [(self.person, points[36:48].reshape(2, 6, 2), points)]

    monkeypatch.setattr(Tracker, "process_frame", process)
    monkeypatch.setattr("blinkcounter.core.video_analyzer.EyeStateClassifier", OpenEyes)

    normal = VideoAnalyzer().analyze(clip).persons[0]
    with_cnn = VideoAnalyzer(use_cnn=True).analyze(clip).persons[0]
    cut = 87
    edited = VideoAnalyzer().analyze(clip).persons[0]

    assert normal.blink_count == 1
    assert normal.blink_events[0].timestamp == pytest.approx(85 / 30)
    assert with_cnn.blink_count == edited.blink_count == 0


def test_tiny_eyes_are_visible_but_do_not_supply_a_rate(clip, tracked, monkeypatch):
    def distant(self, frame, timestamp):
        points = landmarks(0.12 if 1 < timestamp < 1.2 else 0.30) * 0.5
        return [(self.person, points[36:48].reshape(2, 6, 2), points)]

    monkeypatch.setattr(Tracker, "process_frame", distant)

    (person,) = VideoAnalyzer().analyze(clip).persons

    assert person.total_visible_duration == pytest.approx(121 / 30)
    assert person.measured_seconds == 0
    assert person.blink_count == 0


def test_hide_only_short_empty_fragments_when_longer_track_exists(clip, tracked, monkeypatch):
    from blinkcounter.core.models import BlinkEvent, EyeSample

    short = Person("fragment", "Fragment", samples=[EyeSample(1, 0.25, True, (0, 0, 60, 20))])
    useful = Person(
        "short", "Short", samples=short.samples, blink_events=[BlinkEvent(0, "short", 0.10)]
    )

    monkeypatch.setattr(Tracker, "get_persons", lambda self: [self.person, short, useful])
    result = VideoAnalyzer().analyze(clip)
    assert [person.id for person in result.persons] == ["id", "short"]

    monkeypatch.setattr(Tracker, "get_persons", lambda self: [short])
    assert VideoAnalyzer().analyze(clip).persons == [short]


def test_worker_can_cancel_and_propagate_tracker_errors(clip, tracked, monkeypatch):
    with pytest.raises(CancelledError):
        VideoAnalyzer().analyze(clip, cancelled=lambda: True)

    def broken(*args):
        raise ValueError("tracking failed")

    monkeypatch.setattr(Tracker, "process_frame", broken)
    with pytest.raises(ValueError, match="tracking failed"):
        VideoAnalyzer().analyze(clip)


@pytest.mark.parametrize("cancel", [True, False])
def test_detailed_worker_releases_model_and_video_on_interruption(
    clip, tracked, monkeypatch, cancel
):
    cap = cv2.VideoCapture(clip)
    calls = []

    class Model:
        def measure(self, *args):
            calls.append("measure")
            if not cancel:
                raise RuntimeError("inference failed")

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(cv2, "VideoCapture", lambda path: cap)
    monkeypatch.setattr("blinkcounter.core.video_analyzer.DetailedDetector", Model)

    with pytest.raises(CancelledError if cancel else RuntimeError):
        VideoAnalyzer(detailed=True).analyze(clip, cancelled=lambda: bool(calls))

    assert calls == ["measure", "closed"]
    assert not cap.isOpened()


def test_batch_progress_and_cached_paths(clip, tracked, monkeypatch):
    from blinkcounter.core.batch_analyzer import BatchAnalyzer

    url = "https://youtu.be/abc123"
    progress = []

    def download(_, progress_callback):
        progress_callback(0.4, "downloading")
        return clip

    monkeypatch.setattr("blinkcounter.core.batch_analyzer.download_video", download)
    batch = BatchAnalyzer().analyze([clip, url], lambda p, msg: progress.append(p))

    assert progress == sorted(progress)
    assert progress[-1] == 1.0
    assert batch.video_results[1].video_source == url
    assert batch.video_results[1].local_path == clip
    assert [r.persons[0].blink_count for r in batch.video_results] == [1, 1]
