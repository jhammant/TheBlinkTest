"""Face identity continuity, cuts and benchmark accounting."""

import numpy as np
import pytest

from blinkcounter.core.face_tracker import FaceTracker, _TrackedFace
from blinkcounter.core.models import AnalysisResult, BlinkEvent, EyeSample, Person
from run_multi_dataset_validation import analyze_subject, match_blinks, rate_summary


def face(label, offset, frame):
    return Person(
        label,
        label,
        face_encoding=np.array([offset, 0.0]),
        first_seen_at=frame / 30,
        last_seen_at=(frame + 4) / 30,
        blink_events=[BlinkEvent(frame / 30, label, 0.14)],
        samples=[EyeSample(frame, 0.14, True, (20, 30, 80, 50))],
    )


def test_batch_rates_omit_unmeasurable_tracks_but_retain_measured_zero():
    from blinkcounter.core.batch_analyzer import BatchAnalyzer

    videos = []
    for name, seconds, step, count in [
        ("short", 0.8, 1, 1),
        ("slow", 12.0, 15, 0),
        ("still open", 10.0, 1, 0),
        ("one blink", 5.0, 1, 1),
    ]:
        person = face("A", 0, 0)
        person.analyzable_duration = seconds
        person.blink_events = person.blink_events[:count]
        videos.append(AnalysisResult(name, 12, 30, 360 // step, [person], frame_step=step))

    (match,) = BatchAnalyzer()._match_persons_across_videos(videos)

    assert match.per_video_rates == {"still open": 0.0, "one blink": 12.0}
    assert match.average_blinks_per_minute == pytest.approx(6.0)
    assert len(match.per_video_ids) == 4
    assert match.per_video_blink_counts["short"] == 1


def test_same_position_cannot_override_different_encoding():
    tracker = FaceTracker()
    tracker._tracked_faces = [_TrackedFace(face("A", 0, 0), None, None, (30, 40))]

    assert tracker._find_best_tracked_match(np.array([0.68, 0]), 30, 40, set()) is None
    assert tracker._find_best_tracked_match(np.array([0.1, 0]), 60, 55, set()) == 0
    assert tracker._find_best_tracked_match(np.array([0.1, 0]), 60, 55, {0}) is None
    tracker.scene_changed = True
    assert tracker._find_best_tracked_match(None, 30, 40, set()) is None


def test_empty_title_cards_get_periodic_searches_and_immediate_checks_on_change(monkeypatch):
    calls = []
    tracker = FaceTracker(detect_interval=5)
    monkeypatch.setattr(tracker, "_detection_pass", lambda *a: calls.append(a[-1]) or [])
    frame = np.zeros((96, 160, 3), np.uint8)

    for index in range(8):
        tracker.process_frame(frame, index)
    frame[50:60, 40:50] = 70
    tracker.process_frame(frame, 8)
    tracker.process_frame(frame, 9)
    tracker.reset()
    tracker.process_frame(frame, 10)

    assert calls == [0, 5, 8, 10]


def test_gradual_fade_is_compared_with_the_last_actual_search(monkeypatch):
    tracker = FaceTracker()
    calls = []
    monkeypatch.setattr(tracker, "_detection_pass", lambda *a: calls.append(a[-1]) or [])

    for index in range(7):
        tracker.process_frame(np.full((96, 160, 3), index * 2, np.uint8), index)

    assert calls == [0, 4]


def test_cut_between_detection_frames_forces_a_new_detection(monkeypatch):
    calls = []
    tracker = FaceTracker(detect_interval=10)
    tracker._tracked_faces = [_TrackedFace(face("A", 0, 0), None, None, (30, 40))]
    monkeypatch.setattr(tracker, "_detection_pass", lambda *a: calls.append("detect") or [])
    monkeypatch.setattr(tracker, "_tracking_pass", lambda *a: calls.append("track") or [])

    for frame, pixel in enumerate((40, 41, 119, 117)):
        tracker.process_frame(np.full((60, 80, 3), pixel, np.uint8), frame / 30)
    assert calls == ["detect", "track", "detect", "track"]
    tracker.reset()
    tracker.process_frame(np.zeros((60, 80, 3), np.uint8), 0)
    assert not tracker.scene_changed


def test_merge_transfers_events_and_samples_only_for_disjoint_tracks():
    tracker = FaceTracker()
    tracker._persons = [face("A", 0, 0), face("B", 0.3, 0), face("C", 0.15, 30)]

    first, second = tracker.get_persons()

    assert first.label == "A" and second.label == "B"
    assert [s.frame for s in first.samples] == [0, 30]
    assert [e.person_id for e in first.blink_events] == ["A", "A"]
    assert second.blink_count == 1


def test_validation_uses_actual_fps_and_counts_missed_tracks(monkeypatch):
    from blinkcounter.core.video_analyzer import VideoAnalyzer

    result = AnalysisResult("sample", 10, 25, 250, [face("A", 0, 120)])
    monkeypatch.setattr(VideoAnalyzer, "analyze", lambda *args: result)

    match = analyze_subject("sample", [100], tolerance=0.01)
    result.persons.clear()
    missed = analyze_subject("sample", [100], tolerance=0.01)

    assert (match["tp"], match["fp"], match["fn"]) == (1, 0, 0)
    assert (missed["tp"], missed["fp"], missed["fn"]) == (0, 0, 1)
    assert match["bpm_reference"] == missed["bpm_reference"] == 6
    assert match["bpm_detected"] is missed["bpm_detected"] is None


def test_validation_measures_rate_error_separately_from_event_matches(monkeypatch):
    from blinkcounter.core.video_analyzer import VideoAnalyzer

    person = face("A", 0, 120)
    person.analyzable_duration = 30.0
    result = AnalysisResult("sample", 60, 25, 1500, [person])
    monkeypatch.setattr(VideoAnalyzer, "analyze", lambda *args: result)

    measured = analyze_subject("sample", [100, 120, 132, 155])
    result.persons.clear()
    missing = analyze_subject("sample", [100])
    summary = rate_summary([measured, missing])

    assert measured["bpm_detected"] == 2
    assert measured["bpm_reference"] == 4
    assert missing["bpm_absolute_error"] is None
    assert summary == {"rates_available": 1, "bpm_mean_absolute_error": 2, "rates_within_two": 1}
    assert rate_summary([missing])["bpm_mean_absolute_error"] is None


def test_dataset_reports_complete_minutes_without_restarting_or_filling_gaps(monkeypatch, capsys):
    from blinkcounter.core.video_analyzer import VideoAnalyzer
    from run_multi_dataset_validation import run_dataset

    person = face("A", 0, 1800)
    person.samples = [EyeSample(i, 0.3, True, (20, 30, 80, 50)) for i in range(900, 3600)]
    person.analyzable_duration = 90
    videos = iter(
        [
            AnalysisResult("present", 121, 30, 3630, [person]),
            AnalysisResult("absent", 60, 30, 1800, []),
        ]
    )
    monkeypatch.setattr(VideoAnalyzer, "analyze", lambda *args: next(videos))

    subjects = [("one", "present", [1799, 1800, 3600]), ("two", "absent", [15])]
    result = run_dataset("test", subjects, 0.5)

    first, second = result["per_subject"][0]["minutes"]
    assert (first["analyzable_seconds"], second["analyzable_seconds"]) == (30, 60)
    assert (first["bpm_reference"], second["bpm_reference"]) == (1, 1)
    assert (first["bpm_detected"], second["bpm_detected"]) == (0, 1)
    assert result["per_subject"][1]["minutes"][0]["bpm_detected"] is None
    assert result["minute_summary"] == {
        "eligible": 3,
        "rates_available": 2,
        "bpm_mean_absolute_error": 0.5,
        "rates_within_two": 2,
    }
    output = capsys.readouterr().out
    assert "Rates available for 2/3 complete minutes" in output
    assert "2/2 measured rates within 2 blinks/min" in output


def test_first_reviewer_trace_reproduces_current_minute_rows():
    from types import SimpleNamespace

    from blinkcounter.core.review import ReviewTrack
    from run_multi_dataset_validation import score_minutes

    person = face("A", 0, 1800)
    person.samples = [EyeSample(i, 0.3, i % 3 != 0, (20, 30, 80, 50)) for i in range(1700, 2000)]
    video = AnalysisResult("clip", 3600 / 29.97, 29.97, 3600, [person])
    previous = SimpleNamespace(person=person)

    from_trace = score_minutes(video, previous, [1798, 1799])
    from_viewer = score_minutes(video, ReviewTrack(video, person), [1798, 1799])

    assert len(from_trace) == 2
    assert from_trace == from_viewer


def test_validation_runs_against_previous_detector_signature(monkeypatch):
    from types import SimpleNamespace

    from blinkcounter.core import video_analyzer

    person = SimpleNamespace(
        total_visible_duration=10.0, analyzable_duration=10.0, blinks_per_minute=0, blink_events=[]
    )

    class Previous:
        def __init__(self, use_cnn=False):
            assert not use_cnn

        def analyze(self, path, progress):
            return AnalysisResult(path, 10, 30, 300, [person])

    monkeypatch.setattr(video_analyzer, "VideoAnalyzer", Previous)

    result = analyze_subject("sample", [])

    assert result["bpm_detected"] == result["bpm_absolute_error"] == 0


def test_validation_stops_if_the_requested_classifier_fell_back(monkeypatch):
    from blinkcounter.core import video_analyzer

    result = AnalysisResult("clip", 1, 30, 30, [], detector="Standard")
    monkeypatch.setattr(video_analyzer.VideoAnalyzer, "analyze", lambda *args: result)

    with pytest.raises(RuntimeError, match="CNN validation requested but Standard ran"):
        analyze_subject("clip", [5], use_cnn=True)


def test_validation_never_labels_a_standard_run_as_cnn(tmp_path, monkeypatch, capsys):
    import sys
    from types import SimpleNamespace

    import run_multi_dataset_validation as validation
    from blinkcounter.core import eye_classifier

    previous = tmp_path / "scores.json"
    previous.write_text("previous report")
    monkeypatch.setattr(
        eye_classifier, "EyeStateClassifier", lambda: SimpleNamespace(is_available=False)
    )
    monkeypatch.setattr(sys, "argv", ["validate", "--use-cnn", "--output", str(previous)])

    with pytest.raises(SystemExit) as stopped:
        validation.main()

    assert stopped.value.code == 2
    assert "CNN validation requires" in capsys.readouterr().err
    assert previous.read_text() == "previous report"


def test_validation_reports_missing_model_and_preserves_previous_output(
    tmp_path, monkeypatch, capsys
):
    import sys

    import run_multi_dataset_validation as validation
    from blinkcounter.services import landmarker

    previous = tmp_path / "scores.json"
    previous.write_text("previous report")
    monkeypatch.setattr(landmarker, "has_mediapipe", lambda: True)
    monkeypatch.setattr(landmarker, "_CACHE", tmp_path / "absent")
    monkeypatch.setattr(landmarker, "_CHECKOUT", tmp_path / "absent")
    monkeypatch.setattr(sys, "argv", ["validate", "--detailed", "--output", str(previous)])

    with pytest.raises(SystemExit) as stopped:
        validation.main()

    assert stopped.value.code == 2
    assert "setup-detailed" in capsys.readouterr().err
    assert previous.read_text() == "previous report"


@pytest.mark.parametrize("start", [0, 166, 12748, 108000])
def test_validation_includes_exact_six_frame_boundary_in_both_directions(start):
    left, right = start / 30, (start + 6) / 30

    early = match_blinks([left], [right], 0.2)
    late = match_blinks([right], [left], 0.2)

    assert early["tp"] == late["tp"] == 1


def test_validation_only_allows_timestamp_roundoff():
    reference = 172 / 30

    outside = match_blinks([reference + 0.200000001], [reference], 0.2)
    strict = match_blinks([reference + 1e-15], [reference], 0)
    exact = match_blinks([reference], [reference], 0)

    assert outside["tp"] == strict["tp"] == 0
    assert exact["tp"] == 1


def test_validation_does_not_reward_duplicate_detections():
    result = match_blinks([1.05, 1.1, 4.0], [1.0, 6.0], 0.2)
    assert (result["tp"], result["fp"], result["fn"]) == (1, 2, 1)
    with pytest.raises(ValueError):
        match_blinks([], [], -1)


def test_ubfc_runner_forwards_requested_tolerance_and_counts_absent_faces(monkeypatch, tmp_path):
    import json
    import sys

    import run_ground_truth_validation as ubfc
    from blinkcounter.core.video_analyzer import VideoAnalyzer

    for name in ("a", "b"):
        (tmp_path / f"{name}_blink_groundtruth.txt").write_text("100\n")
        (tmp_path / f"{name}.avi").touch()

    def measurement(self, path, callback):
        persons = [face("a", 0, 129)] if path.endswith("a.avi") else []
        return AnalysisResult(path, 10, 30, 300, persons)

    monkeypatch.setattr(VideoAnalyzer, "analyze", measurement)
    monkeypatch.setattr(ubfc, "__file__", str(tmp_path / "validate.py"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate",
            "--annotation-dir",
            str(tmp_path),
            "--video-dir",
            str(tmp_path),
            "--tolerance",
            "0.01",
        ],
    )

    ubfc.main()

    report = json.loads((tmp_path / "ground_truth_results.json").read_text())
    assert (report["total_tp"], report["total_fp"], report["total_fn"]) == (0, 1, 2)
    assert report["tolerance_seconds"] == 0.01
    assert [row["name"] for row in report["per_subject"]] == ["a", "b"]
