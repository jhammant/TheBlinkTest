"""Synthetic checks for the post-detection comparison on edited clips."""

import json
import sys

import pytest

import run_mpeblink_validation as validation
from blinkcounter.core.models import AnalysisResult, BlinkEvent, EyeSample, Person

FPS = 25
LENGTH = 100


def track(label, centers, calls=(), rejected=()):
    samples = [
        EyeSample(i, 0.3, i not in rejected, (x - 10, 40, x + 10, 60))
        for i, x in enumerate(centers)
    ]
    return Person(
        label,
        label,
        samples=samples,
        blink_events=[BlinkEvent(i / FPS, label, 0.08) for i in calls],
        analyzable_duration=sum(s.usable for s in samples) / FPS,
    )


def analysis(*tracks):
    return AnalysisResult("synthetic.mp4", LENGTH / FPS, FPS, LENGTH, list(tracks))


def reference(left, intervals, visible=LENGTH, width=100):
    return {
        "bbox": [[left, 0, width, 100]] * visible + [None] * (LENGTH - visible),
        "blink": intervals,
    }


def test_first_twenty_and_unseen_samples_are_fixed_and_disjoint():
    previous = validation.test_ids_for("previous")
    unseen = validation.test_ids_for("unseen")

    assert previous == [
        5,
        13,
        14,
        18,
        19,
        28,
        34,
        39,
        50,
        56,
        60,
        61,
        68,
        71,
        101,
        112,
        115,
        129,
        131,
        134,
    ]
    assert len(unseen) == 115
    assert sorted(previous + unseen) == validation.test_ids_for("all") == list(range(1, 136))


def test_second_edition_keeps_relabelled_and_new_clips_separate():
    overlap = validation.test_ids_for("v2-overlap")
    added = validation.test_ids_for("v2-added")

    assert overlap == validation.test_ids_for("all")
    assert overlap + added == list(range(1, 213))
    assert set(overlap).isdisjoint(added)


@pytest.mark.parametrize("split, number", [("v2-overlap", 1), ("v2-added", 136)])
def test_second_edition_scores_only_the_new_annotation_file(tmp_path, monkeypatch, split, number):
    folder = tmp_path / str(number)
    folder.mkdir()
    (folder / "video.mp4").touch()
    (folder / "annotation.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(validation, "test_ids_for", lambda split: [number])
    seen = []

    class Detector:
        def analyze(self, path):
            seen.append(path)
            return analysis(track("A", [50] * LENGTH, [18]))

    monkeypatch.setattr("blinkcounter.core.video_analyzer.VideoAnalyzer", Detector)
    with pytest.raises(FileNotFoundError, match="annotation_WFLW.json"):
        validation.evaluate(tmp_path, split, False)
    assert not seen
    person = reference(0, [[19, 21, 0]])
    person["landmark_WFLW"] = ["unused"] * LENGTH
    data = dict(length=LENGTH, person0=person)
    (folder / "annotation_WFLW.json").write_text(json.dumps(data), encoding="utf-8")

    report = validation.evaluate(tmp_path, split, False)

    assert seen == [str(folder / "video.mp4")]
    assert report["split"] == split
    assert report["events"][500]["tp"] == 1
    assert "landmark_WFLW" not in json.dumps(report)


def test_overlap_uses_normalized_centers_and_splits_calls_by_owner():
    # x=100 is closer to the narrow box center in pixels, but nearer the
    # wide box center relative to face width. The last sample is outside both.
    video = analysis(track("A", [100] * 50 + [93] * 49 + [700], [15, 60, 99]))
    annotation = dict(
        length=LENGTH,
        person0=reference(0, [[20, 20]], width=220),
        person1=reference(73, [[60, 60]], width=40),
    )

    result = validation.score_video(video, annotation)

    assert result["events"][200]["tp"] == 2
    assert result["events"][200]["fp"] == 1
    assert all(row["bpm_detected"] is None for row in result["rates"])


def test_longest_eligible_track_and_only_usable_votes_for_rate():
    first = track("short", [50] * 30, [10])
    second = track("longer", [50] * 45 + [200] * 55, [10, 23], rejected=range(45, 100))
    annotation = dict(length=LENGTH, person0=reference(0, [[9, 11]], visible=50))

    result = validation.score_video(analysis(first, second), annotation)

    assert result["events"][500]["tp"] == 1
    assert result["events"][500]["fp"] == 2
    (row,) = result["rates"]
    assert row["assigned"] == "longer"
    assert row["bpm_reference"] == 30
    assert row["bpm_detected"] == pytest.approx(120 / (45 / FPS))


def test_missing_rejected_invalid_and_unmeasurable_are_distinct():
    video = analysis(track("A", [50] * 20, [0], rejected=[19]))
    annotation = dict(
        length=LENGTH,
        person0=reference(0, [[5, 6], [19, 19], [50, 52], [-1, 9], [77, 100]]),
        person1=reference(150, [[70, 71]]),
    )

    result = validation.score_video(video, annotation)

    assert result["invalid_intervals"] == 2
    assert result["events"][500] == dict(
        tp=1, fp=0, fn=3, missed_without_sample=2, missed_without_usable_sample=3
    )
    # [5,6] rounds to frame 6, just beyond 200 ms from frame 0.
    assert result["events"][200]["tp"] == 0
    assert [r["assigned"] for r in result["rates"]] == ["A", None]
    assert all(r["bpm_absolute_error"] is None for r in result["rates"])


def test_complete_minutes_use_one_assigned_track_and_keep_missing_rates():
    length = 125 * FPS
    # Most of this person's usable samples belong to person0. Keep that
    # assignment even though another face is present near the end.
    samples = [50] * (90 * FPS) + [200] * (35 * FPS)
    person = track("A", samples, [1499, 1500, 3000], rejected=range(30 * FPS))
    video = AnalysisResult("clip", 125, FPS, length, [person])
    annotation = dict(
        length=length,
        person0=dict(
            bbox=[[0, 0, 100, 100]] * (90 * FPS) + [None] * (35 * FPS),
            blink=[[1499, 1499], [1500, 1500], [2000, 2000]],
        ),
        person1=dict(bbox=[None] * (90 * FPS) + [[150, 0, 100, 100]] * (35 * FPS), blink=[]),
    )

    result = validation.score_video(video, annotation)

    first, second, missing = result["minutes"]
    assert first["assigned"] == second["assigned"] == "A"
    assert (first["start_s"], second["start_s"], missing["start_s"]) == (0, 60, 60)
    assert (first["gt_count"], second["gt_count"]) == (1, 2)
    assert (first["det_count"], second["det_count"]) == (1, 1)
    assert (first["bpm_detected"], second["bpm_detected"]) == (2, 1)
    assert (first["bpm_reference"], second["bpm_reference"]) == (1, 4)
    assert missing["track"] == "person1" and missing["bpm_reference"] == 0
    assert missing["bpm_detected"] is missing["bpm_absolute_error"] is None


def test_intervals_with_the_same_center_still_have_distinct_sample_windows():
    # MPEblink 2.0 has both nested intervals and repeated rows. Preserve each
    # annotation and use file order for ties, even when no event is detected.
    video = analysis(track("A", [50] * 11))
    data = dict(length=LENGTH, person0=reference(0, [[10, 19], [14, 16]]))

    result = validation.score_video(video, data)

    assert result["rates"][0]["gt_count"] == 2
    assert result["events"][500]["fn"] == 2
    assert result["events"][500]["missed_without_sample"] == 1


def test_reference_visibility_splits_a_frame_at_fractional_minute_boundary():
    fps = 29.97
    length = 3600
    video = AnalysisResult("clip", length / fps, fps, length)
    boxes = [None] * 1740 + [[0, 0, 100, 100]] * 120 + [None] * 1740
    # The second annotation has less than one second of boxes in either minute.
    brief = [None] * 1790 + [[150, 0, 100, 100]] * 20 + [None] * 1790
    annotation = dict(
        length=length,
        person0=dict(bbox=boxes, blink=[[1798, 1798], [1799, 1799]]),
        person1=dict(bbox=brief, blink=[]),
    )

    first, second = validation.score_video(video, annotation)["minutes"]

    assert first["visible_seconds"] == pytest.approx((fps * 60 - 1740) / fps)
    assert second["visible_seconds"] == pytest.approx((1860 - fps * 60) / fps)
    assert first["gt_count"] == second["gt_count"] == 1
    assert first["bpm_detected"] is second["bpm_detected"] is None


def test_incomplete_recordings_rejected_before_scoring():
    with pytest.raises(ValueError, match="full sampling"):
        validation.score_video(analysis(), {"length": LENGTH + 1})
    with pytest.raises(ValueError, match="boxes for person0"):
        validation.score_video(analysis(), {"length": LENGTH, "person0": {"bbox": []}})


def test_incomplete_split_does_not_start_a_partial_benchmark(tmp_path):
    with pytest.raises(FileNotFoundError, match="video.mp4"):
        validation.evaluate(tmp_path, "all", False)


def test_cli_aggregates_empty_and_measured_clips_without_exporting_boxes(tmp_path, monkeypatch):
    monkeypatch.setattr(validation, "TEST_IDS", (1, 2))
    for number in ("1", "2"):
        folder = tmp_path / number
        folder.mkdir()
        (folder / "video.mp4").touch()
        data = dict(length=LENGTH, person0=reference(0, [[19, 21]]))
        (folder / "annotation.json").write_text(json.dumps(data))
    answers = iter([analysis(track("A", [50] * LENGTH, [18])), analysis()])

    class Detector:
        def __init__(self, detailed):
            assert detailed

        def analyze(self, path):
            assert path.endswith("video.mp4")
            return next(answers)

    monkeypatch.setattr("blinkcounter.core.video_analyzer.VideoAnalyzer", Detector)
    output = tmp_path / "comparison.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--test-dir",
            str(tmp_path),
            "--split",
            "all",
            "--detailed",
            "--output",
            str(output),
        ],
    )

    validation.main()

    report = json.loads(output.read_text())
    assert report["tracks"] == 2 and report["rates_available"] == 1
    assert report["bpm_mean_absolute_error"] == 0
    assert report["events"]["500"]["f1"] == pytest.approx(2 / 3)
    assert "bbox" not in output.read_text()
    with pytest.raises(SystemExit):
        validation.main()
    assert json.loads(output.read_text()) == report
