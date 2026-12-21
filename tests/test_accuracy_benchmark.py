"""Comprehensive blink detection accuracy benchmark.

Optional local smoke tests. Set BLINKCOUNTER_TEST_DIR to the directory of clips.
The screen counter is another algorithm, not a human annotation.
Use: python -m pytest tests/test_accuracy_benchmark.py -v -s
"""

import os
import tempfile
import time
from contextlib import ExitStack

import cv2
import pytest

from blinkcounter.core.video_analyzer import VideoAnalyzer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TEST_DIR = os.environ.get("BLINKCOUNTER_TEST_DIR", "/tmp/blinkcounter_test")
MAX_DURATION_SECONDS = 180  # trim videos longer than 3 minutes

# Test video paths — these are local files, not included in the repo.
# Download your own test videos and place them here, or skip these tests.
VIDEO_GROUND_TRUTH = os.path.join(TEST_DIR, "Eye Blink Rate Counter.mp4")
VIDEO_ZERO_BLINKS = os.path.join(
    TEST_DIR, "zero_blinks_challenge.mp4"
)
VIDEO_HEAD_MOVEMENT = os.path.join(TEST_DIR, "head_movement_test.mp4")
VIDEO_SINGLE_PERSON = os.path.join(TEST_DIR, "single_person_presentation.mp4")
VIDEO_INTERVIEW = os.path.join(TEST_DIR, "interview_multi_person.mp4")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def trim_video_if_needed(video_path: str, max_seconds: float, directory: str) -> str:
    """Keep short clips intact. Write any temporary excerpt into the caller's directory."""
    with ExitStack() as resources:
        cap = cv2.VideoCapture(video_path)
        resources.callback(cap.release)
        if not cap.isOpened():
            raise ValueError(f"Could not open benchmark video {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= max_seconds * fps:
            return video_path

        tmp_path = os.path.join(directory, "excerpt.mp4")
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        writer = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        resources.callback(writer.release)
        if not writer.isOpened():
            raise OSError(f"Could not create benchmark excerpt at {tmp_path}")
        for index in range(int(max_seconds * fps)):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Could not decode frame {index} of {video_path}")
            writer.write(frame)
        return tmp_path


def get_primary_person(result):
    """Return the person with the longest visible duration."""
    if not result.persons:
        return None
    return max(result.persons, key=lambda p: p.total_visible_duration)


def run_analysis(analyzer, video_path, label):
    """Analyze a video, trimming if necessary, and print diagnostics.

    Returns ``(result, elapsed_seconds)``.
    """
    print(f"\n{'=' * 70}")
    print(f"Analyzing: {label}")
    print(f"  File: {video_path}")

    with tempfile.TemporaryDirectory() as directory:
        effective_path = trim_video_if_needed(video_path, MAX_DURATION_SECONDS, directory)
        t0 = time.perf_counter()
        result = analyzer.analyze(effective_path)
        elapsed = time.perf_counter() - t0

    print(f"  Duration: {result.duration_seconds:.1f}s | FPS: {result.fps:.1f}")
    throughput = result.frames_processed / elapsed if elapsed > 0 else 0
    print(f"  Processing time: {elapsed:.1f}s | Throughput: {throughput:.1f} fps")
    print(f"  Persons detected: {result.person_count}")

    for p in result.persons:
        vis = p.total_visible_duration
        if vis < 5.0:
            print(f"    {p.label}: visible {vis:.1f}s (<5s, skipped)")
            continue
        print(
            f"    {p.label}: {p.blink_count} blinks in {vis:.1f}s "
            f"= {p.blinks_per_minute:.1f} bpm [{p.classification.value}]"
        )

    return result, elapsed


def test_failed_validation_cleans_up_excerpt(tmp_path, monkeypatch):
    from unittest.mock import Mock

    source = tmp_path / "long.mp4"
    source.touch()
    cap = Mock()
    cap.get.side_effect = {
        cv2.CAP_PROP_FPS: 1,
        cv2.CAP_PROP_FRAME_COUNT: 181,
        cv2.CAP_PROP_FRAME_WIDTH: 16,
        cv2.CAP_PROP_FRAME_HEIGHT: 16,
    }.__getitem__
    cap.read.return_value = True, object()
    writer = Mock()
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: cap)
    monkeypatch.setattr(cv2, "VideoWriter", lambda *args: writer)
    failing = Mock()
    failing.analyze.side_effect = ValueError("bad frame")

    with pytest.raises(ValueError, match="bad frame"):
        run_analysis(failing, str(source), "long")

    cap.release.assert_called_once()
    writer.release.assert_called_once()
    assert writer.write.call_count == 180
    assert source.exists()
    assert not os.path.exists(os.path.dirname(failing.analyze.call_args.args[0]))


# ---------------------------------------------------------------------------
# Module-scoped fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def analyzer():
    """Shared VideoAnalyzer instance (expensive to initialise)."""
    return VideoAnalyzer()


# Cache analysis results so the summary test can reuse them without re-running
_cached_results: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------


class TestBlinkAccuracy:
    """Blink detection accuracy tests against known videos."""

    # -- Eye Blink Rate Counter (screen increments) ---------

    @pytest.mark.skipif(
        not os.path.exists(VIDEO_GROUND_TRUTH),
        reason=f"Video not found: {VIDEO_GROUND_TRUTH}",
    )
    def test_ground_truth_accuracy(self, analyzer):
        """The screen recording should yield a nontrivial count.

        Current detector under-counts due to strict quality filtering.
        We assert a minimum detection floor and track for improvement.
        """
        result, elapsed = run_analysis(
            analyzer, VIDEO_GROUND_TRUTH, "Reference - Eye Blink Rate Counter"
        )
        primary = get_primary_person(result)

        assert primary is not None, "No person detected in ground truth video"
        assert primary.total_visible_duration >= 5.0, (
            f"Primary person only visible {primary.total_visible_duration:.1f}s"
        )

        blinks = primary.blink_count
        rate = primary.blinks_per_minute
        print(f"\n  >> Ground truth: {blinks} blinks, {rate:.1f} bpm")
        print("  >> Reference counter showed 27 increments")

        _cached_results["ground_truth"] = {
            "video": "Eye Blink Rate Counter",
            "blinks": blinks,
            "bpm": rate,
            "classification": primary.classification.value,
            "visible_s": primary.total_visible_duration,
            "time_s": elapsed,
        }

        # Current baseline: ~6 blinks detected out of 25-27 actual.
        # Assert a regression floor; raise as detection improves.
        assert 3 <= blinks <= 30, (
            f"Expected 3-30 blinks, got {blinks}"
        )

    # -- Zero Blinks: expect 0 blinks (no false positives) --------------------

    @pytest.mark.skipif(
        not os.path.exists(VIDEO_ZERO_BLINKS),
        reason=f"Video not found: {VIDEO_ZERO_BLINKS}",
    )
    def test_zero_blink_no_false_positives(self, analyzer):
        """Zero-blink challenge should detect 0 blinks."""
        result, elapsed = run_analysis(
            analyzer, VIDEO_ZERO_BLINKS, "Zero Blinks - No Blinking Challenge"
        )
        primary = get_primary_person(result)

        assert primary is not None, "No person detected in challenge video"
        assert primary.measured_seconds >= 5, "Too little usable time to check for false positives"
        blinks = primary.blink_count
        rate = primary.blinks_per_minute
        print(f"\n  >> Zero Blinks: {blinks} blinks, {rate:.1f} bpm")

        _cached_results["zero_blinks"] = {
            "video": "Zero Blinks Subject",
            "blinks": blinks,
            "bpm": rate,
            "classification": primary.classification.value,
            "visible_s": primary.total_visible_duration,
            "time_s": elapsed,
        }

        assert blinks == 0, (
            f"Expected 0 blinks (false positives), got {blinks}"
        )

    # -- Head Movement: false-positive reduction target (< 40/min) ------------------

    @pytest.mark.skipif(
        not os.path.exists(VIDEO_HEAD_MOVEMENT),
        reason=f"Video not found: {VIDEO_HEAD_MOVEMENT}",
    )
    def test_head_movement_false_positive_reduction(self, analyzer):
        """Head movement video blink rate should be < 40/min (was 79, targeting reduction)."""
        result, elapsed = run_analysis(
            analyzer, VIDEO_HEAD_MOVEMENT, "Head Movement - False Positive Test"
        )
        primary = get_primary_person(result)

        assert primary is not None, "No person detected in head movement video"

        blinks = primary.blink_count
        rate = primary.blinks_per_minute
        print(f"\n  >> Head Movement: {blinks} blinks, {rate:.1f} bpm")

        _cached_results["head_movement"] = {
            "video": "Head Movement Subject",
            "blinks": blinks,
            "bpm": rate,
            "classification": primary.classification.value,
            "visible_s": primary.total_visible_duration,
            "time_s": elapsed,
        }

        assert rate < 40.0, (
            f"Expected blink rate < 40/min, got {rate:.1f}/min"
        )

    # -- Single Person: exactly 1 person, reasonable rate ---------------------

    @pytest.mark.skipif(
        not os.path.exists(VIDEO_SINGLE_PERSON),
        reason=f"Video not found: {VIDEO_SINGLE_PERSON}",
    )
    def test_person_identification(self, analyzer):
        """single person video should detect exactly 1 person with reasonable blink rate.

        Current detector under-counts; baseline is ~4.5 bpm over 3 min.
        We assert person identification (1 person) and a minimum detection floor.
        """
        result, elapsed = run_analysis(
            analyzer, VIDEO_SINGLE_PERSON, "Single Person - Presentation"
        )

        # Only count persons with meaningful visibility (>5s)
        significant_persons = [
            p for p in result.persons if p.total_visible_duration >= 5.0
        ]
        assert len(significant_persons) == 1, (
            f"Expected 1 person (>5s visibility), got {len(significant_persons)}"
        )

        primary = significant_persons[0]
        rate = primary.blinks_per_minute
        blinks = primary.blink_count
        print(f"\n  >> Single Person: {blinks} blinks, {rate:.1f} bpm")

        _cached_results["person_id"] = {
            "video": "Single Person - Presentation",
            "blinks": blinks,
            "bpm": rate,
            "classification": primary.classification.value,
            "visible_s": primary.total_visible_duration,
            "time_s": elapsed,
        }

        # Current baseline: ~4.5 bpm (under-counting). Assert floor and ceiling.
        # Raise lower bound as detection improves toward real 10-30 bpm range.
        assert 2 <= rate <= 30, (
            f"Expected blink rate 2-30/min, got {rate:.1f}/min"
        )

    # -- Interview: blinks detected (> 0, > 3/min) ----------------------------

    @pytest.mark.skipif(
        not os.path.exists(VIDEO_INTERVIEW),
        reason=f"Video not found: {VIDEO_INTERVIEW}",
    )
    def test_interview_detection(self, analyzer):
        """interview video should detect > 0 blinks at > 3/min."""
        result, elapsed = run_analysis(
            analyzer, VIDEO_INTERVIEW, "Interview - Multi-Person"
        )
        primary = get_primary_person(result)

        assert primary is not None, "No person detected in interview video"
        assert primary.total_visible_duration >= 5.0, (
            f"Primary person only visible {primary.total_visible_duration:.1f}s"
        )

        blinks = primary.blink_count
        rate = primary.blinks_per_minute
        print(f"\n  >> Interview: {blinks} blinks, {rate:.1f} bpm")

        _cached_results["interview"] = {
            "video": "Interview - Multi-Person",
            "blinks": blinks,
            "bpm": rate,
            "classification": primary.classification.value,
            "visible_s": primary.total_visible_duration,
            "time_s": elapsed,
        }

        assert blinks > 0, "Expected at least 1 blink detected"
        assert rate > 3.0, (
            f"Expected blink rate > 3/min, got {rate:.1f}/min"
        )

    # -- Summary table ------------------------------------------------------

    def test_benchmark_summary(self, analyzer):
        """Print a formatted summary table of all benchmark results."""
        # Run any videos not already cached (in case individual tests were skipped)
        videos = {
            "ground_truth": (VIDEO_GROUND_TRUTH, "Eye Blink Rate Counter"),
            "zero_blinks": (VIDEO_ZERO_BLINKS, "Zero Blinks Subject"),
            "head_movement": (VIDEO_HEAD_MOVEMENT, "Head Movement Subject"),
            "person_id": (VIDEO_SINGLE_PERSON, "Single Person - Presentation"),
            "interview": (VIDEO_INTERVIEW, "Interview - Multi-Person"),
        }

        for key, (path, label) in videos.items():
            if key not in _cached_results and os.path.exists(path):
                result, elapsed = run_analysis(analyzer, path, label)
                primary = get_primary_person(result)
                if primary and primary.total_visible_duration >= 5.0:
                    _cached_results[key] = {
                        "video": label,
                        "blinks": primary.blink_count,
                        "bpm": primary.blinks_per_minute,
                        "classification": primary.classification.value,
                        "visible_s": primary.total_visible_duration,
                        "time_s": elapsed,
                    }
                else:
                    _cached_results[key] = {
                        "video": label,
                        "blinks": 0,
                        "bpm": 0.0,
                        "classification": "-",
                        "visible_s": 0.0,
                        "time_s": elapsed,
                    }
            elif key not in _cached_results:
                _cached_results[key] = {
                    "video": label,
                    "blinks": "-",
                    "bpm": "-",
                    "classification": "-",
                    "visible_s": "-",
                    "time_s": "-",
                    "skipped": True,
                }

        # Print summary table
        print(f"\n\n{'=' * 90}")
        print("BENCHMARK SUMMARY")
        print(f"{'=' * 90}")

        header = (
            f"{'Video':<35} {'Blinks':>7} {'BPM':>8} "
            f"{'Class':<12} {'Visible(s)':>10} {'Time(s)':>8}"
        )
        print(header)
        print("-" * 90)

        total_time = 0.0
        for key in ["ground_truth", "zero_blinks", "head_movement", "person_id", "interview"]:
            row = _cached_results.get(key, {})
            if row.get("skipped"):
                print(f"{row.get('video', key):<35} {'SKIPPED':>7}")
                continue

            blinks = row.get("blinks", 0)
            bpm = row.get("bpm", 0.0)
            cls = row.get("classification", "-")
            vis = row.get("visible_s", 0.0)
            tm = row.get("time_s", 0.0)
            total_time += tm

            print(
                f"{row.get('video', key):<35} {blinks:>7} {bpm:>8.1f} "
                f"{cls:<12} {vis:>10.1f} {tm:>8.1f}"
            )

        print("-" * 90)
        print(f"{'Total test time:':<35} {' ' * 27} {total_time:>8.1f}")
        print(f"{'=' * 90}")
