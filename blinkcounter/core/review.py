"""Editable review layer. Detector output stays intact for later comparison."""

from __future__ import annotations

import csv
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from enum import Enum
from functools import cached_property
from math import ceil
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, TextIO

from blinkcounter.constants import CONSECUTIVE_FRAMES_FOR_BLINK, MAX_BLINK_DURATION_MS
from blinkcounter.core.local_blinks import continuous_runs, inspection_frames
from blinkcounter.core.models import AnalysisResult, BatchResult, BlinkEvent, EyeSample, Person

if TYPE_CHECKING:
    from blinkcounter.core.evidence import EyeSequence
    from blinkcounter.services.astra import Advice


def blink_count_text(count: int) -> str:
    return "1 blink" if count == 1 else f"{count} blinks"


class Decision(Enum):
    PENDING = "Detected"
    KEEP = "Kept"
    EXCLUDE = "Excluded"
    UNCOUNTED = "Uncounted"


@dataclass(eq=False)
class ReviewItem:
    event: BlinkEvent
    manual: bool = False
    decision: Decision = Decision.PENDING
    advice: Advice | None = None
    flag: str = ""
    # Retain only explicitly reviewed sheets in memory so the observations
    # still correspond to the approved pixels if the file changes on disk.
    reviewed_sequence: EyeSequence | None = None

    @property
    def counted(self) -> bool:
        return self.decision in {Decision.PENDING, Decision.KEEP}

    @property
    def status(self) -> str:
        if self.manual and self.counted:
            return "Added"
        return self.decision.value


@dataclass(frozen=True)
class MinuteRate:
    """One source-time interval, including gaps and any short final interval."""

    start: float
    end: float
    usable: float
    detected: int
    count: int
    rate: float | None
    notes: tuple[str, ...]

    @property
    def coverage(self) -> float:
        return self.usable / (self.end - self.start)


def _eye_notes(samples: list[EyeSample]) -> tuple[str, ...]:
    small = bright = total = 0
    for sample in samples:
        if sample.usable:
            total += 1
            small += sample.box[2] - sample.box[0] < 64
            bright += sample.bright_patches
    notes = []
    if 2 * small > total:
        notes.append("Eye region usually under 64 px wide.")
    if 2 * bright > total:
        notes.append("Bright patches over both eyes. Check for glare.")
    return tuple(notes)


class ReviewTrack:
    """A single person's editable event list for one video."""

    def __init__(self, video: AnalysisResult, person: Person) -> None:
        self.video = video
        self.person = person
        self.items = [ReviewItem(event, flag=self._flag(event)) for event in person.blink_events]
        # Looking at the trace must never insert events into the count.
        self._inspections: dict[int, ReviewItem] = {}

    @cached_property
    def _dip_frames(self) -> tuple[int, ...]:
        return tuple(
            inspection_frames(
                self.person, self.video.fps, self.video.frame_step, self.video.scene_cuts
            )
        )

    def dip_frames(self) -> tuple[int, ...]:
        """Keep detections and manual marks out of the navigation hints."""
        if not self._dip_frames:
            return ()
        fps = self.video.fps
        marked = set()
        margin = int(0.12 * fps)
        for item in self.items:
            if item.manual:
                frame = round(item.event.peak * fps)
                marked.update(range(frame - margin, frame + margin + 1))
        return tuple(frame for frame in self._dip_frames if frame not in marked)

    def _covering(self, frame: int) -> ReviewItem | None:
        time = frame / self.video.fps
        for item in self.items:
            if item.event.timestamp - 0.08 <= time <= item.event.end + 0.08:
                return item
        return None

    def inspect_frame(self, frame: int) -> ReviewItem:
        """Reopen an existing event or inspect this frame without marking a blink."""
        sample = self.sample_at(frame)
        if not sample or not sample.usable:
            raise ValueError("Choose a frame where both eyes could be measured.")
        if item := self._covering(frame):
            return item
        if frame not in self._inspections:
            time = frame / self.video.fps
            event = BlinkEvent(time, self.person.id, sample.ear, peak_timestamp=time)
            self._inspections[frame] = ReviewItem(event, manual=True, decision=Decision.UNCOUNTED)
        return self._inspections[frame]

    def export_items(self) -> list[ReviewItem]:
        """Include requested opinions, never untouched or merely visited hints."""
        if not self._inspections:
            return self.items
        added = {round(i.event.peak * self.video.fps) for i in self.items if i.manual}
        reviewed = [
            item
            for frame, item in self._inspections.items()
            if item.advice is not None and frame not in added
        ]
        return sorted(self.items + reviewed, key=lambda item: item.event.peak)

    def event_samples(self, event: BlinkEvent, margin: float) -> list[EyeSample]:
        """Include only neighboring samples in the same continuous shot as the event."""
        fps = self.video.fps
        samples = self.person.samples
        start, end = round(event.timestamp * fps), round(event.end * fps)
        first = bisect_left(samples, start - margin * fps, key=lambda s: s.frame)
        last = bisect_right(samples, end + margin * fps, key=lambda s: s.frame)
        for run in continuous_runs(
            samples[first:last], self.video.frame_step, self.video.scene_cuts
        ):
            if run[0].frame <= start and run[-1].frame >= end:
                return run
        return []

    def _flag(self, event: BlinkEvent) -> str:
        """Explain inspectable edge cases without assigning a probability."""
        samples = self.person.samples
        if not samples or event.duration_ms is None:
            return ""
        fps = self.video.fps
        start = round(event.timestamp * fps)
        end = round(event.end_timestamp * fps)
        detailed = self.video.detector == "Detailed"
        nearby = self.event_samples(event, 0.3 if detailed else 0.4)
        if not nearby:
            return "Frame gap"
        before = [s.ear for s in nearby if s.frame < start]
        if detailed:
            # Mesh landmarks can close more completely than the dlib points.
            # Inspect residual opening against the more open side of the dip.
            after = [s.ear for s in nearby if s.frame > end]
            levels = [median(side) for side in (before, after) if len(side) >= 3]
            if levels and event.ear_value > 0.40 * max(levels):
                return "Shallow dip"
        elif len(before) >= 3 and event.ear_value > 0.65 * median(before):
            return "Shallow dip"
        if event.duration_ms < 90:
            return "Brief dip"
        if event.duration_ms > 400:
            return "Slow return"
        return ""

    def flagged_indices(self) -> list[int]:
        return [
            i
            for i, item in enumerate(self.items)
            if item.flag and item.decision == Decision.PENDING
        ]

    @property
    def count(self) -> int:
        return sum(item.counted for item in self.items)

    @property
    def coverage(self) -> float:
        duration = self.video.duration_seconds
        return min(1.0, self.person.measured_seconds / duration) if duration > 0 else 0.0

    @property
    def can_sample_blink(self) -> bool:
        """Two low samples and a reopening must fit inside the duration limit."""
        return self.video.sample_fps * MAX_BLINK_DURATION_MS >= 1000 * CONSECUTIVE_FRAMES_FOR_BLINK

    @cached_property
    def _track_eye_notes(self) -> tuple[str, ...]:
        return _eye_notes(self.person.samples)

    @property
    def rate_notes(self) -> tuple[str, ...]:
        """Describe observable limitations without presenting a confidence score."""
        return self._notes(
            self.person.measured_seconds, self.coverage, self._track_eye_notes, "clip"
        )

    def _notes(
        self, seconds: float, coverage: float, eye_notes: tuple[str, ...], span: str
    ) -> tuple[str, ...]:
        if seconds <= 0:
            return ("No usable eye measurements.",)
        hz = self.video.sample_fps
        if not self.can_sample_blink:
            return (f"At {hz:.2f} samples/s a blink cannot meet the timing rules.",)
        notes = []
        if seconds < 1:
            notes.append("Less than one second of usable video.")
        elif seconds < 30:
            notes.append(f"One blink changes this rate by {60 / seconds:.1f}/min.")
        if coverage < 0.75:
            notes.append(f"{coverage:.0%} of the {span} measured.")
        if hz < 15:
            notes.append(f"{hz:.1f} samples/s can miss brief blinks.")
        if self.video.irregular_timing:
            notes.append("Uneven frame timing. Times and rates are approximate.")
        notes.extend(eye_notes)
        return tuple(notes)

    @property
    def rate(self) -> float | None:
        return self._rate(self.count, self.person.measured_seconds)

    def _rate(self, count: int, seconds: float) -> float | None:
        return 60 * count / seconds if seconds >= 1 and self.can_sample_blink else None

    def minutes(self) -> list[MinuteRate]:
        """Split usable time at exact minute boundaries without restarting detection."""
        video = self.video
        samples = self.person.samples
        size = ceil(video.duration_seconds / 60)
        detected = [0] * size
        counts = [0] * size
        for item in self.items:
            # Detector onsets and manually marked peaks each belong to one minute.
            index = int(item.event.timestamp // 60)
            if 0 <= index < size:
                detected[index] += int(not item.manual)
                counts[index] += int(item.counted)

        rows = []
        for index in range(size):
            start = index * 60
            end = min(start + 60, video.duration_seconds)
            left, right = start * video.fps, end * video.fps
            # A skipped-frame sample can straddle a boundary. Only attribute
            # the part of its stride that actually falls inside this interval.
            lo = bisect_right(samples, left - video.frame_step, key=lambda s: s.frame)
            hi = bisect_left(samples, right, key=lambda s: s.frame)
            span = samples[lo:hi]
            frames = sum(
                min(right, s.frame + video.frame_step) - max(left, s.frame)
                for s in span
                if s.usable
            )
            seconds = min(end - start, frames / video.fps)
            notes = self._notes(seconds, seconds / (end - start), _eye_notes(span), "interval")
            rows.append(
                MinuteRate(
                    start,
                    end,
                    seconds,
                    detected[index],
                    counts[index],
                    self._rate(counts[index], seconds),
                    notes,
                )
            )
        return rows

    def sample_at(self, frame: int) -> EyeSample | None:
        samples = self.person.samples
        index = bisect_left(samples, frame, key=lambda s: s.frame)
        if index < len(samples) and samples[index].frame == frame:
            return samples[index]
        return None

    def add(self, frame: int) -> ReviewItem:
        """Record a manually identified peak without inventing a closure duration."""
        sample = self.sample_at(frame)
        if not sample or not sample.usable:
            raise ValueError("Choose a frame where both eyes could be measured.")
        time = frame / self.video.fps
        if self._covering(frame):
            raise ValueError("An event already covers this frame. Select it in the list.")
        if frame in self._inspections:
            # Carry advice forward only for the exact frame the user reviewed.
            item = replace(self._inspections[frame], decision=Decision.KEEP)
        else:
            event = BlinkEvent(time, self.person.id, sample.ear, peak_timestamp=time)
            item = ReviewItem(event, manual=True, decision=Decision.KEEP)
        index = bisect_left(self.items, time, key=lambda i: i.event.peak)
        self.items.insert(index, item)
        return item


def _safe_cell(value: str) -> str:
    """Keep filenames and URLs from being interpreted as spreadsheet formulas."""
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


class ReviewSession:
    """Share edits between playback, per-video comparisons and exports."""

    def __init__(self, result: AnalysisResult | BatchResult) -> None:
        self.videos = result.video_results if isinstance(result, BatchResult) else [result]
        self.tracks = [
            ReviewTrack(video, person) for video in self.videos for person in video.persons
        ]
        self.matches = {}
        if isinstance(result, BatchResult):
            for group in result.matched_persons:
                for source, person_id in group.per_video_ids.items():
                    self.matches[source, person_id] = group.label

    def for_video(self, video: AnalysisResult) -> list[ReviewTrack]:
        return [track for track in self.tracks if track.video is video]

    def match_label(self, track: ReviewTrack) -> str:
        return self.matches.get((track.video.video_source, track.person.id), track.person.label)

    def matched_tracks(self, track: ReviewTrack) -> list[ReviewTrack]:
        """Local labels are reused across files. Only pool explicit matches."""
        group = self.matches.get((track.video.video_source, track.person.id))
        if group is None:
            return [track]
        return [
            other
            for other in self.tracks
            if self.matches.get((other.video.video_source, other.person.id)) == group
        ]

    def _open_csv(self, path: Path) -> TextIO:
        if path.suffix.lower() != ".csv":
            raise ValueError("Choose a file with a .csv extension.")
        if path.exists() and any(
            source and Path(source).is_file() and path.samefile(source)
            for video in self.videos
            for source in (video.local_path, video.video_source)
        ):
            raise ValueError("Choose a CSV file separate from the source video.")
        return path.open("w", newline="", encoding="utf-8")

    def export_minutes(self, path: Path) -> None:
        """Write one row per track and source minute, with blank unavailable rates."""
        with self._open_csv(path) as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "Video Source",
                    "Person",
                    "Match",
                    "Start (s)",
                    "End (s)",
                    "Detected",
                    "Total Blinks",
                    "Blinks/Min",
                    "Analyzable (s)",
                    "Coverage (%)",
                    "Samples/s",
                    "Rate notes",
                    "Detector",
                ]
            )
            for track in self.tracks:
                video = track.video
                for row in track.minutes():
                    writer.writerow(
                        [
                            _safe_cell(video.video_source),
                            _safe_cell(track.person.label),
                            _safe_cell(self.match_label(track)),
                            f"{row.start:.3f}",
                            f"{row.end:.3f}",
                            row.detected if row.usable else "",
                            row.count if row.usable else "",
                            "" if row.rate is None else f"{row.rate:.2f}",
                            f"{row.usable:.3f}",
                            f"{100 * row.coverage:.2f}",
                            f"{video.sample_fps:.3f}",
                            " ".join(row.notes),
                            _safe_cell(video.detector),
                        ]
                    )

    def export(self, path: Path, *, events: bool) -> None:
        """Write local CSV without face encodings, thumbnails, crops or model prompts."""
        with self._open_csv(path) as handle:
            writer = csv.writer(handle)
            if events:
                writer.writerow(
                    [
                        "Video Source",
                        "Person",
                        "Match",
                        "Origin",
                        "Onset (s)",
                        "Peak (s)",
                        "End (s)",
                        "Peak frame (0-based)",
                        "Duration (ms)",
                        "Minimum EAR",
                        "Check reason",
                        "Decision",
                        "Counted",
                        "Review model",
                        "Suggestion",
                        "Evidence",
                        "Reviewed frames (0-based)",
                        "Eye states",
                        "Detector",
                    ]
                )
            else:
                writer.writerow(
                    [
                        "Video Source",
                        "Person",
                        "Match",
                        "Detected",
                        "Total Blinks",
                        "Blinks/Min",
                        "Analyzable (s)",
                        "Visible (s)",
                        "Video (s)",
                        "Coverage (%)",
                        "Samples/s",
                        "Rate notes",
                        "Detector",
                    ]
                )
                # Preserve failed measurements in a batch. Blank counts and
                # rates distinguish an absent track from a measured zero.
                for video in self.videos:
                    if not video.persons:
                        writer.writerow(
                            [
                                _safe_cell(video.video_source),
                                "",
                                "",
                                "",
                                "",
                                "",
                                "0.000",
                                "0.000",
                                f"{video.duration_seconds:.3f}",
                                "0.00",
                                f"{video.sample_fps:.3f}",
                                "No face track to measure.",
                                _safe_cell(video.detector),
                            ]
                        )
            for track in self.tracks:
                video, person = track.video, track.person
                row = [
                    _safe_cell(text)
                    for text in (video.video_source, person.label, self.match_label(track))
                ]
                if not events:
                    writer.writerow(
                        row
                        + [
                            person.blink_count,
                            track.count,
                            "" if track.rate is None else f"{track.rate:.2f}",
                            f"{person.measured_seconds:.3f}",
                            f"{person.total_visible_duration:.3f}",
                            f"{video.duration_seconds:.3f}",
                            f"{100 * track.coverage:.2f}",
                            f"{video.sample_fps:.3f}",
                            " ".join(track.rate_notes),
                            _safe_cell(video.detector),
                        ]
                    )
                    continue
                for item in track.export_items():
                    event, advice = item.event, item.advice
                    origin = "Manual" if item.manual else "Detector"
                    if item.decision == Decision.UNCOUNTED:
                        origin = "Trace"
                    writer.writerow(
                        row
                        + [
                            origin,
                            "" if item.manual else f"{event.timestamp:.4f}",
                            f"{event.peak:.4f}",
                            "" if event.end_timestamp is None else f"{event.end_timestamp:.4f}",
                            round(event.peak * video.fps),
                            event.duration_ms,
                            f"{event.ear_value:.4f}",
                            item.flag,
                            item.status,
                            int(item.counted),
                            _safe_cell(advice.model) if advice else "",
                            _safe_cell(advice.verdict) if advice else "",
                            _safe_cell(advice.evidence) if advice else "",
                            " ".join(map(str, item.reviewed_sequence.frames))
                            if item.reviewed_sequence
                            else "",
                            " ".join(advice.states) if advice else "",
                            "" if item.manual else _safe_cell(video.detector),
                        ]
                    )
