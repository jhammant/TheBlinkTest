"""Check the streaming detector against the open eyes on either side of a dip."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator, Set
from math import hypot
from operator import attrgetter

from blinkcounter.constants import (
    CONSECUTIVE_FRAMES_FOR_BLINK,
    MAX_BLINK_DURATION_MS,
    MIN_BLINK_DURATION_MS,
)
from blinkcounter.core.blink_detector import CLOSE_RATIO, REOPEN_RATIO
from blinkcounter.core.models import BlinkEvent, EyeSample, Person


def continuous_runs(
    samples: list[EyeSample], step: int, cuts: Set[int]
) -> Iterator[list[EyeSample]]:
    """Split eye measurements at scene changes, lost tracks and rejected frames."""
    run: list[EyeSample] = []
    for sample in samples:
        if run and (
            not sample.usable or sample.frame in cuts or sample.frame != run[-1].frame + step
        ):
            yield run
            run = []
        if sample.usable:
            run.append(sample)
    if run:
        yield run


def _open_level(before: list[EyeSample], after: list[EyeSample], minimum: int) -> float:
    """Use the lower of two upper quartiles to resist noise and one-way gaze changes."""

    def upper_quartile(side: list[EyeSample]) -> float:
        return sorted(s.ear for s in side)[round(0.75 * (len(side) - 1))]

    if min(len(before), len(after)) < minimum:
        return 0.0
    return min(upper_quartile(before), upper_quartile(after))


def inspection_frames(person: Person, fps: float, step: int, cuts: Set[int]) -> Iterator[int]:
    """Navigate pronounced drops in opening outside detections, for review only.

    A single low sample can come from blur, a glance or a short closure.
    Require visible shoulders on both sides within one uninterrupted shot.
    """
    if step != 1 or fps < 15:
        return
    near = max(1, round(0.10 * fps))
    radius = max(2, round(0.16 * fps))
    flank = round(0.33 * fps)
    margin = int(0.12 * fps)
    covered = set()
    for event in person.blink_events:
        start = round(event.timestamp * fps) - margin
        end = round(event.end * fps) + margin
        covered.update(range(start, end + 1))

    for run in continuous_runs(person.samples, step, cuts):
        for i in range(near, len(run) - near):
            peak = run[i]
            if peak.frame in covered or peak.ear >= run[i - 1].ear or peak.ear > run[i + 1].ear:
                continue
            window = run[max(0, i - radius) : i + radius + 1]
            if min(window, key=attrgetter("ear")) is not peak:
                continue
            level = _open_level(
                run[max(0, i - flank) : i - near + 1], run[i + near : i + flank + 1], 2
            )
            if level > 0 and peak.ear <= 0.70 * level:
                yield peak.frame


def _travel(center: EyeSample, nearby: list[EyeSample]) -> float:
    """Maximum movement of the eye region in units of its width."""
    left, top, right, bottom = center.box
    return max(
        hypot(x1 + x2 - left - right, y1 + y2 - top - bottom)
        for x1, y1, x2, y2 in (s.box for s in nearby)
    ) / (2 * (right - left))


def _recover(run: list[EyeSample], person_id: str, fps: float, step: int) -> Iterator[BlinkEvent]:
    """Look for a complete local closure when the three-second baseline lags."""
    hz = fps / step
    near = max(2, round(0.10 * hz))
    radius = round(0.16 * hz)
    flank = round(0.33 * hz)
    for i in range(near, len(run) - near):
        peak = run[i]
        if peak.ear >= run[i - 1].ear or peak.ear > run[i + 1].ear:
            continue
        window = run[max(0, i - radius) : i + radius + 1]
        if min(window, key=attrgetter("ear")) is not peak:
            continue
        level = _open_level(
            run[max(0, i - flank) : i - near + 1], run[i + near : i + flank + 1], near
        )
        if peak.ear > CLOSE_RATIO * level:
            continue
        # Require adjacent support and a reopening on both sides of the minimum.
        threshold = level * REOPEN_RATIO
        if min(run[i - 1].ear, run[i + 1].ear) >= threshold:
            continue
        start = end = i
        while start and run[start - 1].ear < threshold:
            start -= 1
        while end < len(run) and run[end].ear < threshold:
            end += 1
        if not start or end == len(run) or end - start < CONSECUTIVE_FRAMES_FOR_BLINK:
            continue
        duration = 1000 * (end - start) / hz
        if not MIN_BLINK_DURATION_MS - 1e-6 <= duration <= MAX_BLINK_DURATION_MS + 1e-6:
            continue
        if min(run[start:end], key=attrgetter("ear")) is not peak:
            continue
        travel = _travel(peak, run[i - near : i + near + 1])
        if travel > 0.50 or (travel > 0.10 and peak.ear > 0.60 * level):
            continue
        yield BlinkEvent(
            run[start].frame / fps,
            person_id,
            peak.ear,
            peak.frame / fps,
            run[end].frame / fps,
        )


def refine_blinks(person: Person, fps: float, step: int, cuts: set[int]) -> None:
    """Refine one unmerged track. Preserve original timing for confirmed events."""
    hz = fps / step
    if hz < 15:
        return
    original = person.blink_events
    # Don't calibrate the open level of a rapid second blink on the first one.
    closed = {
        frame
        for event in original
        for frame in range(round(event.timestamp * fps), round(event.end * fps), step)
    }
    ends = [e.end for e in original]
    keep: list[BlinkEvent] = []
    added: list[BlinkEvent] = []
    context = round(0.25 * hz)
    minimum = max(2, round(0.10 * hz))
    for run in continuous_runs(person.samples, step, cuts):
        first, last = run[0].frame, run[-1].frame
        index = bisect_left(original, first, key=lambda e: round(e.peak * fps))
        while index < len(original) and round(original[index].peak * fps) <= last:
            event = original[index]
            index += 1
            start = (round(event.timestamp * fps) - first) // step
            end = (round(event.end * fps) - first) // step
            if start < 0 or end >= len(run):
                keep.append(event)
                continue
            before = [s for s in run[max(0, start - context) : start] if s.frame not in closed]
            after = [s for s in run[end : end + context] if s.frame not in closed]
            level = _open_level(before, after, minimum)
            if not level or event.ear_value <= CLOSE_RATIO * level:
                keep.append(event)

        for event in _recover(run, person.id, fps, step):
            # Protect the entire original interval, even if we just rejected it.
            index = bisect_left(ends, event.timestamp - 0.10)
            if index < len(original) and original[index].timestamp <= event.end + 0.10:
                continue
            if added and added[-1].end >= event.timestamp - 0.10:
                continue
            added.append(event)
    person.blink_events = sorted(keep + added, key=attrgetter("timestamp"))
