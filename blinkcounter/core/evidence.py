"""Extract a small chronological contact sheet from one person's measurements."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from blinkcounter.core.models import BlinkEvent, EyeSample
from blinkcounter.core.review import ReviewTrack


@dataclass(frozen=True)
class EyeSequence:
    """The exact PNG displayed for consent and passed to the reviewer."""

    png: bytes
    frames: tuple[int, ...]


def select_samples(track: ReviewTrack, event: BlinkEvent) -> list[EyeSample]:
    """Select before, trough and recovery frames without crossing a track gap."""
    fps = track.video.fps
    samples = track.person.samples
    first = bisect_left(samples, (event.timestamp - 0.18) * fps, key=lambda s: s.frame)
    last = bisect_right(
        samples, ((event.end_timestamp or event.peak) + 0.18) * fps, key=lambda s: s.frame
    )
    window = samples[first:last]
    peak = round(event.peak * fps)
    center = bisect_left(window, peak, key=lambda s: s.frame)
    if (
        len(window) < 5
        or center < 1
        or center >= len(window) - 1
        or window[center].frame != peak
        or any(b.frame - a.frame > 1 for a, b in zip(window, window[1:]))
    ):
        raise ValueError("Too few consecutive eye frames around this event.")
    # Include onset and reopening even for long closures. Sample the remaining
    # slots across the sequence, prioritising the largest uncovered interval.
    selected = {0, center, len(window) - 1}
    for time in (event.timestamp, event.end_timestamp):
        if time is not None:
            i = bisect_left(window, round(time * fps), key=lambda s: s.frame)
            if i < len(window):
                selected.add(i)
    while len(selected) < min(9, len(window)):
        indices = sorted(selected)
        a, b = max(zip(indices, indices[1:]), key=lambda pair: pair[1] - pair[0])
        selected.add((a + b) // 2)
    return [window[i] for i in sorted(selected)]


def eye_sequence(
    track: ReviewTrack,
    event: BlinkEvent,
    read_frame: Callable[[int], np.ndarray],
) -> EyeSequence:
    """Render only the tracked eye boxes with relative times, never source metadata."""
    selected = select_samples(track, event)
    w, h = 264, 104
    sheet = np.full((((len(selected) + 2) // 3) * h, 3 * w, 3), (41, 31, 21), dtype=np.uint8)
    for index, sample in enumerate(selected):
        frame = read_frame(sample.frame)
        left, top, right, bottom = sample.box
        if not (0 <= left < right <= frame.shape[1] and 0 <= top < bottom <= frame.shape[0]):
            raise ValueError("The eye region is outside the video frame.")
        # Never substitute a whole frame if an eye crop would be unusable.
        if right - left < 16 or bottom - top < 4 or bottom - top > (right - left) * 0.65:
            raise ValueError("This eye region is too small or poorly aligned for review.")
        crop = frame[top:bottom, left:right]
        scale = min((w - 6) / crop.shape[1], (h - 27) / crop.shape[0])
        tile = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        row, col = divmod(index, 3)
        x = col * w + (w - tile.shape[1]) // 2
        y = row * h + (h - 22 - tile.shape[0]) // 2
        sheet[y : y + tile.shape[0], x : x + tile.shape[1]] = tile
        offset = round(1000 * (sample.frame / track.video.fps - event.peak))
        label = f"{index + 1}    {offset:+d} ms"
        cv2.putText(
            sheet,
            label,
            (col * w + 8, (row + 1) * h - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (233, 228, 215),
            1,
            cv2.LINE_AA,
        )
    ok, encoded = cv2.imencode(".png", sheet)
    if not ok:
        raise ValueError("Could not prepare the eye images for review.")
    return EyeSequence(encoded.tobytes(), tuple(s.frame for s in selected))
