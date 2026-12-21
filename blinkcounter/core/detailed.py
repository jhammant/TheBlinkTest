"""Optional local MediaPipe measurements, isolated by track and by shot."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from math import dist, hypot, isfinite
from operator import attrgetter

import cv2
import numpy as np

from blinkcounter.constants import (
    CONSECUTIVE_FRAMES_FOR_BLINK,
    MAX_BLINK_DURATION_MS,
    MIN_BLINK_DURATION_MS,
)
from blinkcounter.core.blink_detector import bright_eye_patches, calculate_ear, eye_box
from blinkcounter.core.local_blinks import continuous_runs
from blinkcounter.core.models import BlinkEvent, EyeSample, Person
from blinkcounter.services.landmarker import SetupError, load_model

# Corners and two opposing pairs of eyelid landmarks in the face mesh.
_EYES = ((33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380))


@dataclass(frozen=True, slots=True)
class Closure:
    """Expression coefficients for the two eyes. These are not probabilities."""

    left: float
    right: float

    @property
    def mean(self) -> float:
        return (self.left + self.right) / 2


def _open_score(values: list[float]) -> float:
    """Use a low percentile instead of trusting a single open frame."""
    return sorted(values)[int(0.2 * (len(values) - 1))]


def _candidates(
    run: list[EyeSample], scores: dict[int, Closure], hz: float
) -> Iterator[tuple[float, int, int]]:
    """Yield closure strength, onset and first reopened sample within one run."""
    radius = max(2, round(0.12 * hz))
    context = max(2, round(0.40 * hz))
    averages = [scores[s.frame].mean for s in run]
    for i in range(2, len(run) - 2):
        value = averages[i]
        eyes = scores[run[i].frame]
        if value < 0.28 or min(eyes.left, eyes.right) < 0.15:
            continue
        # Use the first maximum on a plateau. A wink alone is insufficient.
        start, stop = max(0, i - radius), i + radius + 1
        if max(averages[start:i]) >= value or max(averages[i + 1 : stop]) > value:
            continue
        start, stop = max(0, i - context), min(len(run), i + context + 1)
        baseline = max(_open_score(averages[start:i]), _open_score(averages[i + 1 : stop]))
        rise = value - baseline
        if rise < 0.15 or max(averages[i - 1], averages[i + 1]) < baseline + 0.06:
            continue
        # Check that the eyelid opening actually narrowed and recovered.
        opening = min(max(s.ear for s in run[start:i]), max(s.ear for s in run[i + 1 : stop]))
        if opening <= 0 or run[i].ear > 0.80 * opening:
            continue
        threshold = baseline + 0.30 * rise
        lo = hi = i
        while lo > start and averages[lo - 1] >= threshold:
            lo -= 1
        while hi < stop and averages[hi] >= threshold:
            hi += 1
        if lo == start or hi == stop or hi - lo < CONSECUTIVE_FRAMES_FOR_BLINK:
            continue
        duration = 1000 * (hi - lo) / hz
        if MIN_BLINK_DURATION_MS - 1e-6 <= duration <= MAX_BLINK_DURATION_MS + 1e-6:
            yield rise, lo, hi


def detailed_blinks(
    person: Person, scores: dict[int, Closure], fps: float, step: int, cuts: set[int]
) -> list[BlinkEvent]:
    """Keep the strongest overlapping cycle and return events in source time."""
    events = []
    hz = fps / step
    guard = int(0.08 * hz)
    for run in continuous_runs(person.samples, step, cuts):
        occupied: set[int] = set()
        for _, start, end in sorted(_candidates(run, scores, hz), reverse=True):
            if not occupied.isdisjoint(range(start, end + 1)):
                continue
            occupied.update(range(start - guard, end + guard + 1))
            peak = min(run[start:end], key=attrgetter("ear"))
            events.append(
                BlinkEvent(
                    run[start].frame / fps,
                    person.id,
                    peak.ear,
                    peak.frame / fps,
                    run[end].frame / fps,
                )
            )
    return sorted(events, key=attrgetter("timestamp"))


class DetailedDetector:
    """Use the local task on one tracked face at a time, without temporal smoothing."""

    def __init__(self) -> None:
        data = load_model()
        try:
            import mediapipe as mp

            vision = mp.tasks.vision
            options = vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_buffer=data),
                running_mode=vision.RunningMode.IMAGE,
                output_face_blendshapes=True,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
                num_faces=1,
            )
            self._model = vision.FaceLandmarker.create_from_options(options)
        except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
            raise SetupError("Could not start MediaPipe. Reinstall the detailed extra.") from exc
        self._mp = mp
        self.scores: dict[str, dict[int, Closure]] = {}

    def close(self) -> None:
        self._model.close()

    def measure(
        self, frame: np.ndarray, index: int, person: Person, box: tuple[int, int, int, int]
    ) -> None:
        """Localize the face from the eye box, then refine it at source resolution."""
        left, top, right, bottom = box
        width = (right - left) / 1.18
        cx, cy = (left + right) / 2, (top + bottom) / 2
        half = round(width * 1.38)
        x0, y0 = round(cx), round(cy + 0.25 * width)
        x, y = max(0, x0 - half), max(0, y0 - half)
        crop = frame[y : y0 + half, x : x0 + half]
        if crop.size:
            image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            )
            try:
                result = self._model.detect(image)
            except (RuntimeError, ValueError) as exc:
                raise ValueError(f"MediaPipe could not measure frame {index}.") from exc
            if result.face_landmarks and result.face_blendshapes:
                measured = _measurement(
                    result, index, (x, y), crop.shape[:2], (cx, cy), frame.shape[:2]
                )
                if measured:
                    sample, score = measured
                    if bright_eye_patches(frame, sample.box):
                        sample = replace(sample, bright_patches=True)
                    person.samples.append(sample)
                    self.scores.setdefault(person.id, {})[index] = score
                    return
        person.samples.append(EyeSample(index, 0.0, False, box))


def _measurement(
    result,
    index: int,
    origin: tuple[int, int],
    crop_size: tuple[int, int],
    center: tuple[float, float],
    frame_size: tuple[int, int],
) -> tuple[EyeSample, Closure] | None:
    landmarks = result.face_landmarks[0]
    x, y = origin
    h, w = crop_size
    cx, cy = center
    frame_height, frame_width = frame_size

    def point(i: int) -> tuple[float, float]:
        return x + landmarks[i].x * w, y + landmarks[i].y * h

    eyes = np.array([[point(i) for i in eye] for eye in _EYES])
    span = float(np.linalg.norm(eyes[0, 0] - eyes[1, 3]))
    if (
        not np.isfinite(eyes).all()
        or span < 36
        or (eyes < (x, y)).any()
        or (eyes >= (x + w, y + h)).any()
        or any(dist(eye[0], eye[3]) < 1 for eye in eyes)
    ):
        return None
    box = eye_box(eyes, frame_width, frame_height)
    dx, dy = (box[0] + box[2]) / 2 - cx, (box[1] + box[3]) / 2 - cy
    # Refuse a nearby person's face, extreme foreshortening or a clipped pair.
    if hypot(dx, dy) > 0.45 * span or box[2] - box[0] < 36 or box[3] <= box[1]:
        return None
    height = dist(point(10), point(152))
    eye_depth = abs(landmarks[33].z - landmarks[263].z) * w
    head_depth = abs(landmarks[10].z - landmarks[152].z) * w
    if not (
        isfinite(height) and height > 0 and eye_depth <= 1.5 * span and head_depth <= 0.85 * height
    ):
        return None
    blink = {c.category_name: c.score for c in result.face_blendshapes[0]}
    if "eyeBlinkLeft" not in blink or "eyeBlinkRight" not in blink:
        raise SetupError("The face model did not return both eye closure scores.")
    closure = Closure(blink["eyeBlinkLeft"], blink["eyeBlinkRight"])
    if not (0 <= closure.left <= 1 and 0 <= closure.right <= 1):
        return None
    ear = float((calculate_ear(eyes[0]) + calculate_ear(eyes[1])) / 2)
    return EyeSample(index, ear, True, box), closure
