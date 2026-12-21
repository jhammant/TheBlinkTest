"""Ordered video decoding, per-face measurement and blink detection."""

from __future__ import annotations

import math
from array import array
from collections.abc import Callable
from concurrent.futures import CancelledError
from contextlib import ExitStack
from zlib import crc32

import cv2
import numpy as np

from blinkcounter.constants import VIDEO_FRAME_SKIP
from blinkcounter.core.blink_detector import (
    QUALITY_THRESHOLD,
    BlinkStateMachine,
    bright_eye_patches,
    calculate_detection_quality,
    calculate_ear,
    check_ear_symmetry,
    estimate_head_pose,
    eye_box,
    is_face_frontal,
)
from blinkcounter.core.eye_classifier import EyeStateClassifier
from blinkcounter.core.detailed import DetailedDetector, detailed_blinks
from blinkcounter.core.local_blinks import refine_blinks
from blinkcounter.core.models import AnalysisResult, EyeSample, Person

Progress = Callable[[float, str], None]
Cancelled = Callable[[], bool]

# A one-pixel change becomes a large fraction of the lid opening at small scales.
MIN_EYE_BOX_WIDTH = 48


def _extract_eye_crop(
    frame: np.ndarray, left_eye: np.ndarray, right_eye: np.ndarray
) -> np.ndarray | None:
    """Extract a padded eye crop from the frame using landmark points.

    Combines both eyes into one crop for CNN classification.
    """
    # Get bounding box around both eyes
    all_points = np.vstack([left_eye, right_eye])
    x_min = int(all_points[:, 0].min())
    y_min = int(all_points[:, 1].min())
    x_max = int(all_points[:, 0].max())
    y_max = int(all_points[:, 1].max())

    # Pad by 50%
    w = x_max - x_min
    h = y_max - y_min
    pad_x = int(w * 0.5)
    pad_y = int(h * 0.8)  # More vertical padding for eyelids

    x_min = max(0, x_min - pad_x)
    y_min = max(0, y_min - pad_y)
    x_max = min(frame.shape[1], x_max + pad_x)
    y_max = min(frame.shape[0], y_max + pad_y)

    if x_max <= x_min or y_max <= y_min:
        return None

    crop = frame[y_min:y_max, x_min:x_max]
    if crop.size == 0:
        return None

    return crop


class VideoAnalyzer:
    """Analyze local video in frame order. Call from a worker for interactive use."""

    def __init__(
        self,
        max_workers: int = 0,
        use_cnn: bool = False,
        high_confidence: bool = False,
        frame_skip: int = 0,
        detailed: bool = False,
    ) -> None:
        # max_workers is retained for callers of the original constructor.
        # Tracking and state transitions must operate on the same ordered stream.
        if frame_skip < 0:
            raise ValueError("Frame stride cannot be negative.")
        if detailed and (high_confidence or use_cnn):
            raise ValueError("Choose detailed mode or the original eye classifier.")
        self._detailed = detailed
        self._step = frame_skip or VIDEO_FRAME_SKIP
        self._strict = high_confidence
        self._use_cnn = use_cnn or high_confidence

    def analyze(
        self,
        video_path: str,
        progress_callback: Progress | None = None,
        *,
        cancelled: Cancelled | None = None,
    ) -> AnalysisResult:
        """Decode each frame once. Exceptions and cancellation release the decoder."""
        from blinkcounter.core.face_tracker import FaceTracker

        with ExitStack() as resources:
            cap = cv2.VideoCapture(video_path)
            resources.callback(cap.release)
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {video_path}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError(
                    "This video has no readable frame rate. Try a constant-frame-rate export."
                )
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            detailed = DetailedDetector() if self._detailed else None
            if detailed is not None:
                resources.callback(detailed.close)
            tracker = FaceTracker(detect_interval=10)
            machines: dict[str, BlinkStateMachine] = {}
            tracks: dict[str, Person] = {}
            cuts: set[int] = set()
            cnn = EyeStateClassifier() if self._use_cnn else None
            processed = frame_number = 0
            checksums = array("I")
            first_time = None
            drifted = 0
            while True:
                if cancelled and cancelled():
                    raise CancelledError()
                ok, frame = cap.read()
                if not ok:
                    break
                index = frame_number
                frame_number += 1
                # The player can step onto skipped frames too. Retain four
                # bytes per decoded frame to catch inaccurate video seeks.
                checksums.append(crc32(np.ascontiguousarray(frame)))
                if index % self._step:
                    continue

                # Some decoders report zero for every timestamp, or only on
                # the last frame. Look for sustained positive timestamp data.
                if drifted < 3:
                    time_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    if first_time is None:
                        first_time = time_ms
                    expected = first_time + 1000 * index / fps
                    if time_ms > first_time and abs(time_ms - expected) >= 100:
                        drifted += 1
                    else:
                        drifted = 0
                faces = tracker.process_frame(frame, index / fps)
                if tracker.scene_changed:
                    machines.clear()
                    cuts.add(index)
                for person, eyes, landmarks in faces:
                    tracks[person.id] = person
                    if detailed is not None:
                        box = eye_box(eyes, frame.shape[1], frame.shape[0])
                        detailed.measure(frame, index, person, box)
                        continue
                    if person.id not in machines:
                        machines[person.id] = BlinkStateMachine(person.id)
                    self._measure(
                        frame,
                        index,
                        fps,
                        person,
                        eyes,
                        landmarks,
                        machines[person.id],
                        cnn,
                    )
                processed += 1
                if progress_callback and (processed == 1 or processed % 10 == 0):
                    progress_callback(
                        min(frame_number / total, 0.99) if total > 0 else 0.0,
                        f"Reading frame {frame_number:,}" + (f" of {total:,}" if total > 0 else ""),
                    )

        if not processed:
            raise ValueError("No video frames could be decoded. Try another file or codec.")

        # Work on the original streams before the tracker merges fragments.
        # Never restore a blink that the optional classifier vetoed.
        classifier_active = cnn is not None and cnn.is_available
        if not self._strict and not classifier_active:
            for person in tracks.values():
                if cancelled and cancelled():
                    raise CancelledError()
                if detailed is not None:
                    person.blink_events = detailed_blinks(
                        person, detailed.scores.get(person.id, {}), fps, self._step, cuts
                    )
                else:
                    refine_blinks(person, fps, self._step, cuts)

        persons = []
        for person in tracker.get_persons():
            if person.is_still_image:
                continue
            # Gaps count toward neither visibility nor the rate denominator.
            # The final stride may be shorter than the requested frame step.
            person.total_visible_duration = (
                sum(min(self._step, frame_number - s.frame) for s in person.samples) / fps
            )
            person.analyzable_duration = (
                sum(min(self._step, frame_number - s.frame) for s in person.samples if s.usable)
                / fps
            )
            if self._strict and person.analyzable_duration < 3.0:
                continue
            persons.append(person)
        # A re-detection can briefly split a track. Suppress only fragments
        # with no blink and no reportable rate, preserving short clips.
        if any(p.total_visible_duration >= 1.0 for p in persons):
            persons = [p for p in persons if p.total_visible_duration >= 1.0 or p.blink_count]
        if progress_callback:
            progress_callback(1.0, "Analysis complete")
        detector = "Standard"
        if self._detailed:
            detector = "Detailed"
        elif self._strict:
            detector = "High confidence + CNN" if classifier_active else "High confidence"
        elif classifier_active:
            detector = "CNN"
        return AnalysisResult(
            video_source=video_path,
            local_path=video_path,
            duration_seconds=frame_number / fps,
            fps=fps,
            frames_processed=processed,
            persons=persons,
            frame_step=self._step,
            detector=detector,
            scene_cuts=frozenset(cuts),
            irregular_timing=drifted >= 3,
            frame_checksums=checksums,
        )

    def _measure(
        self,
        frame: np.ndarray,
        index: int,
        fps: float,
        person: Person,
        eyes: np.ndarray,
        landmarks: np.ndarray,
        machine: BlinkStateMachine,
        cnn: EyeStateClassifier | None,
    ) -> None:
        left, right = eyes
        a, b = calculate_ear(left), calculate_ear(right)
        ear = float((a + b) * 0.5)
        pose = estimate_head_pose(landmarks)
        quality = calculate_detection_quality(a, b, pose, landmarks)
        threshold = 0.35 if self._strict else QUALITY_THRESHOLD
        box = eye_box(eyes, frame.shape[1], frame.shape[0])
        usable = bool(
            quality >= threshold
            and is_face_frontal(pose)
            and check_ear_symmetry(a, b)
            and box[2] - box[0] >= MIN_EYE_BOX_WIDTH
            and box[1] < box[3]
        )
        bright = usable and bright_eye_patches(frame, box)
        person.samples.append(EyeSample(index, ear, usable, box, bright))

        if not usable:
            if self._strict:
                machine.interrupt()
            return

        probability = None
        if cnn is not None and cnn.is_available and ear < 0.28:
            crop = _extract_eye_crop(frame, left, right)
            if crop is not None:
                probability = cnn.predict(crop)

        # In standard mode tolerate one missing frame, but never bridge long
        # gaps or join two separate appearances into a single closure.
        interval = self._step / fps
        max_gap = interval * 1.1 if self._strict else max(interval * 1.1, min(0.15, interval * 2.1))
        event = machine.update(
            ear,
            index / fps,
            pose,
            landmarks[30],
            quality,
            probability,
            eye_span=float(np.linalg.norm(landmarks[36] - landmarks[45])),
            max_gap=max_gap,
        )
        if event is not None:
            person.blink_events.append(event)
