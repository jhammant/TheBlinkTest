"""Blink detection engine using Eye Aspect Ratio (EAR) and state machine."""

from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

from blinkcounter.constants import (
    CONSECUTIVE_FRAMES_FOR_BLINK,
    MAX_BLINK_DURATION_MS,
    MIN_BLINK_DURATION_MS,
)
from blinkcounter.core.models import BlinkEvent, EyeState


def eye_box(eyes: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    """Bound both eyes. Scale padding by their span so closed eyes stay in view."""
    points = eyes.reshape(-1, 2)
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    span = x2 - x1
    pad_x = span * 0.09
    center = (y1 + y2) / 2
    half_height = max((y2 - y1) / 2 + span * 0.05, span * 0.17)
    return (
        max(0, int(x1 - pad_x)),
        max(0, int(center - half_height)),
        min(width, math.ceil(x2 + pad_x)),
        min(height, math.ceil(center + half_height)),
    )


def bright_eye_patches(frame: np.ndarray, box: tuple[int, int, int, int]) -> bool:
    """Find large bright patches over both eyes, without retaining any pixels."""
    left, top, right, bottom = box
    strip = frame[top:bottom, left:right]
    if not strip.size:
        return False
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    average = cv2.mean(gray)[0]
    threshold = max(155, average + 45)
    # Compare the central band of each eye to the entire surrounding strip.
    # Requiring two bright areas avoids flagging a single catchlight or sclera.
    half = max(1, round(0.08 * width))
    band = gray[max(0, height // 2 - half) : height // 2 + half]
    for center in (0.22, 0.78):
        patch = band[:, round(width * (center - 0.1)) : round(width * (center + 0.1))]
        if not patch.size or cv2.mean(patch)[0] <= average:
            return False
        if np.count_nonzero(patch > threshold) < 0.10 * patch.size:
            return False
    return True


def calculate_ear(eye_landmarks: np.ndarray) -> float:
    """Calculate Eye Aspect Ratio from 6 landmark points.

    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

    Args:
        eye_landmarks: Array of shape (6, 2) with points:
            p1=outer corner, p2=upper1, p3=upper2,
            p4=inner corner, p5=lower1, p6=lower2

    Returns:
        Eye Aspect Ratio as a float.
    """
    p1, p2, p3, p4, p5, p6 = eye_landmarks

    vertical_a = np.linalg.norm(p2 - p6)
    vertical_b = np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)

    if horizontal < 1e-6:
        return 0.0

    return (vertical_a + vertical_b) / (2.0 * horizontal)


def estimate_head_pose(shape_points: np.ndarray) -> dict:
    """Estimate head pose from dlib 68-landmark points.

    Uses nose bridge and chin to estimate vertical tilt (pitch).
    Uses eye corners to estimate horizontal rotation (yaw).

    Args:
        shape_points: Array of shape (68, 2) with all landmark points.

    Returns:
        Dict with 'pitch_ratio' and 'yaw_ratio' (both ~1.0 when frontal).
    """
    # Nose bridge: point 27 (between eyes) to point 30 (nose tip)
    nose_top = shape_points[27]
    nose_tip = shape_points[30]
    chin = shape_points[8]  # Bottom of chin

    # Pitch: ratio of nose-to-chin distance vs expected
    # When looking down, nose tip moves down relative to chin
    nose_to_chin = np.linalg.norm(nose_tip - chin)
    nose_top_to_chin = np.linalg.norm(nose_top - chin)

    if nose_top_to_chin < 1e-6:
        pitch_ratio = 1.0
    else:
        # When frontal, nose_to_chin / nose_top_to_chin ~ 0.6-0.7
        # When looking down, this ratio decreases
        pitch_ratio = nose_to_chin / nose_top_to_chin

    # Yaw: compare left eye to right eye horizontal distances from nose
    left_eye_corner = shape_points[36]  # Left eye outer corner
    right_eye_corner = shape_points[45]  # Right eye outer corner
    nose_center = shape_points[30]

    left_dist = np.linalg.norm(left_eye_corner - nose_center)
    right_dist = np.linalg.norm(right_eye_corner - nose_center)

    if max(left_dist, right_dist) < 1e-6:
        yaw_ratio = 1.0
    else:
        # When frontal, left_dist / right_dist ~ 1.0
        yaw_ratio = min(left_dist, right_dist) / max(left_dist, right_dist)

    return {"pitch_ratio": pitch_ratio, "yaw_ratio": yaw_ratio}


def is_face_frontal(
    head_pose: dict, pitch_threshold: float = 0.40, yaw_threshold: float = 0.5
) -> bool:
    """Check if face is frontal enough for reliable EAR measurement.

    Args:
        head_pose: Dict from estimate_head_pose().
        pitch_threshold: Minimum pitch_ratio (looking down reduces this).
        yaw_threshold: Minimum yaw_ratio (turning sideways reduces this).
    """
    return head_pose["pitch_ratio"] >= pitch_threshold and head_pose["yaw_ratio"] >= yaw_threshold


QUALITY_THRESHOLD = 0.2  # Below this, skip the frame for blink detection
CLOSE_RATIO = 0.75
REOPEN_RATIO = 0.82


def calculate_detection_quality(
    left_ear: float,
    right_ear: float,
    head_pose: dict,
    all_landmarks: np.ndarray,
) -> float:
    """Calculate a 0.0-1.0 confidence score for the current frame's detection quality.

    Factors that reduce quality:
    - EAR asymmetry (face turned sideways)
    - Head pose away from frontal (pitch/yaw)
    - Small face size (eye landmarks very close together)

    Args:
        left_ear: Left eye EAR value.
        right_ear: Right eye EAR value.
        head_pose: Dict with 'pitch_ratio' and 'yaw_ratio' from estimate_head_pose().
        all_landmarks: Array of shape (68, 2) with all landmark points.

    Returns:
        Quality score between 0.0 and 1.0.
    """
    quality = 1.0

    # EAR symmetry: large L/R difference means face is turned
    symmetry_factor = min(1.0, 1.0 - abs(left_ear - right_ear) / 0.15)
    quality *= max(0.0, symmetry_factor)

    # Yaw: how frontal the face is horizontally
    yaw_factor = min(1.0, head_pose["yaw_ratio"] / 0.7)
    quality *= max(0.0, yaw_factor)

    # Pitch: how frontal the face is vertically
    pitch_factor = min(1.0, head_pose["pitch_ratio"] / 0.6)
    quality *= max(0.0, pitch_factor)

    # Face size: distance between outer eye corners (landmarks 36 and 45)
    eye_width = float(np.linalg.norm(all_landmarks[36] - all_landmarks[45]))
    size_factor = min(1.0, eye_width / 15.0)
    quality *= max(0.0, size_factor)

    return quality


def check_ear_symmetry(left_ear: float, right_ear: float, max_ratio: float = 3.0) -> bool:
    """Check if left and right EAR are reasonably symmetric.

    Large asymmetry suggests the face is at an angle or landmarks are unreliable.
    """
    if min(left_ear, right_ear) < 0.01:
        return False
    ratio = max(left_ear, right_ear) / max(min(left_ear, right_ear), 0.01)
    return ratio <= max_ratio


class BlinkStateMachine:
    """Look for an open → dip → recovery cycle in one person's eye signal.

    Freeze the baseline during a dip. A brief re-crossing of the closing
    threshold cannot count twice, and missing observations never complete a
    blink. Time is measured in seconds, independent of sampling frequency.
    """

    def __init__(self, person_id: str) -> None:
        self.person_id = person_id
        self._history: deque[tuple[float, float]] = deque()
        self._last_time: float | None = None
        self._baseline = 0.28
        self.interrupt()

    def interrupt(self) -> None:
        """Lose the current cycle but keep the person's short-term calibration."""
        self.state = EyeState.OPEN
        self._ready = False
        self._below = 0
        self._start = self._peak = 0.0
        self._minimum = 1.0
        self._nose: np.ndarray | None = None
        self._cnn_max: float | None = None

    def update(
        self,
        ear: float,
        timestamp: float,
        head_pose: dict | None = None,
        nose_tip: np.ndarray | None = None,
        quality: float = 1.0,
        cnn_closed_prob: float | None = None,
        *,
        eye_span: float | None = None,
        max_gap: float = 0.15,
    ) -> BlinkEvent | None:
        if self._last_time is not None and not 0 < timestamp - self._last_time <= max_gap:
            self.interrupt()
        self._last_time = timestamp

        if (
            not np.isfinite(ear)
            or ear <= 0
            or quality < QUALITY_THRESHOLD
            or (head_pose is not None and not is_face_frontal(head_pose))
        ):
            self.interrupt()
            return None

        while self._history and self._history[0][0] < timestamp - 3.0:
            self._history.popleft()
        if not self._history and self.state == EyeState.OPEN:
            self._baseline = ear

        close_at = self._baseline * CLOSE_RATIO
        open_at = self._baseline * REOPEN_RATIO
        if self.state == EyeState.OPEN:
            if self._ready and ear < close_at:
                self.state = EyeState.CLOSING
                self._start = self._peak = timestamp
                self._minimum = ear
                self._below = 1
                self._nose = nose_tip.copy() if nose_tip is not None else None
                self._cnn_max = cnn_closed_prob
            else:
                self._ready = ear >= open_at or self._ready
                self._history.append((timestamp, ear))
                # A robust open-eye level adapts to squinting and lighting.
                # Variance over all frames would suppress real, repeated blinks.
                values = sorted(v for _, v in self._history)
                self._baseline = values[int((len(values) - 1) * 0.6)]
            return None

        if ear < close_at:
            self._below += 1
            if ear < self._minimum:
                self._minimum, self._peak = ear, timestamp
            if cnn_closed_prob is not None:
                self._cnn_max = max(self._cnn_max or 0.0, cnn_closed_prob)
            if self._below >= CONSECUTIVE_FRAMES_FOR_BLINK:
                self.state = EyeState.CLOSED
            return None

        if self.state == EyeState.CLOSING:
            self.interrupt()
            self._ready = ear >= open_at
            return None

        if ear < open_at:
            self.state = EyeState.OPENING
            return None

        event = self._complete(timestamp, nose_tip, eye_span)
        self.interrupt()
        self._ready = True
        return event

    def _complete(
        self,
        timestamp: float,
        nose_tip: np.ndarray | None,
        eye_span: float | None,
    ) -> BlinkEvent | None:
        duration = (timestamp - self._start) * 1000
        if not MIN_BLINK_DURATION_MS - 1e-6 <= duration <= MAX_BLINK_DURATION_MS + 1e-6:
            return None
        if self._cnn_max is not None and self._cnn_max <= 0.3:
            return None
        # A shallow dip coincident with head movement is often pose jitter.
        # A fixed pixel limit disproportionately rejects close-ups.
        depth = 1.0 - self._minimum / self._baseline
        if depth < 0.30:
            return None
        if self._nose is not None and nose_tip is not None:
            span = eye_span if eye_span and eye_span > 0 else 150.0
            motion = float(np.linalg.norm(nose_tip - self._nose)) / span
            if motion > 0.5 or (motion > 0.10 and depth < 0.40):
                return None
        return BlinkEvent(
            timestamp=self._start,
            person_id=self.person_id,
            ear_value=float(self._minimum),
            peak_timestamp=self._peak,
            end_timestamp=timestamp,
        )
