"""Face tracking and re-identification using dlib correlation tracking and face_recognition."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import dlib
import face_recognition
import numpy as np

from blinkcounter.constants import FACE_MATCH_TOLERANCE, PERSON_LABELS
from blinkcounter.core.models import Person

# Tracking constants
_CORRELATION_TRACKER_CONFIDENCE_THRESHOLD = 6.0  # Below this, re-detect
_SPATIAL_WEIGHT = 0.3  # Weight for spatial distance in matching
_ENCODING_WEIGHT = 0.7  # Weight for encoding distance in matching
_WEIGHTED_MATCH_THRESHOLD = 0.8  # Combined score threshold for matching
_ENCODING_RECOMPUTE_INTERVAL = (
    90  # Re-compute encoding every N frames of visibility (less frequent = faster)
)
_MAX_SPATIAL_DISTANCE = 300.0  # Normalisation factor for spatial distance (pixels)
_INACTIVE_GRACE_FRAMES = 30  # Keep inactive trackers for this many frames before discarding


@dataclass
class _TrackedFace:
    """Internal state for a face being tracked via correlation tracker."""

    person: Person
    tracker: dlib.correlation_tracker
    last_rect: dlib.rectangle
    last_center: tuple[float, float]  # (cx, cy) of face
    frames_since_encoding: int = 0  # Frames since last encoding computation
    frames_visible: int = 0  # Total frames this face has been visible
    active: bool = True  # Whether the correlation tracker is still valid
    frames_since_inactive: int = 0  # Frames since tracker became inactive
    center_history: list = field(default_factory=list)  # Recent face centers for movement detection


class FaceTracker:
    """Tracks multiple faces across video frames with re-identification.

    Uses dlib correlation trackers for frame-to-frame continuity and
    face_recognition encodings for identity matching. Merge non-overlapping
    fragments only once all measurements have been attached to the tracks.
    """

    def __init__(self, detect_interval: int = 10) -> None:
        self._detector = dlib.get_frontal_face_detector()
        # face_recognition already loads the identical 68-point dlib model.
        self._predictor = face_recognition.api.pose_predictor_68_point
        self._persons: list[Person] = []
        self._tracked_faces: list[_TrackedFace] = []
        self._next_label_index: int = 0
        # Only re-detect faces every N frames (correlation tracker fills the gap)
        self._detect_interval: int = detect_interval
        self._frame_count: int = 0
        self._previous_preview: np.ndarray | None = None
        self._empty_preview: np.ndarray | None = None
        self.scene_changed = False

    def process_frame(
        self, frame: np.ndarray, timestamp: float
    ) -> list[tuple[Person, np.ndarray, np.ndarray]]:
        """Process a single BGR frame and return detected persons with eye landmarks.

        Args:
            frame: BGR OpenCV image.
            timestamp: Current timestamp in seconds from video start.

        Returns:
            List of (Person, eye_landmarks, all_landmarks) tuples where:
            - eye_landmarks has shape (2, 6, 2) -- [left_eye, right_eye] pixel coords
            - all_landmarks has shape (68, 2) -- all dlib landmark points (for head pose)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # A cut can fall between detector passes. Check a small luminance
        # preview before letting the correlation tracker carry a face across.
        preview = cv2.resize(gray, (32, 24))
        self.scene_changed = (
            self._previous_preview is not None
            and float(cv2.absdiff(preview, self._previous_preview).mean()) > 32
        )
        self._previous_preview = preview
        self._frame_count += 1
        is_detection_frame = (
            (self._frame_count - 1) % self._detect_interval == 0
            or not self._tracked_faces
            or self.scene_changed
        )

        if is_detection_frame:
            # On a static title card the full-resolution fallback can dominate
            # runtime. Compare with the last *searched* frame so gradual fades
            # accumulate, and always search at the regular detector interval.
            empty_preview = None
            if not self._tracked_faces:
                empty_preview = cv2.resize(gray, (160, 96), interpolation=cv2.INTER_AREA)
                if (
                    self._empty_preview is not None
                    and not self.scene_changed
                    and (self._frame_count - 1) % self._detect_interval
                    and cv2.norm(empty_preview, self._empty_preview, cv2.NORM_INF) < 8
                ):
                    return []
            # Full detection + re-identification pass
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = self._detection_pass(gray, rgb_frame, frame, timestamp)
            self._empty_preview = None if faces else empty_preview
            return faces
        return self._tracking_pass(gray, frame, timestamp)

    def get_persons(self) -> list[Person]:
        """Return all tracked persons, with still-image detection."""
        # Check each tracked face for movement — if face barely moved, it's a still image
        for tf in self._tracked_faces:
            if len(tf.center_history) >= 10:
                centers = np.array(tf.center_history)
                # Standard deviation of face center position
                std_x = float(np.std(centers[:, 0]))
                std_y = float(np.std(centers[:, 1]))
                # Real video: face moves at least a few pixels from breathing/micro-movements
                # Still image: std < 1 pixel
                if std_x < 1.0 and std_y < 1.0 and not tf.person.blink_events:
                    tf.person.is_still_image = True
        self._merge_persons()
        return list(self._persons)

    def reset(self) -> None:
        """Clear all tracking state."""
        self._persons.clear()
        self._tracked_faces.clear()
        self._next_label_index = 0
        self._frame_count = 0
        self._previous_preview = None
        self._empty_preview = None
        self.scene_changed = False

    # ------------------------------------------------------------------
    # Detection pass: run dlib HOG detector, match/create persons
    # ------------------------------------------------------------------

    def _detection_pass(
        self,
        gray: np.ndarray,
        rgb_frame: np.ndarray,
        frame: np.ndarray,
        timestamp: float,
    ) -> list[tuple[Person, np.ndarray, np.ndarray]]:
        """Run face detection, match to existing tracked faces, create new ones."""
        # Adaptive downscale based on frame width for faster face detection
        width = gray.shape[1]
        if width >= 960:
            s = 0.5
        elif width >= 640:
            s = 0.75
        else:
            s = 1.0
        if s < 1.0:
            small_gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            small_rects = self._detector(small_gray, 0)
            # Scale rects back to original size
            detected_rects = [
                dlib.rectangle(
                    int(r.left() / s), int(r.top() / s), int(r.right() / s), int(r.bottom() / s)
                )
                for r in small_rects
            ]
        else:
            detected_rects = self._detector(gray, 0)

        # Adaptive fallback: if downscaled detection found nothing, retry at
        # full scale with upsample=1 to catch smaller / distant faces.
        if not detected_rects:
            detected_rects = list(self._detector(gray, 1))

        if not detected_rects:
            # No faces found even after fallback -- tick inactive counters
            for tf in self._tracked_faces:
                if tf.active:
                    tf.active = False
                    tf.frames_since_inactive = 0
                else:
                    tf.frames_since_inactive += 1
            # Discard trackers that exceeded the grace period
            self._tracked_faces = [
                tf
                for tf in self._tracked_faces
                if tf.active or tf.frames_since_inactive <= _INACTIVE_GRACE_FRAMES
            ]
            return []

        output: list[tuple[Person, np.ndarray, np.ndarray]] = []
        matched_tracked_indices: set[int] = set()

        for rect in detected_rects:
            shape = self._predictor(gray, rect)
            all_landmarks = np.array(
                [[shape.part(i).x, shape.part(i).y] for i in range(68)],
                dtype=np.float64,
            )
            left_eye = all_landmarks[36:42]
            right_eye = all_landmarks[42:48]
            eye_landmarks = np.array([left_eye, right_eye])

            cx = (rect.left() + rect.right()) / 2.0
            cy = (rect.top() + rect.bottom()) / 2.0

            # Compute encoding (or defer if we can spatially match)
            x_min = max(0, rect.left())
            y_min = max(0, rect.top())
            x_max = min(frame.shape[1], rect.right())
            y_max = min(frame.shape[0], rect.bottom())

            # Padded face crop for better thumbnails
            fw, fh = x_max - x_min, y_max - y_min
            pad_x, pad_y = int(fw * 0.3), int(fh * 0.2)
            crop_x1 = max(0, x_min - pad_x)
            crop_y1 = max(0, y_min - pad_y)
            crop_x2 = min(frame.shape[1], x_max + pad_x)
            crop_y2 = min(frame.shape[0], y_max + pad_y)
            face_crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]

            encoding = self._compute_encoding(rgb_frame, x_min, y_min, x_max, y_max)
            index = self._find_best_tracked_match(encoding, cx, cy, matched_tracked_indices)
            tracker = dlib.correlation_tracker()
            tracker.start_track(rgb_frame, rect)
            if index is None:
                person = self._create_person(encoding, face_crop, timestamp)
                index = len(self._tracked_faces)
                tf = _TrackedFace(person, tracker, rect, (cx, cy), frames_visible=1)
                self._tracked_faces.append(tf)
            else:
                tf = self._tracked_faces[index]
                person = tf.person
                tf.tracker = tracker
                tf.last_rect = rect
                tf.last_center = (cx, cy)
                if len(tf.center_history) < 300:
                    tf.center_history.append((cx, cy))
                tf.active = True
                tf.frames_since_inactive = 0
                tf.frames_visible += 1
                tf.frames_since_encoding += 1
                if encoding is not None and (
                    person.face_encoding is None
                    or tf.frames_since_encoding >= _ENCODING_RECOMPUTE_INTERVAL
                ):
                    person.face_encoding = encoding
                    tf.frames_since_encoding = 0

                self._update_person_timing(person, timestamp)
                person.face_thumbnail = self._make_thumbnail(face_crop)
            matched_tracked_indices.add(index)
            output.append((person, eye_landmarks, all_landmarks))

        # Mark unmatched active trackers as inactive; tick inactive counters
        for i, tf in enumerate(self._tracked_faces):
            if i not in matched_tracked_indices:
                if tf.active:
                    tf.active = False
                    tf.frames_since_inactive = 0
                else:
                    tf.frames_since_inactive += 1

        # Discard trackers that exceeded the grace period
        self._tracked_faces = [
            tf
            for tf in self._tracked_faces
            if tf.active or tf.frames_since_inactive <= _INACTIVE_GRACE_FRAMES
        ]

        return output

    # ------------------------------------------------------------------
    # Tracking pass: use correlation trackers (fast, no detection)
    # ------------------------------------------------------------------

    def _tracking_pass(
        self,
        gray: np.ndarray,
        frame: np.ndarray,
        timestamp: float,
    ) -> list[tuple[Person, np.ndarray, np.ndarray]]:
        """Update correlation trackers and extract landmarks."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        output: list[tuple[Person, np.ndarray, np.ndarray]] = []

        for tf in self._tracked_faces:
            if not tf.active:
                continue

            # Update correlation tracker
            confidence = tf.tracker.update(rgb_frame)

            if confidence < _CORRELATION_TRACKER_CONFIDENCE_THRESHOLD:
                tf.active = False
                tf.frames_since_inactive = 0
                continue

            # Get tracked position
            pos = tf.tracker.get_position()
            rect = dlib.rectangle(
                int(pos.left()),
                int(pos.top()),
                int(pos.right()),
                int(pos.bottom()),
            )

            # Clamp to frame bounds
            rect_left = max(0, rect.left())
            rect_top = max(0, rect.top())
            rect_right = min(frame.shape[1], rect.right())
            rect_bottom = min(frame.shape[0], rect.bottom())

            if rect_right <= rect_left or rect_bottom <= rect_top:
                tf.active = False
                continue

            clamped_rect = dlib.rectangle(rect_left, rect_top, rect_right, rect_bottom)

            # Extract landmarks from tracked position
            shape = self._predictor(gray, clamped_rect)
            all_landmarks = np.array(
                [[shape.part(i).x, shape.part(i).y] for i in range(68)],
                dtype=np.float64,
            )
            left_eye = all_landmarks[36:42]
            right_eye = all_landmarks[42:48]
            eye_landmarks = np.array([left_eye, right_eye])

            tf.last_rect = clamped_rect
            tf.last_center = (
                (clamped_rect.left() + clamped_rect.right()) / 2.0,
                (clamped_rect.top() + clamped_rect.bottom()) / 2.0,
            )
            tf.frames_visible += 1

            self._update_person_timing(tf.person, timestamp)

            # Update thumbnail with padding
            rw, rh = rect_right - rect_left, rect_bottom - rect_top
            rpx, rpy = int(rw * 0.3), int(rh * 0.2)
            ct1 = max(0, rect_top - rpy)
            cb1 = min(frame.shape[0], rect_bottom + rpy)
            cl1 = max(0, rect_left - rpx)
            cr1 = min(frame.shape[1], rect_right + rpx)
            face_crop = frame[ct1:cb1, cl1:cr1]
            tf.person.face_thumbnail = self._make_thumbnail(face_crop)

            output.append((tf.person, eye_landmarks, all_landmarks))

        return output

    # ------------------------------------------------------------------
    # Matching logic: weighted encoding + spatial distance
    # ------------------------------------------------------------------

    def _find_best_tracked_match(
        self,
        encoding: np.ndarray | None,
        cx: float,
        cy: float,
        already_matched: set[int],
    ) -> int | None:
        """Use position to rank plausible matches, never to override a mismatch."""
        best_idx = None
        best_score = _WEIGHTED_MATCH_THRESHOLD
        for index, tf in enumerate(self._tracked_faces):
            if index in already_matched or tf.frames_since_inactive > _INACTIVE_GRACE_FRAMES:
                continue
            distance = np.hypot(cx - tf.last_center[0], cy - tf.last_center[1])
            spatial = min(distance / _MAX_SPATIAL_DISTANCE, 1.0)
            previous = tf.person.face_encoding
            if previous is not None and encoding is not None:
                difference = float(np.linalg.norm(previous - encoding))
                if difference >= FACE_MATCH_TOLERANCE:
                    continue
                score = difference * _ENCODING_WEIGHT + spatial * _SPATIAL_WEIGHT
            elif tf.active and not self.scene_changed:
                score = spatial
            else:
                continue
            if score < best_score:
                best_score = score
                best_idx = index
        return best_idx

    # ------------------------------------------------------------------
    # Person merge: combine fragmented identities
    # ------------------------------------------------------------------

    def _merge_persons(self) -> None:
        """Merge persons with similar face encodings to reduce fragmentation.

        When two persons are merged, blink events from the absorbed person
        are transferred to the surviving person.
        """
        if len(self._persons) < 2:
            return

        merged_away: set[int] = set()

        for i in range(len(self._persons)):
            if i in merged_away:
                continue
            pi = self._persons[i]
            if pi.face_encoding is None:
                continue

            for j in range(i + 1, len(self._persons)):
                if j in merged_away:
                    continue
                pj = self._persons[j]
                if pj.face_encoding is None:
                    continue

                dist = float(
                    face_recognition.face_distance([pi.face_encoding], pj.face_encoding)[0]
                )
                if dist < FACE_MATCH_TOLERANCE and (
                    pi.last_seen_at < pj.first_seen_at or pj.last_seen_at < pi.first_seen_at
                ):
                    # Merge pj into pi
                    for event in pj.blink_events:
                        event.person_id = pi.id
                    pi.blink_events.extend(pj.blink_events)
                    pi.blink_events.sort(key=lambda e: e.timestamp)
                    pi.samples.extend(pj.samples)
                    pi.samples.sort(key=lambda sample: sample.frame)
                    pi.is_still_image = pi.is_still_image and pj.is_still_image
                    pi.first_seen_at = min(pi.first_seen_at, pj.first_seen_at)
                    pi.last_seen_at = max(pi.last_seen_at, pj.last_seen_at)
                    pi.total_visible_duration += pj.total_visible_duration
                    pi.analyzable_duration += pj.analyzable_duration
                    merged_away.add(j)

                    # Update tracked faces referencing the merged person
                    for tf in self._tracked_faces:
                        if tf.person is pj:
                            tf.person = pi

        if merged_away:
            self._persons = [p for i, p in enumerate(self._persons) if i not in merged_away]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_encoding(
        rgb_frame: np.ndarray,
        x_min: int,
        y_min: int,
        x_max: int,
        y_max: int,
    ) -> Optional[np.ndarray]:
        """Compute a 128-dim face encoding for the given face region."""
        face_location = [(y_min, x_max, y_max, x_min)]
        encodings = face_recognition.face_encodings(rgb_frame, face_location)
        if encodings:
            return encodings[0]
        return None

    def _create_person(
        self,
        encoding: Optional[np.ndarray],
        face_crop: np.ndarray,
        timestamp: float,
    ) -> Person:
        """Create a new tracked person."""
        if self._next_label_index >= len(PERSON_LABELS):
            label_char = f"#{self._next_label_index + 1}"
        else:
            label_char = PERSON_LABELS[self._next_label_index]

        person_id = f"person_{label_char.lower()}"
        label = f"Person {label_char}"

        thumbnail = self._make_thumbnail(face_crop)

        person = Person(
            id=person_id,
            label=label,
            face_encoding=encoding,
            face_thumbnail=thumbnail,
            first_seen_at=timestamp,
            last_seen_at=timestamp,
            total_visible_duration=0.0,
        )
        self._persons.append(person)
        self._next_label_index += 1
        return person

    @staticmethod
    def _update_person_timing(person: Person, timestamp: float) -> None:
        """Update a person's timing fields."""
        if person.last_seen_at > 0:
            person.total_visible_duration += timestamp - person.last_seen_at
        person.last_seen_at = timestamp

    @staticmethod
    def _make_thumbnail(face_crop: np.ndarray) -> np.ndarray:
        """Resize face crop to 128x128 thumbnail with padding."""
        if face_crop.size == 0:
            return np.zeros((128, 128, 3), dtype=np.uint8)
        return cv2.resize(face_crop, (128, 128), interpolation=cv2.INTER_AREA)
