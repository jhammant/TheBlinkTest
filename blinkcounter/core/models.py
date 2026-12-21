"""Data models for blink detection and analysis."""

from __future__ import annotations

import re
from array import array
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
from urllib.parse import parse_qs, urlsplit

import numpy as np

from blinkcounter.constants import (
    CLASSIFICATION_LOW_MAX,
    CLASSIFICATION_NORMAL_MAX,
    CLASSIFICATION_VERY_LOW_MAX,
    CONSECUTIVE_FRAMES_FOR_BLINK,
    MAX_BLINK_DURATION_MS,
)


class BlinkClassification(Enum):
    """Blink rate classification based on blinks per minute."""

    VERY_LOW = "Very Low"
    LOW = "Low"
    NORMAL = "Normal"
    HIGH = "High"

    @staticmethod
    def from_rate(blinks_per_minute: float) -> BlinkClassification:
        if blinks_per_minute < CLASSIFICATION_VERY_LOW_MAX:
            return BlinkClassification.VERY_LOW
        elif blinks_per_minute < CLASSIFICATION_LOW_MAX:
            return BlinkClassification.LOW
        elif blinks_per_minute < CLASSIFICATION_NORMAL_MAX:
            return BlinkClassification.NORMAL
        else:
            return BlinkClassification.HIGH


class EyeState(Enum):
    """State machine states for blink detection."""

    OPEN = "open"
    CLOSING = "closing"
    CLOSED = "closed"
    OPENING = "opening"


@dataclass
class BlinkEvent:
    """A single detected blink."""

    timestamp: float  # Seconds from video start
    person_id: str
    ear_value: float  # EAR at lowest point of blink
    peak_timestamp: float | None = None  # Lowest measured EAR, in seconds
    end_timestamp: float | None = None  # First reopened frame

    @property
    def peak(self) -> float:
        return self.peak_timestamp if self.peak_timestamp is not None else self.timestamp

    @property
    def end(self) -> float:
        """Last known event time, including manual observations with only a peak."""
        return self.end_timestamp if self.end_timestamp is not None else self.peak

    @property
    def duration_ms(self) -> int | None:
        if self.end_timestamp is None:
            return None
        return round(1000 * (self.end_timestamp - self.timestamp))


@dataclass(frozen=True, slots=True)
class EyeSample:
    """One tracked frame. Keep coordinates, never a copy of the video."""

    frame: int
    ear: float
    usable: bool
    box: tuple[int, int, int, int]  # Tight eye region in source pixels, x1 y1 x2 y2
    bright_patches: bool = False  # Bright areas over both eyes, for review only


@dataclass
class Person:
    """A tracked individual in a video."""

    id: str
    label: str  # "Person A", "Person B", etc.
    face_encoding: Optional[np.ndarray] = None  # 128-dim face_recognition encoding
    face_thumbnail: Optional[np.ndarray] = None  # Cropped face image (BGR)
    blink_events: list[BlinkEvent] = field(default_factory=list)
    first_seen_at: float = 0.0  # Seconds from video start
    last_seen_at: float = 0.0
    total_visible_duration: float = 0.0  # Total seconds on screen
    analyzable_duration: float = 0.0  # Seconds where detection quality was sufficient
    is_still_image: bool = False  # True if face barely moved (likely a static photo)
    samples: list[EyeSample] = field(default_factory=list, repr=False)

    @property
    def blink_count(self) -> int:
        return len(self.blink_events)

    @property
    def blinks_per_minute(self) -> float:
        duration = self.measured_seconds
        if duration < 1.0:
            return 0.0
        return (self.blink_count / duration) * 60.0

    @property
    def measured_seconds(self) -> float:
        # Legacy callers can construct a Person with only total_visible_duration.
        if self.samples or self.analyzable_duration > 0:
            return self.analyzable_duration
        return self.total_visible_duration

    @property
    def classification(self) -> BlinkClassification:
        return BlinkClassification.from_rate(self.blinks_per_minute)


@dataclass
class AnalysisResult:
    """Results from analyzing a single video."""

    video_source: str  # File path or YouTube URL
    duration_seconds: float
    fps: float
    frames_processed: int
    persons: list[Person] = field(default_factory=list)
    local_path: str | None = None  # Replay a cached download without reopening the URL
    frame_step: int = 1
    detector: str = "Standard"
    scene_cuts: frozenset[int] = frozenset()
    irregular_timing: bool = False
    # In-memory checks for decoder seek errors. Excluded from CSV exports.
    frame_checksums: array = field(default_factory=lambda: array("I"), repr=False)

    @property
    def person_count(self) -> int:
        return len(self.persons)

    @property
    def sample_fps(self) -> float:
        return self.fps / self.frame_step

    @property
    def can_sample_blink(self) -> bool:
        """Two low samples and a reopening must fit inside the duration limit."""
        return self.sample_fps * MAX_BLINK_DURATION_MS >= 1000 * CONSECUTIVE_FRAMES_FOR_BLINK

    def rate_for(self, count: int, seconds: float) -> float | None:
        """Return a rate only for a measurable interval of this recording."""
        return 60 * count / seconds if seconds >= 1 and self.can_sample_blink else None


@dataclass
class VideoSource:
    """A video to be analyzed - either a local file or YouTube URL."""

    path_or_url: str
    label: str = ""  # Optional user-friendly label

    @property
    def youtube_id(self) -> str | None:
        """Stable ID for display and cache lookup, without sharing parameters."""
        if not self.is_youtube:
            return None
        parsed = urlsplit(self.path_or_url)
        if parsed.path.rstrip("/") == "/watch":
            video_id = parse_qs(parsed.query).get("v", [""])[0]
        else:
            video_id = parsed.path.rstrip("/").rsplit("/", 1)[-1]
        return video_id if re.fullmatch(r"[a-zA-Z0-9_-]{11}", video_id) else None

    @property
    def is_youtube(self) -> bool:
        try:
            url = urlsplit(self.path_or_url)
            host = url.hostname or ""
            if (
                url.scheme not in {"http", "https"}
                or url.username is not None
                or url.port is not None
            ):
                return False
            parts = url.path.strip("/").split("/")
            if host in {"youtu.be", "www.youtu.be"}:
                return len(parts) == 1 and bool(parts[0])
            if host != "youtube.com" and not host.endswith(".youtube.com"):
                return False
            if parts == ["watch"]:
                return bool(parse_qs(url.query).get("v"))
            return (
                len(parts) == 2 and parts[0] in {"shorts", "live", "embed", "v"} and bool(parts[1])
            )
        except ValueError:
            return False


@dataclass
class BatchResult:
    """Results from analyzing multiple videos with cross-video person matching."""

    video_results: list[AnalysisResult] = field(default_factory=list)
    matched_persons: list[MatchedPerson] = field(default_factory=list)


@dataclass
class MatchedPerson:
    """A suggested match. Only measurable clips have entries in per_video_rates."""

    label: str  # "Person A", etc.
    face_thumbnail: Optional[np.ndarray] = None
    face_encoding: Optional[np.ndarray] = None
    per_video_rates: dict[str, float] = field(default_factory=dict)  # video_source -> bpm
    per_video_blink_counts: dict[str, int] = field(default_factory=dict)
    per_video_durations: dict[str, float] = field(default_factory=dict)  # seconds
    per_video_ids: dict[str, str] = field(default_factory=dict)  # source -> local person id

    @property
    def average_blinks_per_minute(self) -> float:
        if not self.per_video_rates:
            return 0.0
        return sum(self.per_video_rates.values()) / len(self.per_video_rates)

    @property
    def classification(self) -> BlinkClassification:
        return BlinkClassification.from_rate(self.average_blinks_per_minute)
