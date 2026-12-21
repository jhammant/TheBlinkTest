"""Batch analysis of multiple videos with cross-video person matching."""

from __future__ import annotations

import logging
from concurrent.futures import CancelledError
from pathlib import Path
from typing import Callable, Optional

import face_recognition

from blinkcounter.constants import FACE_MATCH_TOLERANCE, PERSON_LABELS
from blinkcounter.core.models import (
    AnalysisResult,
    BatchResult,
    MatchedPerson,
    Person,
    VideoSource,
)
from blinkcounter.core.video_analyzer import Cancelled, VideoAnalyzer
from blinkcounter.services.youtube import download_video

logger = logging.getLogger(__name__)


class BatchAnalyzer:
    """Analyzes multiple videos and matches persons across them."""

    def __init__(self, high_confidence: bool = False, *, detailed: bool = False) -> None:
        self._high_confidence = high_confidence
        self._detailed = detailed

    def analyze(
        self,
        sources: list[str] | list[VideoSource],
        progress_callback: Optional[Callable[[float, str], None]] = None,
        *,
        cancelled: Cancelled | None = None,
    ) -> BatchResult:
        """Analyze a batch of video sources and match persons across videos.

        Args:
            sources: List of video sources to analyze.
            progress_callback: Optional callback receiving (progress 0.0-1.0, status).

        Returns:
            BatchResult with per-video results and cross-video matched persons.
        """
        # Convert strings to VideoSource objects if needed
        video_sources: list[VideoSource] = []
        for s in sources:
            if isinstance(s, str):
                video_sources.append(VideoSource(path_or_url=s))
            else:
                video_sources.append(s)

        video_results: list[AnalysisResult] = []
        total_sources = len(video_sources)

        analyzer = VideoAnalyzer(high_confidence=self._high_confidence, detailed=self._detailed)
        if self._detailed:
            from blinkcounter.services.landmarker import load_model

            load_model()  # Validate setup before accessing any queued YouTube link.
        for idx, source in enumerate(video_sources):

            def report(fraction: float, message: str) -> None:
                if cancelled and cancelled():
                    raise CancelledError()
                if progress_callback:
                    progress_callback(
                        0.98 * (idx + fraction) / total_sources,
                        f"Video {idx + 1} of {total_sources}   {message}",
                    )

            report(0, "Preparing video")
            video_path = source.path_or_url
            download_share = 0.15 if source.is_youtube else 0.0
            if source.is_youtube:
                video_path = download_video(
                    source.path_or_url,
                    progress_callback=lambda p, message: report(p * download_share, message),
                )
            elif not Path(video_path).is_file():
                raise ValueError("Choose an existing local file or a direct YouTube video link.")

            def _video_progress(p: float, message: str = "") -> None:
                report(download_share + p * (1 - download_share), message)

            result = analyzer.analyze(video_path, _video_progress, cancelled=cancelled)
            result.local_path = video_path
            # Override video_source with the original URL/path
            result.video_source = source.path_or_url
            video_results.append(result)

        if progress_callback:
            progress_callback(0.98, "Matching people across videos")

        matched_persons = self._match_persons_across_videos(video_results)

        if progress_callback:
            progress_callback(1.0, "Analysis complete")

        return BatchResult(
            video_results=video_results,
            matched_persons=matched_persons,
        )

    def _match_persons_across_videos(self, results: list[AnalysisResult]) -> list[MatchedPerson]:
        """Match persons across multiple video results using face encodings.

        Groups persons with similar face encodings and builds MatchedPerson
        objects with per-video statistics.
        """
        # Collect all persons with their video source
        videos = {result.video_source: result for result in results}
        all_persons: list[tuple[str, Person]] = []
        for result in results:
            for person in result.persons:
                all_persons.append((result.video_source, person))

        if not all_persons:
            return []

        # Build groups of matched persons using union-find style grouping
        groups: list[list[tuple[str, Person]]] = []

        for video_source, person in all_persons:
            matched_group = None

            if person.face_encoding is not None:
                for group in groups:
                    if any(source == video_source for source, _ in group):
                        continue
                    # Compare against the first person in each group that has an encoding
                    for _, group_person in group:
                        if group_person.face_encoding is not None:
                            matches = face_recognition.compare_faces(
                                [group_person.face_encoding],
                                person.face_encoding,
                                tolerance=FACE_MATCH_TOLERANCE,
                            )
                            if matches[0]:
                                matched_group = group
                                break
                    if matched_group is not None:
                        break

            if matched_group is not None:
                matched_group.append((video_source, person))
            else:
                groups.append([(video_source, person)])

        # Build MatchedPerson objects
        matched_persons: list[MatchedPerson] = []
        for group_idx, group in enumerate(groups):
            label = (
                f"Person {PERSON_LABELS[group_idx]}"
                if group_idx < len(PERSON_LABELS)
                else f"Person {group_idx + 1}"
            )

            per_video_rates: dict[str, float] = {}
            per_video_blink_counts: dict[str, int] = {}
            per_video_durations: dict[str, float] = {}
            per_video_ids: dict[str, str] = {}
            best_thumbnail = None
            best_thumbnail_size = 0
            best_encoding = None

            for video_source, person in group:
                rate = videos[video_source].rate_for(person.blink_count, person.measured_seconds)
                if rate is not None:
                    per_video_rates[video_source] = rate
                per_video_blink_counts[video_source] = person.blink_count
                per_video_durations[video_source] = person.measured_seconds
                per_video_ids[video_source] = person.id

                # Pick the largest face thumbnail as the best one
                if person.face_thumbnail is not None:
                    size = person.face_thumbnail.shape[0] * person.face_thumbnail.shape[1]
                    if size > best_thumbnail_size:
                        best_thumbnail = person.face_thumbnail
                        best_thumbnail_size = size

                if person.face_encoding is not None and best_encoding is None:
                    best_encoding = person.face_encoding

            matched_persons.append(
                MatchedPerson(
                    label=label,
                    face_thumbnail=best_thumbnail,
                    face_encoding=best_encoding,
                    per_video_rates=per_video_rates,
                    per_video_blink_counts=per_video_blink_counts,
                    per_video_durations=per_video_durations,
                    per_video_ids=per_video_ids,
                )
            )

        return matched_persons
