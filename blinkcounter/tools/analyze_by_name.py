"""Search YouTube for a person and analyze their blink rate across multiple videos.

Usage:
    python -m blinkcounter.tools.analyze_by_name "Oprah Winfrey"
    python -m blinkcounter.tools.analyze_by_name "David Attenborough" --videos 3
    python -m blinkcounter.tools.analyze_by_name "Taylor Swift" --max-duration 120
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
import time
import warnings

import cv2

from blinkcounter.constants import FACE_MATCH_TOLERANCE
from blinkcounter.core.review import ReviewTrack

# Suppress noisy warnings
warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

# Suppress yt-dlp error output globally
logging.getLogger("yt_dlp").setLevel(logging.CRITICAL)


def search_youtube(query: str, max_results: int = 5) -> list[dict]:
    """Search YouTube for videos matching the query.

    Returns list of dicts with 'title', 'url', 'duration' keys.
    """
    import yt_dlp
    from blinkcounter.services.youtube import get_cookies_from_browser

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "ignoreerrors": True,
        "simulate": True,
        "cachedir": False,
        "extract_flat": "in_playlist",
    }
    cookies = get_cookies_from_browser()
    if cookies:
        ydl_opts["cookiesfrombrowser"] = cookies

    full_name_lower = query.lower().strip()
    # Also match with spaces removed (e.g. "Mr Beast" -> "mrbeast")
    name_nospace = "".join(full_name_lower.split())

    # Search with multiple queries to maximise coverage
    search_queries = [
        f"ytsearch{max_results * 5}:{query}",  # Plain name (matches YouTube's top results)
        f"ytsearch{max_results * 3}:{query} interview",
        f"ytsearch{max_results * 3}:{query} speech talk",
    ]

    seen_urls = set()
    scored = []

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for sq in search_queries:
            try:
                # Suppress yt-dlp stderr output (ERROR lines for unavailable videos)
                import io
                old_stderr = sys.stderr
                sys.stderr = io.StringIO()
                try:
                    results = ydl.extract_info(sq, download=False)
                finally:
                    sys.stderr = old_stderr
            except Exception:
                continue

            for entry in (results or {}).get("entries", []):
                if not entry or (entry.get("duration") or 0) < 120:
                    continue  # Skip videos under 2 min — too short for reliable rates
                url = entry.get("webpage_url") or entry.get("url") or f"https://www.youtube.com/watch?v={entry.get('id', '')}"
                if url in seen_urls:
                    continue
                seen_urls.add(url)

                title_lower = (entry.get("title") or "").lower()
                desc_lower = (entry.get("description") or "").lower()

                title_nospace = "".join(title_lower.split())
                desc_nospace = "".join(desc_lower.split())

                # Check for full name as a phrase in title or description (with or without spaces)
                in_title = full_name_lower in title_lower or name_nospace in title_nospace
                in_desc = full_name_lower in desc_lower or name_nospace in desc_nospace

                # If description is unavailable (extract_flat mode), trust YouTube's search
                # ranking — the query already filtered for relevance.
                has_desc = bool(desc_lower)
                if not in_title and not in_desc:
                    if has_desc:
                        continue  # Description was there but name not mentioned — skip

                # Prefer longer videos (more data = more reliable rate)
                dur = entry.get("duration") or 0
                duration_bonus = min(dur / 300, 2.0)  # Up to 2.0 for 10min+
                score = (3 if in_title else 0) + (1 if in_desc else 0) + duration_bonus
                entry["webpage_url"] = url
                scored.append((score, entry))

    # Sort by score (best matches first) and take top results
    scored.sort(key=lambda x: x[0], reverse=True)
    videos = []
    for _, entry in scored[:max_results]:
        videos.append({
            "title": entry.get("title", "Unknown"),
            "url": entry.get("webpage_url") or entry.get("url") or f"https://www.youtube.com/watch?v={entry.get('id', '')}",
            "duration": int(entry.get("duration") or 0),
        })

    return videos


def download_video(url: str, output_dir: str) -> str:
    """Download a YouTube video, return local path."""
    from blinkcounter.services.youtube import download_video as dl
    return dl(url, output_dir=output_dir)


def trim_video(input_path: str, max_seconds: int = 180) -> str:
    """Trim video to max_seconds, return path to trimmed file."""
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / fps

    if duration <= max_seconds:
        cap.release()
        return input_path

    fd, output_path = tempfile.mkstemp(suffix=".mp4", prefix="blink-trim-")
    os.close(fd)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    max_frames = int(max_seconds * fps)
    count = 0
    while count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
        count += 1

    cap.release()
    out.release()
    return output_path


def find_common_person(all_results: list) -> dict | None:
    """Find the person who appears across the most videos.

    Uses face_recognition encodings to match faces across video results.
    Returns dict with per-video data for the matched person.
    """
    import face_recognition

    if not all_results:
        return None

    # Exclude tracks whose rates cannot be reported.
    video_persons = []
    for video_label, result in all_results:
        persons_with_enc = [
            p for p in result.persons
            if p.face_encoding is not None and p.total_visible_duration > 5
            and ReviewTrack(result, p).rate is not None
        ]
        video_persons.append((video_label, persons_with_enc))

    if not video_persons:
        return None

    # For each person in video 1, check how many other videos they appear in
    best_match = None
    best_video_count = 0

    for _, persons in video_persons:
        for candidate in persons:
            if candidate.face_encoding is None:
                continue

            matched_videos = {}
            for video_label, other_persons in video_persons:
                for other in other_persons:
                    if other.face_encoding is None:
                        continue
                    dist = face_recognition.face_distance(
                        [candidate.face_encoding], other.face_encoding
                    )[0]
                    if dist < FACE_MATCH_TOLERANCE:
                        # Prefer the most usable footage within the same clip.
                        if video_label not in matched_videos or other.measured_seconds > matched_videos[video_label].measured_seconds:
                            matched_videos[video_label] = other

            if len(matched_videos) > best_video_count:
                best_video_count = len(matched_videos)
                best_match = matched_videos

    if not best_match:
        return None

    # Build result
    per_video_rates = {}
    per_video_persons = {}
    total_blinks = 0
    total_analyzable = 0

    for video_label, person in best_match.items():
        per_video_rates[video_label] = person.blinks_per_minute
        per_video_persons[video_label] = person
        total_blinks += person.blink_count
        total_analyzable += person.measured_seconds

    aggregate_rate = (total_blinks / total_analyzable * 60) if total_analyzable > 0 else 0

    return {
        "per_video_rates": per_video_rates,
        "per_video_persons": per_video_persons,
        "aggregate_rate": aggregate_rate,
        "total_analyzable": total_analyzable,
        "total_blinks": total_blinks,
        "video_count": len(best_match),
        "face_thumbnail": next(
            (p.face_thumbnail for p in best_match.values() if p.face_thumbnail is not None),
            None,
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Search YouTube for a person and analyze their blink rate"
    )
    parser.add_argument("name", help="Person's name to search for")
    parser.add_argument(
        "--videos", type=int, default=3,
        help="Number of YouTube videos to search for (default: 3)",
    )
    parser.add_argument(
        "--max-duration", type=int, default=180,
        help="Max seconds per video to analyze (default: 180 = 3 min)",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Directory to save downloaded videos (default: temp dir)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--high-confidence", action="store_true",
        help="Only analyze high-quality segments (frontal, well-lit, stable). "
             "Discards ambiguous periods for more accurate rates on long videos.",
    )
    mode.add_argument("--detailed", action="store_true", help="Use the local MediaPipe model")
    parser.add_argument(
        "--frame-skip", type=int, default=1,
        help="Process every Nth frame. 1=every frame (accurate), 2=2x faster, 3=3x faster (default: 1)",
    )
    parser.add_argument(
        "--cookies-from-browser", default=None,
        help="Browser to load YouTube cookies from (chrome, safari, firefox, edge, brave). "
             "Required when YouTube returns 'Sign in to confirm you're not a bot'. "
             "Also settable via BLINKCOUNTER_COOKIES_BROWSER env var.",
    )
    args = parser.parse_args(argv)
    if not args.name.strip() or min(args.videos, args.max_duration, args.frame_skip) < 1:
        parser.error("Provide a name and positive video count, duration and frame stride.")

    if args.detailed:
        from blinkcounter.services.landmarker import SetupError, load_model

        try:
            load_model()
        except SetupError as exc:
            parser.error(str(exc))

    if args.cookies_from_browser:
        os.environ["BLINKCOUNTER_COOKIES_BROWSER"] = args.cookies_from_browser

    print(f"\n{'='*60}")
    print(f"  BLINK RATE ANALYSIS: {args.name}")
    print(f"{'='*60}\n")

    # Step 1: Search YouTube
    print(f"Searching YouTube for '{args.name}'...")
    # Search for more than needed — some will be skipped (stills, bad data, download failures)
    videos = search_youtube(args.name, max_results=args.videos * 3)

    if not videos:
        print("No videos found!")
        sys.exit(1)

    print(f"Found {len(videos)} videos:")
    for v in videos:
        mins = v["duration"] // 60
        secs = v["duration"] % 60
        print(f"  [{mins}:{secs:02d}] {v['title']}")
    print()

    output_dir = args.output_dir or tempfile.mkdtemp(prefix="blinkcounter_")

    from blinkcounter.core.video_analyzer import VideoAnalyzer

    # Step 2: Download and analyze videos until we have enough good results
    # Skip videos that give bad data (stills, too short analyzable time, download failures)
    all_results = []
    attempted = 0
    min_analyzable = 30  # Minimum seconds of analyzable video to accept
    start = time.time()

    for v in videos:
        if len(all_results) >= args.videos:
            break  # Got enough good results

        attempted += 1
        mins = v["duration"] // 60
        secs = v["duration"] % 60
        print(f"\n  [{len(all_results)+1}/{args.videos}] {v['title'][:60]}")

        # Download
        print(f"         Downloading ({mins}:{secs:02d})...", end=" ", flush=True)
        try:
            from blinkcounter.services.youtube import download_video as dl_video, _get_cache_path
            cached = _get_cache_path(v["url"]).exists()
            original = dl_video(v["url"], output_dir=args.output_dir)
            local_path = trim_video(original, args.max_duration)
            print("cached" if cached else "done")
        except Exception as e:
            print(f"failed ({e})")
            continue

        # Analyze
        print("         Analyzing...", end="", flush=True)
        analyze_start = time.time()

        def _progress(val, msg=""):
            pct = int(val * 100)
            elapsed_so_far = time.time() - analyze_start
            print(f"\r         Analyzing... {pct}% ({elapsed_so_far:.0f}s)", end="", flush=True)

        try:
            analyzer = VideoAnalyzer(
                high_confidence=args.high_confidence,
                frame_skip=args.frame_skip,
                detailed=args.detailed,
            )
            result = analyzer.analyze(local_path, _progress)
            elapsed = time.time() - analyze_start
        except Exception as e:
            print(f"\r         Analyzing... error: {e}")
            continue
        finally:
            if local_path != original:
                os.unlink(local_path)

        if not result.persons:
            print(f"\r         Analyzing... no faces detected ({elapsed:.0f}s) — skipping")
            continue

        main = max(result.persons, key=lambda p: p.measured_seconds)
        analyzable = main.measured_seconds
        track = ReviewTrack(result, main)
        if not track.can_sample_blink:
            print(" ".join(track.rate_notes) + " Skipping.")
            continue

        if analyzable < min_analyzable:
            print(f"\r         Analyzing... only {analyzable:.0f}s analyzable ({elapsed:.0f}s) — skipping")
            continue

        if main.is_still_image:
            print(f"\r         Analyzing... still image detected ({elapsed:.0f}s) — skipping")
            continue

        n_persons = len(result.persons)
        print(f"\r         Analyzing... done! {main.blinks_per_minute:.1f} blinks/min "
              f"({analyzable:.0f}s analyzable, {n_persons} person(s), {elapsed:.0f}s)")
        if track.rate_notes:
            print("         " + " ".join(track.rate_notes))
        all_results.append((v["title"], result))

    total_elapsed = time.time() - start
    print(f"\n  Analyzed {attempted} videos, {len(all_results)} usable ({total_elapsed:.0f}s total)")
    print(f"{'='*60}")

    if len(all_results) < 1:
        print("No videos were successfully analyzed!")
        sys.exit(1)

    # A repeated face is a candidate match, not a verified identity.
    if len(all_results) > 1:
        print(f"\nMatching '{args.name}' across {len(all_results)} videos...")
        common = find_common_person(all_results)

        if common and common["video_count"] > 1:
            if args.output_dir and common.get("face_thumbnail") is not None:
                face_path = os.path.join(output_dir, "matched_face.png")
                cv2.imwrite(face_path, common["face_thumbnail"])
                print(f"  Matched face saved: {face_path}")
            print(f"Candidate match across {common['video_count']} videos (identity unverified)")
            for title, rate in common["per_video_rates"].items():
                print(f"  {rate:5.1f} blinks/min   {title[:60]}")
                matched = ReviewTrack(dict(all_results)[title], common["per_video_persons"][title])
                if matched.rate_notes:
                    print("        " + " ".join(matched.rate_notes))
            print(f"Combined   {common['total_blinks']} blinks   {common['aggregate_rate']:.1f} blinks/min"
                  f"   {common['total_analyzable']:.1f} s usable")
            return
        print("No reliable match across videos.")
    for title, result in all_results:
        primary = max(result.persons, key=lambda p: p.measured_seconds)
        print(f"{title[:60]}   {primary.label}   {primary.blink_count} blinks   "
              f"{primary.blinks_per_minute:.1f} blinks/min   {primary.measured_seconds:.1f} s usable")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nAnalysis interrupted by user.")
        sys.exit(0)
