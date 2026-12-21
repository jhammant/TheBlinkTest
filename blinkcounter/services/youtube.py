"""YouTube video download service using yt-dlp."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import parse_qs, urlsplit

import yt_dlp

from blinkcounter.core.models import VideoSource

logger = logging.getLogger(__name__)

# Persistent cache directory for downloaded videos
_CACHE_DIR = Path.home() / ".cache" / "blinkcounter" / "videos"


def get_cookies_from_browser() -> Optional[tuple]:
    """Return a yt-dlp cookiesfrombrowser tuple.

    No browser data is used unless BLINKCOUNTER_COOKIES_BROWSER is set.
    """
    browser = os.environ.get("BLINKCOUNTER_COOKIES_BROWSER", "none").strip().lower()
    if not browser or browser == "none":
        return None
    return (browser,)


def _get_cache_path(url: str) -> Path:
    """Use one full-video cache key across time links, sharing links and Shorts."""
    parsed = urlsplit(url)
    if parsed.path.rstrip("/") == "/watch":
        video_id = parse_qs(parsed.query).get("v", [""])[0]
    else:
        video_id = parsed.path.rstrip("/").rsplit("/", 1)[-1]
    if re.fullmatch(r"[a-zA-Z0-9_-]{11}", video_id):
        url = f"https://www.youtube.com/watch?v={video_id}"
    url_hash = hashlib.md5(url.encode(), usedforsecurity=False).hexdigest()[:12]
    return _CACHE_DIR / f"{url_hash}.mp4"


def download_video(
    url: str,
    output_dir: Optional[str] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> str:
    """Download a video from YouTube using yt-dlp.

    Downloads are cached in ~/.cache/blinkcounter/videos/ so repeated
    analysis of the same video doesn't re-download.

    Args:
        url: YouTube video URL.
        output_dir: Optional directory for a separate working copy.
        progress_callback: Optional callback receiving (progress 0.0-1.0, status).

    Returns:
        Path to the downloaded video file.

    Raises:
        yt_dlp.utils.DownloadError: If the download fails.
    """
    if not VideoSource(url).is_youtube:
        raise ValueError("Enter a YouTube video link.")
    cache_path = _get_cache_path(url)
    if cache_path.is_file() and cache_path.stat().st_size > 0:
        logger.info("Cache hit: %s", cache_path)
        if progress_callback:
            progress_callback(1.0, "Cached")
    else:
        _download_to_cache(url, cache_path, progress_callback)

    if output_dir is None or Path(output_dir).resolve() == _CACHE_DIR.resolve():
        return str(cache_path)
    # Explicit working copies can be trimmed or removed without touching the cache.
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    copy = tempfile.NamedTemporaryFile(
        prefix=f"{cache_path.stem}-", suffix=".mp4", dir=folder, delete=False
    )
    try:
        with copy, cache_path.open("rb") as source:
            shutil.copyfileobj(source, copy)
    except OSError:
        Path(copy.name).unlink(missing_ok=True)
        raise
    return copy.name


def _download_to_cache(
    url: str, cache_path: Path, progress_callback: Optional[Callable[[float, str], None]]
) -> None:
    """Publish one complete download, even if two videos have identical titles."""
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def _progress_hook(d: dict) -> None:
        if progress_callback is None:
            return

        status = d.get("status", "")
        if status == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            downloaded = d.get("downloaded_bytes", 0)
            if total > 0:
                progress = min(downloaded / total, 1.0)
                progress_callback(progress, f"Downloading: {progress:.0%}")
            else:
                progress_callback(0.0, "Downloading...")
        elif status == "finished":
            progress_callback(1.0, "Download complete, processing...")

    completed: list[str] = []
    ydl_opts = {
        "format": (
            "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best"
        ),
        "post_hooks": [completed.append],
        "progress_hooks": [_progress_hook],
        "quiet": True,
        "noprogress": True,
        "noplaylist": True,
        "socket_timeout": 15,
        "no_warnings": True,
    }

    cookies = get_cookies_from_browser()
    if cookies:
        ydl_opts["cookiesfrombrowser"] = cookies

    if progress_callback:
        progress_callback(0.0, "Starting download...")

    with tempfile.TemporaryDirectory(dir=_CACHE_DIR) as stage:
        ydl_opts["outtmpl"] = str(Path(stage) / "video.%(ext)s")
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.extract_info(url, download=True)
        if len(completed) != 1:
            raise yt_dlp.utils.DownloadError("Expected a single completed video download.")
        # The post hook runs after merging streams and knows the actual filename.
        media = Path(completed[0]).resolve()
        if media.parent != Path(stage).resolve() or not media.is_file() or not media.stat().st_size:
            raise yt_dlp.utils.DownloadError("The download produced no usable media file.")
        media.replace(cache_path)

    if progress_callback:
        progress_callback(1.0, "Download complete")
