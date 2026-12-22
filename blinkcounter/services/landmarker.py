"""Explicit setup for the optional local face landmarker. Analysis stays offline."""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Callable
from concurrent.futures import CancelledError
from http.client import HTTPException
from importlib.util import find_spec
from pathlib import Path
from urllib.request import urlopen

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_BYTES = 3_758_596
MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
_FILENAME = "face_landmarker.task"
_CACHE = Path.home() / ".cache" / "blinkcounter" / "models" / _FILENAME
_CHECKOUT = Path(__file__).resolve().parents[1] / "models" / _FILENAME


class SetupError(ValueError):
    """An actionable setup message safe to display in the GUI and CLI."""


def has_mediapipe() -> bool:
    return find_spec("mediapipe") is not None


def _verified(data: bytes) -> bool:
    return len(data) == MODEL_BYTES and hashlib.sha256(data).hexdigest() == MODEL_SHA256


def _installed() -> tuple[Path, bytes] | None:
    for path in (_CACHE, _CHECKOUT):
        if not path.is_file():
            continue
        try:
            with path.open("rb") as handle:
                data = handle.read(MODEL_BYTES + 1)
        except OSError:
            continue
        if _verified(data):
            return path, data
    return None


def load_model() -> bytes:
    """Return the same bytes we verified. Never download while opening a clip."""
    if not has_mediapipe():
        raise SetupError(
            "Install detailed mode with python -m pip install 'theblinktest[detailed]'."
        )
    installed = _installed()
    if not installed:
        raise SetupError(
            "The local face model is missing or damaged. Run theblinktest setup-detailed."
        )
    return installed[1]


def setup_model(*, cancelled: Callable[[], bool] | None = None) -> Path:
    """Download the pinned public model only on explicit request."""
    installed = _installed()
    if installed:
        return installed[0]
    try:
        with urlopen(MODEL_URL, timeout=30) as response:
            data = response.read(MODEL_BYTES + 1)
    except (HTTPException, OSError) as exc:
        raise SetupError(
            "Could not download the face model. Check the connection and retry."
        ) from exc
    if not _verified(data):
        raise SetupError("The face model failed its integrity check. Nothing was installed.")
    if cancelled and cancelled():
        raise CancelledError()
    try:
        _CACHE.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=_CACHE.parent) as folder:
            staging = Path(folder) / _FILENAME
            staging.write_bytes(data)
            staging.replace(_CACHE)
    except OSError as exc:
        raise SetupError(
            "Could not save the face model. Check your cache folder and free space."
        ) from exc
    return _CACHE
