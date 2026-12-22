"""Optional local model setup is explicit, bounded and checksum verified."""

import hashlib
import io
import sys
from concurrent.futures import CancelledError

import pytest

from blinkcounter import cli
from blinkcounter.core.batch_analyzer import BatchAnalyzer
from blinkcounter.services import landmarker

MODEL = b"local model for tests"


@pytest.fixture
def cache(tmp_path, monkeypatch):
    path = tmp_path / "cache" / "model.task"
    monkeypatch.setattr(landmarker, "_CACHE", path)
    monkeypatch.setattr(landmarker, "_CHECKOUT", tmp_path / "checkout.task")
    monkeypatch.setattr(landmarker, "MODEL_BYTES", len(MODEL))
    monkeypatch.setattr(landmarker, "MODEL_SHA256", hashlib.sha256(MODEL).hexdigest())
    monkeypatch.setattr(landmarker, "has_mediapipe", lambda: True)
    monkeypatch.setattr(landmarker, "urlopen", lambda *a, **kw: pytest.fail("unexpected network"))
    return path


def test_setup_downloads_once_and_reuses_only_verified_bytes(cache, monkeypatch):
    calls = []

    def fetch(url, timeout):
        calls.append((url, timeout))
        return io.BytesIO(MODEL)

    monkeypatch.setattr(landmarker, "urlopen", fetch)
    first = landmarker.setup_model()
    second = landmarker.setup_model()

    assert first == second == cache
    assert calls == [(landmarker.MODEL_URL, 30)]
    assert landmarker.load_model() == MODEL
    assert list(cache.parent.iterdir()) == [cache]


def test_local_checkout_also_requires_a_matching_digest(cache):
    landmarker._CHECKOUT.write_bytes(MODEL)

    assert landmarker.load_model() == MODEL
    assert landmarker.setup_model() == landmarker._CHECKOUT
    assert not cache.exists()
    landmarker._CHECKOUT.write_bytes(b"x" * len(MODEL))
    with pytest.raises(landmarker.SetupError, match="missing or damaged"):
        landmarker.load_model()


@pytest.mark.parametrize("body", [MODEL + b"extra", b"partial", b"x" * len(MODEL)])
def test_invalid_download_does_not_replace_existing_file(cache, monkeypatch, body):
    cache.parent.mkdir()
    cache.write_bytes(b"original")
    monkeypatch.setattr(landmarker, "urlopen", lambda *a, **kw: io.BytesIO(body))

    with pytest.raises(landmarker.SetupError, match="integrity"):
        landmarker.setup_model()

    assert cache.read_bytes() == b"original"


def test_cancelled_download_never_reaches_the_cache(cache, monkeypatch):
    monkeypatch.setattr(landmarker, "urlopen", lambda *a, **kw: io.BytesIO(MODEL))

    with pytest.raises(CancelledError):
        landmarker.setup_model(cancelled=lambda: True)

    assert not cache.exists()


def test_network_failure_is_actionable_and_sanitized(cache, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("low-level transcript")

    monkeypatch.setattr(landmarker, "urlopen", fail)
    with pytest.raises(landmarker.SetupError, match="connection") as failure:
        landmarker.setup_model()

    assert "transcript" not in str(failure.value)
    assert not cache.exists()


def test_missing_python_package_has_separate_guidance(cache, monkeypatch):
    monkeypatch.setattr(landmarker, "has_mediapipe", lambda: False)

    with pytest.raises(landmarker.SetupError, match=r"pip install 'theblinktest\[detailed\]'"):
        landmarker.load_model()


def test_missing_model_fails_before_any_youtube_request(cache, monkeypatch, capsys):
    def no_download(*args, **kwargs):
        pytest.fail("YouTube should not be accessed")

    monkeypatch.setattr("blinkcounter.core.batch_analyzer.download_video", no_download)
    monkeypatch.setattr("blinkcounter.services.youtube.download_video", no_download)
    source = "https://youtu.be/AVideoId123"
    monkeypatch.setattr(sys, "argv", ["theblinktest", "video", source, "--detailed"])

    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "setup-detailed" in capsys.readouterr().err
    with pytest.raises(landmarker.SetupError, match="setup-detailed"):
        BatchAnalyzer(detailed=True).analyze([source])


def test_cli_setup_writes_the_verified_model_only_when_requested(cache, monkeypatch, capsys):
    monkeypatch.setattr(landmarker, "urlopen", lambda *a, **kw: io.BytesIO(MODEL))
    monkeypatch.setattr(sys, "argv", ["theblinktest", "setup-detailed"])

    cli.main()

    assert "Verified face model" in capsys.readouterr().out
    assert cache.read_bytes() == MODEL


@pytest.mark.parametrize("subcommand", ["video", "analyze", "gui"])
def test_incompatible_detectors_rejected_before_launch(subcommand, monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["theblinktest", subcommand, "x", "--detailed", "--high-confidence"]
    )

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 2
