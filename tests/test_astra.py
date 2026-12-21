"""Offline contract tests. These never invoke a real provider or spend quota."""

import json
import subprocess
from concurrent.futures import CancelledError
from pathlib import Path

import pytest

from blinkcounter.core.evidence import EyeSequence
from blinkcounter.services import astra


def response(finding="closure", states=None):
    if states is None:
        states = ["open", "partial", "closed", "partial", "open"]
    return json.dumps({"states": states, "finding": finding}).encode()


@pytest.mark.parametrize(
    "data",
    [
        b"not-json",
        b"null",
        b"[]",
        b"{}",
        b"x" * 5000,
        response("unknown"),
        response(states=["open"] * 4),
        response(states=["open", "open", "closed", 1, "open"]),
        response(states=["open", "partial", "closed", "partial", "other"]),
        response(finding=[]),
        response(states={}),
        response()[:-1] + b', "extra": "value"}',
    ],
)
def test_rejects_invalid_or_unexpected_model_output(data):
    with pytest.raises(astra.ReviewError, match="invalid review"):
        astra.parse_advice(data, 5, "model")


@pytest.mark.parametrize(
    "states",
    [
        ["open"] * 5,
        ["closed", "partial", "open", "open", "open"],
        ["open", "open", "partial", "closed", "closed"],
    ],
)
def test_closure_needs_positive_visual_evidence(states):
    advice = astra.parse_advice(response(states=states), 5, "model")
    assert advice.verdict == "Unclear"


def test_review_cli_receives_only_preview_and_schema(monkeypatch):
    seen = []
    expected = EyeSequence(b"approved pixels only", (1, 2, 3, 4, 5))
    monkeypatch.setenv("THEBLINKTEST_MODEL", "test-vision")
    monkeypatch.setattr(astra.shutil, "which", lambda name: "/test/codex")

    class Process:
        returncode = 0

        def __init__(self, command, *, cwd, stdin, stdout, stderr):
            seen.append(Path(cwd))
            assert sorted(p.name for p in cwd.iterdir()) == ["eyes.png", "review.json"]
            assert command[:4] == ["/test/codex", "exec", "--model", "test-vision"]
            assert command[command.index("--sandbox") + 1] == "read-only"
            assert "--ephemeral" in command and "--ignore-user-config" in command
            assert (cwd / command[command.index("--image") + 1]).read_bytes() == expected.png
            schema = json.loads((cwd / command[command.index("--output-schema") + 1]).read_text())
            assert schema["properties"]["states"]["maxItems"] == len(expected.frames)
            assert stderr == subprocess.DEVNULL

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def communicate(self, input, timeout):
            assert b"5 numbered crops" in input
            return response(), None

        def poll(self):
            return self.returncode

    monkeypatch.setattr(astra.subprocess, "Popen", Process)

    advice = astra.review(expected, "test-vision")

    assert advice.verdict == "Likely blink"
    assert len(seen) == 1
    assert not seen[0].exists()


@pytest.mark.parametrize("mode", ["timeout", "cancel", "failed", "invalid"])
def test_failures_are_bounded_clean_and_not_retried(tmp_path, monkeypatch, mode):
    # Disposable executable. No network or installed Codex needed.
    marker = tmp_path / "visits"
    program = tmp_path / "codex"
    action = {
        "timeout": "exec sleep 10",
        "cancel": "exec sleep 10",
        "failed": "echo PRIVATE-OUTPUT >&2; exit 1",
        "invalid": "echo PRIVATE-OUTPUT",
    }[mode]
    program.write_text(f"#!/bin/sh\npwd >> '{marker}'\n{action}\n")
    program.chmod(0o700)
    monkeypatch.setattr(astra.shutil, "which", lambda name: str(program))
    monkeypatch.delenv("THEBLINKTEST_MODEL", raising=False)

    with pytest.raises(CancelledError if mode == "cancel" else astra.ReviewError) as exc:
        astra.review(
            EyeSequence(b"preview", tuple(range(5))),
            astra.DEFAULT_MODEL,
            timeout=0.5,
            cancelled=lambda: mode == "cancel" and marker.exists(),
        )

    assert "PRIVATE-OUTPUT" not in str(exc.value)
    (folder,) = marker.read_text().splitlines()
    assert not Path(folder).exists()


def test_missing_cli_never_sends(monkeypatch):
    monkeypatch.setattr(astra.shutil, "which", lambda name: None)
    with pytest.raises(astra.ReviewError, match="Codex CLI"):
        astra.review(EyeSequence(b"unused", ()), astra.DEFAULT_MODEL)


@pytest.mark.parametrize("value", ["--bad-option", "two words", "x/../../", ""])
def test_model_is_a_single_valid_id(monkeypatch, value):
    monkeypatch.setenv("THEBLINKTEST_MODEL", value)
    with pytest.raises(astra.ReviewError):
        astra.configured_model()
