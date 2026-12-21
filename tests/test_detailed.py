"""Local expression and geometry checks without any network or model dependency."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from blinkcounter.core.detailed import Closure, _measurement, detailed_blinks
from blinkcounter.core.models import EyeSample, Person
from blinkcounter.core.video_analyzer import VideoAnalyzer
from blinkcounter.services.landmarker import SetupError


def observations(values, *, step=1):
    person = Person("a", "A")
    scores = {}
    for i, value in enumerate(values):
        frame = i * step
        person.samples.append(EyeSample(frame, 0.33 - value * 0.4, True, (10, 30, 170, 80)))
        scores[frame] = Closure(value, value)
    return person, scores


@pytest.mark.parametrize("fps,step", [(15, 1), (25, 1), (30, 2), (60, 2), (120, 1)])
def test_bilateral_closure_uses_source_timestamps(fps, step):
    hz = fps // step
    length = round(0.16 * hz)
    person, scores = observations([0.1] * hz + [0.65] * length + [0.1] * hz, step=step)

    (event,) = detailed_blinks(person, scores, fps, step, set())

    assert event.person_id == "a"
    assert event.timestamp == event.peak == 1
    assert event.end_timestamp == pytest.approx(1 + length / hz)
    assert event.ear_value == pytest.approx(0.07)


def test_eye_minimum_can_follow_the_expression_peak():
    person, scores = observations([0.08] * 10 + [0.55, 0.52, 0.36] + [0.07] * 9)
    person.samples[11] = replace(person.samples[11], ear=0.07)

    (event,) = detailed_blinks(person, scores, 30, 1, set())

    assert event.timestamp == 10 / 30
    assert event.peak == 11 / 30
    assert event.end == 13 / 30
    assert event.ear_value == 0.07


@pytest.mark.parametrize("issue", ["wink", "no_dip", "cut", "lost", "gap", "flat"])
def test_requires_a_complete_observable_cycle(issue):
    person, scores = observations([0.1] * 12 + [0.62, 0.61, 0.53] + [0.1] * 15)
    cuts = set()
    if issue == "wink":
        for i in (12, 13, 14):
            scores[i] = Closure(0.95, 0.02)
    if issue in ("no_dip", "flat"):
        person.samples = [replace(s, ear=0.31 if issue == "no_dip" else 0) for s in person.samples]
    if issue == "cut":
        cuts.add(14)
    if issue == "lost":
        person.samples[14] = replace(person.samples[14], usable=False)
        del scores[14]
    if issue == "gap":
        del person.samples[14]
        del scores[14]

    assert not detailed_blinks(person, scores, 30, 1, cuts)


@pytest.mark.parametrize(
    "trace",
    [
        [0.1] * 12 + [0.65] + [0.1] * 12,
        [0.1] * 12 + [0.65] * 25 + [0.1] * 12,
        [0.1] * 12 + [0.65] * 3,
        [0.65] * 3 + [0.1] * 12,
        [0.46] * 10 + [0.56, 0.57, 0.54] + [0.44] * 10,
    ],
)
def test_rejects_isolated_peaks_long_closures_and_missing_context(trace):
    person, scores = observations(trace)

    assert not detailed_blinks(person, scores, 30, 1, set())


def test_double_blink_requires_a_clear_reopening():
    open_eyes = [0.05] * 12
    pair = [0.65] * 3 + [0.05] * 5 + [0.6] * 3
    person, scores = observations(open_eyes + pair + open_eyes)

    events = detailed_blinks(person, scores, 30, 1, set())

    assert [e.peak for e in events] == [12 / 30, 20 / 30]


@pytest.mark.parametrize("option", ["high_confidence", "use_cnn"])
def test_detailed_mode_cannot_bypass_classifier(option):
    with pytest.raises(ValueError, match="detailed"):
        VideoAnalyzer(detailed=True, **{option: True})


@pytest.fixture
def mesh():
    def point(x, y):
        return SimpleNamespace(x=x / 200, y=y / 200, z=0.0)

    landmarks = [point(100, 100) for _ in range(478)]
    landmarks[10], landmarks[152] = point(100, 16), point(100, 178)
    for start, keys in (
        (50, [33, 160, 158, 133, 153, 144]),
        (120, [362, 385, 387, 263, 373, 380]),
    ):
        coords = [(0, 0), (10, -4), (20, -4), (30, 0), (20, 4), (10, 4)]
        for key, (dx, dy) in zip(keys, coords):
            landmarks[key] = point(start + dx, 70 + dy)
    scores = [
        SimpleNamespace(category_name="eyeBlinkRight", score=0.60),
        SimpleNamespace(category_name="eyeBlinkLeft", score=0.56),
    ]
    return SimpleNamespace(face_landmarks=[landmarks], face_blendshapes=[scores])


def test_mesh_coordinates_map_back_to_the_original_frame(mesh):
    sample, closure = _measurement(mesh, 10, (300, 80), (200, 200), (400, 150), (720, 1280))

    assert sample.frame == 10
    assert sample.ear == pytest.approx(8 / 30)
    assert sample.box == (341, 133, 459, 167)
    assert closure == Closure(0.56, 0.60)


@pytest.mark.parametrize(
    "issue", ["other_face", "pose", "missing_landmark", "clipped", "degenerate", "invalid_score"]
)
def test_rejects_unrelated_or_invalid_measurements(mesh, issue):
    expected = (100, 70)
    if issue == "other_face":
        expected = (190, 70)
    elif issue == "pose":
        mesh.face_landmarks[0][33].z = 0.9
    elif issue == "missing_landmark":
        mesh.face_landmarks[0][33].y = float("nan")
    elif issue == "clipped":
        mesh.face_landmarks[0][160].y = -0.01
    elif issue == "degenerate":
        mesh.face_landmarks[0][133].x = mesh.face_landmarks[0][33].x
    else:
        mesh.face_blendshapes[0][0].score = float("nan")

    assert _measurement(mesh, 10, (0, 0), (200, 200), expected, (200, 200)) is None


def test_missing_expression_channel_cannot_be_treated_as_an_open_eye(mesh):
    mesh.face_blendshapes[0].pop()

    with pytest.raises(SetupError, match="both eye"):
        _measurement(mesh, 10, (0, 0), (200, 200), (100, 70), (200, 200))
