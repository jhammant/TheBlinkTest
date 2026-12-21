"""Local calibration may repair a drifting baseline, never a missing observation."""

from dataclasses import replace

import pytest

from blinkcounter.core.blink_detector import BlinkStateMachine
from blinkcounter.core.local_blinks import refine_blinks
from blinkcounter.core.models import BlinkEvent, EyeSample, Person


def track(values, step=1):
    person = Person("a", "A")
    person.samples = [
        EyeSample(i * step, value, True, (100, 50, 220, 90)) for i, value in enumerate(values)
    ]
    return person


@pytest.mark.parametrize("fps,step", [(15, 1), (24, 1), (30, 1), (30, 2), (60, 1), (120, 2)])
def test_recovers_a_blink_after_a_change_of_open_level(fps, step):
    hz = fps // step
    length = round(0.15 * hz)
    person = track([0.18] * (hz * 2) + [0.32] * hz + [0.18] * length + [0.32] * hz, step)
    machine = BlinkStateMachine(person.id)
    for sample in person.samples:
        assert machine.update(sample.ear, sample.frame / fps) is None

    refine_blinks(person, fps, step, set())

    (event,) = person.blink_events
    assert event.person_id == "a"
    assert event.timestamp == event.peak == 3.0
    assert event.end_timestamp == pytest.approx(3 + length / hz)
    assert event.ear_value == 0.18


@pytest.mark.parametrize("interruption", ["unusable", "missing", "cut", "movement"])
def test_will_not_infer_across_lost_eyes_or_a_cut(interruption):
    person = track([0.30] * 12 + [0.18, 0.11, 0.14] + [0.31] * 12)
    cuts = set()
    if interruption == "unusable":
        person.samples[14] = replace(person.samples[14], usable=False)
    elif interruption == "missing":
        del person.samples[14]
    elif interruption == "cut":
        cuts.add(14)
    else:
        person.samples[14] = replace(person.samples[14], box=(200, 50, 320, 90))

    refine_blinks(person, 30, 1, cuts)

    assert not person.blink_events


@pytest.mark.parametrize(
    "values",
    [
        [0.30] * 12 + [0.11] + [0.30] * 12,
        [0.30] * 12 + [0.12] * 21 + [0.30] * 12,
        [0.12] * 4 + [0.30] * 12,
        [0.30] * 12 + [0.12] * 4,
        [0.30] * 12 + [0.19] * 3 + [0.18] * 12,
    ],
)
def test_rejects_noise_sustained_closure_and_one_way_changes(values):
    person = track(values)

    refine_blinks(person, 30, 1, set())

    assert not person.blink_events


def test_effective_frame_rate_too_low_to_recover():
    person = track([0.30] * 12 + [0.14, 0.11] + [0.31] * 12, step=3)

    refine_blinks(person, 30, 3, set())

    assert not person.blink_events


def test_rechecks_slow_drift_and_preserves_confirmed_timing():
    person = track([0.22] * 15 + [0.20] * 3 + [0.23] * 15 + [0.12, 0.10, 0.11] + [0.23] * 15)
    shallow = BlinkEvent(0.5, "a", 0.20, 0.5, 0.6)
    original = BlinkEvent(1.1, "a", 0.10, 34 / 30, 1.2)
    person.blink_events = [shallow, original]

    refine_blinks(person, 30, 1, set())

    assert person.blink_events == [original]
    assert person.blink_events[0] is original


def test_adjacent_blinks_do_not_calibrate_each_other_or_duplicate():
    person = track([0.30] * 12 + [0.13] * 5 + [0.27] * 3 + [0.19] * 3 + [0.30] * 12)
    original = [
        BlinkEvent(12 / 30, "a", 0.13, 12 / 30, 17 / 30),
        BlinkEvent(20 / 30, "a", 0.19, 20 / 30, 23 / 30),
    ]
    person.blink_events = original.copy()

    refine_blinks(person, 30, 1, set())

    assert person.blink_events == original


def test_intermittent_reopening_cannot_add_another_blink_inside_a_cycle():
    person = track([0.30] * 12 + [0.15] * 3 + [0.27] * 5 + [0.11] * 3 + [0.30] * 12)
    original = BlinkEvent(12 / 30, "a", 0.11, 20 / 30, 23 / 30)
    person.blink_events = [original]

    refine_blinks(person, 30, 1, set())

    assert person.blink_events == [original]
