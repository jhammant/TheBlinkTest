"""Exercise the real Qt widgets, signals, player and worker threads offscreen."""

import csv
import os
import time

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")
from PyQt6.QtCore import QPoint, Qt, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QFileDialog, QLabel, QMessageBox

from blinkcounter.core.models import AnalysisResult, BatchResult, MatchedPerson, VideoSource
from blinkcounter.gui.comparison import Comparison, MinuteDialog, video_name
from blinkcounter.gui.demo import demo_result
from blinkcounter.gui.main_window import MainWindow
from blinkcounter.gui.player import FrameReader
from blinkcounter.gui.review_dialog import AdviceDialog, ReviewDialog
from blinkcounter.gui.theme import install_theme
from blinkcounter.sample_videos import SAMPLE_VIDEOS
from blinkcounter.services import astra, landmarker

CLICK = Qt.MouseButton.LeftButton


def test_minute_dialog_jumps_and_exports_reviewed_counts(window, monkeypatch, tmp_path):
    from dataclasses import replace

    source = demo_result()
    source.duration_seconds = 130
    person = source.persons[0]
    person.samples = [
        replace(person.samples[i % 720], frame=i) for i in range(3900) if i < 1800 or i >= 3600
    ]
    person.analyzable_duration = 70
    window.show_result(source, demo=True)
    result = window.results
    result.exclude.click()
    observed = []

    def choose():
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, MinuteDialog):
            observed.append(dialog.table.item(0, 1).text())
            observed.append(dialog.table.item(1, 4).text())
            dialog.table.setCurrentCell(2, 0)
            observed.append(dialog.note.text())
            dialog.accept()
        elif dialog:
            dialog.reject()

    QTimer.singleShot(60, choose)
    QTest.keyClick(result, Qt.Key.Key_M)
    output = tmp_path / "minutes.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(output), "CSV"))
    window.export_menu.actions()[2].trigger()

    assert observed == ["5", "—", "One blink changes this rate by 6.0/min."]
    assert result.player.frame == 3600
    assert result.by_minute.isVisible()
    assert result.dirty  # A minute summary cannot restore the edited event list.
    with output.open() as file:
        first, middle, final = csv.DictReader(file)
    assert first["Total Blinks"] == "5"
    assert middle["Blinks/Min"] == ""
    assert final["Blinks/Min"] == "0.00"


def test_reader_decodes_initial_frames_in_order_after_jumping_back(monkeypatch, tmp_path):
    """A seek can claim success and silently land on the next keyframe."""
    video = tmp_path / "sample.avi"
    video.touch()
    seeks = []
    closed = []

    class Decoder:
        def __init__(self, path):
            self.next = 0

        def set(self, prop, frame):
            seeks.append(frame)
            self.next = frame if frame >= 60 else 250
            return True

        def get(self, prop):
            return self.next

        def grab(self):
            self.next += 1
            return True

        def read(self):
            self.grab()
            return True, np.full((2, 2, 3), self.next - 1, np.uint16)

        def release(self):
            closed.append(self)

    monkeypatch.setattr(cv2, "VideoCapture", Decoder)
    previous = AnalysisResult(str(video), 10, 30, 300)
    del previous.frame_checksums
    reader = FrameReader(previous)

    frames = [int(reader.read(i)[0, 0, 0]) for i in (55, 230, 0, 2, 55)]
    reader.close()

    assert frames == [55, 230, 0, 2, 55]
    assert seeks == [230]
    assert len(closed) == 2


def test_reader_fails_closed_on_inaccurate_seek(monkeypatch, tmp_path):
    from unittest.mock import Mock

    video = tmp_path / "sample.avi"
    video.touch()
    capture = Mock()
    capture.set.return_value = True
    capture.get.return_value = 250.0
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: capture)
    reader = FrameReader(AnalysisResult(str(video), 10, 30, 300))

    with pytest.raises(ValueError, match="seek"):
        reader.read(156)

    capture.read.assert_not_called()
    capture.release.assert_called_once()


def test_reader_recovers_shifted_pixels_and_rejects_changed_source(monkeypatch, tmp_path):
    from zlib import crc32

    path = tmp_path / "uneven.avi"
    path.touch()
    result = AnalysisResult(str(path), 10, 30, 300)

    def frame(index):
        return np.full((2, 2, 3), index, np.uint16)

    result.frame_checksums.extend(crc32(frame(i)) for i in range(300))

    class ShiftedDecoder:
        def __init__(self, path):
            self.index = 0

        def set(self, prop, index):
            self.index = index
            return True

        def get(self, prop):
            return self.index

        def grab(self):
            self.index += 1
            return True

        def read(self):
            self.grab()
            return True, frame(self.index - 1 + 12)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", ShiftedDecoder)
    reader = FrameReader(result)

    assert np.array_equal(reader.read(200), frame(200))
    assert np.array_equal(reader.read(201), frame(201))
    result.frame_checksums[202] = crc32(frame(999))
    with pytest.raises(ValueError, match="verify"):
        reader.read(202)
    reader.close()


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    install_theme(application)
    return application


@pytest.fixture
def window(app, monkeypatch):
    def offline(*args, **kwargs):
        raise AssertionError("The desktop suite must not call a model")

    monkeypatch.setattr(astra, "review", offline)
    monkeypatch.setattr(landmarker, "setup_model", offline)
    win = MainWindow()
    win.show()
    app.processEvents()
    yield win
    if win.results:
        win.results.dirty = False
    if win.worker:
        win.worker.requestInterruption()
        win.worker.wait(5000)
        app.processEvents()
    win.close()
    win.deleteLater()
    app.processEvents()


def wait_until(test, timeout=5):
    deadline = time.monotonic() + timeout
    while not test() and time.monotonic() < deadline:
        QTest.qWait(15)
    assert test()


def test_offline_demo_review_replay_corrections_and_exports(window, tmp_path, monkeypatch):
    QTest.mouseClick(window.sources.example.try_demo, CLICK)
    QTest.qWait(50)
    result = window.results
    assert result.track.count == 6
    assert result.rate.text() == "15.0"
    assert result.player.frame == 0
    assert result.track.dip_frames() == (90,)
    assert result.dips.isVisible()
    assert not result.dirty

    QTest.mouseClick(result.replay, CLICK)
    assert result.player.timer.isActive()
    assert result.player.frame < 54
    wait_until(lambda: not result.player.timer.isActive())
    assert result.player.frame > 54
    QTest.mouseClick(result.sheet, CLICK, pos=QPoint(12, 12))
    assert result.player.frame == result.sequence.frames[0]
    QTest.keyClick(result, Qt.Key.Key_Right)
    assert result.player.frame == result.sequence.frames[0] + 1

    QTest.mouseClick(result.exclude, CLICK)
    assert result.track.count == 5
    assert result.track.person.blink_count == 6
    assert result.rate.text() == "12.5"
    assert result.dirty
    QTest.mouseClick(result.keep, CLICK)
    assert result.track.count == 6
    QTest.mouseClick(result.zoom, CLICK)
    assert result.timeline.end - result.timeline.start == pytest.approx(6)
    QTest.mouseClick(result.zoom, CLICK)
    QTest.mouseClick(result.timeline, CLICK, pos=QPoint(result.timeline.width() // 2, 40))
    assert abs(result.player.frame - 360) <= 1
    QTest.mouseClick(result.player.add_btn, CLICK)
    assert result.track.count == 7
    assert result.item.manual

    events = tmp_path / "events.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(events), ""))
    window.export_menu.actions()[0].trigger()

    assert not result.dirty
    with events.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 7
    assert sum(row["Origin"] == "Manual" for row in rows) == 1
    QTest.mouseClick(result.reset, CLICK)
    assert result.track.count == 6
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Cancel)
    QTest.mouseClick(window.back, CLICK)
    assert window.results is result
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Discard)
    QTest.mouseClick(window.back, CLICK)
    assert window.results is None
    assert result.player.reader is None


@pytest.mark.parametrize("model", ["gpt-6.3-astra", "W" * 100], ids=["default", "long"])
def test_review_notice_stays_below_crops_even_at_minimum_height(window, model):
    window.demo()
    dialog = ReviewDialog(window.results.sequence, model, window)
    dialog.show()
    notice = dialog.findChild(QLabel, "copy")

    for with_error in (False, True):
        if with_error:
            dialog.message.setText("Review unavailable. Check Codex sign-in and your connection.")
            dialog.message.show()
        dialog.resize(dialog.width(), 1)
        QTest.qWait(30)

        assert dialog.width() <= 950
        assert dialog.preview.geometry().bottom() < notice.geometry().top()
        assert notice.height() >= notice.heightForWidth(notice.width())
        assert model in notice.text().replace("\u200b", "")
        assert notice.geometry().bottom() < dialog.cancel.geometry().top()
        if with_error:
            assert notice.geometry().bottom() < dialog.message.geometry().top()
            assert dialog.message.geometry().bottom() < dialog.cancel.geometry().top()
        assert dialog.rect().contains(dialog.send.geometry())
    dialog.close()


def test_model_preview_in_bounds_cancel_and_confirm(window, monkeypatch, tmp_path):
    window.demo()
    result = window.results
    sent = []
    sizes = []
    monkeypatch.setenv("THEBLINKTEST_MODEL", "test-model")

    def review(sequence, model, **kwargs):
        sent.append((sequence, model))
        return astra.Advice(model, "Unclear", "Occluded", ("obscured",) * len(sequence.frames))

    def interact(confirm):
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, ReviewDialog):
            sizes.append(
                (
                    dialog.rect().contains(dialog.preview.geometry()),
                    dialog.preview.size(),
                    dialog.preview.pixmap().size(),
                )
            )
            QTest.mouseClick(dialog.send if confirm else dialog.cancel, CLICK)

    monkeypatch.setattr(astra, "review", review)
    QTimer.singleShot(25, lambda: interact(False))
    QTest.mouseClick(result.ask, CLICK)
    assert not sent
    assert not result.dirty
    QTimer.singleShot(25, lambda: interact(True))
    QTest.mouseClick(result.ask, CLICK)

    assert len(sizes) == 2
    assert all(inside and actual == expected for inside, actual, expected in sizes)
    assert sent == [(result.sequence, "test-model")]
    assert result.item.advice.verdict == "Unclear"
    assert result.track.count == 6
    assert result.item.status == "Detected"
    assert result.ask.text() == "View Astra review"
    assert result.dirty

    def inspect_local_response():
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, AdviceDialog):
            QTest.mouseClick(dialog.tiles[4], CLICK)
        elif dialog:
            dialog.reject()

    result.events.setCurrentRow(1)
    result.events.setCurrentRow(0)
    QTimer.singleShot(25, inspect_local_response)
    QTest.mouseClick(result.ask, CLICK)
    path = tmp_path / "events.csv"
    result.session.export(path, events=True)

    assert len(sent) == 1
    assert result.sequence is sent[0][0]
    assert result.player.frame == result.sequence.frames[4]
    with path.open() as handle:
        first = next(csv.DictReader(handle))
    assert first["Eye states"].split() == ["obscured"] * len(result.sequence.frames)
    assert tuple(map(int, first["Reviewed frames (0-based)"].split())) == result.sequence.frames


def test_comparison_weights_checked_clips_and_preserves_edits_after_sort(window):
    clips = [demo_result() for _ in range(3)]
    for name, clip in zip(("short", "long", "unmatched"), clips, strict=True):
        clip.video_source = name
    clips[0].persons[0].analyzable_duration = 12.0
    match = MatchedPerson("A", per_video_ids={"short": "demo", "long": "demo"})
    window.show_result(BatchResult(clips, [match]), demo=True)
    result = window.results
    result.exclude.click()

    dialog = Comparison(result.session, result)
    dialog.table.sortItems(1, Qt.SortOrder.AscendingOrder)
    dialog.table.selectRow(0)
    assert dialog.selected_index() == 1
    assert "1 clip" in dialog.total.text()
    assert "15.0 per minute" in dialog.total.text()
    assert "11 blinks" not in dialog.total.text()
    dialog.table.item(0, 0).setCheckState(Qt.CheckState.Checked)
    dialog.table.item(1, 0).setCheckState(Qt.CheckState.Checked)
    assert "11 blinks in 36.0 usable seconds" in dialog.total.text()
    assert "18.3 per minute" in dialog.total.text()
    dialog.table.selectRow(2)
    assert "18.3 per minute" in dialog.total.text()
    dialog.clear_checks.click()
    assert "1 clip" in dialog.total.text()
    assert "15.0 per minute" in dialog.total.text()
    dialog.close()


def test_manual_comparison_can_override_a_bad_suggestion_and_reopen(window, tmp_path):
    from copy import deepcopy

    first, second = demo_result(), demo_result()
    first.video_source, second.video_source = "first", "second"
    other = deepcopy(second.persons[0])
    other.id, other.label = "other", "Second track"
    other.blink_events = []
    second.persons.append(other)
    match = MatchedPerson("A", per_video_ids={"first": "demo", "second": "demo"})
    window.show_result(BatchResult([first, second], [match]), demo=True)
    session = window.results.session
    dialog = Comparison(session, window.results)
    dialog.show()
    QApplication.processEvents()
    dialog.table.sortItems(1, Qt.SortOrder.DescendingOrder)
    checks = {
        item.data(Qt.ItemDataRole.UserRole): item
        for item in (dialog.table.item(i, 0) for i in range(3))
    }

    assert all(item.checkState() == Qt.CheckState.Unchecked for item in checks.values())
    checks[1].setCheckState(Qt.CheckState.Checked)
    checks[0].setCheckState(Qt.CheckState.Checked)
    assert "12 blinks in 48.0 usable seconds" in dialog.total.text()
    dialog.table.setCurrentItem(checks[2])
    QTest.keyClick(dialog.table, Qt.Key.Key_Space)
    assert checks[1].checkState() == Qt.CheckState.Unchecked
    assert "6 blinks in 48.0 usable seconds" in dialog.total.text()
    assert "7.5 per minute" in dialog.total.text()
    dialog.close()

    reopened = Comparison(session, window.results)
    assert "7.5 per minute" in reopened.total.text()
    output = tmp_path / "selection.csv"
    session.export(output, events=False)
    with output.open() as handle:
        rows = list(csv.DictReader(handle))
    assert [row["Suggested match"] for row in rows] == ["A", "A", ""]
    assert [row["Selected for comparison"] for row in rows] == ["1", "0", "1"]
    assert [row["Total Blinks"] for row in rows] == ["6", "6", "0"]
    reopened.clear_checks.click()
    assert not session.comparison
    assert not reopened.clear_checks.isEnabled()
    reopened.close()


def test_comparison_of_two_tracks_in_one_clip_never_combines_them(window):
    from copy import deepcopy

    clip = demo_result()
    other = deepcopy(clip.persons[0])
    other.id, other.label = "other", "Other"
    other.blink_events.clear()
    clip.persons.append(other)
    window.show_result(clip, demo=True)
    dialog = Comparison(window.results.session, window.results)

    dialog.show()
    dialog.table.sortItems(3, Qt.SortOrder.AscendingOrder)
    dialog.table.selectRow(0)

    assert not dialog.clear_checks.isVisible()
    assert not dialog.table.item(0, 0).flags() & Qt.ItemFlag.ItemIsUserCheckable
    assert "0 blinks in 24.0 usable seconds" in dialog.total.text()
    dialog.close()


def test_comparison_opens_on_reviewed_track_and_keeps_sources_readable(window):
    clips = [demo_result() for _ in range(18)]
    for i, clip in enumerate(clips):
        clip.video_source = f"recording {i:02d}.mp4"
    window.show_result(BatchResult(clips), demo=True)
    session = window.results.session
    dialog = Comparison(session, window.results, session.tracks[-1])
    dialog.resize(770, 410)
    dialog.show()
    QApplication.processEvents()

    table = dialog.table
    selected = table.visualItemRect(table.currentItem())

    assert dialog.selected_index() == len(clips) - 1
    assert table.viewport().rect().contains(selected)
    assert table.columnWidth(1) >= 90
    assert not session.comparison
    dialog.close()


def test_limits_follow_clip_selection_and_fit_the_small_window(window):
    short, clear = demo_result(), demo_result()
    short.video_source = "https://youtu.be/A12345_b-66?si=sharing"
    short.persons[0].analyzable_duration = 10
    short.frame_step = 4
    clear.video_source = "Clear local clip"
    clear.duration_seconds = clear.persons[0].analyzable_duration = 60
    window.resize(950, 680)

    window.show_result(BatchResult([short, clear]), demo=True)
    QTest.qWait(30)
    result = window.results

    assert result.sources.currentText() == "YouTube · A12345_b-66"
    assert result.rate_note.isVisible()
    assert "6.0/min" in result.rate_note.text()
    assert "7.5 samples/s" in result.rate_note.text()
    assert result.sheet.geometry().bottom() < result.keep.geometry().top()
    result.sources.setCurrentIndex(1)
    assert result.rate_note.isHidden()
    assert result.rate_note.text() == ""
    assert result.coverage.text() == "100%"


def test_undersampled_source_does_not_lower_a_matched_total(window):
    slow, clear = demo_result(), demo_result()
    slow.frame_step = 12
    slow.video_source, clear.video_source = "slow", "clear"
    match = MatchedPerson("A", per_video_ids={"slow": "demo", "clear": "demo"})
    window.show_result(BatchResult([slow, clear], [match]), demo=True)

    result = window.results
    dialog = Comparison(result.session, result)
    dialog.table.sortItems(1, Qt.SortOrder.DescendingOrder)
    dialog.table.selectRow(0)

    assert result.rate.text() == "—"
    assert "timing rules" in result.rate_note.text()
    assert dialog.table.item(0, 6).text() == "No rate"
    assert "Rate unavailable" in dialog.total.text()
    for i in (0, 1):
        dialog.table.item(i, 0).setCheckState(Qt.CheckState.Checked)
    assert "6 blinks in 24.0 usable seconds" in dialog.total.text()
    assert "excludes" in dialog.rate_note.text()
    dialog.close()


@pytest.mark.parametrize("valid_blinks", [0, 1])
def test_comparison_includes_measured_zero_but_skips_unavailable_rate(window, valid_blinks):
    brief, measured = demo_result(), demo_result()
    brief.video_source, measured.video_source = "brief", "measured"
    brief.persons[0].analyzable_duration = 0.8
    brief.persons[0].blink_events = brief.persons[0].blink_events[:1]
    measured.persons[0].blink_events = measured.persons[0].blink_events[:valid_blinks]
    match = MatchedPerson("A", per_video_ids={"brief": "demo", "measured": "demo"})
    window.show_result(BatchResult([brief, measured], [match]), demo=True)

    dialog = Comparison(window.results.session, window.results)

    for i in (0, 1):
        dialog.table.item(i, 0).setCheckState(Qt.CheckState.Checked)
    for row in (0, 1):
        dialog.table.selectRow(row)
        assert "1 of 2 clips" in dialog.total.text()
        expected = "1 blink" if valid_blinks else "0 blinks"
        assert f"{expected} in 24.0 usable seconds" in dialog.total.text()
        assert f"{valid_blinks * 2.5:.1f} per minute" in dialog.total.text()
        assert "excludes" in dialog.rate_note.text()
    dialog.close()


def test_comparison_cannot_create_a_rate_from_two_unmeasurable_tracks(window):
    clips = [demo_result(), demo_result()]
    for index, clip in enumerate(clips):
        clip.video_source = str(index)
        clip.persons[0].analyzable_duration = 0.6
        clip.persons[0].blink_events.clear()
    match = MatchedPerson("A", per_video_ids={"0": "demo", "1": "demo"})
    window.show_result(BatchResult(clips, [match]), demo=True)

    dialog = Comparison(window.results.session, window.results)

    for i in (0, 1):
        dialog.table.item(i, 0).setCheckState(Qt.CheckState.Checked)
    assert "Rate unavailable" in dialog.total.text()
    assert "0 of 2 clips" in dialog.total.text()
    assert "per minute" not in dialog.total.text()
    assert "0 blinks" not in dialog.total.text()
    dialog.close()


def test_inspect_current_frame_without_a_hint_or_automatic_blink(window):
    window.demo()
    result = window.results
    result.player.seek(200)
    assert result.player.frame not in result.track.dip_frames()

    QTest.keyClick(window.export, Qt.Key.Key_I)

    assert result.player.frame == 200 and 200 in result.sequence.frames
    assert result.item.status == "Uncounted"
    assert result.add_dip.isVisible() and result.next_dip.isVisible()
    assert result.ask.isEnabled()
    assert not result.dirty and result.track.count == 6
    result.player.seek(54)
    QTest.mouseClick(result.player.inspect, CLICK)
    assert result.item is result.track.items[0]
    assert result.events.currentRow() == 0
    assert result.track.count == 6 and not result.dirty
    assert not result.add_dip.isVisible()


def test_review_trace_dips_without_counting_until_added(window, tmp_path):
    source = demo_result()
    del source.persons[0].blink_events[0]
    window.show_result(source, demo=True)
    result = window.results
    first, second = result.track.dip_frames()
    assert result.dips.isVisible()
    assert result.count.text() == "5"
    assert not result.add_dip.isVisible()

    QTest.mouseClick(result.dips, CLICK)
    assert result.item.status == "Uncounted"
    assert result.events.currentRow() == -1
    assert result.player.frame == first and first in result.sequence.frames
    assert result.add_dip.isVisible() and result.next_dip.isVisible()
    assert not result.keep.isVisible() and not result.exclude.isVisible()
    QTest.keyClick(window.export, Qt.Key.Key_K)
    QTest.keyClick(window.export, Qt.Key.Key_X)
    assert result.count.text() == "5" and not result.dirty
    QTest.keyClick(window.export, Qt.Key.Key_D)
    assert result.player.frame == second
    result.next_dip.click()
    assert result.player.frame == first
    result.events.setCurrentRow(0)
    assert result.keep.isVisible() and not result.add_dip.isVisible()
    x = round(result.timeline._x(second / source.fps))
    QTest.mouseClick(result.timeline, CLICK, pos=QPoint(x, 7))
    assert result.player.frame == second
    result.replay.click()
    assert result.player.timer.isActive()
    result.add_dip.click()

    assert result.item.manual and result.item.status == "Added"
    assert result.player.frame == second
    assert result.count.text() == "6" and result.dirty
    assert not result.next_dip.isVisible()
    assert result.track.dip_frames() == (first,)
    path = tmp_path / "decisions.csv"
    result.session.export(path, events=True)
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    assert rows[0]["Origin"] == "Manual" and rows[0]["Counted"] == "1"
    result.reset.click()
    assert result.track.dip_frames() == (first, second)
    assert result.count.text() == "5"


def test_dip_review_is_opt_in_and_does_not_count_model_advice(window, monkeypatch):
    source = demo_result()
    source.persons[0].blink_events.clear()
    window.show_result(source, demo=True)
    result = window.results
    seen = []

    def review(sequence, model, **kwargs):
        seen.append(sequence)
        return astra.Advice(model, "Likely blink", "Reopens", ("open",) * len(sequence.frames))

    def respond(confirm):
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, ReviewDialog):
            QTest.mouseClick(dialog.send if confirm else dialog.cancel, CLICK)
        elif dialog:
            dialog.reject()

    monkeypatch.setattr(astra, "review", review)
    result.dips.click()
    QTimer.singleShot(25, lambda: respond(False))
    result.ask.click()
    assert not seen and not result.dirty
    QTimer.singleShot(25, lambda: respond(True))
    result.ask.click()
    assert seen == [result.sequence]
    assert result.item.status == "Uncounted" and result.count.text() == "0"
    assert result.track.minutes()[0].count == 0
    assert result.dirty
    result._scrub(90)
    assert result.item is None and not result.ask.isEnabled()
    result.dips.click()
    assert result.ask.text() == "View Astra review"
    result.add_dip.click()
    assert result.item.advice.verdict == "Likely blink"
    assert result.count.text() == "1"
    assert len(result.track.export_items()) == 1
    result.reset.click()
    assert len(seen) == 1 and result.count.text() == "0"
    assert result.track.export_items()[0].status == "Uncounted"


def test_next_flag_wraps_and_stops_showing_after_decisions(window):
    demo = demo_result()
    for index in (1, 4):
        event = demo.persons[0].blink_events[index]
        event.ear_value = 0.23
    window.show_result(demo, demo=True)
    result = window.results
    assert result.next_flag.text() == "Next flag (2)"
    result.events.setCurrentRow(5)

    result.next_flag.click()
    assert result.events.currentRow() == 1
    result.keep.click()
    result.next_flag.click()
    assert result.events.currentRow() == 4
    result.exclude.click()

    assert not result.next_flag.isVisible()
    assert result.progress.text() == "2 of 6 checked"
    assert result.track.count == 5
    result.reset.click()
    assert result.next_flag.isVisible()
    assert result.next_flag.text() == "Next flag (1)"


def test_keyboard_decisions_advance_once_and_wrap_to_unchecked_events(window):
    window.demo()
    result = window.results
    result.events.setCurrentRow(5)
    window.export.setFocus()
    QTest.qWait(25)

    QTest.keyClick(window.export, Qt.Key.Key_X)
    assert result.events.currentRow() == 0
    assert result.track.count == 5
    for _ in range(5):
        QTest.keyClick(result, Qt.Key.Key_K)

    assert result.progress.text() == "6 of 6 checked"
    assert result.events.currentRow() == 4
    assert result.track.items[5].status == "Excluded"
    assert result.track.count == 5
    assert result.track.person.blink_count == 6


def test_cancel_during_model_review_leaves_original_intact(window, monkeypatch):
    from concurrent.futures import CancelledError

    window.demo()
    result = window.results

    def wait_for_cancel(sequence, model, *, cancelled):
        deadline = time.monotonic() + 2
        while not cancelled() and time.monotonic() < deadline:
            time.sleep(0.01)
        raise CancelledError()

    monkeypatch.setattr(astra, "review", wait_for_cancel)
    dialog = ReviewDialog(result.sequence, "test-model", result)
    dialog.show()
    dialog.send.click()
    assert dialog.worker is not None
    dialog.reject()
    wait_until(lambda: dialog.worker is None)

    assert not dialog.isVisible()
    assert dialog.advice is None
    assert not result.dirty


def test_switching_video_preserves_review_state_and_keeps_empty_tracks_usable(window):
    first = demo_result()
    empty = AnalysisResult("Empty clip", 24, 30, 720)
    window.show_result(BatchResult(video_results=[first, empty]), demo=True)
    result = window.results
    result.exclude.click()

    result.sources.setCurrentIndex(1)
    assert result.track is None
    assert result.empty.isVisible()
    assert not result.ask.isEnabled()
    assert not result.player.add_btn.isEnabled()
    assert not result.player.inspect.isEnabled()
    result.sources.setCurrentIndex(0)

    assert result.count.text() == "5"
    assert result.item.status == "Excluded"
    assert result.player.frame == round(result.item.event.peak * 30)


def test_queue_url_validation_and_deduplication(window, tmp_path):
    sources = window.sources
    sources.url.setText("https://example.com/?youtube.com")
    sources.start.click()
    assert not sources.paths
    assert sources.message.isVisible()
    clip = tmp_path / "local.mp4"
    clip.touch()
    sources.url.clear()
    sources.add_sources([str(clip), str(clip)])
    sources.url.setText("https://youtu.be/abc123")
    QTest.keyClick(sources.url, Qt.Key.Key_Return)
    assert sources.start.text() == "Analyze 2 videos"
    assert sources.list.count() == 2
    sources.remove_selected()
    assert sources.paths == [str(clip.resolve())]


def test_examples_have_consistent_names_and_never_start_automatically(window):
    sources = window.sources
    actions = sources.examples.menu().actions()
    assert len(actions) == len(SAMPLE_VIDEOS) > 1
    for action, (video_id, title) in zip(actions, SAMPLE_VIDEOS.items()):
        action.trigger()
        url = sources.url.text()
        assert VideoSource(url).youtube_id == video_id
        assert action.text() == title == video_name(AnalysisResult(url, 30, 30, 900))
        assert window.worker is None
        sources.add_link()
        assert sources.list.currentItem().text() == title
        assert sources.list.currentItem().toolTip() == url
    assert len(sources.paths) == len(SAMPLE_VIDEOS)


def test_shared_links_do_not_double_count_the_same_video(window):
    sources = window.sources
    original = "https://youtu.be/H8VdMxTxgKA?t=13"
    sources.add_sources([original])
    sources.url.setText("https://www.youtube.com/watch?v=H8VdMxTxgKA&list=sample")
    assert sources.start.text() == "Analyze video"

    sources.add_link()
    sources.add_sources(["https://youtube.com/shorts/H8VdMxTxgKA"])

    assert sources.paths == [original]
    assert sources.list.count() == 1
    assert sources.list.item(0).toolTip() == original


def test_real_worker_handles_video_with_no_faces(window, tmp_path):
    video = str(tmp_path / "empty.avi")
    writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 24, (160, 120))
    assert writer.isOpened()
    for _ in range(12):
        writer.write(np.zeros((120, 160, 3), np.uint8))
    writer.release()

    window.sources.add_sources([video])
    QTest.mouseClick(window.sources.start, CLICK)
    assert window.worker is not None
    wait_until(lambda: window.worker is None, timeout=15)

    assert window.results is not None
    assert window.results.empty.isVisible()
    assert not window.export.isEnabled()
    assert not window.results.ask.isEnabled()
    assert window.results.player.reader.last == 11


def test_analysis_worker_error_allows_retry(window, tmp_path):
    clip = tmp_path / "corrupt.mp4"
    clip.write_bytes(b"unreadable video")
    window.sources.add_sources([str(clip)])
    window.sources.start.click()
    wait_until(lambda: window.worker is None, timeout=15)
    assert window.results is None
    assert "Cannot open video" in window.sources.message.text()
    assert window.sources.start.isEnabled()


def test_optional_detector_setup_does_not_start_a_job(window, monkeypatch):
    sources = window.sources
    instructions = []
    monkeypatch.setattr(landmarker, "has_mediapipe", lambda: False)
    monkeypatch.setattr(QMessageBox, "information", lambda *args: instructions.append(args[2]))

    assert sources.detector.currentData() == "standard"
    sources.detector.setCurrentIndex(sources.detector.findData("detailed"))
    sources.start.click()

    assert window.worker is None
    assert len(instructions) == 1
    assert "'theblinktest[gui,detailed]'" in instructions[0] and "setup-detailed" in instructions[0]
    sources.detector.setCurrentIndex(sources.detector.findData("standard"))
    assert not sources.start.isEnabled()


def test_model_download_retries_and_preserves_unsubmitted_url(window, monkeypatch):
    sources = window.sources
    url = "https://youtu.be/H8VdMxTxgKA"
    requests = []

    def load():
        if len(requests) < 2:
            raise landmarker.SetupError("Missing")
        return b"verified"

    def setup(*, cancelled):
        requests.append(cancelled())
        if len(requests) == 1:
            raise landmarker.SetupError("Download failed")

    monkeypatch.setattr(landmarker, "has_mediapipe", lambda: True)
    monkeypatch.setattr(landmarker, "load_model", load)
    monkeypatch.setattr(landmarker, "setup_model", setup)
    sources.url.setText(url)
    sources.detector.setCurrentIndex(sources.detector.findData("detailed"))
    assert not requests
    assert "3.8 MB" in sources.start.text()
    sources.start.click()
    wait_until(lambda: window.worker is None)
    assert sources.message.isVisible() and sources.message.text() == "Download failed"
    assert sources.start.isEnabled()

    sources.start.click()
    wait_until(lambda: window.worker is None)

    assert requests == [False, False]
    assert sources.mode_note.text() == "Ready offline"
    assert sources.start.text() == "Analyze video"
    assert not sources.message.isVisible()
    assert sources.url.text() == url and not sources.paths
    assert window.results is None


@pytest.mark.parametrize("mode", ["standard", "detailed", "strict"])
def test_analysis_worker_selects_one_local_detector(window, tmp_path, monkeypatch, mode):
    from blinkcounter.core import batch_analyzer

    selected = []

    def analyze(analyzer, *args, **kwargs):
        selected.append((analyzer._detailed, analyzer._high_confidence))
        return BatchResult([demo_result()])

    clip = tmp_path / "movie.mp4"
    clip.touch()
    monkeypatch.setattr(batch_analyzer.BatchAnalyzer, "analyze", analyze)
    monkeypatch.setattr(landmarker, "has_mediapipe", lambda: True)
    monkeypatch.setattr(landmarker, "load_model", lambda: b"verified")
    sources = window.sources
    sources.add_sources([str(clip)])
    sources.detector.setCurrentIndex(sources.detector.findData(mode))

    sources.start.click()
    wait_until(lambda: window.worker is None)

    assert selected == [(mode == "detailed", mode == "strict")]
    assert window.results is not None
