"""Interactive event review, with one shared time axis per source."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
from PyQt6.QtCore import QRect, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QKeySequence, QPainter, QPixmap, QShortcut
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from blinkcounter.core.evidence import EyeSequence, eye_sequence
from blinkcounter.core.models import AnalysisResult, BatchResult
from blinkcounter.core.review import Decision, ReviewItem, ReviewSession, ReviewTrack
from blinkcounter.gui.charts import Timeline
from blinkcounter.gui.comparison import Comparison, MinuteDialog, video_name
from blinkcounter.gui.player import Player
from blinkcounter.gui.review_dialog import AdviceDialog, ReviewDialog
from blinkcounter.gui.theme import (
    BLUE,
    INK,
    MUTED,
    RED,
    TEAL,
    Selector,
    bgr_image,
    button,
    clock_text,
    label,
    rule,
    set_font,
)
from blinkcounter.services.astra import ReviewError, configured_model


class FrameStrip(QLabel):
    """Click a tile to check it at source resolution in the player."""

    seek = pyqtSignal(int)

    def __init__(self) -> None:
        super().__init__()
        self.frames = ()
        self.setWordWrap(True)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedSize(282, 111)
        self.setStyleSheet("background: #EFF3FA; color: #506581; border-radius: 6px;")
        self.setAccessibleName("Eye sequence")

    def set_sequence(self, sequence: EyeSequence | None) -> None:
        self.clear()
        self.frames = sequence.frames if sequence else ()
        self.setCursor(
            Qt.CursorShape.PointingHandCursor if sequence else Qt.CursorShape.ArrowCursor
        )
        self.setToolTip("Select a crop to view that frame in the player." if sequence else "")
        if sequence:
            pixels = QPixmap()
            pixels.loadFromData(sequence.png)
            scaled = pixels.scaled(
                self.size() * 2,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            scaled.setDevicePixelRatio(2)
            self.setPixmap(scaled)

    def mousePressEvent(self, event) -> None:
        if not self.frames or event.button() != Qt.MouseButton.LeftButton:
            return
        size = self.pixmap().deviceIndependentSize()
        x = event.position().x() - (self.width() - size.width()) / 2
        y = event.position().y() - (self.height() - size.height()) / 2
        if 0 <= x < size.width() and 0 <= y < size.height():
            rows = (len(self.frames) + 2) // 3
            index = 3 * int(rows * y / size.height()) + int(3 * x / size.width())
            if index < len(self.frames):
                self.seek.emit(self.frames[index])


class EventRow(QStyledItemDelegate):
    """Draw a compact list with aligned time, duration and decision columns."""

    def sizeHint(self, option, index) -> QSize:
        return QSize(245, 38)

    def paint(self, painter: QPainter, option, index) -> None:
        item: ReviewItem = index.data(Qt.ItemDataRole.UserRole)
        painter.save()
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        rect = option.rect
        if selected:
            painter.fillRect(rect, QColor("#E8EFFF"))
            painter.fillRect(QRect(rect.left(), rect.top(), 3, rect.height()), QColor(BLUE))
        elif option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(rect, QColor("#F4F7FB"))
        color = RED if not item.counted else (TEAL if item.decision == Decision.KEEP else MUTED)
        set_font(painter, 13, selected)
        painter.setPen(QColor(BLUE if selected else INK))
        left = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
        right = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight
        painter.drawText(rect.adjusted(13, 0, 0, 0), left, clock_text(item.event.peak))
        set_font(painter, 12)
        painter.setPen(QColor(MUTED))
        duration = item.event.duration_ms
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, f"{duration} ms" if duration else "—")
        flag = item.flag if item.decision == Decision.PENDING else ""
        painter.setPen(QColor("#935518" if flag else color))
        painter.drawText(rect.adjusted(0, 0, -12, 0), right, flag or item.status)
        painter.restore()


class ResultsWidget(QWidget):
    def __init__(self, result: AnalysisResult | BatchResult, *, demo: bool = False) -> None:
        super().__init__()
        self.session = ReviewSession(result)
        self.demo = demo
        self.track: ReviewTrack | None = None
        self.item: ReviewItem | None = None
        self.sequence = None
        self.dirty = False
        self.video_tracks: list[ReviewTrack] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 16, 22, 18)
        layout.setSpacing(12)
        layout.addWidget(self._summary())
        body = QHBoxLayout()
        body.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(11)
        self.player = Player()
        self.player.add.connect(self._add)
        self.player.inspect.clicked.connect(self._inspect_current)
        left.addWidget(self.player, 1)
        left.addWidget(self._chart())
        self.player.position.connect(self.timeline.set_frame)
        body.addLayout(left, 1)
        body.addWidget(self._inspector())
        layout.addLayout(body, 1)
        self.notice = label("", "warning", wrap=True)
        self.notice.hide()
        layout.addWidget(self.notice)
        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.timeout.connect(self.notice.hide)
        self._shortcuts = []
        for key, callback in (
            ("Space", self.player.toggle),
            ("Left", lambda: self.player.step(-1)),
            ("Right", lambda: self.player.step(1)),
            ("R", self._replay),
            ("K", lambda: self._decide_and_advance(Decision.KEEP)),
            ("X", lambda: self._decide_and_advance(Decision.EXCLUDE)),
            ("F", self._next_flag),
            ("D", self._next_dip),
            ("I", self._inspect_current),
            ("M", self._by_minute),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            # The toolbar can have focus when a review first opens.
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.setAutoRepeat(key in {"Left", "Right"})
            shortcut.activated.connect(callback)
            self._shortcuts.append(shortcut)
        self._source_changed(0)
        if self.demo:
            self.player.seek(0)

    def _summary(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("panel")
        summary = QVBoxLayout(panel)
        summary.setContentsMargins(16, 11, 16, 11)
        summary.setSpacing(8)
        row = QHBoxLayout()
        summary.addLayout(row)
        row.setSpacing(16)
        self.sources = Selector()
        self.sources.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.sources.setMinimumContentsLength(10)
        self.sources.setAccessibleName("Video")
        for index, video in enumerate(self.session.videos):
            self.sources.addItem(video_name(video))
            self.sources.setItemData(
                index, f"{video.video_source}\n{video.detector}", Qt.ItemDataRole.ToolTipRole
            )
        self.sources.setMinimumWidth(150)
        self.sources.setMaximumWidth(350)
        self.sources.currentIndexChanged.connect(self._source_changed)
        if len(self.session.videos) == 1:
            video = self.session.videos[0]
            name = label(video_name(video), "bold")
            name.setToolTip(video.video_source)
            name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            info = QVBoxLayout()
            info.setSpacing(3)
            info.addWidget(name)
            kind = "Offline demo" if self.demo else video.detector
            detail = label(f"{kind}   /   {video.fps:.2f} fps", "caption")
            detail.setToolTip(f"{video.frames_processed:,} frames processed")
            info.addWidget(detail)
            row.addLayout(info, 1)
        else:
            row.addWidget(self.sources, 1)
        self.people = Selector()
        self.people.setAccessibleName("Person")
        self.people.setIconSize(QSize(26, 26))
        self.people.currentIndexChanged.connect(self._track_changed)
        row.addWidget(self.people)
        if len(self.session.tracks) > 1:
            compare = button("Compare", "ghost", "chart", BLUE)
            compare.clicked.connect(self._compare)
            row.addWidget(compare)
        self.count = label("", "value")
        self.rate = label("", "value")
        self.measured = label("", "value")
        self.coverage = label("", "value")
        self.coverage.setToolTip(
            "Time with usable eye measurements divided by the entire video length. "
            "Even at full coverage the detector can miss blinks or count partial closures."
        )
        for name, value in (
            ("Blinks", self.count),
            ("Per minute", self.rate),
            ("Usable time", self.measured),
            ("Coverage", self.coverage),
        ):
            row.addWidget(rule(True))
            metric = QVBoxLayout()
            metric.setContentsMargins(0, 0, 4, 0)
            metric.setSpacing(0)
            metric.addWidget(value)
            metric.addWidget(label(name, "caption"))
            row.addLayout(metric)
        self.rate_note = label("", "rateNote", wrap=True)
        self.rate_note.setAccessibleName("Blink rate limitations")
        summary.addWidget(self.rate_note)
        return panel

    def _chart(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("panel")
        box = QVBoxLayout(panel)
        box.setContentsMargins(12, 6, 12, 8)
        box.setSpacing(2)
        header = QHBoxLayout()
        header.addSpacing(5)
        header.addWidget(label("Eye openness", "bold"))
        header.addSpacing(6)
        legend = label("●   Blink", "small")
        legend.setStyleSheet(f"color: {TEAL}")
        header.addWidget(legend)
        header.addStretch()
        self.seek_hint = label("Drag to seek", "small")
        header.addWidget(self.seek_hint)
        self.dips = button("", "ghost")
        self.dips.setStyleSheet("color: #8C4E11; padding: 2px 4px; font-size: 13px;")
        self.dips.setToolTip(
            "Review an uncounted drop in eye opening (D). It could be a blink, a glance "
            "or a tracking error. Only adding a blink changes the total."
        )
        self.dips.clicked.connect(self._next_dip)
        header.addWidget(self.dips)
        self.by_minute = button("By minute", "ghost", "chart", BLUE)
        self.by_minute.setToolTip("Compare rates across each minute of this track (M)")
        self.by_minute.clicked.connect(self._by_minute)
        header.addWidget(self.by_minute)
        self.zoom = button("Zoom to 6 s", "ghost", "zoom")
        self.zoom.setCheckable(True)
        self.zoom.toggled.connect(self._zoom)
        header.addWidget(self.zoom)
        box.addLayout(header)
        self.timeline = Timeline()
        self.timeline.seek.connect(self._scrub)
        self.timeline.inspect_dip.connect(self._inspect_frame)
        box.addWidget(self.timeline)
        return panel

    def _inspector(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setFixedWidth(312)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 14, 14, 15)
        layout.setSpacing(8)
        header = QHBoxLayout()
        header.addWidget(label("Blink events", "heading"))
        header.addStretch()
        self.progress = label("", "caption")
        header.addWidget(self.progress)
        self.next_flag = button("", "ghost")
        self.next_flag.setStyleSheet("color: #8C4E11; padding: 1px 4px; font-size: 13px;")
        self.next_flag.setToolTip(
            "Jump to an unchecked event with a gap, shallow dip or unusual timing (F)."
        )
        self.next_flag.clicked.connect(self._next_flag)
        header.addWidget(self.next_flag)
        layout.addLayout(header)
        layout.addWidget(rule())
        self.events = QListWidget()
        self.events.setObjectName("events")
        self.events.setItemDelegate(EventRow(self.events))
        self.events.setAccessibleName("Blink events")
        self.events.setMinimumHeight(44)
        self.events.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.events.setMouseTracking(True)
        self.events.setUniformItemSizes(True)
        self.events.itemClicked.connect(self._jump_to_item)
        self.events.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.events.currentRowChanged.connect(self._select)
        layout.addWidget(self.events, 1)
        self.empty = label("", "copy", wrap=True)
        layout.addWidget(self.empty, 1)
        layout.addWidget(rule())
        details = QHBoxLayout()
        details.setSpacing(2)
        self.selected = label("", "bold")
        self.selected.setStyleSheet("font-size: 13px; font-weight: 600;")
        details.addWidget(self.selected)
        details.addStretch()
        self.replay = button("Replay", "ghost", "play", BLUE)
        self.replay.setToolTip("Play the selected blink with context (R)")
        self.replay.clicked.connect(self._replay)
        details.addWidget(self.replay)
        self.reset = button("", "ghost", "restore", MUTED)
        self.reset.setToolTip("Undo this decision or remove an added event")
        self.reset.setAccessibleName("Reset selected event")
        self.reset.clicked.connect(self._reset)
        details.addWidget(self.reset)
        layout.addLayout(details)
        self.sheet = FrameStrip()
        self.sheet.seek.connect(self.player.seek)
        layout.addWidget(self.sheet)
        actions = QHBoxLayout()
        self.keep = button("Keep", "keep", "check", TEAL)
        self.exclude = button("Exclude", "exclude", "close", RED)
        self.keep.setToolTip("Keep this event. Press K to keep and visit the next unchecked blink.")
        self.exclude.setToolTip(
            "Exclude this event. Press X to exclude and visit the next unchecked blink."
        )
        for control, decision in ((self.keep, Decision.KEEP), (self.exclude, Decision.EXCLUDE)):
            control.setCheckable(True)
            control.clicked.connect(
                lambda checked, d=decision: self._decide(d if checked else Decision.PENDING)
            )
            actions.addWidget(control)
        self.add_dip = button("Count this dip", "keep", "plus", TEAL)
        self.add_dip.setToolTip("Add a manual blink at the time shown above the eye crops.")
        self.add_dip.clicked.connect(self._add_dip)
        self.next_dip = button("Next dip")
        self.next_dip.clicked.connect(self._next_dip)
        actions.addWidget(self.add_dip)
        actions.addWidget(self.next_dip)
        layout.addLayout(actions)
        self.ask = button("Review with Astra", "astra", "astra", "#423CA7")
        self.ask.clicked.connect(self._ask)
        layout.addWidget(self.ask)
        self.advice = label("", "caption", wrap=True)
        self.advice.setMinimumHeight(37)
        layout.addWidget(self.advice)
        return panel

    def _source_changed(self, index: int) -> None:
        video = self.session.videos[index]
        self.player.set_source(video, self.demo)
        self.video_tracks = self.session.for_video(video)
        self.video_tracks.sort(key=lambda t: t.person.measured_seconds, reverse=True)
        self.people.blockSignals(True)
        self.people.clear()
        for track in self.video_tracks:
            person = track.person
            thumbnail = QIcon()
            if person.face_thumbnail is not None:
                thumbnail = QIcon(QPixmap.fromImage(bgr_image(person.face_thumbnail)))
            self.people.addItem(thumbnail, person.label)
        self.people.blockSignals(False)
        self.people.setVisible(bool(self.video_tracks) and not self.demo)
        self.zoom.setEnabled(video.duration_seconds > 6 and bool(self.video_tracks))
        self.by_minute.setVisible(video.duration_seconds > 60 and bool(self.video_tracks))
        self.zoom.setChecked(False)
        self._track_changed(0)

    def _track_changed(self, index: int) -> None:
        self.track = self.video_tracks[index] if 0 <= index < len(self.video_tracks) else None
        self.player.set_track(self.track)
        self.timeline.set_track(self.track)
        self.notice.hide()
        self._refresh_list(0)
        if not self.item:
            self.player.seek(
                round(self.track.person.first_seen_at * self.track.video.fps) if self.track else 0
            )

    def _refresh_list(self, index: int) -> None:
        self.events.blockSignals(True)
        self.events.clear()
        items = self.track.items if self.track else []
        for item in items:
            row = QListWidgetItem()
            row.setData(Qt.ItemDataRole.UserRole, item)
            row.setData(
                Qt.ItemDataRole.AccessibleTextRole,
                f"{clock_text(item.event.peak)}, {item.flag or item.status}",
            )
            if item.flag:
                row.setToolTip(f"{item.flag}. Review this event in the footage before deciding.")
            self.events.addItem(row)
        self.events.setVisible(bool(items))
        self.empty.setVisible(not items)
        if not self.track:
            message = (
                "No usable face track. Try a closer, well-lit view or turn off high confidence."
            )
        elif not self.track.person.measured_seconds:
            message = (
                "No usable view of both eyes. Try a closer shot with the person facing the camera."
            )
        else:
            message = (
                "No blinks detected. Choose a frame and use Inspect to check the eye sequence."
            )
        self.empty.setText(message)
        self.events.setCurrentRow(min(index, len(items) - 1))
        self.events.blockSignals(False)
        self._select(self.events.currentRow())

    def _jump_to_item(self, row: QListWidgetItem) -> None:
        # Re-clicking the selected event also returns from playback to its peak.
        if self.track:
            item = row.data(Qt.ItemDataRole.UserRole)
            self.player.seek(round(item.event.peak * self.track.video.fps))

    def _select(self, row: int, *, seek: bool = True) -> None:
        item = self.track.items[row] if self.track and 0 <= row < len(self.track.items) else None
        self._preview(item, seek=seek)

    def _preview(self, item: ReviewItem | None, *, seek: bool = True) -> None:
        self.pause()
        self.item = item
        self.timeline.selected = self.item
        self.timeline.invalidate()
        self.sequence = None
        self.sheet.set_sequence(None)
        if self.item:
            event = self.item.event
            if seek:
                self.player.seek(round(event.peak * self.track.video.fps))
            detail = (
                "Uncounted" if item.decision == Decision.UNCOUNTED else f"EAR {event.ear_value:.3f}"
            )
            self.selected.setText(f"{clock_text(event.peak)}   {detail}")
            self.selected.setToolTip(f"Eye aspect ratio at this frame is {event.ear_value:.3f}.")
            try:
                self.sequence = self.item.reviewed_sequence or eye_sequence(
                    self.track,
                    event,
                    self.player.reader.read,
                )
                self.sheet.set_sequence(self.sequence)
            except (ValueError, cv2.error) as exc:
                self.sheet.setText(str(exc))
        else:
            self.selected.setText("Frame review")
            self.sheet.setText("Select an event to see the eye sequence.")
        self._update_metrics()

    def _update_metrics(self) -> None:
        track, item = self.track, self.item
        self.count.setText(str(track.count) if track else "—")
        self.rate.setText(f"{track.rate:.1f}" if track and track.rate is not None else "—")
        seconds = track.person.measured_seconds if track else 0
        self.measured.setText(f"{seconds:.1f} s" if track else "—")
        self.coverage.setText(f"{track.coverage:.0%}" if track else "—")
        notes = " ".join(track.rate_notes) if track else ""
        self.rate_note.setText(notes)
        self.rate_note.setVisible(bool(notes))
        self.rate.setToolTip(notes)
        n = len(track.items) if track else 0
        reviewed = sum(i.decision != Decision.PENDING for i in track.items) if track else 0
        self.progress.setText(f"{reviewed} of {n} checked" if n else "")
        flags = track.flagged_indices() if track else []
        self.progress.setVisible(not flags)
        self.next_flag.setVisible(bool(flags))
        self.next_flag.setText(f"Next flag ({len(flags)})")
        dips = track.dip_frames() if track else ()
        inspecting = bool(item and item.decision == Decision.UNCOUNTED)
        frame = round(item.event.peak * track.video.fps) if inspecting else None
        at_dip = frame in dips
        self.seek_hint.setVisible(not dips)
        self.dips.setVisible(bool(dips))
        if at_dip:
            self.dips.setText(f"○  Dip {dips.index(frame) + 1} of {len(dips)}")
        else:
            self.dips.setText(f"○  Review dips ({len(dips)})")
        self.keep.setVisible(not inspecting)
        self.exclude.setVisible(not inspecting)
        self.add_dip.setVisible(inspecting)
        self.add_dip.setText("Count this dip" if at_dip else "Count as blink")
        self.next_dip.setVisible(inspecting and len(dips) > int(at_dip))
        self.reset.setVisible(not inspecting)
        self.keep.setEnabled(bool(item and not item.manual))
        self.replay.setEnabled(bool(item))
        self.exclude.setEnabled(bool(item))
        self.reset.setEnabled(bool(item and (item.manual or item.decision != Decision.PENDING)))
        self.keep.setChecked(bool(item and item.decision == Decision.KEEP))
        self.exclude.setChecked(bool(item and item.decision == Decision.EXCLUDE))
        self.ask.setEnabled(self.sequence is not None)
        self.ask.setText("View Astra review" if item and item.advice else "Review with Astra")
        if item and item.advice:
            self.advice.setText(f"{item.advice.verdict}. {item.advice.evidence}")
            self.advice.setToolTip(f"{item.advice.model}   " + " → ".join(item.advice.states))
        elif inspecting:
            self.advice.setText("Check for a closure and reopening. The count is unchanged.")
            self.advice.setToolTip("")
        else:
            self.advice.setText("Preview the eye crops before sending. You decide what counts.")
            self.advice.setToolTip("")

    def _next_flag(self) -> None:
        if not self.track:
            return
        flags = self.track.flagged_indices()
        if flags:
            current = self.events.currentRow()
            index = next((i for i in flags if i > current), flags[0])
            if current == index:
                self._replay()
            else:
                self.events.setCurrentRow(index)

    def _next_dip(self) -> None:
        if not self.track or not (frames := self.track.dip_frames()):
            return
        frame = frames[0]
        if self.item and self.item.decision == Decision.UNCOUNTED:
            current = round(self.item.event.peak * self.track.video.fps)
            frame = next((f for f in frames if f > current), frames[0])
        self._inspect_frame(frame)

    def _inspect_current(self) -> None:
        if self.player.inspect.isEnabled():
            self._inspect_frame(self.player.frame)

    def _inspect_frame(self, frame: int) -> None:
        if not self.track:
            return
        try:
            item = self.track.inspect_frame(frame)
        except ValueError as exc:
            self._message(str(exc))
            return
        row = -1 if item.decision == Decision.UNCOUNTED else self.track.items.index(item)
        self.events.blockSignals(True)
        self.events.setCurrentRow(row)
        self.events.blockSignals(False)
        self._preview(item)

    def _add_dip(self) -> None:
        if self.item and self.item.decision == Decision.UNCOUNTED:
            frame = round(self.item.event.peak * self.track.video.fps)
            self.player.seek(frame)
            if not self.player.view.message:
                self._add(frame)

    def _replay(self) -> None:
        if self.item:
            event = self.item.event
            self.player.replay(event.timestamp, event.end)

    def resizeEvent(self, event) -> None:
        if self.events.currentItem():
            self.events.scrollToItem(
                self.events.currentItem(), QAbstractItemView.ScrollHint.PositionAtCenter
            )
        super().resizeEvent(event)

    def _decide(self, decision: Decision) -> None:
        if not self.item or self.item.decision == Decision.UNCOUNTED:
            return
        self.pause()
        if self.item.manual and decision == Decision.PENDING:
            decision = Decision.KEEP
        self.item.decision = decision
        self.dirty = True
        row = self.events.currentItem()
        row.setData(
            Qt.ItemDataRole.AccessibleTextRole,
            f"{clock_text(self.item.event.peak)}, {self.item.status}",
        )
        self.events.viewport().update()
        self.timeline.invalidate()
        self._update_metrics()

    def _decide_and_advance(self, decision: Decision) -> None:
        """A single key reviews one detection, then wraps to the next pending one."""
        if not self.item or self.item.manual:
            return
        current = self.events.currentRow()
        self._decide(decision)
        pending = [
            i for i, item in enumerate(self.track.items) if item.decision == Decision.PENDING
        ]
        if pending:
            self.events.setCurrentRow(next((i for i in pending if i > current), pending[0]))

    def _reset(self) -> None:
        if self.item and self.item.decision == Decision.UNCOUNTED:
            return
        if self.item and self.item.manual:
            index = self.events.currentRow()
            self.track.items.remove(self.item)
            self.dirty = True
            self._refresh_list(index)
        else:
            self._decide(Decision.PENDING)

    def _add(self, frame: int) -> None:
        self.pause()
        if not self.track:
            return
        try:
            item = self.track.add(frame)
        except ValueError as exc:
            self._message(str(exc))
            return
        self.dirty = True
        self._refresh_list(self.track.items.index(item))

    def _zoom(self, checked: bool) -> None:
        self.zoom.setText("Full clip" if checked else "Zoom to 6 s")
        self.timeline.set_zoomed(checked)

    def _scrub(self, frame: int) -> None:
        self.player.seek(frame)
        if not self.track:
            return
        time = self.player.frame / self.track.video.fps
        closest = min(self.track.items, key=lambda i: abs(i.event.peak - time), default=None)
        tolerance = max(0.12, (self.timeline.end - self.timeline.start) * 4 / self.timeline.width())
        index = (
            self.track.items.index(closest)
            if closest and abs(closest.event.peak - time) <= tolerance
            else -1
        )
        if index != self.events.currentRow() or (
            self.item and self.item.decision == Decision.UNCOUNTED
        ):
            self.events.blockSignals(True)
            self.events.setCurrentRow(index)
            self.events.blockSignals(False)
            self._select(index, seek=False)

    def _ask(self) -> None:
        self.pause()
        if not self.item or not self.sequence:
            return
        if self.item.advice:
            saved = AdviceDialog(self.sequence, self.item.advice, self)
            if saved.exec() == QDialog.DialogCode.Accepted and saved.frame is not None:
                self.player.seek(saved.frame)
            saved.deleteLater()
            return
        try:
            dialog = ReviewDialog(self.sequence, configured_model(), self)
        except ReviewError as exc:
            self._message(str(exc))
            return
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.advice:
            self.item.advice = dialog.advice
            self.item.reviewed_sequence = self.sequence
            self.dirty = True
            self._update_metrics()
        dialog.deleteLater()

    def _compare(self) -> None:
        self.pause()
        dialog = Comparison(self.session, self, self.track)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            track = self.session.tracks[dialog.selected_index()]
            index = next(i for i, video in enumerate(self.session.videos) if video is track.video)
            self.sources.setCurrentIndex(index)
            self.people.setCurrentIndex(self.video_tracks.index(track))
        dialog.deleteLater()

    def _by_minute(self) -> None:
        if not self.track or self.track.video.duration_seconds <= 60:
            return
        self.pause()
        dialog = MinuteDialog(self.track, self.player.frame, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._scrub(dialog.start_frame())
        dialog.deleteLater()

    def _message(self, text: str) -> None:
        self.notice.setText(text)
        self.notice.show()
        self._notice_timer.start(5000)

    def export(self, report: Literal["events", "summary", "minutes"]) -> bool:
        self.pause()
        name = f"blink_{report}.csv"
        path, _ = QFileDialog.getSaveFileName(self, "Export CSV", name, "CSV files (*.csv)")
        if not path:
            return False
        try:
            if report == "minutes":
                self.session.export_minutes(Path(path))
            else:
                self.session.export(Path(path), events=report == "events")
        except (OSError, ValueError) as exc:
            self._message(f"Could not save the CSV. {exc}")
            return False
        if report == "events":
            self.dirty = False
        return True

    def may_leave(self) -> bool:
        self.pause()
        if not self.dirty:
            return True
        choices = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self,
            "Save review",
            "Export your event decisions before leaving?",
            choices.Save | choices.Discard | choices.Cancel,
            choices.Save,
        )
        return answer == choices.Discard or (answer == choices.Save and self.export("events"))

    def pause(self) -> None:
        self.player.pause()

    def dispose(self) -> None:
        self.player.release()
