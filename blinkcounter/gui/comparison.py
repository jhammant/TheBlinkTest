"""A sortable cross-clip measurement table with links back to the footage."""

from __future__ import annotations

from math import ceil
from pathlib import Path

from PyQt6.QtCore import QRectF, QSignalBlocker, QSize, Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QTableWidget,
    QStyle,
    QStyledItemDelegate,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from blinkcounter.core.models import AnalysisResult, VideoSource
from blinkcounter.core.review import ReviewSession, ReviewTrack, blink_count_text
from blinkcounter.gui.theme import BLUE, INK, bgr_image, button, clock_text, label
from blinkcounter.sample_videos import youtube_label


def video_name(video: AnalysisResult) -> str:
    source = video.video_source
    link = VideoSource(source)
    if video_id := link.youtube_id:
        return youtube_label(video_id)
    return source if link.is_youtube else Path(source).name


class RateBar(QStyledItemDelegate):
    """Draw all rates on a common scale without losing numeric sorting."""

    def __init__(self, maximum: float, parent: QWidget) -> None:
        super().__init__(parent)
        self.maximum = max(maximum, 1)

    def paint(self, painter: QPainter, option, index) -> None:
        rect = option.rect
        value = index.data()
        painter.save()
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(rect, QColor("#EAF0FF"))
        if isinstance(value, (int, float)):
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(BLUE))
            width = max(0, rect.width() - 72) * value / self.maximum
            painter.drawRoundedRect(QRectF(rect.left() + 8, rect.center().y() - 4, width, 8), 4, 4)
        painter.setPen(QColor(INK))
        painter.drawText(
            rect.adjusted(0, 0, -9, 0),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            str(value),
        )
        painter.restore()


def _measurement_table(rows: int, headers: list[str]) -> QTableWidget:
    table = QTableWidget(rows, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(42)
    table.setShowGrid(False)
    table.setWordWrap(False)
    table.setIconSize(QSize(30, 30))
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    return table


class MinuteDialog(QDialog):
    """Navigate a single track by source minute without rerunning the detector."""

    def __init__(self, track: ReviewTrack, frame: int, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Blink rate by minute")
        self.setMinimumWidth(660)
        self.resize(735, 460)
        self.rows = track.minutes()
        self.fps = track.video.fps
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 22, 22, 22)
        layout.setSpacing(12)
        layout.addWidget(label("Blink rate by minute", "heading"))
        layout.addWidget(
            label(
                f"{video_name(track.video)}   ·   {track.person.label}   ·   {track.video.detector}",
                "caption",
                wrap=True,
            )
        )
        self.table = table = _measurement_table(
            len(self.rows), ["In video", "Blinks", "Usable (s)", "Coverage", "Per minute", "Check"]
        )
        table.setAccessibleName("Blink rates by minute")
        table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        maximum = max((row.rate or 0 for row in self.rows), default=1)
        table.setItemDelegateForColumn(4, RateBar(maximum, table))
        for i, row in enumerate(self.rows):
            partial = row.end - row.start < 60
            interval = f"{clock_text(row.start, False)} – {clock_text(row.end, partial)}"
            check = "Review" if row.notes else ""
            if not row.usable:
                check = "No data"
            elif partial:
                check = "Partial"
            values = [
                interval,
                row.count if row.usable else "—",
                round(row.usable, 1),
                f"{row.coverage:.0%}",
                round(row.rate, 1) if row.rate is not None else "—",
                check,
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem()
                item.setData(Qt.ItemDataRole.DisplayRole, value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setToolTip(" ".join(row.notes))
                table.setItem(i, col, item)
        layout.addWidget(table, 1)
        self.note = label("", "rateNote", wrap=True)
        layout.addWidget(self.note)
        layout.addWidget(
            label(
                "Rates use only the usable time in each interval. A dash means there was too little data.",
                "caption",
                wrap=True,
            )
        )
        table.currentCellChanged.connect(self._selection_changed)
        table.setCurrentCell(min(len(self.rows) - 1, int(frame / self.fps // 60)), 0)
        table.cellDoubleClicked.connect(self.accept)

        buttons = QHBoxLayout()
        buttons.addStretch()
        close = button("Close")
        close.clicked.connect(self.reject)
        buttons.addWidget(close)
        jump = button("Jump to interval", "primary")
        jump.setDefault(True)
        jump.clicked.connect(self.accept)
        buttons.addWidget(jump)
        layout.addLayout(buttons)

    def _selection_changed(self) -> None:
        row = self.rows[self.table.currentRow()]
        self.note.setText(" ".join(row.notes))
        self.note.setVisible(bool(row.notes))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.table.currentItem() is not None:
            self.table.scrollToItem(self.table.currentItem())

    def start_frame(self) -> int:
        return ceil(self.rows[self.table.currentRow()].start * self.fps)


class Comparison(QDialog):
    def __init__(
        self, session: ReviewSession, parent: QWidget, current: ReviewTrack | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Compare measurements")
        self.resize(980, 520)
        self.session = session
        multiple = len({t.video.video_source for t in session.tracks}) > 1
        self._items: dict[ReviewTrack, QTableWidgetItem] = {}
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(22, 22, 22, 22)
        layout.addWidget(label("Compare measurements", "heading"))
        layout.addWidget(
            label(
                "Check one track per video to combine rates. Use Review track to verify suggested matches."
                if multiple
                else "Select a row and choose Review track to check the footage.",
                "copy",
                wrap=True,
            )
        )
        self.table = table = _measurement_table(
            len(session.tracks),
            [
                "Use · Suggestion" if multiple else "Face",
                "Video",
                "Track",
                "Blinks",
                "Per minute",
                "Usable (s)",
                "Rate check",
            ],
        )
        table.setAccessibleName("Compare blink rates")
        table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        # Keep source names legible when the dialog is narrower than its columns.
        table.horizontalHeader().setMinimumSectionSize(96)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        table.setColumnWidth(0, 162 if multiple else 96)
        table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        table.setColumnWidth(4, 142)
        maximum = max((t.rate or 0 for t in session.tracks), default=1)
        table.setItemDelegateForColumn(4, RateBar(maximum, table))
        for row, track in enumerate(session.tracks):
            person = track.person
            match = QTableWidgetItem(session.match_label(track) or ("—" if multiple else ""))
            match.setData(Qt.ItemDataRole.UserRole, row)
            self._items[track] = match
            if multiple:
                match.setCheckState(
                    Qt.CheckState.Checked
                    if session.in_comparison(track)
                    else Qt.CheckState.Unchecked
                )
                match.setToolTip(
                    "Check to include this track. It replaces any other track from this video."
                )
            else:
                match.setFlags(match.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
            if person.face_thumbnail is not None:
                match.setIcon(QIcon(QPixmap.fromImage(bgr_image(person.face_thumbnail))))
            table.setItem(row, 0, match)
            source = QTableWidgetItem(video_name(track.video))
            source.setToolTip(track.video.video_source)
            table.setItem(row, 1, source)
            table.setItem(row, 2, QTableWidgetItem(person.label))
            for col, value in enumerate(
                (
                    track.count,
                    round(track.rate, 1) if track.rate is not None else "—",
                    round(person.measured_seconds, 1),
                ),
                start=3,
            ):
                item = QTableWidgetItem()
                item.setData(Qt.ItemDataRole.DisplayRole, value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                table.setItem(row, col, item)
            note = QTableWidgetItem("Review" if track.rate_notes else "—")
            if track.rate is None:
                note.setText("No rate")
            if track.rate_notes:
                note.setToolTip(" ".join(track.rate_notes))
                note.setForeground(QColor("#805010"))
            table.setItem(row, 6, note)
        table.setSortingEnabled(True)
        table.sortItems(0, Qt.SortOrder.AscendingOrder)
        if current in self._items:
            table.setCurrentItem(self._items[current])
        else:
            table.selectRow(0)
        table.cellDoubleClicked.connect(self._open_track)
        layout.addWidget(table)
        self.total = label("", "bold", wrap=True)
        layout.addWidget(self.total)
        self.rate_note = label("", "rateNote", wrap=True)
        layout.addWidget(self.rate_note)
        actions = QHBoxLayout()
        self.clear_checks = button("Clear checks", "ghost")
        self.clear_checks.clicked.connect(self._clear_checks)
        self.clear_checks.setVisible(multiple)
        actions.addWidget(self.clear_checks)
        actions.addStretch()
        close = button("Close")
        close.clicked.connect(self.reject)
        actions.addWidget(close)
        view = button("Review track", "primary")
        view.clicked.connect(self.accept)
        actions.addWidget(view)
        layout.addLayout(actions)
        table.currentCellChanged.connect(self._update_total)
        table.itemChanged.connect(self._check_changed)
        self._update_total()

    def _open_track(self, row: int, column: int) -> None:
        # Double-clicking a checkbox must not navigate away.
        if column or not self.table.item(row, 0).flags() & Qt.ItemFlag.ItemIsUserCheckable:
            self.accept()

    def _check_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != 0:
            return
        track = self.session.tracks[item.data(Qt.ItemDataRole.UserRole)]
        source = track.video.video_source
        if item.checkState() == Qt.CheckState.Checked:
            previous = self.session.comparison.get(source)
            if previous is not None and previous is not track:
                with QSignalBlocker(self.table):
                    self._items[previous].setCheckState(Qt.CheckState.Unchecked)
            self.session.comparison[source] = track
        elif self.session.in_comparison(track):
            del self.session.comparison[source]
        self._update_total()

    def _clear_checks(self) -> None:
        with QSignalBlocker(self.table):
            for track in self.session.comparison.values():
                self._items[track].setCheckState(Qt.CheckState.Unchecked)
        self.session.comparison.clear()
        self._update_total()

    def _update_total(self) -> None:
        if self.table.currentRow() < 0:
            return
        selected = self.session.tracks[self.selected_index()]
        checked = list(self.session.comparison.values())
        self.clear_checks.setEnabled(bool(checked))
        name = "Checked tracks" if checked else "Selected row"
        group = checked or [selected]
        # Only pool rows with a rate. A measured zero still contributes its time.
        usable = [track for track in group if track.rate is not None]
        clips = "1 clip" if len(group) == 1 else f"{len(group)} clips"
        notes = []
        if selected.rate_notes:
            prefix = "Selected row · " if checked else ""
            notes.append(prefix + " ".join(selected.rate_notes))
        if len(usable) < len(group):
            clips = f"{len(usable)} of {clips}"
            if checked:
                notes.append("The combined rate excludes rows marked “No rate”.")
        if usable:
            count = sum(track.count for track in usable)
            seconds = sum(track.person.measured_seconds for track in usable)
            result = (
                f"{blink_count_text(count)} in {seconds:.1f} usable seconds    "
                f"{60 * count / seconds:.1f} per minute"
            )
        else:
            result = "Rate unavailable"
        used = f"{clips} used    " if usable or checked else ""
        self.total.setText(f"{name}    {used}{result}")
        if any(t is not selected and t.rate_notes for t in usable):
            notes.append("A checked clip needs review.")
        self.rate_note.setText(" ".join(notes))
        self.rate_note.setVisible(bool(notes))

    def selected_index(self) -> int:
        return self.table.item(self.table.currentRow(), 0).data(Qt.ItemDataRole.UserRole)
