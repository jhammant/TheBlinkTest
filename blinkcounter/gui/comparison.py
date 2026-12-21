"""A sortable cross-clip measurement table with links back to the footage."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QRectF, QSize, Qt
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
from blinkcounter.core.review import ReviewSession
from blinkcounter.gui.theme import BLUE, INK, bgr_image, button, label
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
            width = (rect.width() - 72) * value / self.maximum
            painter.drawRoundedRect(QRectF(rect.left() + 8, rect.center().y() - 4, width, 8), 4, 4)
        painter.setPen(QColor(INK))
        painter.drawText(
            rect.adjusted(0, 0, -9, 0),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            str(value),
        )
        painter.restore()


class Comparison(QDialog):
    def __init__(self, session: ReviewSession, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Compare measurements")
        self.resize(940, 490)
        self.session = session
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(22, 22, 22, 22)
        layout.addWidget(label("Compare measurements", "heading"))
        layout.addWidget(
            label(
                "Matches are estimates based on face similarity. Select a row to check the footage.",
                "copy",
                wrap=True,
            )
        )
        table = QTableWidget(len(session.tracks), 7)
        self.table = table
        table.setHorizontalHeaderLabels(
            [
                "Match",
                "Video",
                "Track",
                "Blinks",
                "Per minute",
                "Usable (s)",
                "Rate check",
            ]
        )
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.verticalHeader().hide()
        table.verticalHeader().setDefaultSectionSize(42)
        table.setShowGrid(False)
        table.setWordWrap(False)
        table.setIconSize(QSize(30, 30))
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        table.setColumnWidth(0, 128)
        table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        table.setColumnWidth(4, 156)
        maximum = max((t.rate or 0 for t in session.tracks), default=1)
        table.setItemDelegateForColumn(4, RateBar(maximum, table))
        for row, track in enumerate(session.tracks):
            person = track.person
            match = QTableWidgetItem(session.match_label(track))
            match.setData(Qt.ItemDataRole.UserRole, row)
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
        table.selectRow(0)
        table.cellDoubleClicked.connect(self.accept)
        layout.addWidget(table)
        self.total = label("", "bold", wrap=True)
        layout.addWidget(self.total)
        self.rate_note = label("", "rateNote", wrap=True)
        layout.addWidget(self.rate_note)
        table.currentCellChanged.connect(self._update_total)
        self._update_total()
        actions = QHBoxLayout()
        actions.addStretch()
        close = button("Close")
        close.clicked.connect(self.reject)
        actions.addWidget(close)
        view = button("Review track", "primary")
        view.clicked.connect(self.accept)
        actions.addWidget(view)
        layout.addLayout(actions)

    def _update_total(self) -> None:
        if self.table.currentRow() < 0:
            return
        selected = self.session.tracks[self.selected_index()]
        name = self.session.match_label(selected)
        group = self.session.matched_tracks(selected)
        usable = [
            track for track in group if track.can_sample_blink and track.person.measured_seconds
        ]
        count = sum(track.count for track in usable)
        seconds = sum(track.person.measured_seconds for track in usable)
        rate = f"{60 * count / seconds:.1f} per minute" if seconds >= 1 else "Rate unavailable"
        clips = "1 clip" if len(group) == 1 else f"{len(group)} clips"
        self.total.setText(
            f"{name} across {clips}    {count} blinks in {seconds:.1f} usable seconds    {rate}"
        )
        notes = list(selected.rate_notes)
        if len(usable) < len(group):
            notes.append(
                "The combined rate excludes clips without usable measurements or sufficient sampling."
            )
        elif any(t is not selected and t.rate_notes for t in group):
            notes.append("Another clip in this total needs review.")
        self.rate_note.setText(" ".join(notes))
        self.rate_note.setVisible(bool(notes))

    def selected_index(self) -> int:
        return self.table.item(self.table.currentRow(), 0).data(Qt.ItemDataRole.UserRole)
