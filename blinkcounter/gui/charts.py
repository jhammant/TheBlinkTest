"""Scrubbable eye-openness signal and local event markers."""

from __future__ import annotations

from bisect import bisect_left
from math import ceil

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import QWidget

from blinkcounter.core.review import ReviewItem, ReviewTrack
from blinkcounter.gui.theme import BLUE, LINE, MUTED, RED, clock_text, set_font


class Timeline(QWidget):
    """Cache the waveform so playback only needs to move a playhead."""

    seek = pyqtSignal(int)
    inspect_dip = pyqtSignal(int)

    def __init__(self) -> None:
        super().__init__()
        self.track: ReviewTrack | None = None
        self.selected: ReviewItem | None = None
        self.frame = 0
        self.start = 0.0
        self.end = 1.0
        self.zoomed = False
        self._cache: QPixmap | None = None
        self.setMinimumHeight(106)
        self.setMaximumHeight(165)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setAccessibleName("Eye openness over time")
        self.setToolTip(
            "Click or drag to seek. Higher values mean the eyelids are farther apart. "
            "Click an amber ring to inspect an uncounted dip."
        )

    def set_track(self, track: ReviewTrack | None) -> None:
        self.track = track
        self.start = 0.0
        self.end = max(track.video.duration_seconds, 0.01) if track else 1.0
        self.set_frame(0, center=True)

    def set_zoomed(self, zoomed: bool) -> None:
        self.zoomed = zoomed
        self.set_frame(self.frame, center=True)

    def invalidate(self) -> None:
        self._cache = None
        self.update()

    def set_frame(self, frame: int, center: bool = False) -> None:
        self.frame = frame
        if self.track:
            duration = self.track.video.duration_seconds
            time = frame / self.track.video.fps
            if center or time < self.start or time >= self.end:
                span = min(duration, 6) if self.zoomed else duration
                self.start = min(max(time - span / 2, 0), duration - span)
                self.end = self.start + span
                self.invalidate()
        self.update()

    def _x(self, time: float) -> float:
        return 28 + (self.width() - 56) * (time - self.start) / (self.end - self.start)

    def resizeEvent(self, event) -> None:
        self.invalidate()

    def paintEvent(self, event) -> None:
        if not self.track:
            return
        if self._cache is None:
            ratio = self.devicePixelRatioF()
            self._cache = QPixmap(round(self.width() * ratio), round(self.height() * ratio))
            self._cache.setDevicePixelRatio(ratio)
            self._cache.fill(Qt.GlobalColor.transparent)
            drawing = QPainter(self._cache)
            drawing.setRenderHint(QPainter.RenderHint.Antialiasing)
            self._draw_signal(drawing)
            drawing.end()
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._cache)
        x = self._x(self.frame / self.track.video.fps)
        painter.setPen(QPen(QColor("#152B54"), 1.6))
        painter.drawLine(QPointF(x, 3), QPointF(x, self.height() - 25))
        painter.setBrush(QColor("#152B54"))
        painter.drawEllipse(QPointF(x, 7), 3.5, 3.5)
        painter.end()

    def _draw_signal(self, painter: QPainter) -> None:
        track = self.track
        fps = track.video.fps
        bottom = self.height() - 26
        left = 28
        width = self.width() - left * 2
        ticks = max(2, min(8, width // 100))
        set_font(painter, 11)
        for i in range(ticks + 1):
            t = self.start + i * (self.end - self.start) / ticks
            x = self._x(t)
            painter.setPen(QColor(LINE))
            painter.drawLine(QPointF(x, 18), QPointF(x, bottom))
            painter.setPen(QColor(MUTED))
            time = clock_text(t, False) if self.end - self.start >= ticks else f"{t:.2f}s"
            painter.drawText(QRectF(x - 28, bottom + 4, 56, 20), Qt.AlignmentFlag.AlignCenter, time)
        painter.setPen(QColor(LINE))
        painter.drawLine(left, bottom, left + width, bottom)

        samples = track.person.samples
        lo = bisect_left(samples, self.start * fps, key=lambda s: s.frame)
        hi = bisect_left(samples, self.end * fps, key=lambda s: s.frame)
        gradient = QLinearGradient(0, 16, 0, bottom)
        gradient.setColorAt(0, QColor(74, 130, 244, 55))
        gradient.setColorAt(1, QColor(74, 130, 244, 6))
        # Keep the lowest and highest point per pixel. Averages erase short blinks.
        path = QPainterPath()
        first = last = None
        previous = -2
        bucket = []

        def flush() -> None:
            nonlocal first, last
            if not bucket:
                return
            low = min(bucket, key=lambda s: s.ear)
            high = max(bucket, key=lambda s: s.ear)
            for sample in sorted((low, high), key=lambda s: s.frame):
                x = self._x(sample.frame / fps)
                y = bottom - min(1, sample.ear / 0.45) * (bottom - 16)
                if first is None:
                    first = x
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
                last = x
            bucket.clear()

        def finish_run() -> None:
            nonlocal first
            flush()
            if first is None:
                return
            painter.setPen(QPen(QColor(BLUE), 1.6))
            painter.drawPath(path)
            path.lineTo(last, bottom)
            path.lineTo(first, bottom)
            painter.fillPath(path, gradient)
            path.clear()
            first = None

        pixel = -1
        for i in range(lo, hi):
            sample = samples[i]
            if (
                sample.frame != previous + track.video.frame_step
                or sample.frame in track.video.scene_cuts
                or not sample.usable
            ):
                finish_run()
            previous = sample.frame
            x = int(self._x(sample.frame / fps))
            if sample.usable:
                if x != pixel:
                    flush()
                    pixel = x
                bucket.append(sample)
        finish_run()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#A45E12"), 1.6))
        for frame in track.dip_frames():
            if self.start <= frame / fps < self.end:
                point = QPointF(self._x(frame / fps), 7)
                painter.drawEllipse(point, 3.5, 3.5)
                if self.selected and frame == round(self.selected.event.peak * fps):
                    painter.drawEllipse(point, 6, 6)
        for item in track.items:
            if self.start <= item.event.peak <= self.end:
                x = self._x(item.event.peak)
                color = QColor("#008975" if item.counted else RED)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(color)
                painter.drawRoundedRect(QRectF(x - 2, 2, 4, 10), 2, 2)
                if item is self.selected:
                    painter.setPen(QPen(color, 1.2))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(QPointF(x, 7), 6, 6)

    def _scrub(self, x: float) -> None:
        if not self.track:
            return
        fraction = max(0, min(1, (x - 28) / (self.width() - 56)))
        t = self.start + fraction * (self.end - self.start)
        self.seek.emit(
            min(ceil(self.end * self.track.video.fps) - 1, round(t * self.track.video.fps))
        )

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            if self.track and event.position().y() <= 14:
                fps = self.track.video.fps
                distance, frame = min(
                    (
                        (abs(self._x(f / fps) - event.position().x()), f)
                        for f in self.track.dip_frames()
                        if self.start <= f / fps < self.end
                    ),
                    default=(float("inf"), -1),
                )
                if distance <= 6:
                    self.inspect_dip.emit(frame)
                    return
            self._scrub(event.position().x())

    def mouseMoveEvent(self, event) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._scrub(event.position().x())
