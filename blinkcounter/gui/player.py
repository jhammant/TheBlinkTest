"""Silent frame-accurate video playback on the same time axis as the detector."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from zlib import crc32

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from blinkcounter.core.models import AnalysisResult
from blinkcounter.core.review import ReviewTrack
from blinkcounter.gui.demo import demo_frame
from blinkcounter.gui.theme import Selector, bgr_image, button, clock_text, icon, label


class FrameReader:
    """Seek in source-frame units, using sequential reads across short intervals."""

    # Some H.264 AVI decoders report success seeking into the lead-in but
    # return a *later* keyframe. Decode this short prefix from the start.
    _LINEAR_PREFIX = 96

    def __init__(self, video: AnalysisResult, demo: bool = False) -> None:
        # A completed analysis may predate the in-memory decoder checks.
        self._checksums = getattr(video, "frame_checksums", ())
        frames = len(self._checksums) or round(video.duration_seconds * video.fps)
        self.last = max(0, frames - 1)
        self.source = video.local_path or video.video_source
        self.demo = demo
        self._irregular = getattr(video, "irregular_timing", False)
        self._capture = None
        self._next = 0
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._cache.clear()
        self._next = 0

    def read(self, index: int) -> np.ndarray:
        if not 0 <= index <= self.last:
            raise ValueError("The requested frame lies outside the video.")
        if index in self._cache:
            return self._cache[index]
        if self.demo:
            frame = demo_frame(index)
        else:
            try:
                frame = self._decode(index)
            except ValueError:
                if not self._irregular or not self._checksums or index < self._LINEAR_PREFIX:
                    raise
                frame = self._recover(index)
            else:
                if self._checksums and crc32(frame) != self._checksums[index]:
                    frame = self._recover(index)
        self._cache[index] = frame
        while len(self._cache) > max(1, min(14, 32_000_000 // frame.nbytes)):
            self._cache.popitem(last=False)
        return frame

    def _recover(self, index: int) -> np.ndarray:
        """An apparently successful seek can miss on variable-rate footage."""
        # Find an earlier frame by its pixels, then advance in decode order.
        # Bound both kinds of work on the UI thread. Recheck the target even
        # when the anchor matched, since a video may contain repeated frames.
        probe = max(0, index - self._LINEAR_PREFIX)
        for _ in range(4):
            self.close()
            try:
                frame = self._decode(probe)
            except ValueError:
                if probe == 0:
                    raise
                probe //= 2
                continue
            try:
                actual = self._checksums.index(crc32(frame))
            except ValueError:
                break  # This image was never present in the analyzed video.
            if actual <= index <= actual + 360:
                self._next = actual + 1
                if actual < index:
                    frame = self._advance_to(index)
                if crc32(frame) == self._checksums[index]:
                    return frame
                break
            probe = min(self.last, max(0, probe + index - actual))
        self.close()
        raise ValueError(
            "Could not verify this frame. Check the source file or use a constant-frame-rate copy."
        )

    def _decode(self, index: int) -> np.ndarray:
        if index < self._LINEAR_PREFIX and index < self._next:
            self.close()
        if self._capture is None:
            if not Path(self.source).is_file():
                raise ValueError(
                    "The local video is no longer available. Reopen the file to review it."
                )
            self._capture = cv2.VideoCapture(self.source)
        if index >= self._LINEAR_PREFIX and (index < self._next or index > self._next + 16):
            if (
                not self._capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                or self._capture.get(cv2.CAP_PROP_POS_FRAMES) != index
            ):
                self.close()
                raise ValueError("Could not seek to this frame.")
            self._next = index
        return self._advance_to(index)

    def _advance_to(self, index: int) -> np.ndarray:
        while self._next < index:
            if not self._capture.grab():
                self.close()
                raise ValueError("Could not advance to this frame.")
            self._next += 1
        ok, frame = self._capture.read()
        if not ok:
            self.close()
            raise ValueError("This frame could not be read. Check the local video.")
        self._next = index + 1
        return frame


class Viewport(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(165)
        self.image = QImage()
        self.box = None
        self.message = ""
        self.zoom = False
        self.setAccessibleName("Selected video frame")

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        area = QRectF(self.rect())
        path = QPainterPath()
        path.addRoundedRect(area, 11, 11)
        painter.setClipPath(path)
        painter.fillRect(area, QColor("#0C1B33"))
        if self.message or self.image.isNull():
            painter.setPen(QColor("white"))
            painter.drawText(
                area.adjusted(20, 12, -20, -12),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self.message,
            )
            return
        source = QRectF(self.image.rect())
        if self.zoom:
            if self.box is None:
                painter.setPen(QColor("white"))
                painter.drawText(
                    area, Qt.AlignmentFlag.AlignCenter, "Eyes not tracked in this frame"
                )
                return
            x1, y1, x2, y2 = self.box
            padding = (x2 - x1) * 0.1
            source = source.intersected(
                QRectF(x1 - padding, y1 - padding, x2 - x1 + 2 * padding, y2 - y1 + 2 * padding)
            )
        if source.isEmpty():
            return
        scale = min(area.width() / source.width(), area.height() / source.height())
        target = QRectF(0, 0, source.width() * scale, source.height() * scale)
        target.moveCenter(area.center())
        painter.drawImage(target, self.image, source)
        if self.box and not self.zoom:
            x1, y1, x2, y2 = self.box
            painter.setPen(QPen(QColor("#59F2D1"), 2))
            for x, dx in ((x1, 1), (x2, -1)):
                for y, dy in ((y1, 1), (y2, -1)):
                    corner = target.topLeft() + QPointF(x * scale, y * scale)
                    length = min(12, (y2 - y1) * scale / 3)
                    painter.drawLine(corner, corner + QPointF(dx * length, 0))
                    painter.drawLine(corner, corner + QPointF(0, dy * length))
        painter.end()


class Player(QWidget):
    position = pyqtSignal(int)
    add = pyqtSignal(int)

    def __init__(self) -> None:
        super().__init__()
        self.reader: FrameReader | None = None
        self.track: ReviewTrack | None = None
        self.fps = 30.0
        self.frame = 0
        self._stop_at: int | None = None
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._advance)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.view = Viewport()
        layout.addWidget(self.view, 1)
        controls = QHBoxLayout()
        controls.setSpacing(3)
        self.play = button("", "primary", "play")
        self.play.setAccessibleName("Play or pause")
        self.play.setToolTip("Play or pause (Space)")
        self.play.clicked.connect(self.toggle)
        prev = button("", "ghost", "prev")
        prev.setAccessibleName("Previous frame")
        prev.setToolTip("Previous frame (←)")
        prev.clicked.connect(lambda: self.step(-1))
        after = button("", "ghost", "next")
        after.setAccessibleName("Next frame")
        after.setToolTip("Next frame (→)")
        after.clicked.connect(lambda: self.step(1))
        self.time = label("", "caption")
        self.time.setMinimumWidth(130)
        self.speed = Selector()
        self.speed.setFixedWidth(90)
        self.speed.setAccessibleName("Playback speed")
        for speed in (0.25, 0.5, 1.0, 2.0):
            self.speed.addItem(f"{speed:g}×", speed)
        self.speed.setCurrentIndex(1)
        self.speed.currentIndexChanged.connect(self._set_speed)
        self.zoom = button("", "ghost", "zoom")
        self.zoom.setToolTip("Toggle eye close-up")
        self.zoom.setAccessibleName("Toggle eye close-up")
        self.zoom.setCheckable(True)
        self.zoom.toggled.connect(self._set_zoom)
        self.inspect = button("Inspect", "ghost")
        self.inspect.setAccessibleName("Inspect current eye sequence without counting a blink")
        self.inspect.setToolTip("Preview the eyes around this frame without adding a blink (I)")
        for control in (prev, after, self.zoom, self.inspect):
            control.setStyleSheet("padding: 5px 5px;")
        self.add_btn = button("Add blink", "", "plus")
        self.add_btn.setToolTip("Mark a missed blink at this frame")
        self.add_btn.clicked.connect(lambda: self.add.emit(self.frame))
        for control in (prev, self.play, after, self.time):
            controls.addWidget(control)
        controls.addStretch()
        for control in (self.speed, self.zoom, self.inspect, self.add_btn):
            controls.addWidget(control)
        layout.addLayout(controls)

    def set_source(self, video: AnalysisResult, demo: bool) -> None:
        self.release()
        self.reader = FrameReader(video, demo)
        self.fps = video.fps
        self.frame = 0
        self._set_speed()

    def set_track(self, track: ReviewTrack | None) -> None:
        self.track = track
        self.zoom.setChecked(False)
        self.zoom.setEnabled(track is not None)

    def _set_speed(self) -> None:
        self.timer.setInterval(max(1, round(1000 / (self.fps * self.speed.currentData()))))

    def _set_zoom(self, checked: bool) -> None:
        self.view.zoom = checked
        self.view.update()

    def pause(self) -> None:
        self.timer.stop()
        self._stop_at = None
        self.play.setIcon(icon("play", "white"))

    def release(self) -> None:
        self.pause()
        if self.reader:
            self.reader.close()
            self.reader = None

    def toggle(self) -> None:
        if not self.reader or self.timer.isActive():
            self.pause()
        else:
            if self.frame == self.reader.last:
                self.seek(0)
            self.play.setIcon(icon("pause", "white"))
            self.timer.start()

    def _advance(self) -> None:
        if self.frame >= self.reader.last or (
            self._stop_at is not None and self.frame >= self._stop_at
        ):
            self.pause()
        else:
            self.show_frame(self.frame + 1)

    def replay(self, start: float, end: float) -> None:
        self.seek(round((start - 0.35) * self.fps))
        self._stop_at = round((end + 0.35) * self.fps)
        self.toggle()

    def step(self, offset: int) -> None:
        self.seek(self.frame + offset)

    def seek(self, index: int) -> None:
        self.pause()
        self.show_frame(index)

    def show_frame(self, index: int) -> None:
        if self.reader is None:
            return
        self.frame = max(0, min(index, self.reader.last))
        sample = self.track.sample_at(self.frame) if self.track else None
        try:
            self.view.image = bgr_image(self.reader.read(self.frame))
            self.view.box = sample.box if sample else None
            self.view.message = ""
        except (ValueError, cv2.error) as error:
            self.pause()
            self.view.message = str(error)
            self.view.image = QImage()
        self.view.update()
        usable = bool(sample and sample.usable and not self.view.message)
        self.add_btn.setEnabled(usable)
        self.inspect.setEnabled(usable)
        self.time.setText(
            f"{clock_text(self.frame / self.fps)}  /  {clock_text((self.reader.last + 1) / self.fps, False)}"
        )
        self.position.emit(self.frame)
