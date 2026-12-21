"""An offline, procedural eye sequence. No footage, weights or network required."""

from __future__ import annotations

import math

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QColor,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PyQt6.QtWidgets import QFrame, QVBoxLayout

from blinkcounter.core.blink_detector import BlinkStateMachine
from blinkcounter.core.models import AnalysisResult, EyeSample, Person
from blinkcounter.gui.theme import button, label

DEMO_SOURCE = "Synthetic eye sequence"
_FPS = 30
_SECONDS = 24
_PEAKS = (54, 127, 255, 390, 465, 622)


def _ear(frame: int) -> float:
    # An isolated partial movement for practising review. It must not pass
    # the two-sample duration rule or change the six detected closures.
    if frame == 3 * _FPS:
        return 0.17
    # Small drift and six closures with different widths.
    distance = min(abs(frame - peak) / (3.2 + i % 3) for i, peak in enumerate(_PEAKS))
    drop = 0.24 * math.exp(-1.6 * distance**2)
    return 0.315 + 0.008 * math.sin(frame * 0.2) + 0.013 * math.sin(frame * 0.07) - drop


def demo_result() -> AnalysisResult:
    person = Person("demo", "Demo", total_visible_duration=_SECONDS, analyzable_duration=_SECONDS)
    machine = BlinkStateMachine(person.id)
    for frame in range(_FPS * _SECONDS):
        ear = _ear(frame)
        person.samples.append(EyeSample(frame, ear, True, (114, 146, 846, 394)))
        event = machine.update(ear, frame / _FPS)
        if event:
            person.blink_events.append(event)
    return AnalysisResult(DEMO_SOURCE, _SECONDS, _FPS, _SECONDS * _FPS, [person], detector="Demo")


def _background(painter: QPainter, area: QRectF) -> None:
    gradient = QLinearGradient(area.topLeft(), area.bottomRight())
    gradient.setColorAt(0, QColor("#143663"))
    gradient.setColorAt(0.64, QColor("#0F264C"))
    gradient.setColorAt(1, QColor("#091936"))
    painter.fillRect(area, gradient)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(130, 181, 232, 40))
    for x in range(15, int(area.width()), 24):
        for y in range(15, int(area.height()), 24):
            painter.drawEllipse(QPointF(x, y), 0.9, 0.9)


def _eye(painter: QPainter, x: float, y: float, width: float, openness: float) -> None:
    painter.save()
    painter.translate(x, y)
    painter.scale(width / 300, width / 300)
    aperture = max(0.0, min(1.0, openness))
    eye = QPainterPath()
    eye.moveTo(-150, 0)
    eye.cubicTo(-62, 38 - 139 * aperture, 62, 38 - 139 * aperture, 150, 0)
    eye.cubicTo(62, 38 + 52 * aperture, -62, 38 + 52 * aperture, -150, 0)
    painter.save()
    painter.setClipPath(eye)
    gradient = QLinearGradient(0, -78, 0, 70)
    gradient.setColorAt(0, QColor("#95BDE7"))
    gradient.setColorAt(0.65, QColor("#EDFAFF"))
    gradient.setColorAt(1, QColor("#A3DBE3"))
    painter.fillPath(eye, gradient)
    # Draw the iris as radial fibres between two dark rings.
    iris = QRadialGradient(0, 0, 78)
    for fraction, color in (
        (0, "#162C5C"),
        (0.46, "#39CCB6"),
        (0.68, "#2D98D8"),
        (0.92, "#3756C6"),
        (1, "#0A1B42"),
    ):
        iris.setColorAt(fraction, QColor(color))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(iris)
    painter.drawEllipse(QPointF(0, 0), 78, 78)
    for i in range(220):
        angle = i * math.tau / 220
        start = 34 + 5 * math.sin(47 * angle)
        end = 65 + 9 * math.cos(39 * angle)
        painter.setPen(QPen(QColor(178, 251, 255, 110) if i % 3 else QColor(9, 46, 115, 135), 0.85))
        painter.drawLine(
            QPointF(start * math.cos(angle), start * math.sin(angle)),
            QPointF(end * math.cos(angle + 0.032), end * math.sin(angle + 0.032)),
        )
    painter.setPen(QPen(QColor("#61EDD7"), 2))
    painter.setBrush(QColor("#091B3B"))
    painter.drawEllipse(QPointF(), 34, 34)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#FFFFFF"))
    painter.drawEllipse(QPointF(21, -23), 10, 10)
    painter.drawEllipse(QPointF(33, -9), 4, 4)
    painter.restore()
    painter.setPen(QPen(QColor("#CCF8FF"), 2.6))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(eye)
    painter.restore()


def demo_frame(frame: int) -> np.ndarray:
    """Use the same simulated aperture for the illustration and the detector."""
    image = QImage(960, 540, QImage.Format.Format_RGB32)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    _background(painter, QRectF(image.rect()))
    openness = max(0, (_ear(frame) - 0.09) / 0.23)
    for x in (285, 675):
        _eye(painter, x, 270, 302, openness)
    painter.end()
    bgr = image.convertToFormat(QImage.Format.Format_BGR888)
    return np.frombuffer(bgr.constBits().asstring(bgr.sizeInBytes()), np.uint8).reshape(540, 960, 3)


class DemoPanel(QFrame):
    """A diagram of a blink, with the demo's actual EAR trace below it."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumWidth(328)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 0, 22, 35)
        layout.addStretch()
        title = label("See a blink in motion", "heading")
        title.setStyleSheet("color: white; font-size: 21px")
        detail = label("Explore a 24-second synthetic clip.", "caption")
        detail.setStyleSheet("color: #C6DCF8; font-size: 14px")
        self.try_demo = button("Try the demo", "demo", "play")
        for widget in (title, detail):
            layout.addWidget(widget, alignment=Qt.AlignmentFlag.AlignHCenter)
        layout.addSpacing(12)
        layout.addWidget(self.try_demo, alignment=Qt.AlignmentFlag.AlignHCenter)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        outline = QPainterPath()
        outline.addRoundedRect(QRectF(self.rect()), 14, 14)
        painter.setClipPath(outline)
        _background(painter, QRectF(self.rect()))
        w, h = self.width(), self.height()
        size = min(w * 0.68, (h - 175) * 0.74)
        y = (h - 160) * 0.4
        painter.setPen(QPen(QColor(78, 152, 218, 96), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for factor in (0.33, 0.41, 0.49):
            painter.drawEllipse(QPointF(w / 2, y), size * factor, size * factor)
        for i in range(96):
            angle = math.tau * i / 96
            a = size * 0.41
            b = a + (7 if i % 4 == 0 else 3)
            painter.drawLine(
                QPointF(w / 2 + a * math.cos(angle), y + a * math.sin(angle)),
                QPointF(w / 2 + b * math.cos(angle), y + b * math.sin(angle)),
            )
        _eye(painter, w / 2, y, size, 1)
        # The curve is sampled directly from the demo, centered on the first dip.
        base = h - 224
        path = QPainterPath()
        for i in range(65):
            x = w * (0.09 + 0.82 * i / 64)
            point = QPointF(x, base + (0.31 - _ear(22 + i)) * 142)
            if not i:
                path.moveTo(point)
            else:
                path.lineTo(point)
        painter.setPen(QPen(QColor("#56E2CD"), 2.4))
        painter.drawPath(path)
        painter.setBrush(QColor("#56E2CD"))
        painter.drawEllipse(QPointF(w / 2, base + (0.31 - _ear(54)) * 142), 3, 3)
        painter.end()
