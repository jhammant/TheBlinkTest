"""Explicit crop preview and cancellable, single-event model request."""

from __future__ import annotations

from concurrent.futures import CancelledError

from PyQt6.QtCore import QThread, Qt
from PyQt6.QtGui import QIcon, QPixmap
from PyQt6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLayout,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from blinkcounter.core.evidence import EyeSequence
from blinkcounter.gui.theme import button, label
from blinkcounter.services import astra


class AdviceDialog(QDialog):
    """Show the original crops and the returned labels, with no provider call."""

    def __init__(self, sequence: EyeSequence, advice: astra.Advice, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Astra review")
        self.frame = None
        self.tiles = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 19, 22, 19)
        layout.setSpacing(10)
        heading = QHBoxLayout()
        heading.addWidget(label(advice.verdict, "heading"))
        heading.addStretch()
        model = label(advice.model, "badge")
        model.setMaximumWidth(510)
        model.setToolTip(advice.model)
        heading.addWidget(model)
        layout.addLayout(heading)
        layout.addWidget(label(advice.evidence, "copy"))
        grid = QGridLayout()
        grid.setSpacing(8)
        image = QPixmap()
        image.loadFromData(sequence.png)
        width = image.width() // 3
        height = image.height() // ((len(sequence.frames) + 2) // 3)
        for index, (frame, state) in enumerate(zip(sequence.frames, advice.states, strict=True)):
            row, col = divmod(index, 3)
            crop = image.copy(col * width, row * height, width, height)
            tile = QToolButton()
            tile.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            tile.setIcon(QIcon(crop))
            tile.setIconSize(crop.size())
            tile.setText(f"{state.capitalize()}    ·    Frame {frame}")
            tile.setAccessibleName(f"View frame {frame}, eyes {state}")
            tile.setCursor(Qt.CursorShape.PointingHandCursor)
            tile.setFixedSize(width + 10, height + 34)
            tile.setStyleSheet("""
                QToolButton {background: white; border: 1px solid #CBD6E7;
                             border-radius: 7px; font-size: 13px; font-weight: 600}
                QToolButton:hover, QToolButton:focus {background: #E4EAFF; border-color: #305AD9}
            """)
            tile.clicked.connect(lambda checked, selected=frame: self._select(selected))
            grid.addWidget(tile, row, col)
            self.tiles.append(tile)
        layout.addLayout(grid)
        footer = QHBoxLayout()
        footer.addWidget(
            label("Select a frame to inspect it in the player. This view is offline.", "caption")
        )
        footer.addStretch()
        close = button("Close")
        close.clicked.connect(self.reject)
        footer.addWidget(close)
        layout.addLayout(footer)

    def _select(self, frame: int) -> None:
        self.frame = frame
        self.accept()


class ReviewWorker(QThread):
    def __init__(self, sequence: EyeSequence, model: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.sequence = sequence
        self.model = model
        self.advice = None
        self.error = ""

    def run(self) -> None:
        try:
            self.advice = astra.review(
                self.sequence,
                self.model,
                cancelled=self.isInterruptionRequested,
            )
        except CancelledError:
            pass
        except astra.ReviewError as exc:
            self.error = str(exc)
        except Exception:
            self.error = "The review could not finish. Local measurements are unchanged."


class ReviewDialog(QDialog):
    def __init__(self, sequence: EyeSequence, model: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Review an eye sequence")
        self.sequence = sequence
        self.model = model
        self.worker = None
        self.advice = None
        self.stopping = False
        layout = QVBoxLayout(self)
        # Keep the crop sheet at its native size and reserve the full wrapped
        # notice height, including when a retry message appears.
        layout.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(12)
        layout.addWidget(label("Send these eye crops to Astra?", "heading"))
        self.preview = label("")
        pixels = QPixmap()
        if not pixels.loadFromData(sequence.png):
            raise astra.ReviewError("The preview cannot be displayed. No images were sent.")
        self.preview.setPixmap(pixels)
        self.preview.setFixedSize(pixels.size())
        layout.addWidget(self.preview, alignment=Qt.AlignmentFlag.AlignCenter)
        # Let long model IDs wrap in the notice without changing the request.
        display_model = "\u200b".join(model[i : i + 36] for i in range(0, len(model), 36))
        layout.addWidget(
            label(
                f"Codex will send this one image to OpenAI using {display_model}. "
                "This uses your account quota. Eye crops can identify people. "
                "Only send them if you have permission.",
                "copy",
                wrap=True,
            )
        )
        layout.addWidget(
            label(
                "The review is a suggestion. It cannot change your count.",
                "caption",
                wrap=True,
            )
        )
        self.message = label("", "warning", wrap=True)
        self.message.hide()
        layout.addWidget(self.message)
        actions = QHBoxLayout()
        actions.addStretch()
        self.cancel = button("Cancel")
        self.cancel.setDefault(True)
        self.cancel.clicked.connect(self.reject)
        actions.addWidget(self.cancel)
        self.send = button("Send eye crops", "primary", "astra")
        self.send.setAutoDefault(False)
        self.send.clicked.connect(self._run)
        actions.addWidget(self.send)
        layout.addLayout(actions)

    def _run(self) -> None:
        if self.worker:
            return
        self.message.hide()
        self.send.setText("Reviewing…")
        self.send.setEnabled(False)
        self.worker = ReviewWorker(self.sequence, self.model, self)
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def _finished(self) -> None:
        worker, self.worker = self.worker, None
        worker.deleteLater()
        if self.stopping:
            self.reject()
        elif worker.advice:
            self.advice = worker.advice
            self.accept()
        else:
            self.message.setText(worker.error)
            self.message.show()
            self.send.setText("Send again")
            self.send.setEnabled(True)

    def reject(self) -> None:
        if self.worker:
            self.stopping = True
            self.worker.requestInterruption()
            self.cancel.setEnabled(False)
            self.cancel.setText("Stopping…")
            return
        super().reject()
