"""Local source queue, background analysis and the review window."""

from __future__ import annotations

from concurrent.futures import CancelledError
from pathlib import Path

from PyQt6.QtCore import QThread, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from blinkcounter.core.models import VideoSource
from blinkcounter.gui.demo import DemoPanel, demo_result
from blinkcounter.gui.theme import BLUE, MUTED, button, icon, label, rule
from blinkcounter.sample_videos import SAMPLE_VIDEOS

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v")


class AnalysisWorker(QThread):
    """Run downloads, decoding and matching off the GUI thread."""

    progress = pyqtSignal(float, str)

    def __init__(self, sources: list[str], strict: bool, parent: QWidget) -> None:
        super().__init__(parent)
        self.sources = sources
        self.strict = strict
        self.result = None
        self.error = ""

    def run(self) -> None:
        try:
            from blinkcounter.core.batch_analyzer import BatchAnalyzer

            batch = BatchAnalyzer(high_confidence=self.strict).analyze(
                self.sources,
                self.progress.emit,
                cancelled=self.isInterruptionRequested,
            )
            if not self.isInterruptionRequested():
                self.result = batch if len(self.sources) > 1 else batch.video_results[0]
        except CancelledError:
            pass
        except (Exception, SystemExit) as exc:
            if not self.isInterruptionRequested():
                self.error = (
                    str(exc)
                    or "Check that the video is readable and the dependencies are installed."
                )


class Sources(QWidget):
    analyze = pyqtSignal(list, bool)
    demo = pyqtSignal()
    cancel = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.paths: list[str] = []
        self.setAcceptDrops(True)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(30, 20, 30, 24)
        area = QWidget()
        area.setMaximumWidth(970)
        area.setMaximumHeight(610)
        area.setMinimumHeight(500)
        area.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        split = QHBoxLayout(area)
        split.setContentsMargins(0, 0, 0, 0)
        split.setSpacing(18)
        outer.addStretch(1)
        centered = QHBoxLayout()
        centered.addStretch(1)
        centered.addWidget(area, 100)
        centered.addStretch(1)
        outer.addLayout(centered, 12)
        outer.addStretch(1)

        form = QFrame()
        form.setObjectName("panel")
        split.addWidget(form, 6)
        layout = QVBoxLayout(form)
        layout.setContentsMargins(32, 26, 32, 28)
        layout.setSpacing(11)
        self.heading = label("Analyze a video", "title")
        layout.addWidget(self.heading)
        self.intro = label("Count blinks, then check each one frame by frame.", "copy", wrap=True)
        layout.addWidget(self.intro)
        layout.addSpacing(4)

        self.input_area = QWidget()
        controls = QVBoxLayout(self.input_area)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(12)
        self.drop = QFrame()
        self.drop.setObjectName("drop")
        box = QVBoxLayout(self.drop)
        box.setContentsMargins(12, 14, 12, 14)
        box.setSpacing(5)
        box.addStretch()
        symbol = label("")
        symbol.setPixmap(icon("video", BLUE, 34).pixmap(34, 34))
        box.addWidget(symbol, alignment=Qt.AlignmentFlag.AlignHCenter)
        box.addWidget(label("Drop videos here", "heading"), alignment=Qt.AlignmentFlag.AlignHCenter)
        box.addWidget(
            label("MP4, MOV, AVI, MKV, M4V or WebM", "caption"),
            alignment=Qt.AlignmentFlag.AlignHCenter,
        )
        box.addSpacing(6)
        choose = button("Choose videos", "primary", "folder")
        choose.clicked.connect(self.browse)
        box.addWidget(choose, alignment=Qt.AlignmentFlag.AlignHCenter)
        box.addStretch()
        controls.addWidget(self.drop, 1)

        self.queue = QWidget()
        queued = QVBoxLayout(self.queue)
        queued.setContentsMargins(0, 0, 0, 0)
        queued.setSpacing(5)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.list.setAccessibleName("Video queue")
        queued.addWidget(self.list, 1)
        actions = QHBoxLayout()
        more = button("Add videos", "ghost", "plus", BLUE)
        more.clicked.connect(self.browse)
        actions.addWidget(more)
        actions.addStretch()
        remove = button("Remove", "ghost", "close")
        remove.clicked.connect(self.remove_selected)
        self.list.itemSelectionChanged.connect(
            lambda: remove.setEnabled(bool(self.list.selectedItems()))
        )
        actions.addWidget(remove)
        queued.addLayout(actions)
        controls.addWidget(self.queue, 1)
        self.queue.hide()

        links = QHBoxLayout()
        links.addWidget(label("YouTube link", "bold"))
        links.addStretch()
        examples = button("Examples", "ghost")
        examples.setToolTip("Choose a sample YouTube link")
        menu = QMenu(examples)
        for sample in SAMPLE_VIDEOS:
            menu.addAction(
                sample["label"], lambda checked=False, url=sample["url"]: self.url.setText(url)
            )
        examples.setMenu(menu)
        links.addWidget(examples)
        controls.addLayout(links)
        entry = QHBoxLayout()
        self.url = QLineEdit()
        self.url.setAccessibleName("YouTube video link")
        self.url.setPlaceholderText("Paste a video URL")
        self.url.setClearButtonEnabled(True)
        self.url.returnPressed.connect(self.add_link)
        self.url.textChanged.connect(self._refresh_action)
        entry.addWidget(self.url, 1)
        add_link = button("Add", "", "plus")
        add_link.clicked.connect(self.add_link)
        entry.addWidget(add_link)
        controls.addLayout(entry)
        self.strict = QCheckBox("High confidence only")
        self.strict.setToolTip(
            "Skip lower-quality frames and tracks with less than three seconds of usable footage."
        )
        controls.addWidget(self.strict)
        layout.addWidget(self.input_area, 1)

        self.message = label("", "warning", wrap=True)
        self.message.setMaximumHeight(60)
        self.message.hide()
        layout.addWidget(self.message)
        self.start = button("Analyze video", "primary")
        self.start.clicked.connect(self._start)
        self.start.setMinimumHeight(28)
        self.start.setEnabled(False)
        layout.addWidget(self.start)
        self.progress_area = QWidget()
        progress = QVBoxLayout(self.progress_area)
        progress.setContentsMargins(0, 10, 0, 10)
        progress.addStretch()
        self.status = label("", "copy", wrap=True)
        progress.addWidget(self.status)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 1000)
        progress.addWidget(self.bar)
        progress.addStretch()
        self.stop = button("Cancel", "", "close")
        self.stop.clicked.connect(self.cancel)
        progress.addWidget(self.stop)
        self.progress_area.hide()
        layout.addWidget(self.progress_area, 1)
        self.example = DemoPanel()
        self.example.try_demo.clicked.connect(self.demo)
        split.addWidget(self.example, 4)

    def browse(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Choose videos",
            "",
            "Video files (" + " ".join("*" + s for s in VIDEO_EXTENSIONS) + ")",
        )
        self.add_sources(files)

    def _refresh_action(self) -> None:
        count = len(self.paths) + bool(self.url.text().strip())
        self.start.setText(f"Analyze {count} videos" if count > 1 else "Analyze video")
        self.start.setEnabled(count > 0)

    def add_link(self) -> bool:
        value = self.url.text().strip()
        if not VideoSource(value).is_youtube:
            self.show_error("Paste a full YouTube video link, including https://.")
            self.url.setFocus()
            return False
        self.add_sources([value])
        self.url.clear()
        return True

    def add_sources(self, paths: list[str]) -> None:
        if not paths:
            return
        self.message.hide()
        for path in paths:
            remote = VideoSource(path).is_youtube
            if not remote:
                local = Path(path).expanduser()
                if local.suffix.lower() not in VIDEO_EXTENSIONS or not local.is_file():
                    self.show_error("Choose a supported local video file or a YouTube video link.")
                    continue
                path = str(local.resolve())
            if path in self.paths:
                continue
            self.paths.append(path)
            row = QListWidgetItem(
                icon("link" if remote else "video", BLUE), path if remote else Path(path).name
            )
            row.setToolTip(path)
            self.list.addItem(row)
            self.list.clearSelection()
            self.list.setCurrentItem(row)
        self._sync_queue()

    def remove_selected(self) -> None:
        for index in sorted((i.row() for i in self.list.selectedIndexes()), reverse=True):
            self.list.takeItem(index)
            self.paths.pop(index)
        self.message.hide()
        self._sync_queue()

    def _sync_queue(self) -> None:
        self.queue.setVisible(bool(self.paths))
        self.drop.setVisible(not self.paths)
        self._refresh_action()

    def _start(self) -> None:
        if self.url.text().strip() and not self.add_link():
            return
        if self.paths:
            self.analyze.emit(self.paths.copy(), self.strict.isChecked())

    def set_busy(self, busy: bool) -> None:
        self.setAcceptDrops(not busy)
        self.message.hide()
        self.heading.setText("Measuring blinks" if busy else "Analyze a video")
        self.intro.setText(
            "The detector checks each frame locally."
            if busy
            else "Count blinks, then check each one frame by frame."
        )
        self.progress_area.setVisible(busy)
        self.input_area.setVisible(not busy)
        self.start.setVisible(not busy)
        self.stop.setEnabled(True)
        self.example.try_demo.setEnabled(not busy)
        if busy:
            self.update_progress(0, "Preparing analysis")

    def update_progress(self, value: float, message: str) -> None:
        self.bar.setValue(round(value * 1000))
        self.status.setText(f"{message}   {value:.0%}")

    def show_error(self, message: str) -> None:
        self.message.setText(message[:220])
        self.message.setToolTip(message)
        self.message.show()

    def _highlight(self, active: bool) -> None:
        target = self.drop if not self.paths else self.list
        target.setProperty("active", active)
        target.style().unpolish(target)
        target.style().polish(target)

    def dragEnterEvent(self, event) -> None:
        if any(
            u.isLocalFile() and u.toLocalFile().lower().endswith(VIDEO_EXTENSIONS)
            for u in event.mimeData().urls()
        ):
            self._highlight(True)
            event.acceptProposedAction()

    def dragLeaveEvent(self, event) -> None:
        self._highlight(False)

    def dropEvent(self, event) -> None:
        self._highlight(False)
        self.add_sources([u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()])
        event.acceptProposedAction()


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("TheBlinkTest")
        self.setMinimumSize(950, 680)
        self.resize(1150, 790)
        self.worker: AnalysisWorker | None = None
        self.results = None
        self._closing = False
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        header = QFrame()
        header.setObjectName("header")
        row = QHBoxLayout(header)
        row.setContentsMargins(26, 11, 24, 11)
        row.setSpacing(10)
        brand = label("")
        brand.setPixmap(icon("logo", size=39).pixmap(39, 39))
        row.addWidget(brand)
        row.addWidget(label("TheBlinkTest", "brand"))
        row.addStretch()
        self.local = label("Local detection", "caption")
        self.lock = label("")
        self.lock.setPixmap(icon("lock", MUTED).pixmap(18, 18))
        row.addWidget(self.lock)
        row.addWidget(self.local)
        self.back = button("New analysis", "ghost", "back")
        self.back.clicked.connect(self._back)
        self.back.hide()
        row.addWidget(self.back)
        self.export = button("Export CSV", "primary", "save")
        self.export_menu = QMenu(self.export)
        self.export_menu.addAction("Events and decisions…", lambda: self.results.export(True))
        self.export_menu.addAction("Per-person summary…", lambda: self.results.export(False))
        self.export.setMenu(self.export_menu)
        self.export.hide()
        row.addWidget(self.export)
        row.addSpacing(6)
        row.addWidget(rule(True))
        info = button("Help", "ghost", "info")
        info.clicked.connect(self._help)
        row.addWidget(info)
        layout.addWidget(header)
        self.pages = QStackedWidget()
        self.sources = Sources()
        self.pages.addWidget(self.sources)
        self.sources.analyze.connect(self.analyze)
        self.sources.demo.connect(self.demo)
        self.sources.cancel.connect(self._cancel)
        layout.addWidget(self.pages, 1)

    def demo(self) -> None:
        self.show_result(demo_result(), demo=True)

    def analyze(self, paths: list[str], strict: bool) -> None:
        if self.worker or self.results or not paths:
            return
        self.sources.set_busy(True)
        self.worker = AnalysisWorker(paths, strict, self)
        self.worker.progress.connect(self.sources.update_progress)
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def _cancel(self) -> None:
        if self.worker:
            self.worker.requestInterruption()
            self.sources.stop.setEnabled(False)
            self.sources.status.setText("Stopping after the current operation…")

    def _finished(self) -> None:
        worker, self.worker = self.worker, None
        worker.deleteLater()
        self.sources.set_busy(False)
        if self._closing:
            QTimer.singleShot(0, self.close)
        elif worker.error:
            self.sources.show_error(worker.error)
        elif worker.result is not None and not worker.isInterruptionRequested():
            self.show_result(worker.result)

    def show_result(self, result, demo: bool = False) -> None:
        from blinkcounter.gui.results_widget import ResultsWidget

        self.results = ResultsWidget(result, demo=demo)
        self.pages.addWidget(self.results)
        self.pages.setCurrentWidget(self.results)
        self._review_header(True)
        self.export.setEnabled(bool(self.results.session.tracks))

    def _review_header(self, review: bool) -> None:
        self.back.setVisible(review)
        self.export.setVisible(review)
        self.local.setVisible(not review)
        self.lock.setVisible(not review)

    def _back(self) -> None:
        if self.results and self.results.may_leave():
            self.results.dispose()
            self.pages.setCurrentWidget(self.sources)
            self.pages.removeWidget(self.results)
            self.results.deleteLater()
            self.results = None
            self._review_header(False)

    def closeEvent(self, event) -> None:
        if self.worker:
            self._closing = True
            self._cancel()
            event.ignore()
            return
        if self.results:
            if not self.results.may_leave():
                event.ignore()
                return
            self.results.dispose()
        event.accept()

    def _help(self) -> None:
        if self.results:
            self.results.pause()
        QMessageBox.information(
            self,
            "About TheBlinkTest",
            "Drop videos or add YouTube links. Local files are processed on this device. "
            "YouTube links are downloaded and cached.\n\n"
            "Select an event or drag on the eye-openness trace. Space plays or pauses. "
            "Use ← and → to step by one frame and R to replay a blink. Select any eye crop to see "
            "that frame. Keep or exclude a detection, or add a missed blink. "
            "K keeps a detection and X excludes it, then jumps to the next unchecked blink. "
            "F jumps to an unchecked gap, shallow dip or unusual duration. "
            "Export events before leaving to save your edits.\n\n"
            "Astra is optional. You see the exact eye crops before sending them through Codex. "
            "View Astra review reopens those crops and their labels offline. "
            "Suggestions never change your measurements.\n\n"
            "This is an experimental measurement tool. Blink counts cannot establish a person's "
            "character, intentions or health.",
        )
