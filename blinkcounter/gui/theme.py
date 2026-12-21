"""Shared drawing, typography and controls for the desktop app."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, Qt, QSize
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QIcon,
    QImage,
    QPainter,
    QPalette,
    QPen,
    QPixmap,
)
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import QApplication, QComboBox, QFrame, QLabel, QPushButton

INK = "#142640"
MUTED = "#506581"
BLUE = "#305AD9"
TEAL = "#087563"
RED = "#B13A47"
LINE = "#DCE4F0"

STYLE = """
QMainWindow, QDialog, QWidget#surface { background: #F2F5FA; }
QWidget { color: #142640; font-size: 14px; }
QLabel { background: transparent; border: none; }
QLabel#brand { font-weight: 700; font-size: 22px; }
QLabel#title { font-size: 32px; font-weight: 700; }
QLabel#heading { font-size: 18px; font-weight: 700; }
QLabel#copy { font-size: 15px; color: #506581; }
QLabel#caption { font-size: 13px; color: #506581; }
QLabel#small { font-size: 12px; color: #506581; }
QLabel#value { font-size: 23px; font-weight: 600; }
QLabel#bold { font-weight: 600; }
QLabel#warning { color: #A63440; font-size: 13px; }
QLabel#rateNote { color: #805010; background: #FFF5DF; font-size: 13px; padding: 6px 10px; border-radius: 6px; }
QLabel#badge { background: #E8EEFF; color: #2947AF; padding: 4px 10px; border-radius: 8px; font-size: 12px; font-weight: 600; }
QFrame#header { background: white; border: none; border-bottom: 1px solid #DCE4F0; }
QFrame#panel { background: white; border: 1px solid #DCE4F0; border-radius: 14px; }
QFrame#rule { background: #E3E9F3; border: none; }
QFrame#drop { background: #F5F8FF; border: 1px dashed #8299D5; border-radius: 12px; }
QFrame#drop[active="true"] { background: #DDE8FF; border: 2px solid #305AD9; }
QPushButton, QComboBox, QLineEdit {
    background: white; border: 1px solid #CBD6E7; border-radius: 8px;
    padding: 7px 13px; min-height: 20px;
}
QPushButton { font-weight: 600; }
QPushButton:hover, QComboBox:hover { background: #EDF2FC; border-color: #95AAD5; }
QPushButton:pressed { background: #DCE6F9; }
QPushButton#primary { background: #305AD9; color: white; border-color: #305AD9; }
QPushButton#primary:hover { background: #2349C0; border-color: #2349C0; }
QPushButton#primary:pressed { background: #193DAE; }
QPushButton#ghost { background: transparent; border-color: transparent; padding: 5px 9px; }
QPushButton#ghost:hover { background: #E8EFFC; }
QPushButton#keep { color: #087563; border-color: #ABBFD1; }
QPushButton#keep:checked, QPushButton#keep:hover { background: #D9F5EB; border-color: #40A790; }
QPushButton#exclude { color: #B13A47; border-color: #D8C1C8; }
QPushButton#exclude:checked, QPushButton#exclude:hover { background: #FFE7EA; border-color: #DA8992; }
QPushButton#astra { color: #423CA7; background: #F0EFFF; border-color: #D8D5FB; }
QPushButton#astra:hover { background: #E4E2FF; border-color: #A9A3F9; }
QPushButton#demo { background: white; color: #102B52; padding: 10px 24px; }
QPushButton#demo:hover { background: #DAF8FC; }
QPushButton:disabled, QPushButton#primary:disabled, QPushButton#astra:disabled,
QPushButton#keep:disabled, QPushButton#exclude:disabled {
    color: #72829C; background: #EDF1F6; border-color: #DFE6F0;
}
QLineEdit { selection-background-color: #305AD9; }
QPushButton:focus, QComboBox:focus, QLineEdit:focus, QListWidget:focus { border-color: #315BD6; }
QComboBox { padding-right: 23px; }
QComboBox::drop-down { subcontrol-position: center right; border: none; width: 22px; }
QComboBox::down-arrow { image: none; }
QPushButton#ghost:checked { background: #DFE9FC; }
QListWidget[active="true"] { border: 2px solid #305AD9; }
QComboBox QAbstractItemView, QMenu {
    background: white; color: #142640; border: 1px solid #CBD6E7;
    padding: 4px; selection-background-color: #E8EEFF; selection-color: #254BB4;
}
QMenu::item { padding: 7px 20px 7px 10px; border-radius: 5px; }
QMenu::item:selected { background: #EAF0FF; }
QPushButton::menu-indicator { width: 0; }
QListWidget, QTableWidget {
    background: white; border: 1px solid #DCE4F0; border-radius: 9px;
    selection-background-color: #EAF0FF; selection-color: #183FA6; outline: none;
}
QListWidget::item { padding: 7px; }
QListWidget::item:selected { background: #EAF0FF; color: #183FA6; }
QListWidget#events { border: none; border-radius: 0; }
QListWidget#events::item { padding: 0; }
QHeaderView::section { background: #F3F6FB; color: #506581; border: none; padding: 6px; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { width: 9px; background: transparent; }
QScrollBar::handle:vertical { background: #C9D4E5; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QProgressBar { background: #DFE7F5; height: 8px; max-height: 8px; border-radius: 4px; }
QProgressBar::chunk { background: #305AD9; border-radius: 4px; }
QCheckBox { spacing: 8px; }
QToolTip { color: white; background: #142640; border: none; padding: 5px; }
"""

# Simple vector paths on a 24-point grid. Render at double size on Retina displays.
_PATHS = {
    "logo": '<path d="M1 12 Q12 -3 23 12 Q12 27 1 12Z" fill="#305AD9" stroke="none"/>'
    '<circle cx="12" cy="12" r="5" fill="white" stroke="none"/>'
    '<circle cx="12" cy="12" r="3" fill="#142640" stroke="none"/>'
    '<circle cx="14" cy="10" r="1.2" fill="#54E7CF" stroke="none"/>',
    "video": '<rect x="2" y="5" width="14" height="14" rx="3"/><path d="M16 10L22 6V18L16 14"/>',
    "folder": '<path d="M3 18V5Q3 4 4 4H9L12 7H20Q21 7 21 8V18Q21 20 19 20H5Q3 20 3 18ZM3 10H21"/>',
    "link": '<path d="M9 15L15 9M8 10L5 13A4 4 0 0 0 11 19L14 16M10 8L13 5A4 4 0 0 1 19 11L16 14"/>',
    "plus": '<path d="M12 5V19M5 12H19"/>',
    "close": '<path d="M6 6L18 18M18 6L6 18"/>',
    "check": '<path d="M4 12L10 18L20 6"/>',
    "lock": '<rect x="5" y="10" width="14" height="11" rx="3"/><path d="M8 10V7A4 4 0 0 1 16 7V10M12 14V17"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11V16M12 7V7.5"/>',
    "play": '<path d="M6 4L20 12L6 20Z" fill="currentColor"/>',
    "pause": '<path d="M8 5V19M16 5V19" stroke-width="4"/>',
    "next": '<path d="M6 5L15 12L6 19ZM19 5V19"/>',
    "prev": '<path d="M18 5L9 12L18 19ZM5 5V19"/>',
    "back": '<path d="M11 5L4 12L11 19M5 12H21"/>',
    "save": '<path d="M12 3V15M7 10L12 15L17 10M4 15V20H20V15"/>',
    "astra": '<path d="M10 3Q10 12 2 13Q10 14 10 22Q11 14 19 13Q11 12 10 3ZM18 2V8M15 5H21"/>',
    "chart": '<path d="M3 19H21M5 15V11M12 15V4M19 15V8"/>',
    "zoom": '<circle cx="10" cy="10" r="7"/><path d="M15 15L21 21M10 7V13M7 10H13"/>',
    "restore": '<path d="M4 5V11H10M4 11A8 8 0 1 1 6 18"/>',
}


def install_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    # The drawing surfaces are light even when the OS defaults to dark mode.
    palette = app.palette()
    for role, color in (
        (QPalette.ColorRole.Base, "#FFFFFF"),
        (QPalette.ColorRole.Window, "#F2F5FA"),
        (QPalette.ColorRole.Text, INK),
        (QPalette.ColorRole.ButtonText, INK),
        (QPalette.ColorRole.WindowText, INK),
        (QPalette.ColorRole.PlaceholderText, MUTED),
        (QPalette.ColorRole.Highlight, BLUE),
        (QPalette.ColorRole.HighlightedText, "#FFFFFF"),
    ):
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    installed = QFontDatabase.families()
    for name in ("Avenir Next", "Segoe UI", "Noto Sans", "DejaVu Sans"):
        if name in installed:
            app.setFont(QFont(name))
            break
    app.setStyleSheet(STYLE)
    app.setWindowIcon(icon("logo", size=64))


def icon(name: str, color: str = INK, size: int = 18) -> QIcon:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round">{_PATHS[name].replace("currentColor", color)}</svg>'
    )
    pixels = QPixmap(size * 2, size * 2)
    pixels.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixels)
    QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    pixels.setDevicePixelRatio(2.0)
    return QIcon(pixels)


class Selector(QComboBox):
    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(MUTED), 1.6))
        center = QPointF(self.width() - 15, self.height() / 2 + 2)
        painter.drawLine(center + QPointF(-4, -4), center)
        painter.drawLine(center, center + QPointF(4, -4))
        painter.end()


def button(text: str, role: str = "", symbol: str = "", color: str = INK) -> QPushButton:
    control = QPushButton(text)
    control.setObjectName(role)
    control.setCursor(Qt.CursorShape.PointingHandCursor)
    if symbol:
        control.setIcon(icon(symbol, "white" if role == "primary" else color))
        control.setIconSize(QSize(18, 18))
    return control


def label(text: str, role: str = "", *, wrap: bool = False) -> QLabel:
    result = QLabel(text)
    result.setTextFormat(Qt.TextFormat.PlainText)
    result.setObjectName(role)
    result.setWordWrap(wrap)
    return result


def rule(vertical: bool = False) -> QFrame:
    frame = QFrame()
    frame.setObjectName("rule")
    if vertical:
        frame.setFixedWidth(1)
    else:
        frame.setFixedHeight(1)
    return frame


def bgr_image(frame) -> QImage:
    height, width = frame.shape[:2]
    return QImage(frame.data, width, height, frame.strides[0], QImage.Format.Format_BGR888).copy()


def clock_text(seconds: float, precision: bool = True) -> str:
    centiseconds = max(0, round(seconds * 100))
    minutes, rest = divmod(centiseconds, 6000)
    mmss = f"{minutes:02d}:{rest // 100:02d}"
    return mmss + f".{rest % 100:02d}" if precision else mmss


def set_font(painter: QPainter, size: int, bold: bool = False) -> None:
    font = painter.font()
    font.setPixelSize(size)
    font.setBold(bold)
    painter.setFont(font)
