"""Desktop application entry point."""

from __future__ import annotations

import sys


def main(sources: list[str] | None = None, *, demo: bool = False, strict: bool = False) -> int:
    from PyQt6.QtWidgets import QApplication

    from blinkcounter.gui.main_window import MainWindow
    from blinkcounter.gui.theme import install_theme

    app = QApplication([sys.argv[0]])
    app.setApplicationName("TheBlinkTest")
    app.setOrganizationName("TheBlinkTest")
    install_theme(app)
    window = MainWindow()
    window.sources.strict.setChecked(strict)
    if demo:
        window.demo()
    elif sources:
        window.sources.add_sources(sources)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
