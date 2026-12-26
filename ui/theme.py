"""Shared Qt defaults for the station and the standalone LiDAR viewer."""
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from .graphics import GRAY, INK, MINT


def apply_light_theme(app):
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    app.setStyle("Fusion")
    # Native controls and popups also need light defaults outside the styled cards.
    palette = app.style().standardPalette()
    for role, color in (
        (QPalette.Window, "#f3f6fa"), (QPalette.Base, "#ffffff"),
        (QPalette.Button, "#f7f9fc"), (QPalette.Text, INK),
        (QPalette.WindowText, INK), (QPalette.ButtonText, INK),
        (QPalette.PlaceholderText, GRAY), (QPalette.Highlight, MINT),
        (QPalette.HighlightedText, "#ffffff"),
    ):
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    app.setStyleSheet(Path(__file__).with_name("style.qss").read_text(encoding="utf-8"))
    return app


def create_application(argv):
    return apply_light_theme(QApplication(argv))
