"""Colours and styles. Neutral greys, so that photos can be judged, and one amber accent, like a darkroom's safelight."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QPalette

BACK, PANEL, RAISED, LINE = "#1b1c1d", "#232425", "#2c2d2f", "#3a3b3d"
TEXT, SOFT, FAINT = "#e9e7e4", "#aba8a3", "#94918c"
ACCENT, ACCENT_DARK, GOOD, BAD = "#e5a03c", "#b87a22", "#82b586", "#e07a62"

STYLE = f"""
* {{ font-family: "Segoe UI Variable Text", "Segoe UI"; font-size: 14px; color: {TEXT}; }}
QMainWindow, QDialog, #page, QScrollArea, #body {{ background: {BACK}; }}
QScrollArea {{ border: 0; }}
#rail {{ background: {PANEL}; border-right: 1px solid {LINE}; }}
#brand {{ font-size: 15px; font-weight: 600; }}
#title {{ font-family: "Segoe UI Variable Display", "Segoe UI"; font-size: 27px; font-weight: 600; }}
#lead {{ font-size: 15px; color: {SOFT}; }}
#h2 {{ font-size: 16px; font-weight: 600; }}
#soft {{ color: {SOFT}; }}
#faint {{ color: {FAINT}; font-size: 13px; }}
#good {{ color: {GOOD}; }}
#bad {{ color: {BAD}; }}
#big {{ font-family: "Segoe UI Variable Display", "Segoe UI"; font-size: 21px; font-weight: 600; }}
#card {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 8px; }}
#notice {{ background: #33291a; border: 1px solid #5e4a27; border-radius: 8px; }}
QPushButton {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 6px; padding: 7px 14px; }}
QPushButton:hover {{ background: #36373a; }}
QPushButton:pressed {{ background: #28292b; }}
QPushButton:focus {{ border-color: {ACCENT}; }}
QPushButton:disabled {{ color: {FAINT}; background: {PANEL}; }}
QPushButton#primary {{ background: {ACCENT}; border-color: {ACCENT}; color: #1d1405; font-weight: 600; padding: 9px 22px; }}
QPushButton#primary:hover {{ background: #efb055; }}
QPushButton#primary:pressed {{ background: {ACCENT_DARK}; }}
QPushButton#primary:focus {{ border-color: {TEXT}; }}
QPushButton#primary:disabled {{ background: {RAISED}; border-color: {LINE}; color: {FAINT}; }}
QPushButton#link {{ background: transparent; border: 1px solid transparent; color: {ACCENT}; padding: 4px 0; text-align: left; }}
QPushButton#link:hover {{ text-decoration: underline; }}
QPushButton#link:focus {{ border-color: {LINE}; }}
QPushButton#step {{ background: transparent; border: 0; border-left: 3px solid transparent; border-radius: 0; text-align: left; padding: 0; }}
QPushButton#step:hover {{ background: #28292b; }}
QPushButton#step:checked {{ background: {RAISED}; border-left-color: {ACCENT}; }}
QPushButton#step:focus {{ border-left-color: {SOFT}; }}
QPushButton#step:checked:focus {{ border-left-color: {ACCENT}; }}
QPushButton#choice {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 8px; text-align: left; padding: 0; }}
QPushButton#choice:hover {{ background: {RAISED}; }}
QPushButton#choice:checked {{ border: 2px solid {ACCENT}; background: {RAISED}; }}
QPushButton#choice:focus {{ border-color: {ACCENT}; }}
QProgressBar {{ background: {RAISED}; border: 0; border-radius: 4px; max-height: 8px; min-height: 8px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QComboBox, QLineEdit {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 6px; padding: 6px 10px; selection-background-color: {ACCENT_DARK}; }}
QComboBox:focus, QLineEdit:focus {{ border-color: {ACCENT}; }}
QComboBox::drop-down {{ border: 0; width: 24px; }}
QComboBox::down-arrow {{ image: url({(Path(__file__).with_name("down.svg")).as_posix()}); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{ background: {RAISED}; border: 1px solid {LINE}; selection-background-color: {ACCENT_DARK}; outline: 0; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid {FAINT}; border-radius: 4px; background: {RAISED}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url({(Path(__file__).with_name("tick.svg")).as_posix()}); }}
QCheckBox::indicator:focus {{ border-color: {ACCENT}; }}
QTableWidget {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 8px; gridline-color: transparent; }}
QTableWidget::item {{ padding: 5px 10px; border-bottom: 1px solid {RAISED}; }}
QHeaderView::section {{ background: {PANEL}; color: {SOFT}; border: 0; border-bottom: 1px solid {LINE}; padding: 7px 10px; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {LINE}; padding: 5px; }}
QScrollBar:vertical {{ background: transparent; width: 11px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ height: 0; background: transparent; }}
"""


def apply(app) -> None:
    app.setStyle("Fusion")
    p = QPalette()
    for role, colour in ((QPalette.Window, BACK), (QPalette.Base, PANEL), (QPalette.AlternateBase, RAISED), (QPalette.Button, RAISED),
                         (QPalette.WindowText, TEXT), (QPalette.Text, TEXT), (QPalette.ButtonText, TEXT), (QPalette.Highlight, ACCENT_DARK),
                         (QPalette.HighlightedText, TEXT), (QPalette.PlaceholderText, FAINT), (QPalette.ToolTipBase, RAISED), (QPalette.ToolTipText, TEXT)):
        p.setColor(role, QColor(colour))
    app.setPalette(p)
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(STYLE)


ICON = Path(__file__).with_name("icon.ico")
