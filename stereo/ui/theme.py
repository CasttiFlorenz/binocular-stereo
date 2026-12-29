"""Define the desktop color palette, widget styles, and application icon."""

from pathlib import Path

from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget


class LensMark(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(48, 48)
        self.setToolTip("Stereo Calibration and 3D Reconstruction")

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for x, color in ((6, "#242630"), (19, "#6877cf")):
            p.setPen(QPen(QColor(color), 2.4))
            p.drawEllipse(x, 13, 22, 22)
            p.fillRect(x + 9, 22, 4, 4, QColor(color))


STYLE = """
QWidget { font: 14px "Segoe UI"; color: #272832; }
/* Qt file dialogs inherit the app's dark text even on a dark system palette. */
QFileDialog { background: #f1f2f5; }
QFileDialog QAbstractItemView {
 background: white; alternate-background-color: #f8f8fa; color: #272832;
 selection-background-color: #394686; selection-color: white;
}
QFileDialog QAbstractItemView::item:hover:!selected { background: #e9ebfb; }
QFileDialog QAbstractItemView::item:selected { background: #394686; color: white; }
QFileDialog QLineEdit { selection-color: white; }
#shell { background: #f1f2f5; }
#bar, StepNavigation { background: #ffffff; border: none; outline: none; }
StepNavigation::item { color: #454754; border-bottom: 3px solid transparent; }
StepNavigation::item:disabled { color: #92939e; }
StepNavigation::item:enabled:hover { background: #f5f6fa; }
StepNavigation::item:selected { background: #ffffff; color: #414fa4; border-bottom-color: #5264c6; font-weight: bold; }
QScrollArea { border: none; background: transparent; }
#panel { background: #ffffff; border-radius: 9px; }
#stage { background: #ffffff; border-radius: 9px; }
QGroupBox { border: none; margin-top: 18px; font-weight: bold; }
QGroupBox::title { subcontrol-origin: margin; left: 0; padding-left: 7px;
 border-left: 3px solid #6976b8; }
QPushButton, QComboBox, QLineEdit, QAbstractSpinBox {
 background: white; border: 1px solid #d5d6de; border-radius: 5px;
 padding: 2px 8px; min-height: 25px; selection-background-color: #4654ab;
}
QPushButton:hover, QComboBox:hover { background: #f7f8fd; border-color: #8b95cd; }
QPushButton:pressed { background: #e4e6f7; }
QPushButton#primary { background: #394686; color: white; border-color: #394686; font-weight: bold; }
QPushButton#primary:hover { background: #4c5ca3; }
QPushButton#primary:pressed { background: #323d74; }
QPushButton:disabled, #stage QComboBox:disabled { color: #95a8bd; background: #1b2c40; border-color: #31475d; }
QPushButton:disabled, QPushButton#primary:disabled { background: #f1f1f4; color: #838591; border-color: #e6e6eb; }
#rebuildOptions QLabel:disabled { color: #858998; }
#rebuildOptions QComboBox:disabled, #rebuildOptions QLineEdit:disabled,
#rebuildOptions QAbstractSpinBox:disabled {
 background: #f3f4f7; color: #828796; border-color: #e2e4ea;
}
QPushButton:focus, QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus { border-color: #6979cf; }
QComboBox QAbstractItemView { background: white; color: #272832; selection-background-color: #394686; selection-color: white; }
QTableWidget, #pairs { background: white; alternate-background-color: #f8f8fa; border: 1px solid #e6e6ec;
 gridline-color: #ededf1; selection-background-color: #e4e7fa; selection-color: #303966; }
QHeaderView::section { background: #f1f2f6; padding: 5px 3px; border: none; font-weight: bold; }
#pairs { margin: 0 12px; }
#pairs::item:selected { background: #e9ebfb; color: #343e83; }
#pairs::item { padding: 4px; border-bottom: 1px solid #eeeef1; }
#pairs::item:hover:!selected { background: #f6f7fd; }
#status { color: #575a67; }

QAbstractSpinBox { padding-right: 60px; }
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {
    subcontrol-origin: border; subcontrol-position: center right;
    width: 28px; border: none; border-left: 1px solid #dedfe5;
}
QAbstractSpinBox::down-button { right: 28px; }
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover { background: #e9ebfb; }
QAbstractSpinBox::up-button:pressed, QAbstractSpinBox::down-button:pressed { background: #d5daf5; }
QAbstractSpinBox::up-arrow { image: url("@ui/plus.svg"); width: 16px; height: 16px; }
QAbstractSpinBox::down-arrow { image: url("@ui/minus.svg"); width: 16px; height: 16px; }
""".replace("@ui", Path(__file__).resolve().parent.as_posix())
