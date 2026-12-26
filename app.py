"""Launch the stereo calibration and 3D reconstruction desktop application."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from stereo.ui.window import App

if __name__ == "__main__":
    # Use Qt's English file dialogs even on localized Windows installations.
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs)
    app = QApplication([])
    window = App()
    window.show()
    app.exec()
