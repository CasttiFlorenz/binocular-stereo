"""Launch the binocular stereo desktop application."""

from PySide6.QtWidgets import QApplication

from stereo.ui.window import App


if __name__ == "__main__":
    app = QApplication([])
    window = App()
    window.show()
    app.exec()
