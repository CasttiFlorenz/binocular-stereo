"""启动双目视觉标定与三维重建桌面应用。"""

from PySide6.QtWidgets import QApplication

from stereo.ui.window import App

if __name__ == "__main__":
    app = QApplication([])
    window = App()
    window.show()
    app.exec()
