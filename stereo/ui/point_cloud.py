"""Embed the native Open3D viewer in Qt and manage detached windows."""

import sys
from pathlib import Path

from PySide6.QtCore import QProcess, QTimer
from PySide6.QtGui import QWindow
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget


def window_for_pid(pid):
    if sys.platform != "win32" or not pid:
        return None
    import ctypes
    from ctypes import wintypes

    user = ctypes.windll.user32
    found = []
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user.IsWindowVisible.argtypes = [wintypes.HWND]
    user.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]

    def visit(hwnd, _):
        owner = wintypes.DWORD()
        user.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and user.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True

    user.EnumWindows(callback_type(visit), 0)
    return found[0] if found else None


class PointCloudView(QWidget):
    def __init__(self):
        super().__init__()
        self.cloud_path = self.calibration_path = None
        self.container = self.native_window = None
        self.layout_box = QVBoxLayout(self)
        self.message = QLabel("Export a cloud or open a PLY to view all valid points.")
        self.message.setWordWrap(True)
        self.layout_box.addWidget(self.message)
        self.open_button = QPushButton("Open in separate window")
        self.open_button.setEnabled(False)
        self.open_button.clicked.connect(self.open_cloud)
        self.layout_box.addWidget(self.open_button)
        self.output_log = ""
        self.process = self.make_process()
        self.external = self.make_process()
        self.poll = QTimer(self)
        self.poll.setInterval(100)
        self.poll.timeout.connect(self.attach_window)

    def make_process(self):
        process = QProcess(self)
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        process.readyReadStandardOutput.connect(lambda: self.read_log(process))
        process.errorOccurred.connect(
            lambda _: self.message.setText("Open3D failed to start: " + process.errorString())
        )
        process.finished.connect(lambda code, _: self.on_finished(process, code))
        return process

    def read_log(self, process):
        self.output_log = (
            self.output_log + bytes(process.readAllStandardOutput()).decode(errors="replace")
        )[-6000:]

    def on_finished(self, process, code):
        self.read_log(process)
        if process is self.process:
            self.poll.stop()
            self.remove_container()
        if code:
            self.message.setText(
                "Open3D closed. Reopen the viewer to retry. Details: " + self.output_log[-1500:]
            )

    def start_process(self, process):
        args = ["-B", "-m", "stereo.point_cloud_viewer", "--cloud", str(self.cloud_path.resolve())]
        if sys.platform == "win32":
            # Create the viewer on the parent monitor to avoid scaling errors across displays.
            import ctypes
            from ctypes import wintypes

            rect = wintypes.RECT()
            get_rect = ctypes.windll.user32.GetWindowRect
            get_rect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
            get_rect(int(self.window().winId()), ctypes.byref(rect))
            args += ["--window-x", str(max(0, rect.left)), "--window-y", str(max(0, rect.top))]
        if self.calibration_path is not None and self.calibration_path.is_file():
            args += ["--calibration", str(self.calibration_path.resolve())]
        process.setWorkingDirectory(str(Path(__file__).resolve().parents[2]))
        process.start(sys.executable, args)

    def set_cloud_path(self, cloud_path, calibration_path=None):
        self.close_viewer()
        self.cloud_path = Path(cloud_path)
        self.calibration_path = Path(calibration_path) if calibration_path else None
        self.output_log = ""
        self.open_button.setEnabled(True)
        self.message.setText(
            "Loading geometry... Drag to rotate, Shift+drag to pan, scroll to zoom. F/R resets the view."
        )
        self.start_process(self.process)
        self.attempts = 0
        if sys.platform == "win32":
            self.poll.start()
        else:
            self.message.setText("Open3D opens in a separate window on this platform.")

    def attach_window(self):
        self.attempts += 1
        hwnd = window_for_pid(int(self.process.processId()))
        if hwnd:
            self.poll.stop()
            self.native_window = QWindow.fromWinId(int(hwnd))
            self.container = QWidget.createWindowContainer(self.native_window, self)
            self.container.setMinimumSize(240, 180)
            self.layout_box.insertWidget(1, self.container, 1)
            self.container.show()
            self.message.setText(
                "Drag to rotate, Shift+drag to pan, scroll to zoom. F/R resets the view."
            )
        elif self.attempts >= 600:
            self.poll.stop()
            self.message.setText(
                "Embedded view unavailable. Open a separate window. Details: "
                + self.output_log[-1000:]
            )

    def open_cloud(self):
        if self.cloud_path is not None:
            self.stop_process(self.external)
            self.start_process(self.external)

    def reset_view(self):
        if self.cloud_path is not None:
            self.set_cloud_path(self.cloud_path, self.calibration_path)

    def remove_container(self):
        if self.container is not None:
            self.container.hide()
            self.container.deleteLater()
            self.container = self.native_window = None

    @staticmethod
    def stop_process(process):
        if process.state() != QProcess.ProcessState.NotRunning:
            process.terminate()
            if not process.waitForFinished(1000):
                process.kill()
                process.waitForFinished(1000)

    def close_viewer(self):
        self.poll.stop()
        self.stop_process(self.process)
        self.stop_process(self.external)
        self.remove_container()

    def clear_cloud(self):
        self.close_viewer()
        self.cloud_path = self.calibration_path = None
        self.open_button.setEnabled(False)
        self.message.setText("Export a cloud or open a PLY to view all valid points.")
