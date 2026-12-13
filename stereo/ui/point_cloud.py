"""Interactive, CPU-rendered preview of a colored point cloud."""

import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QProcess, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QWidget


class PointCloudView(QWidget):
    error = Signal(str)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(285)
        self.cloud_path = self.calibration_path = None
        self.external = QProcess(self)
        self.external.setWorkingDirectory(str(Path(__file__).resolve().parents[2]))
        self.external.errorOccurred.connect(
            lambda _: self.error.emit("Open3D 启动失败：" + self.external.errorString())
        )
        self.external.finished.connect(self.viewer_finished)
        self.setToolTip("左键拖动旋转，右键拖动平移，滚轮缩放。")
        self.points = np.empty((0, 3))
        self.colors = np.empty((0, 3), dtype=np.uint8)
        self.radius = 1.0
        self.anchor = None
        self.reset_view()

    def load_preview(self, path):
        from plyfile import PlyData

        vertices = PlyData.read(str(path))["vertex"].data
        stride = max(1, (len(vertices) + 119999) // 120000)
        sample = vertices[::stride]
        points = np.column_stack([sample[k] for k in "xyz"]).astype(np.float64)
        valid = np.isfinite(points).all(axis=1)
        if not valid.any():
            raise ValueError("点云中没有有效坐标。")
        if all(k in sample.dtype.names for k in ("red", "green", "blue")):
            colors = np.column_stack([sample[k] for k in ("blue", "green", "red")])
        else:
            colors = np.full(points.shape, 210, dtype=np.uint8)
        self.points = points[valid] * 1000
        self.colors = colors[valid].astype(np.uint8)
        self.fit_cloud()

    def set_cloud(self, xyz, bgr, valid):
        indices = np.flatnonzero(valid)
        stride = max(1, (len(indices) + 119999) // 120000)
        indices = indices[::stride]
        self.points = xyz.reshape(-1, 3)[indices]
        self.colors = bgr.reshape(-1, 3)[indices]
        self.fit_cloud()

    def fit_cloud(self):
        if len(self.points):
            bounds = np.percentile(self.points, [2, 98], axis=0)
            self.points = self.points - bounds.mean(axis=0)
            self.radius = max(float(np.max(bounds[1, :2] - bounds[0, :2])) / 2, 1.0)
        self.reset_view()

    def open_cloud(self):
        if self.cloud_path is None or self.external.state() != QProcess.NotRunning:
            return
        args = ["-B", "-m", "stereo.point_cloud_viewer", "--cloud", str(self.cloud_path)]
        if self.calibration_path:
            args.extend(["--calibration", str(self.calibration_path)])
        self.external.start(sys.executable, args)

    def viewer_finished(self, code, _status):
        details = bytes(self.external.readAllStandardError()).decode(errors="replace").strip()
        if code and self.cloud_path:
            self.error.emit("Open3D 退出：" + (details.splitlines()[-1] if details else str(code)))

    def close_viewer(self):
        self.cloud_path = self.calibration_path = None
        if self.external.state() != QProcess.NotRunning:
            self.external.terminate()
            if not self.external.waitForFinished(1200):
                self.external.kill()
                self.external.waitForFinished(1000)

    def reset_view(self):
        self.yaw = self.pitch = 0.0
        self.zoom = 1.0
        self.pan = QPointF()
        self.update()

    def clear_cloud(self):
        self.close_viewer()
        self.points = np.empty((0, 3))
        self.colors = np.empty((0, 3), dtype=np.uint8)
        self.reset_view()

    def mousePressEvent(self, event):
        self.anchor = event.position()
        event.accept()

    def mouseReleaseEvent(self, event):
        self.anchor = None
        event.accept()

    def mouseMoveEvent(self, event):
        if self.anchor is None:
            return
        delta = event.position() - self.anchor
        self.anchor = event.position()
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.yaw += delta.x() * 0.009
            self.pitch += delta.y() * 0.009
        elif event.buttons() & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton):
            self.pan += delta
        self.update()

    def wheelEvent(self, event):
        self.zoom = float(np.clip(self.zoom * 1.18 ** (event.angleDelta().y() / 120), 0.15, 25))
        self.update()
        event.accept()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#20242a"))
        width, height = self.width(), self.height()
        if not len(self.points):
            painter.setPen(QColor("#e5e7eb"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "暂无有效点云")
            return
        x, y, z = self.points.T
        horizontal = x*np.cos(self.yaw) + z*np.sin(self.yaw)
        forward = z*np.cos(self.yaw) - x*np.sin(self.yaw)
        vertical = y*np.cos(self.pitch) - forward*np.sin(self.pitch)
        depth = forward*np.cos(self.pitch) + y*np.sin(self.pitch)
        scale = min(width, height) * 0.48 * self.zoom / self.radius
        cols = np.rint(horizontal * scale + width / 2 + self.pan.x()).astype(int)
        rows = np.rint(vertical * scale + height / 2 + self.pan.y()).astype(int)
        visible = np.flatnonzero((cols >= 0) & (cols < width) & (rows >= 0) & (rows < height))
        ordered = visible[np.argsort(depth[visible])]
        _, nearest = np.unique(rows[ordered] * width + cols[ordered], return_index=True)
        points = ordered[nearest]
        canvas = np.full((height, width, 3), (42, 36, 32), np.uint8)
        canvas[rows[points], cols[points]] = self.colors[points]
        image = QImage(canvas.data, width, height, canvas.strides[0], QImage.Format.Format_BGR888)
        painter.drawImage(0, 0, image)
