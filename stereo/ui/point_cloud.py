"""Interactive, CPU-rendered preview of a colored point cloud."""

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QWidget


class PointCloudView(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(285)
        self.points = np.empty((0, 3))
        self.colors = np.empty((0, 3), dtype=np.uint8)
        self.radius = 1.0
        self.anchor = None
        self.reset_view()

    def set_cloud(self, xyz, bgr, valid):
        indices = np.flatnonzero(valid)
        stride = max(1, (len(indices) + 119999) // 120000)
        indices = indices[::stride]
        self.points = xyz.reshape(-1, 3)[indices]
        self.colors = bgr.reshape(-1, 3)[indices]
        if len(self.points):
            bounds = np.percentile(self.points, [2, 98], axis=0)
            self.points = self.points - bounds.mean(axis=0)
            self.radius = max(float(np.linalg.norm(bounds[1] - bounds[0])) / 2, 1.0)
        self.reset_view()

    def reset_view(self):
        self.yaw = self.pitch = 0.0
        self.zoom = 1.0
        self.pan = QPointF()
        self.update()

    def clear_cloud(self):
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
