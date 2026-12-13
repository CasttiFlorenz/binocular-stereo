"""使用前景与背景画笔标注校正左图，生成 GrabCut 目标提示。"""

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class MaskCanvas(QWidget):
    def __init__(self, image):
        super().__init__()
        self.image = image.copy()
        h, w = image.shape[:2]
        self.seed = np.full((h, w), cv.GC_BGD, np.uint8)
        self.seed[h // 10 : h * 9 // 10, w // 10 : w * 9 // 10] = cv.GC_PR_FGD
        self.foreground = True
        self.radius = max(3, round(min(h, w) * 0.025))
        self.setFixedSize(min(900, w), max(100, round(h * min(900, w) / w)))

    def paintEvent(self, event):
        shown = self.image.copy()
        shown[self.seed == cv.GC_FGD] = (0, 220, 0)
        shown[self.seed == cv.GC_BGD] = shown[self.seed == cv.GC_BGD] // 2 + np.array(
            [80, 0, 0], np.uint8
        )
        image = QImage(
            shown.data,
            shown.shape[1],
            shown.shape[0],
            shown.strides[0],
            QImage.Format.Format_BGR888,
        ).copy()
        with QPainter(self) as painter:
            painter.drawPixmap(self.rect(), QPixmap.fromImage(image))

    def stroke(self, event):
        x = int(event.position().x() * self.image.shape[1] / self.width())
        y = int(event.position().y() * self.image.shape[0] / self.height())
        cv.circle(self.seed, (x, y), self.radius, cv.GC_FGD if self.foreground else cv.GC_BGD, -1)
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.stroke(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.stroke(event)


class TargetMaskDialog(QDialog):
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.setWindowTitle("目标掩码：绿色标物体，蓝色标背景")
        layout = QVBoxLayout(self)
        hint = QLabel(
            "用前景笔涂物体内部、背景笔涂椅子/地面等非目标。边界留给 GrabCut；相机视角改变后需检查并重新标注。"
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.canvas = MaskCanvas(image)
        layout.addWidget(self.canvas)
        row = QHBoxLayout()
        for name, value in (("绿色：物体前景", True), ("蓝色：确定背景", False)):
            button = QPushButton(name)
            button.clicked.connect(
                lambda checked=False, v=value: setattr(self.canvas, "foreground", v)
            )
            row.addWidget(button)
        layout.addLayout(row)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.validate)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def validate(self):
        if not np.any(self.canvas.seed == cv.GC_FGD) or not np.any(self.canvas.seed == cv.GC_BGD):
            QMessageBox.warning(self, "标注不足", "请至少涂抹一处前景和一处确定背景。")
            return
        self.accept()
