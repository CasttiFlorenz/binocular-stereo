"""双目标定 page of the shared desktop window."""

import cv2 as cv
import numpy as np
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QPushButton
from ... import core


class StereoPage:
    def build_stereo_page(self):
        form, workspace = self.page("双目标定")
        self.button(form, "联合标定并预览校正", self.calibrate_stereo)
        self.stereo_table = self.result_table(("指标", "结果"))
        form.addRow(self.stereo_table)
        rect_controls = QHBoxLayout()
        rect_controls.setSpacing(8)
        self.previous_rect = QPushButton("← 上一对")
        self.next_rect = QPushButton("下一对 →")
        self.rect_pair = QComboBox()
        for widget in (self.previous_rect, self.rect_pair, self.next_rect):
            rect_controls.addWidget(widget)
            widget.setEnabled(False)
        rect_controls.setStretch(1, 1)
        self.previous_rect.clicked.connect(lambda: self.rect_pair.setCurrentIndex(self.rect_pair.currentIndex()-1))
        self.next_rect.clicked.connect(lambda: self.rect_pair.setCurrentIndex(self.rect_pair.currentIndex()+1))
        self.rect_pair.currentIndexChanged.connect(self.show_rect_pair)
        workspace.addLayout(rect_controls)
        self.rect_preview = self.preview_row(workspace)

    def calibrate_stereo(self):
        if self.mono is None:
            self.status.setText("请先在单目标定页检查漏检图并确认结果。"
                                if self.pending_mono is not None else "请先完成单目标定。")
            return

        def done(model):
            self.model = model
            self.output = None
            self.capture_completed = False
            self.last_capture = None
            self.capture_completed = False
            self.last_capture = None
            self.cloud_preview.clear_cloud()
            m = self.model
            rotation_vector, _ = cv.Rodrigues(m["r"])
            rotation_angle = np.degrees(np.linalg.norm(rotation_vector))
            self.fill_results(self.stereo_table, [
                ("使用图对", str(m["count"])),
                ("重投影 RMS (px)", f"{m['rms']:.3f}"),
                ("基线长度（mm）", f"{np.linalg.norm(m['t']):.2f}"),
                ("相对旋转角（°）", f"{rotation_angle:.3f}"),
                ("纵差 P95 (px)", f"{m['vertical']:.3f}"),
                *[(f"平移 {axis}（mm）", f"{value:+.3f}")
                  for axis, value in zip(("Tx", "Ty", "Tz"), m["t"].ravel())],
            ])
            self.rect_pair.blockSignals(True)
            self.rect_pair.clear()
            for left, _ in self.data:
                self.rect_pair.addItem(left.stem)
            self.rect_pair.blockSignals(False)
            self.rect_pair.setEnabled(True)
            self.show_rect_pair()

        self.run(lambda: core.stereo(self.mono), done)

    def reset_rect_browser(self):
        self.rect_pair.clear()
        for widget in (self.previous_rect, self.next_rect, self.rect_pair):
            widget.setEnabled(False)

    def show_rect_pair(self):
        index = self.rect_pair.currentIndex()
        if self.model is None or index < 0:
            return
        self.previous_rect.setEnabled(index > 0)
        self.next_rect.setEnabled(index + 1 < self.rect_pair.count())
        paths = self.data[index]
        try:
            images = [core.read(path) for path in paths]
            images = core.rectify(images, self.model)
            preview = np.hstack(images)
        except (OSError, ValueError, cv.error) as error:
            self.rect_preview.clear()
            self.status.setText(str(error))
            return
        for row in range(80, preview.shape[0], 80):
            cv.line(preview, (0, row), (preview.shape[1]-1, row), (0, 240, 130), 2)
        self.show_image(self.rect_preview, preview, 250)
