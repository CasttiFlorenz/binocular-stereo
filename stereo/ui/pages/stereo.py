"""执行双目联合标定并显示校正预览与误差指标。"""

import cv2 as cv
import numpy as np
from PySide6.QtWidgets import QComboBox

from ... import core
from ..widgets import ImagePreview, pager


class StereoPage:
    def build_stereo_page(self):
        form, workspace = self.page("双目标定")
        self.button(form, "联合标定并预览校正", self.calibrate_stereo)
        self.stereo_table = self.result_table(("指标", "结果"))
        form.addRow(self.stereo_table)
        self.rect_pair = QComboBox()
        self.rect_pair.setEnabled(False)
        self.rect_pair.currentIndexChanged.connect(self.show_rect_pair)
        workspace.addWidget(self.rect_pair)
        self.rect_preview = ImagePreview()
        self.rect_preview.expand_viewport()
        row, self.previous_rect, self.next_rect = pager(self.rect_preview, self.rect_pair)
        workspace.addLayout(row, 1)

    def calibrate_stereo(self):
        if self.mono is None:
            self.status.setText(
                "请先在单目标定页检查漏检图并确认结果。"
                if self.pending_mono is not None
                else "请先完成单目标定。"
            )
            return

        def done(model):
            self.model = model
            self.update_distance_limits()
            self.update_live_stats()
            self.output = None
            self.valid_pair = None
            self.capture_completed = False
            self.last_capture = None
            self.clear_cloud_result()
            m = self.model
            rotation_vector, _ = cv.Rodrigues(m["r"])
            rotation_angle = np.degrees(np.linalg.norm(rotation_vector))
            self.fill_results(
                self.stereo_table,
                [
                    ("使用图对", str(m["count"])),
                    ("重投影 RMS (px)", f"{m['rms']:.3f}"),
                    ("基线长度（mm）", f"{np.linalg.norm(m['t']):.2f}"),
                    ("相对旋转角（°）", f"{rotation_angle:.3f}"),
                    ("纵差 P95 (px)", f"{m['vertical']:.3f}"),
                    *[
                        (f"平移 {axis}（mm）", f"{value:+.3f}")
                        for axis, value in zip(("Tx", "Ty", "Tz"), m["t"].ravel())
                    ],
                ],
            )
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
            cv.line(preview, (0, row), (preview.shape[1] - 1, row), (0, 240, 130), 2)
        self.show_image(self.rect_preview, preview, 250)
