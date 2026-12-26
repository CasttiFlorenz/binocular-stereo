"""Calibrate the stereo rig and preview rectification and alignment errors."""

import cv2 as cv
import numpy as np
from PySide6.QtWidgets import QComboBox

from ... import core
from ..widgets import ImagePreview, pager


class StereoPage:
    def build_stereo_page(self):
        form, workspace = self.page("Stereo Calibration")
        self.button(form, "Calibrate and rectify", self.calibrate_stereo)
        self.stereo_table = self.result_table(("Metric", "Result"))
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
                "Review missed detections and confirm the results in step 02."
                if self.pending_mono is not None
                else "Calibrate each camera first."
            )
            return

        def done(model):
            self.model = model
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
                    ("Pairs used", str(m["count"])),
                    ("RMS error (px)", f"{m['rms']:.3f}"),
                    ("Baseline (mm)", f"{np.linalg.norm(m['t']):.2f}"),
                    ("Rotation (deg)", f"{rotation_angle:.3f}"),
                    ("Vertical P95 (px)", f"{m['vertical']:.3f}"),
                    *[
                        (f"{axis} (mm)", f"{value:+.3f}")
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
