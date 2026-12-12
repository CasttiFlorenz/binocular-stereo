"""Native stereo capture and dual depth previews."""

import numpy as np
import cv2 as cv
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QCheckBox, QGridLayout, QGroupBox, QLabel, QPushButton, QVBoxLayout, QWidget

from ...images import save_capture
from ..native_camera import open_stereo_module
from ..widgets import ImagePreview
from ..workers import Live


class LivePage:
    def build_live_page(self):
        form, workspace = self.page("拍照与实时深度")
        self.capture_tab = self.tabs.count() - 1
        self.native_camera = None
        self.session_capture = False
        self.valid_pair = None
        self.capture_dir = self.root / "captures"
        self.live_button = self.button(form, "打开摄像头", self.toggle_live)
        self.take_photo = self.button(form, "保存左右图", self.capture_pair)
        self.take_photo.setEnabled(False)
        self.depth_choices = [QCheckBox("左目深度"), QCheckBox("右目深度")]
        for choice in self.depth_choices:
            choice.setChecked(True)
            form.addRow(choice)
            choice.toggled.connect(self.update_depth_views)

        self.live_stats = self.result_table(("采集指标", "数值"))
        form.addRow(self.live_stats)
        self.update_live_stats()
        self.saved_input = self.button(form, "载入已拍摄图对", self.load_saved_pair)
        viewport = QWidget()
        grid = QGridLayout(viewport)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(10)
        self.raw_views = []
        self.depth_views = []
        self.depth_panels = []
        for column, side in enumerate(("左目", "右目")):
            raw_panel, raw = self.live_view(f"{side}原图", "等待摄像头画面")
            depth_panel, depth = self.live_view(f"{side}深度", "等待深度结果")
            grid.addWidget(raw_panel, 0, column)
            grid.addWidget(depth_panel, 1, column)
            grid.setColumnStretch(column, 1)
            self.raw_views.append(raw)
            self.depth_views.append(depth)
            self.depth_panels.append(depth_panel)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        workspace.addWidget(viewport, 1)
        self.capture_notice = QLabel()
        self.capture_notice.setFixedHeight(self.capture_notice.fontMetrics().height() + 8)
        self.capture_notice.setAlignment(Qt.AlignmentFlag.AlignRight)
        workspace.addWidget(self.capture_notice)
        self.live_timer = QTimer(self)
        self.live_timer.setInterval(80)
        self.live_timer.timeout.connect(self.refresh_live)
        self.raw_sample = None

    def load_saved_pair(self):
        if self.choose_cloud_pair():
            self.capture_completed = True
            self.sync_workflow()
            self.tabs.setCurrentIndex(self.capture_tab + 1)
            self.calculate()

    def update_live_stats(self, result=None):
        if result is not None:
            fps = self.live.fps
            self.live_stats.item(3, 1).setText(f"{fps:.1f} FPS" if fps else "—")
            self.live_stats.item(4, 1).setText(f"{result[3].mean():.1%}")
            return
        model = self.model
        _, near, far = self.depth_settings
        self.fill_results(self.live_stats, [
            ("单目分辨率", "%d × %d" % model["size"] if model else "—"),
            ("基线", f"{np.linalg.norm(model['t']):.1f} mm" if model else "—"),
            ("深度范围", f"{near/1000:g} – {far/1000:g} m"),
            ("深度帧率", "—"),
            ("有效像素", "—"),
        ])

    def live_view(self, title, placeholder):
        group = QGroupBox(title)
        layout = QVBoxLayout(group)
        view = ImagePreview(placeholder)
        view.expand_viewport(72)
        layout.addWidget(view)
        return group, view

    def update_depth_views(self):
        left, right = (choice.isChecked() for choice in self.depth_choices)
        for panel, enabled in zip(self.depth_panels, (left, right)):
            panel.setVisible(enabled)
        if self.live is not None:
            self.live.depth_enabled = left or right
            self.live.right_depth_enabled = right

    def capture_pair(self):
        if self.live is not None and self.take_photo.isEnabled() and self.raw_sample is not None:
            self.write_capture(self.raw_sample)

    def write_capture(self, pair):
        try:
            folder = save_capture(self.capture_dir, pair)
        except (OSError, ValueError, cv.error) as error:
            self.capture_notice.setText("保存失败")
            self.capture_notice.setToolTip(str(error))
            self.status.setText(f"保存失败：{error}")
            return
        self.clear_cloud_result()
        self.session_capture = True
        self.last_capture = folder
        self.cloud_input_label.setText(folder.name)
        self.cloud_input_label.setToolTip(str(folder))
        self.capture_notice.setText(f"已保存到 captures/{folder.name}")
        self.capture_notice.setToolTip(str(folder))
        self.capture_completed = True
        self.sync_workflow()

    def toggle_live(self):
        if self.live is not None:
            self.live.requestInterruption()
            self.live_button.setEnabled(False)
            self.take_photo.setEnabled(False)
            return
        if self.model is None:
            self.status.setText("请先完成双目标定。")
            return
        width, height = self.model["size"]
        try:
            self.native_camera = open_stereo_module((width * 2, height), self)
        except (RuntimeError, ValueError) as error:
            self.status.setText(str(error))
            return
        self.native_camera.failed.connect(self.native_camera_failed)
        search, near, far = self.depth_settings
        self.live = Live("", self.model, search, near, far, self, native=self.native_camera)
        self.update_depth_views()
        self.saved_input.setEnabled(False)
        self.output = None
        self.capture_completed = self.last_capture is not None or self.cloud_input_dir is not None
        self.raw_sample = None
        self.session_capture = False
        self.valid_pair = None
        self.capture_notice.clear()
        self.update_live_stats()
        for view in self.raw_views:
            view.setText("等待摄像头画面")
        for view in self.depth_views:
            view.setText("等待深度结果")
        self.live.failure.connect(self.status.setText)
        self.live.finished.connect(self.live_finished)
        self.sync_workflow()
        self.live_button.setText("停止采集")
        self.status.setText("等待摄像头画面。")
        self.live_timer.start()
        self.live.start()
        self.native_camera.start()

    def native_camera_failed(self, message):
        self.status.setText(f"同步模组采集失败：{message}")
        if self.live is not None:
            self.live.requestInterruption()

    def refresh_live(self):
        if self.live is None:
            return
        enabled = any(choice.isChecked() for choice in self.depth_choices)
        preview = self.live.latest_preview if enabled else None
        pair = self.live.raw_pair
        if pair is not None and pair is not self.raw_sample:
            self.raw_sample = pair
            for view, frame in zip(self.raw_views, pair):
                self.show_image(view, frame)
            self.take_photo.setEnabled(not self.live.isInterruptionRequested())
        if preview is None:
            return
        source_pair, latest, right = preview
        if latest is self.output:
            return
        if latest[1][3].any():
            self.valid_pair = source_pair
            self.output = latest
        self.update_live_stats(latest[1])
        for view, choice, frame in zip(self.depth_views, self.depth_choices, (latest[1][-1], right)):
            if choice.isChecked():
                if frame is None:
                    view.setText("等待深度结果")
                else:
                    self.show_image(view, frame)
        if self.live.isRunning():
            self.status.setText(f"深度 {self.live.fps:.1f} FPS，有效像素 {latest[1][3].mean():.1%}")

    def live_finished(self):
        self.refresh_live()
        self.live_timer.stop()
        self.saved_input.setEnabled(True)
        latest = self.live.latest
        if latest is not None and latest[1][3].any():
            self.valid_pair = self.live.latest_preview[0]
            self.output = latest
        if self.output is not None and not self.session_capture:
            self.last_capture = None
            self.clear_cloud_result()
            self.cloud_input_label.setText("最近有效深度帧")
            self.capture_completed = True
        self.live.deleteLater()
        self.live = None
        self.native_camera.stop()
        self.native_camera.deleteLater()
        self.native_camera = None
        self.sync_workflow()
        self.live_button.setText("打开摄像头")
        self.live_button.setEnabled(True)
        self.take_photo.setEnabled(False)
        if self.status.text().startswith(("深度 ", "等待摄像头")):
            self.status.setText("采集已停止。")
