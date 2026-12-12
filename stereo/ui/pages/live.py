"""Single-device capture and real-time depth preview."""

import cv2 as cv
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QCheckBox, QFileDialog, QHBoxLayout, QPushButton

from ...images import save_capture
from ..workers import Live


class LivePage:
    def build_live_page(self):
        form = self.page(
            "拍照与实时深度",
            "选择同步模组的一个设备编号。每次拍照从同一张拼接帧保存左图和右图。"
        )
        self.capture_tab = self.tabs.count() - 1
        self.device = self.number(form, "同步模组编号", 1, 0, 31)
        self.live_path = self.path_row(form, "测试录像（可选）", video=True)
        self.capture_dir = self.root / "captures"
        actions = QHBoxLayout()
        self.live_button = QPushButton("打开摄像头")
        self.live_button.clicked.connect(self.toggle_live)
        self.take_photo = QPushButton("拍照并保存左右图")
        self.take_photo.setEnabled(False)
        self.take_photo.clicked.connect(self.capture_pair)
        folder = QPushButton("选择照片保存目录")
        folder.clicked.connect(self.choose_capture_dir)
        self.depth_enabled = QCheckBox("实时计算深度")
        self.depth_enabled.setChecked(True)
        self.depth_enabled.toggled.connect(self.change_depth_mode)
        for control in (self.live_button, self.take_photo, folder, self.depth_enabled):
            actions.addWidget(control)
        form.addRow(actions)
        self.capture_info = self.text_row(form)
        self.capture_info.setText(f"照片目录：{self.capture_dir}")
        self.raw_preview = self.preview_row(form)
        self.live_preview = self.preview_row(form)
        self.button(form, "停止后导出最后一帧深度与点云", self.save)
        self.live_timer = QTimer(self)
        self.live_timer.setInterval(80)
        self.live_timer.timeout.connect(self.refresh_live)
        self.raw_sample = None

    def choose_capture_dir(self):
        folder = QFileDialog.getExistingDirectory(self, "照片保存目录", str(self.capture_dir.parent))
        if folder:
            self.capture_dir = self.root.joinpath(folder)
            self.capture_info.setText(f"照片目录：{self.capture_dir}")

    def capture_pair(self):
        if self.live is None or not self.take_photo.isEnabled() or self.raw_sample is None:
            return
        try:
            folder = save_capture(self.capture_dir, self.raw_sample)
        except (OSError, ValueError, cv.error) as error:
            self.capture_info.setText(f"保存失败：{error}")
            return
        self.capture_info.setText(f"已保存左右图：{folder}")

    def change_depth_mode(self, enabled):
        if self.live is not None:
            self.live.depth_enabled = enabled
        if not enabled:
            self.live_preview.clear()

    def toggle_live(self):
        if self.live is not None:
            self.live.requestInterruption()
            self.live_button.setEnabled(False)
            self.take_photo.setEnabled(False)
            return
        if self.model is None:
            self.status.setText("请先完成双目标定。")
            return
        search, near, far = self.search.value(), self.near.value(), self.far.value()
        if search % 16 or search >= self.model["size"][0] or near >= far:
            self.status.setText("请先在「深度与点云」页检查视差搜索和深度范围。")
            return
        source = self.live_path.text().strip() or self.device.value()
        self.live = Live(source, self.model, search, near, far, self,
                         depth_enabled=self.depth_enabled.isChecked())
        self.output = self.raw_sample = None
        self.raw_preview.clear()
        self.live_preview.clear()
        self.live.failure.connect(self.status.setText)
        self.live.finished.connect(self.live_finished)
        for index in range(self.tabs.count()):
            self.tabs.setTabEnabled(index, index == self.capture_tab)
        self.device.setEnabled(False)
        self.live_path.setEnabled(False)
        self.live_button.setText("停止采集")
        self.status.setText("等待同步模组的左右拼接画面…")
        self.live_timer.start()
        self.live.start()

    def refresh_live(self):
        pair = self.live.raw_pair
        if pair is not None and pair is not self.raw_sample:
            self.raw_sample = pair
            self.show_image(self.raw_preview, np.hstack(pair), 180)
            self.take_photo.setEnabled(not self.live.isInterruptionRequested())
            if not self.depth_enabled.isChecked():
                height, width = pair[0].shape[:2]
                self.status.setText(f"同步左右预览 · 每眼 {width} × {height}")
        latest = self.live.latest
        if latest is not None and latest is not self.output:
            self.output = latest
            if self.depth_enabled.isChecked():
                self.show_image(self.live_preview, latest[1][-1], 180)
                height, width = latest[1][1].shape
                if self.live.isRunning():
                    self.status.setText(f"实时深度 · {width} × {height} · 输出 {self.live.fps:.1f} FPS")

    def live_finished(self):
        self.live_timer.stop()
        latest = self.live.latest
        if latest is not None:
            self.output = latest
            if self.depth_enabled.isChecked():
                self.show_image(self.live_preview, latest[1][-1], 180)
        self.live.deleteLater()
        self.live = None
        for index in range(self.tabs.count()):
            self.tabs.setTabEnabled(index, True)
        self.device.setEnabled(True)
        self.live_path.setEnabled(True)
        self.live_button.setText("打开摄像头")
        self.live_button.setEnabled(True)
        self.take_photo.setEnabled(False)
        if self.output is not None and self.status.text().startswith("实时深度"):
            self.status.setText("采集已结束，可导出最后一帧深度。")
        elif self.status.text().startswith("同步左右预览"):
            self.status.setText("采集已结束。")
