"""Single-device capture and real-time depth preview."""

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QPushButton, QSizePolicy, QSpinBox, QVBoxLayout, QWidget,
)

from ...images import save_capture
from ..native_camera import open_stereo_module
from ..obs_snapshot import ObsSnapshot
from ..widgets import ImagePreview
from ..workers import Live


class LivePage:
    def build_live_page(self):
        form, workspace = self.page(
            "拍照与实时深度",
            "直接打开同步 USB 模组。每次拍照从同一张拼接帧保存左图和右图。"
        )
        self.capture_tab = self.tabs.count() - 1
        self.native_camera = None
        self.capture_dir = self.root / "captures"
        actions = QGridLayout()
        actions.setSpacing(8)
        actions.setColumnStretch(0, 1)
        actions.setColumnStretch(1, 1)
        self.live_button = QPushButton("打开摄像头")
        self.live_button.clicked.connect(self.toggle_live)
        self.take_photo = QPushButton("保存左右图")
        self.take_photo.setEnabled(False)
        self.take_photo.clicked.connect(self.capture_pair)
        folder = QPushButton("保存目录…")
        folder.clicked.connect(self.choose_capture_dir)
        self.obs_button = QPushButton("从 OBS 拍照")
        self.obs_button.clicked.connect(self.capture_from_obs)
        self.obs_snapshot = None
        self.obs_settings = None
        self.depth_enabled = QCheckBox("实时计算深度")
        self.depth_enabled.setChecked(True)
        self.depth_enabled.toggled.connect(self.change_depth_mode)
        for index, control in enumerate((self.live_button, self.take_photo, self.obs_button, folder)):
            control.setMinimumHeight(32)
            control.setMinimumWidth(96)
            control.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            actions.addWidget(control, index // 2, index % 2)
        form.addRow(actions)
        self.live_path = self.path_row(form, "测试录像（可选）", video=True)
        self.camera_view = QComboBox()
        self.camera_view.addItems(["双目（上左、下右）", "左目原图", "右目原图"])
        self.camera_view.currentIndexChanged.connect(self.show_camera_pair)
        self.consistency = QCheckBox("左右一致性检查")
        self.consistency.setChecked(True)
        self.consistency.setToolTip("过滤左右匹配不一致的像素。关闭可提高深度刷新速度。")
        self.consistency.toggled.connect(self.change_consistency)
        form.addRow(self.camera_view)
        form.addRow(self.depth_enabled)
        form.addRow(self.consistency)
        self.capture_info = self.text_row(form)
        self.capture_info.setText(f"照片目录：{self.capture_dir}")
        viewport = QWidget()
        viewport.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        previews = QHBoxLayout(viewport)
        previews.setContentsMargins(0, 0, 0, 0)
        previews.setSpacing(12)
        self.raw_preview = self.live_view(previews, "摄像头原图", "等待摄像头画面")
        self.live_preview = self.live_view(previews, "实时深度 · 左目视角", "等待深度结果")
        workspace.addWidget(viewport, 1)
        self.depth_range_info = self.text_row(workspace)
        self.depth_range_info.setText("深度配色：蓝紫较近，红色较远，黑色表示无有效深度。")
        self.button(form, "停止后导出最后一帧深度与点云", self.save)
        self.live_timer = QTimer(self)
        self.live_timer.setInterval(80)
        self.live_timer.timeout.connect(self.refresh_live)
        self.raw_sample = None

    def live_view(self, row, title, placeholder):
        group = QGroupBox(title)
        layout = QVBoxLayout(group)
        view = ImagePreview(placeholder)
        view.expand_viewport(225)
        layout.addWidget(view)
        row.addWidget(group, 1)
        return view

    def choose_capture_dir(self):
        folder = QFileDialog.getExistingDirectory(self, "照片保存目录", str(self.capture_dir.parent))
        if folder:
            self.capture_dir = self.root.joinpath(folder)
            self.capture_info.setText(f"照片目录：{self.capture_dir}")

    def capture_pair(self):
        if self.live is None or not self.take_photo.isEnabled() or self.raw_sample is None:
            return
        self.write_capture(self.raw_sample)

    def capture_from_obs(self):
        if self.obs_snapshot is not None:
            return
        if self.obs_settings is None:
            dialog = QDialog(self)
            dialog.setWindowTitle("连接本机 OBS")
            form = QFormLayout(dialog)
            form.addRow(QLabel("请先在 OBS 启用 WebSocket 服务，并让原始采集来源出图。"))
            source = QLineEdit("视频采集设备")
            port = QSpinBox()
            port.setRange(1, 65535)
            port.setValue(4455)
            password = QLineEdit()
            password.setEchoMode(QLineEdit.EchoMode.Password)
            form.addRow("OBS 来源名称", source)
            form.addRow("本机端口", port)
            form.addRow("WebSocket 密码", password)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
            buttons.accepted.connect(dialog.accept)
            buttons.rejected.connect(dialog.reject)
            form.addRow(buttons)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            if not source.text().strip():
                self.capture_info.setText("请填写 OBS 来源名称。")
                return
            self.obs_settings = (source.text().strip(), port.value(), password.text())
        self.obs_snapshot = ObsSnapshot(*self.obs_settings, self)
        self.obs_snapshot.captured.connect(self.obs_captured)
        self.obs_snapshot.failed.connect(self.obs_failed)
        self.obs_button.setEnabled(False)
        self.capture_info.setText("正在取得 OBS 来源截图…")
        self.obs_snapshot.start()

    def obs_captured(self, pair):
        self.write_capture(pair)
        self.release_obs_snapshot()

    def obs_failed(self, message):
        self.capture_info.setText(message)
        self.obs_settings = None
        self.release_obs_snapshot()

    def release_obs_snapshot(self):
        self.obs_snapshot.deleteLater()
        self.obs_snapshot = None
        self.obs_button.setEnabled(True)

    def write_capture(self, pair):
        try:
            folder = save_capture(self.capture_dir, pair)
        except (OSError, ValueError, cv.error) as error:
            self.capture_info.setText(f"保存失败：{error}")
            return
        self.capture_info.setText(f"已保存左右图：{folder}")

    def change_depth_mode(self, enabled):
        if self.live is not None:
            self.live.depth_enabled = enabled and self.model is not None
        if not enabled:
            self.live_preview.setText("实时深度已关闭")
        elif self.live is not None:
            self.live_preview.setText("等待深度结果")

    def change_consistency(self, enabled):
        if self.live is not None:
            self.live.consistency_enabled = enabled

    def show_camera_pair(self):
        if self.raw_sample is None:
            return
        selection = self.camera_view.currentIndex()
        frame = np.vstack(self.raw_sample) if selection == 0 else self.raw_sample[selection - 1]
        self.show_image(self.raw_preview, frame, 275, max(160, (self.width() - 145) // 2))

    def toggle_live(self):
        if self.live is not None:
            self.live.requestInterruption()
            self.live_button.setEnabled(False)
            self.take_photo.setEnabled(False)
            return
        search, near, far = self.search.value(), self.near.value(), self.far.value()
        if self.model is not None and (search % 16 or search >= self.model["size"][0] or near >= far):
            self.status.setText("请先在「深度与点云」页检查视差搜索和深度范围。")
            return
        source = self.live_path.text().strip()
        if not source:
            width, height = self.model["size"] if self.model is not None else (1920, 1080)
            try:
                self.native_camera = open_stereo_module((width * 2, height), self)
            except (RuntimeError, ValueError) as error:
                self.status.setText(str(error))
                return
            self.native_camera.failed.connect(self.native_camera_failed)
        self.live = Live(source, self.model, search, near, far, self,
                         depth_enabled=self.depth_enabled.isChecked() and self.model is not None,
                         native=self.native_camera)
        self.live.consistency_enabled = self.consistency.isChecked()
        self.depth_range_info.setText(f"显示范围 {near/1000:g}–{far/1000:g} m · 蓝紫较近，红色较远 · 黑色为无有效深度")
        self.output = self.raw_sample = None
        self.raw_preview.setText("等待摄像头画面")
        self.live_preview.setText("标定后可查看实时深度" if self.model is None else
                                  "等待深度结果" if self.depth_enabled.isChecked() else "实时深度已关闭")
        self.live.failure.connect(self.status.setText)
        self.live.finished.connect(self.live_finished)
        for index in range(self.tabs.count()):
            self.tabs.setTabEnabled(index, index == self.capture_tab)
        self.update_step_controls()
        self.live_path.setEnabled(False)
        self.live_button.setText("停止采集")
        self.status.setText("等待同步模组的左右拼接画面…")
        self.live_timer.start()
        if self.native_camera is not None:
            self.native_camera.start()
        self.live.start()

    def native_camera_failed(self, message):
        self.status.setText(f"同步模组采集失败：{message}")
        if self.live is not None:
            self.live.requestInterruption()

    def refresh_live(self):
        enabled = self.depth_enabled.isChecked() and self.model is not None
        preview = self.live.latest_preview if enabled else None
        pair = preview[0] if preview is not None else self.live.raw_pair
        width_limit = max(160, (self.width() - 145) // 2)
        if pair is not None and pair is not self.raw_sample:
            self.raw_sample = pair
            self.show_camera_pair()
            self.take_photo.setEnabled(not self.live.isInterruptionRequested())
            if not enabled:
                height, width = pair[0].shape[:2]
                self.status.setText(f"同步左右预览 · 每眼 {width} × {height}")
        latest = preview[1] if preview is not None else None
        if latest is not None and latest is not self.output:
            self.output = latest
            if enabled:
                self.show_image(self.live_preview, latest[1][-1], 275, width_limit)
                height, width = latest[1][1].shape
                if self.live.isRunning():
                    self.status.setText(
                        f"实时深度 · {width} × {height} · 输出 {self.live.fps:.1f} FPS"
                        f" · 有效深度 {latest[1][3].mean():.1%}"
                    )

    def live_finished(self):
        self.refresh_live()
        self.live_timer.stop()
        latest = self.live.latest
        if latest is not None:
            self.output = latest
        self.live.deleteLater()
        self.live = None
        if self.native_camera is not None:
            self.native_camera.stop()
            self.native_camera.deleteLater()
            self.native_camera = None
        for index in range(self.tabs.count()):
            self.tabs.setTabEnabled(index, True)
        self.update_step_controls()
        self.live_path.setEnabled(True)
        self.live_button.setText("打开摄像头")
        self.live_button.setEnabled(True)
        self.take_photo.setEnabled(False)
        if self.output is not None and self.status.text().startswith("实时深度"):
            self.status.setText("采集已结束，可导出最后一帧深度。")
        elif self.status.text().startswith("同步左右预览"):
            self.status.setText("采集已结束。")
