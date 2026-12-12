"""连续深度 page of the shared desktop window."""

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QPushButton

from ..workers import Live


class LivePage:
    def build_live_page(self):
        form = self.page("连续深度", "输入同步模组编号或选择一段原始左右拼接录像。分辨率需与标定一致。")
        self.live_path = self.path_row(form, "录像路径（留空使用相机）", video=True)
        self.device = self.number(form, "相机编号", 1, 0, 31)
        self.live_button = QPushButton("开始连续深度")
        self.live_button.clicked.connect(self.toggle_live)
        form.addRow(self.live_button)
        self.button(form, "导出最后一帧（停止后）", self.save)
        self.live_preview = self.preview_row(form)
        self.live_timer = QTimer(self)
        self.live_timer.setInterval(100)
        self.live_timer.timeout.connect(self.refresh_live)

    def toggle_live(self):
        if self.live is not None:
            self.live.requestInterruption()
            self.live_button.setEnabled(False)
            return
        if self.model is None:
            self.status.setText("请先完成双目标定。")
            return
        search, near, far = self.search.value(), self.near.value(), self.far.value()
        if search % 16 or search >= self.model["size"][0] or near >= far:
            self.status.setText("请先在「深度与点云」页检查视差搜索和深度范围。")
            return
        self.live = Live(self.live_path.text().strip() or self.device.value(),
                         self.model, search, near, far, self)
        self.output = None
        self.live_preview.clear()
        self.live.failure.connect(self.status.setText)
        self.live.finished.connect(self.live_finished)
        for index in range(4):
            self.tabs.setTabEnabled(index, False)
        self.live_button.setText("停止连续深度")
        self.status.setText("等待拼接画面…")
        self.live_timer.start()
        self.live.start()

    def refresh_live(self):
        latest = self.live.latest
        if latest is not None and latest is not self.output:
            self.output = latest
            self.show_image(self.live_preview, latest[1][-1])
            height, width = latest[1][1].shape
            if self.live.isRunning():
                self.status.setText(f"连续深度 · {width} × {height} · 输出 {self.live.fps:.1f} FPS")

    def live_finished(self):
        self.refresh_live()
        self.live_timer.stop()
        self.live.deleteLater()
        self.live = None
        for index in range(4):
            self.tabs.setTabEnabled(index, True)
        self.live_button.setText("开始连续深度")
        self.live_button.setEnabled(True)
        if self.output is not None:
            self.status.setText("连续深度已结束，可导出最后一帧。")
