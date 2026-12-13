"""采集双目画面，配置推理参数并显示连续深度结果。"""

import cv2 as cv
import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QLabel,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from ... import core
from ...fast_stereo import disparity_limit
from ...reconstruction import OpenCVStereo
from ...images import save_capture
from ...inference_process import get_engine
from ..native_camera import open_stereo_module
from ..widgets import ImagePreview
from ..workers import Live


class LivePage:
    def algorithm_picker(self, form):
        picker = QComboBox()
        picker.addItem("Fast-FoundationStereo", "ffs")
        picker.addItem("OpenCV SGBM", "opencv")
        form.addRow("深度算法", picker)
        return picker

    def live_algorithm_changed(self, index):
        show_ffs = self.live_algorithm.currentData() == "ffs"
        for field in (self.scale_choice, self.backend_choice):
            self.live_form.setRowVisible(field, show_ffs)
        self.backend_choice.setEnabled(show_ffs)
        self.cloud_algorithm.setCurrentIndex(index)
        self.update_live_stats()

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

        self.live_algorithm = self.algorithm_picker(form)
        self.live_algorithm.currentIndexChanged.connect(self.live_algorithm_changed)
        self.scale_choice = QComboBox()
        for label, value in [
            ("1/3（快速）", 1 / 3),
            ("1/2（均衡）", 0.5),
            ("1（原图）", 1.0),
        ]:
            self.scale_choice.addItem(label, value)
        self.backend_choice = QComboBox()
        for label, value in [
            ("自动（优先已编译配置）", "auto"),
            ("torch.compile（自动编译加速）", "compile"),
            ("TensorRT（预建引擎加速）", "tensorrt"),
            ("PyTorch（直接运行）", "torch"),
        ]:
            self.backend_choice.addItem(label, value)
        import os

        index = self.backend_choice.findData(os.environ.get("FFS_BACKEND", "auto").lower())
        self.backend_choice.setCurrentIndex(max(0, index))
        form.addRow("深度倍率", self.scale_choice)
        form.addRow("推理后端", self.backend_choice)
        self.near_choice, self.far_choice = QDoubleSpinBox(), QDoubleSpinBox()
        for control, value in ((self.near_choice, 0.3), (self.far_choice, 3.0)):
            control.setRange(0.1, 50.0)
            control.setDecimals(2)
            control.setSingleStep(0.1)
            control.setSuffix(" m")
            control.setValue(value)
        form.addRow("最近距离", self.near_choice)
        form.addRow("最远距离", self.far_choice)
        self.live_form = form
        self.update_distance_limits()
        for control in (self.scale_choice, self.backend_choice):
            control.currentIndexChanged.connect(self.depth_options_changed)
        for control in (self.near_choice, self.far_choice):
            control.valueChanged.connect(self.depth_options_changed)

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
            title = f"{side}深度" if column == 0 else "右目深度（左目重投影）"
            depth_panel, depth = self.live_view(title, "等待深度结果")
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
        self.live_timer.setInterval(33)
        self.live_timer.timeout.connect(self.refresh_live)
        self.raw_sample = None

    def update_distance_limits(self):
        lower = 0.10
        if self.model is not None:
            scale = self.scale_choice.currentData()
            size = tuple(round(v * scale) for v in self.model["size"])
            q = core.depth_model(self.model, size)["q"]
            # disparity_limit reserves 16 pixels and rounds up to blocks of 32.
            d = ((size[0] - 1) // 32) * 32 - 16
            denominator = q[3, 2] * d + q[3, 3]
            if d > 0 and denominator > 0:
                mm = (q[2, 2] * d + q[2, 3]) / denominator
                lower = max(lower, np.ceil(mm / 10) / 100)
        near, far = self.near_choice, self.far_choice
        with QSignalBlocker(near), QSignalBlocker(far):
            far.setMinimum(lower + 0.01)
            near.setRange(lower, far.value() - 0.01)
            far.setMinimum(near.value() + 0.01)
        self.depth_settings = (round(near.value() * 1000), round(far.value() * 1000))

    def depth_options_changed(self, *_):
        self.update_distance_limits()
        self.output = None
        self.valid_pair = None
        if hasattr(self, "cloud_input_label"):
            self.clear_cloud_result()
            self.capture_completed = self.last_capture is not None
        if hasattr(self, "live_stats"):
            self.update_live_stats()

    def apply_depth_options(self, algorithm):
        near, far = self.depth_settings
        if not 100 <= near < far <= 50000:
            raise ValueError("深度范围无效：请满足 0.10 m ≤ 最近距离 < 最远距离 ≤ 50 m。")
        scale = self.scale_choice.currentData()
        if self.model is not None:
            size = tuple(round(v * scale) for v in self.model["size"])
            working = core.depth_model(self.model, size)
            search = disparity_limit(working["q"], near, size[0])
            if algorithm == "opencv":
                return scale, OpenCVStereo(search)
            if self.backend_choice.currentData() == "tensorrt":
                from ...acceleration import artifact_paths
                from ...fast_stereo import ITERATIONS, model_paths

                _, weights = model_paths()
                plan, meta = artifact_paths(
                    weights,
                    (size[0] + 31) // 32 * 32,
                    (size[1] + 31) // 32 * 32,
                    search,
                    ITERATIONS,
                )
                if not plan.is_file() or not meta.is_file():
                    raise ValueError(
                        "当前分辨率/最近距离没有匹配的 TensorRT 引擎，请重选 auto 或 compile，或先构建引擎。"
                    )
        get_engine().configure(self.backend_choice.currentData(), scale)
        return scale, get_engine()

    def inference_failed(self, message):
        if any(
            word in message.lower()
            for word in ("out of memory", "显存不足", "cuda_error_out_of_memory")
        ):
            self.status.setToolTip(message)
            message = "当前参数显存不足，GPU 推理进程已释放。请减小 scale 或增大最近距离，然后重新打开摄像头。"
            self.status.setText(message)
            QMessageBox.warning(self, "显存不足，请重新选择参数", message)
        else:
            self.status.setText(message)

    def load_saved_pair(self):
        if self.choose_cloud_pair():
            self.capture_completed = True
            self.sync_workflow()
            self.tabs.setCurrentIndex(self.capture_tab + 1)
            self.calculate()

    def update_live_stats(self, result=None):
        if result is not None:
            fps = self.live.fps
            values = (
                f"{fps:.2f} FPS" if fps else "—",
                f"{result[3].mean():.1%}",
                f"{self.live.processing_ms:.0f} ms",
                f"{self.live.latency_ms:.0f} ms",
                self.live.engine.last_info.get("backend", "—"),
            )
            start = self.live_stats.rowCount() - len(values)
            for row, value in enumerate(values, start):
                self.live_stats.item(row, 1).setText(value)
            return
        model = self.model
        near, far = self.depth_settings
        resolutions = [("单目分辨率", "%d × %d" % tuple(model["size"]) if model else "—")]
        if self.live_algorithm.currentData() == "ffs":
            scale = self.scale_choice.currentData()
            size = " × ".join(str(round(v * scale)) for v in model["size"]) if model else "—"
            resolutions.append(("深度输出分辨率", size))
        self.fill_results(
            self.live_stats,
            [
                *resolutions,
                ("基线", f"{np.linalg.norm(model['t']):.1f} mm" if model else "—"),
                ("深度范围", f"{near / 1000:g} – {far / 1000:g} m"),
                ("深度帧率", "—"),
                ("有效像素", "—"),
                ("处理耗时", "—"),
                ("输出延迟", "—"),
                ("推理后端", "—"),
            ],
        )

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
            scale, engine = self.apply_depth_options(self.live_algorithm.currentData())
            self.native_camera = open_stereo_module((width * 2, height), self)
        except (RuntimeError, ValueError) as error:
            self.status.setText(str(error))
            return
        self.native_camera.failed.connect(self.native_camera_failed)
        near, far = self.depth_settings
        self.live = Live(
            self.model,
            near,
            far,
            self,
            native=self.native_camera,
            scale=scale,
            engine=engine,
        )
        for control in (self.live_algorithm, self.scale_choice, self.backend_choice, self.near_choice, self.far_choice):
            control.setEnabled(False)
        self.update_depth_views()
        self.saved_input.setEnabled(False)
        self.output = None
        self.capture_completed = self.last_capture is not None or self.cloud_input_dir is not None
        self.raw_sample = None
        self.raw_frame = None
        self.session_capture = False
        self.valid_pair = None
        self.capture_notice.clear()
        self.update_live_stats()
        for view in self.raw_views:
            view.setText("等待摄像头画面")
        for view in self.depth_views:
            view.setText("等待深度结果")
        self.live.failure.connect(self.inference_failed)
        self.live.finished.connect(self.live_finished)
        self.sync_workflow()
        self.live_button.setText("停止采集")
        self.status.setText("等待摄像头与深度，首次加载或编译可能较慢。" if self.live_algorithm.currentData() == "ffs" else "等待摄像头与深度。")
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
        newest = getattr(self.native_camera, "latest", None)
        if newest is not None:
            frame = newest[0]
            if frame is not self.raw_frame:
                self.raw_frame = frame
                width = frame.shape[1] // 2
                pair = frame[:, :width], frame[:, width:]
            else:
                pair = self.raw_sample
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
        for view, choice, frame in zip(
            self.depth_views, self.depth_choices, (latest[1][-1], right)
        ):
            if choice.isChecked():
                if frame is None:
                    view.setText("等待深度结果")
                else:
                    self.show_image(view, frame)
        if self.live.isRunning():
            self.status.setText(f"深度 {self.live.fps:.2f} FPS，有效像素 {latest[1][3].mean():.1%}")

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
        self.output_algorithm = self.live_algorithm.currentData()
        self.output_info = dict(self.live.engine.last_info)
        self.live.deleteLater()
        self.live = None
        self.native_camera.stop()
        self.native_camera.deleteLater()
        self.native_camera = None
        self.sync_workflow()
        self.live_button.setText("打开摄像头")
        self.live_button.setEnabled(True)
        self.take_photo.setEnabled(False)
        for control in (self.live_algorithm, self.scale_choice, self.backend_choice, self.near_choice, self.far_choice):
            control.setEnabled(True)
        self.backend_choice.setEnabled(self.live_algorithm.currentData() == "ffs")
        if self.status.text().startswith(("深度 ", "等待摄像头")):
            self.status.setText("采集已停止。")
