"""采集双目画面，配置推理参数并显示连续深度结果。"""

import os
from time import monotonic

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ... import core
from ...fast_stereo import disparity_limit
from ...images import save_capture
from ...inference import get_engine
from ...remote import RemoteEngine
from ..native_camera import open_stereo_module
from ..widgets import ImagePreview, ScrollSafeComboBox, ScrollSafeDoubleSpinBox, ScrollSafeSpinBox
from ..workers import Live


class LivePage:
    def build_live_page(self):
        form, workspace = self.page("拍照与实时深度")
        self.live_form = form
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        self.capture_tab = self.tabs.count() - 1
        self.native_camera = None
        self.session_capture = False
        self.valid_pair = None
        self.capture_dir = self.root / "captures"
        actions = QHBoxLayout()
        self.live_button = QPushButton("打开摄像头")
        self.live_button.setObjectName("primary")
        self.live_button.clicked.connect(self.toggle_live)
        self.take_photo = QPushButton("保存左右图")
        self.take_photo.clicked.connect(self.capture_pair)
        actions.addWidget(self.live_button)
        actions.addWidget(self.take_photo)
        form.addRow(actions)
        self.take_photo.setEnabled(False)
        self.depth_choices = [QCheckBox("左目深度"), QCheckBox("右目深度")]
        eyes = QHBoxLayout()
        form.addRow(eyes)
        for choice in self.depth_choices:
            choice.setChecked(True)
            eyes.addWidget(choice)
            choice.toggled.connect(self.update_depth_views)

        self.mode_choice = ScrollSafeComboBox()
        self.mode_choice.addItem("Fast-FoundationStereo", "ffs")
        self.mode_choice.addItem("OpenCV SGBM", "sgbm")
        self.mode_choice.setSizeAdjustPolicy(
            ScrollSafeComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        form.addRow("推理模式", self.mode_choice)
        self.location_choice = ScrollSafeComboBox()
        self.location_choice.addItem("本地", "local")
        self.location_choice.addItem("服务器", "remote")
        form.addRow("推理位置", self.location_choice)
        self.scale_choice = ScrollSafeComboBox()
        for label, value in [
            ("1/3（快速）", 1 / 3),
            ("1/2（均衡）", 0.5),
            ("1（原图）", 1.0),
        ]:
            self.scale_choice.addItem(label, value)
        form.addRow("深度倍率", self.scale_choice)
        self.backends = {}
        default = os.environ.get("FFS_BACKEND", "auto").lower()
        for mode, label in (("local", "本机后端"), ("remote", "远程后端")):
            picker = ScrollSafeComboBox()
            for title, value in (
                ("自动", "auto"),
                ("torch.compile", "compile"),
                ("TensorRT", "tensorrt"),
                ("PyTorch", "torch"),
            ):
                picker.addItem(title, value)
            picker.setCurrentIndex(max(0, picker.findData(default)))
            picker.setToolTip("Fast-FoundationStereo · 自动选择该设备已验证的加速配置。")
            self.backends[mode] = picker
            form.addRow(label, picker)
        self.server_address = QLineEdit("http://127.0.0.1:8765")
        self.server_address.setPlaceholderText("http://127.0.0.1:本地转发端口")
        form.addRow("服务地址", self.server_address)
        self.server_timeout = ScrollSafeSpinBox()
        self.server_timeout.setRange(5, 600)
        self.server_timeout.setValue(300)
        self.server_timeout.setSuffix(" 秒")
        form.addRow("请求超时", self.server_timeout)
        self.connection_test = QPushButton("测试服务器连接")
        self.connection_test.clicked.connect(self.test_remote_connection)
        form.addRow(self.connection_test)
        self.server_address.setMinimumWidth(0)
        self.server_address.setToolTip("先建立 SSH 隧道，再填写本地转发地址。")
        self.connection_test.setToolTip("测试服务连接，GPU 和模型在首次推理时检查。")
        self.server_address.textChanged.connect(self.depth_options_changed)
        self.server_timeout.valueChanged.connect(self.depth_options_changed)
        self.near_choice, self.far_choice = ScrollSafeDoubleSpinBox(), ScrollSafeDoubleSpinBox()
        for control, value in ((self.near_choice, 0.3), (self.far_choice, 3.0)):
            control.setRange(0.1, 50.0)
            control.setDecimals(2)
            control.setSingleStep(0.1)
            control.setSuffix(" m")
            control.setValue(value)
        form.addRow("最近距离", self.near_choice)
        form.addRow("最远距离", self.far_choice)
        for control in (self.scale_choice, *self.backends.values()):
            control.currentIndexChanged.connect(self.depth_options_changed)
        for control in (self.near_choice, self.far_choice):
            control.valueChanged.connect(self.depth_options_changed)

        self.saved_input = self.button(form, "载入已拍摄图对", self.load_saved_pair)
        self.live_stats = self.result_table(("采集指标", "数值"))
        form.addRow(self.live_stats)
        self.timing_stats = self.result_table(("处理阶段", "耗时 / 数据量"))
        form.addRow(self.timing_stats)
        self.update_live_stats()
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
        self.mode_choice.currentIndexChanged.connect(self.mode_changed)
        self.location_choice.currentIndexChanged.connect(self.mode_changed)
        self.refresh_mode_fields()

    @property
    def inference_mode(self):
        if self.mode_choice.currentData() == "sgbm":
            return "sgbm"
        return self.location_choice.currentData()

    @property
    def mode_label(self):
        algorithm = self.mode_choice.currentText()
        if self.inference_mode == "sgbm":
            return algorithm
        return f"{algorithm} · {self.location_choice.currentText()}"

    @property
    def depth_scale(self):
        return self.scale_choice.currentData()

    def mode_changed(self):
        self.refresh_mode_fields()
        self.depth_options_changed()
        for view in self.depth_views:
            view.setText("等待深度结果")
        self.status.setText(f"已选择{self.mode_label}")
        self.status.setToolTip("")

    def refresh_mode_fields(self):
        mode = self.inference_mode
        self.live_form.setRowVisible(self.scale_choice, True)
        self.live_form.setRowVisible(self.location_choice, mode != "sgbm")
        for key, picker in self.backends.items():
            self.live_form.setRowVisible(picker, mode == key)
        for field in (self.server_address, self.server_timeout, self.connection_test):
            self.live_form.setRowVisible(field, mode == "remote")

    def test_remote_connection(self):
        address, timeout = self.server_address.text(), self.server_timeout.value()

        def done(result):
            self.status.setText(
                "服务器连接正常（协议 1）；尚未验证 GPU 与模型，打开采集后以实际推理结果为准。"
            )

        self.run(lambda: RemoteEngine(address, timeout).health(), done)

    def depth_options_changed(self, *_):
        self.depth_settings = (self.near_choice.value() * 1000, self.far_choice.value() * 1000)
        self.output = None
        self.valid_pair = None
        if hasattr(self, "cloud_input_label"):
            self.clear_cloud_result()
            self.capture_completed = self.last_capture is not None
        if hasattr(self, "live_stats"):
            self.update_live_stats()

    def apply_depth_options(self, model=None):
        if self.scan_worker is not None:
            raise RuntimeError("引导拍摄正在结束深度计算，请稍后重试。")
        near, far = self.depth_settings
        if not 100 <= near < far <= 50000:
            raise ValueError("深度范围无效：请满足 0.10 m ≤ 最近距离 < 最远距离 ≤ 50 m。")
        scale = self.depth_scale
        mode = self.inference_mode
        if model is None:
            model = self.model
        if model is not None:
            size = tuple(round(v * scale) for v in model["size"])
            working = core.depth_model(model, size)
            search = disparity_limit(working["q"], near, size[0])
            if mode == "local" and self.backends[mode].currentData() == "tensorrt":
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
        if mode == "sgbm":
            get_engine().configure("auto", scale, algorithm="sgbm")
        elif mode == "remote":
            get_engine().configure(
                self.backends[mode].currentData(),
                scale,
                location="remote",
                address=self.server_address.text(),
                timeout=self.server_timeout.value(),
            )
        else:
            get_engine().configure(self.backends[mode].currentData(), scale)
        return scale

    def inference_failed(self, message):
        if "x:torch.size" in message.lower() and "pe:torch.size" in message.lower():
            self.status.setToolTip(message)
            origin = "服务器" if self.inference_mode == "remote" else "本机"
            self.status.setText(
                f"FFS 视差位置编码容量不足；请更新{origin}的 stereo/fast_stereo.py 并重启推理。"
                "临时可增大最近距离或降低深度倍率；这不是视频文件大小错误。"
            )
            return
        if any(
            word in message.lower()
            for word in ("out of memory", "显存不足", "cuda_error_out_of_memory")
        ):
            self.status.setToolTip(message)
            remote = self.inference_mode == "remote"
            sgbm = self.inference_mode == "sgbm"
            origin = "本机 CPU" if sgbm else ("服务器 GPU" if remote else "本机 GPU")
            detail = "请检查服务器所选显卡的空闲显存。" if remote else ""
            message = (
                f"{origin} 内存不足，请释放内存后重新打开摄像头。"
                if sgbm
                else f"{origin} 显存不足，推理进程已释放。{detail}请降低深度倍率或增大最近距离，然后重新打开摄像头。"
            )
            self.status.setText(message)
            capacity = "内存" if sgbm else "显存"
            QMessageBox.warning(self, f"{origin} {capacity}不足，请重新选择参数", message)
        else:
            self.status.setText(message)

    def load_saved_pair(self):
        if self.choose_cloud_pair():
            self.capture_completed = True
            self.sync_workflow()
            self.tabs.setCurrentIndex(self.capture_tab + 1)
            self.calculate()

    def update_live_stats(self, result=None, timing=None):
        if result is not None:
            timing = timing or {}
            fps = timing.get("fps", self.live.fps)
            self.live_stats.item(4, 1).setText(f"{fps:.2f} FPS" if fps else "—")
            self.live_stats.item(5, 1).setText(f"{result[3].mean():.1%}")
            self.live_stats.item(6, 1).setText(
                f"{timing.get('processing_ms', self.live.processing_ms):.0f} ms"
            )
            self.live_stats.item(7, 1).setText(
                f"{timing.get('display_latency_ms', self.live.latency_ms):.0f} ms"
            )
            info = timing.get("info", get_engine().last_info)
            if self.inference_mode == "sgbm":
                values = (info.get("num_disparities"), info.get("consistency_px"))
                for row, value in enumerate(values, 8):
                    text = f"{value:g} px" if value is not None else "—"
                    self.live_stats.item(row, 1).setText(text)
            else:
                for row, key in enumerate(("backend", "gpu"), 8):
                    text = info.get(key) or "—"
                    self.live_stats.item(row, 1).setText(text)
                    self.live_stats.item(row, 1).setToolTip(text)
            return
        self.update_timing_stats({})
        mode = self.inference_mode
        labels = {
            "sgbm": ("视差搜索范围", "一致性阈值"),
            "local": ("本机后端", "本机显卡"),
            "remote": ("服务器后端", "服务器显卡"),
        }
        model = self.model
        near, far = self.depth_settings
        capture_size = depth_size = "—"
        if model:
            width, height = model["size"]
            capture_size = f"{width}×{height}"
            scale = self.depth_scale
            depth_size = f"{round(width * scale)}×{round(height * scale)}"
        self.fill_results(
            self.live_stats,
            [
                ("采集分辨率", capture_size),
                ("深度分辨率", depth_size),
                ("基线", f"{np.linalg.norm(model['t']):.1f} mm" if model else "—"),
                ("深度范围", f"{near / 1000:g} – {far / 1000:g} m"),
                ("深度帧率", "—"),
                ("有效像素", "—"),
                ("后台处理合计", "—"),
                ("结果提交延迟", "—"),
                *((label, "—") for label in labels[mode]),
            ],
        )

    def update_timing_stats(self, timing):
        info = timing.get("info", {})
        remote = info.get("remote_timing", {})
        server = info.get("server_timing", {})
        mode = self.inference_mode
        entries = [
            (
                "本地校正/缩放",
                timing.get("preprocess_ms"),
                "完整左右图校正与缩放，不含传感器曝光。",
            ),
            (
                "立体匹配" if mode == "sgbm" else "推理调用合计",
                timing.get("inference_call_ms"),
                "从提交左右图到收到视差的总耗时。",
            ),
        ]
        if mode == "remote":
            entries.extend(
                [
                    (
                        "本地请求打包",
                        remote.get("pack_ms"),
                        "远程请求无损数组序列化，包含在推理调用合计内。",
                    ),
                    (
                        "HTTP 完整往返",
                        remote.get("http_ms"),
                        "上传、服务端处理、下载与 HTTP/SSH 开销，不能视为纯网络时间。",
                    ),
                    (
                        "服务端处理合计",
                        remote.get("server_total_ms"),
                        "从收齐请求体到打包完响应；包含下面的服务端计算、IPC 和序列化，不含响应发送。",
                    ),
                    (
                        "服务端推理调用",
                        server.get("compute_ms"),
                        "服务器进程启动、模型加载、推理和进程通信；首次可能显著增加。",
                    ),
                ]
            )
        if mode != "sgbm":
            entries.extend(
                [
                    (
                        "模型 GPU 段",
                        info.get("model_gpu_ms"),
                        "CUDA Event 测量模型调用区间；首次编译和 CPU 提交等待会影响数值，并非官方相同口径。",
                    ),
                    (
                        "模型加载/初始化",
                        info.get("model_load_ms"),
                        "推理进程内模型加载与初始化，包含在推理调用合计内。",
                    ),
                ]
            )
        if mode == "remote":
            entries.extend(
                [
                    (
                        "传输/协议余量估算",
                        remote.get("transport_residual_ms"),
                        "HTTP 往返减服务端处理合计；仍包含协议、代理和调度，不能当作纯 SSH 传输时间。",
                    ),
                    (
                        "本地响应解包",
                        remote.get("unpack_ms"),
                        "接收后的数组解码与校验，包含在推理调用合计内。",
                    ),
                ]
            )
        entries.extend(
            [
                (
                    "本地深度/重投影",
                    timing.get("postprocess_ms"),
                    "视差转三维、有效点筛选、深度着色及右目投影。",
                ),
                ("等待 Qt 提交", timing.get("ui_wait_ms"), "后台完成到 Qt 开始处理该结果的等待。"),
                (
                    "本轮 Qt 预览提交",
                    timing.get("ui_submit_ms"),
                    "本轮图像转换、表格更新和设置预览；不包含操作系统实际绘屏。",
                ),
            ]
        )
        self.timing_stats.horizontalHeaderItem(1).setText(
            "耗时 / 数据量" if mode == "remote" else "耗时"
        )
        rows = [
            (name, f"{value:.1f} ms" if value is not None else "—") for name, value, _ in entries
        ]
        if mode == "remote":
            payload = (
                f"{remote['request_bytes'] / 1e6:.2f} / {remote['response_bytes'] / 1e6:.2f} MB"
                if "request_bytes" in remote and "response_bytes" in remote
                else "—"
            )
            rows.append(("请求/响应负载", payload))
        self.fill_results(self.timing_stats, rows)
        for row, (_, _, hint) in enumerate(entries):
            for col in (0, 1):
                self.timing_stats.item(row, col).setToolTip(hint)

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

    def remember_depth_frame(self, latest, source_pair, info=None):
        """保存可独立导出的最后有效帧，不受随后参数修改影响。"""
        if latest is None or not latest[1][3].any() or self.model is None:
            return
        self.valid_pair, self.output = source_pair, latest
        self.last_depth_snapshot = dict(
            output=latest,
            source_model=self.model,
            model=core.depth_model(self.model, latest[0][0].shape[1::-1]),
            info=dict(info if info is not None else get_engine().last_info),
            depth_range=self.depth_settings,
        )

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
            scale = self.apply_depth_options()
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
            engine=get_engine(),
        )
        for control in (
            self.mode_choice,
            self.location_choice,
            self.scale_choice,
            *self.backends.values(),
            self.near_choice,
            self.far_choice,
            self.server_address,
            self.server_timeout,
            self.connection_test,
        ):
            control.setEnabled(False)
        self.update_depth_views()
        self.saved_input.setEnabled(False)
        self.output = None
        self.last_depth_snapshot = None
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
        self.status.setText(f"等待摄像头画面 · {self.mode_label}")
        self.live_timer.start()
        self.live.start()
        self.native_camera.start()

    def native_camera_failed(self, message):
        self.status.setText(f"同步模组采集失败：{message}")
        if self.live is not None:
            self.live.requestInterruption()

    def refresh_live(self):
        refresh_started = monotonic()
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
        source_pair, latest, right, source_timing = preview
        timing = dict(source_timing)
        timing["ui_wait_ms"] = max(0.0, (refresh_started - timing["completed_at"]) * 1000)
        if latest is self.output:
            return
        if latest[1][3].any():
            self.remember_depth_frame(latest, source_pair, timing.get("info", {}))
        for view, choice, frame in zip(
            self.depth_views, self.depth_choices, (latest[1][-1], right)
        ):
            if choice.isChecked():
                if frame is None:
                    view.setText("等待深度结果")
                else:
                    self.show_image(view, frame)
        self.update_live_stats(latest[1], timing)
        timing["ui_submit_ms"] = (monotonic() - refresh_started) * 1000
        timing["display_latency_ms"] = (monotonic() - timing["source_timestamp"]) * 1000
        self.live_stats.item(7, 1).setText(f"{timing['display_latency_ms']:.0f} ms")
        self.update_timing_stats(timing)
        if self.live.isRunning():
            self.status.setText(f"深度 {self.live.fps:.2f} FPS，有效像素 {latest[1][3].mean():.1%}")

    def live_finished(self):
        self.refresh_live()
        self.live_timer.stop()
        self.saved_input.setEnabled(True)
        latest = self.live.latest
        if latest is not None and latest[1][3].any():
            self.remember_depth_frame(
                latest, self.live.latest_preview[0], self.live.latest_preview[3].get("info", {})
            )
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
        for control in (
            self.mode_choice,
            self.location_choice,
            self.scale_choice,
            *self.backends.values(),
            self.near_choice,
            self.far_choice,
        ):
            control.setEnabled(True)
        for control in (self.server_address, self.server_timeout, self.connection_test):
            control.setEnabled(True)
        if self.status.text().startswith(("深度 ", "等待摄像头")):
            self.status.setText("采集已停止。")
