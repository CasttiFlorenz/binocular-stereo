"""采集双目画面，配置推理参数并显示连续深度结果。"""

from time import monotonic

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QGridLayout,
    QGroupBox,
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

        self.algorithm_choice = ScrollSafeComboBox()
        self.algorithm_choice.addItem("Fast-FoundationStereo", "ffs")
        self.algorithm_choice.addItem("OpenCV SGBM（本机 CPU）", "sgbm")
        form.addRow("深度算法", self.algorithm_choice)
        self.scale_choice = ScrollSafeComboBox()
        for label, value in [
            ("0.333（1/3，速度优先）", 1 / 3),
            ("0.5（半分辨率）", 0.5),
            ("1（原分辨率，资源需求高）", 1.0),
        ]:
            self.scale_choice.addItem(label, value)
        self.backend_choice = ScrollSafeComboBox()
        for label, value in [
            ("auto（优先已验证 compile）", "auto"),
            ("torch.compile", "compile"),
            ("TensorRT", "tensorrt"),
            ("普通 PyTorch", "torch"),
        ]:
            self.backend_choice.addItem(label, value)
        import os

        index = self.backend_choice.findData(os.environ.get("FFS_BACKEND", "auto").lower())
        self.backend_choice.setCurrentIndex(max(0, index))
        form.addRow("深度分辨率 scale", self.scale_choice)
        form.addRow("推理后端", self.backend_choice)
        self.location_choice = ScrollSafeComboBox()
        self.location_choice.addItem("本机", "local")
        self.location_choice.addItem("远程服务器（SSH 隧道）", "remote")
        form.addRow("推理位置", self.location_choice)
        self.server_address = QLineEdit("http://127.0.0.1:8765")
        self.server_address.setPlaceholderText("http://127.0.0.1:本地转发端口")
        form.addRow("推理服务地址", self.server_address)
        self.server_timeout = ScrollSafeSpinBox()
        self.server_timeout.setRange(5, 600)
        self.server_timeout.setValue(300)
        self.server_timeout.setSuffix(" 秒")
        form.addRow("远程请求超时", self.server_timeout)
        self.connection_test = QPushButton("测试服务器连接")
        self.connection_test.clicked.connect(self.test_remote_connection)
        form.addRow(self.connection_test)
        self.remote_hint = self.text_row(form)
        self.remote_hint.setText(
            "远程仅执行模型推理；相机、校正、深度和点云留在本机。请先建立 SSH 隧道；连接失败不会自动切回本机。首次编译可能需要增大超时。"
        )
        self.location_choice.currentIndexChanged.connect(self.update_remote_fields)
        self.server_address.textChanged.connect(self.depth_options_changed)
        self.server_timeout.valueChanged.connect(self.depth_options_changed)
        self.update_remote_fields()
        self.near_choice, self.far_choice = ScrollSafeDoubleSpinBox(), ScrollSafeDoubleSpinBox()
        for control, value in ((self.near_choice, 0.3), (self.far_choice, 3.0)):
            control.setRange(0.1, 50.0)
            control.setDecimals(2)
            control.setSingleStep(0.1)
            control.setSuffix(" m")
            control.setValue(value)
        form.addRow("最近距离", self.near_choice)
        form.addRow("最远距离", self.far_choice)
        self.settings_hint = self.text_row(form)
        self.settings_hint.setText(
            "停止采集后修改。范围 0.10–50 m，仅为允许设置的边界，不代表相机在整个范围内可靠。TensorRT 需要匹配尺寸与视差的本机引擎；新配置编译可能较慢。"
        )
        for control in (self.scale_choice, self.backend_choice):
            control.currentIndexChanged.connect(self.depth_options_changed)
        for control in (self.near_choice, self.far_choice):
            control.valueChanged.connect(self.depth_options_changed)

        self.live_stats = self.result_table(("采集指标", "数值"))
        form.addRow(self.live_stats)
        self.timing_stats = self.result_table(("分项诊断", "耗时/数据量"))
        form.addRow(self.timing_stats)
        timing_hint = self.text_row(form)
        timing_hint.setText(
            "耗时项存在包含关系，不能全部相加。余量不是纯网络耗时；旧版服务器部分项显示 —，需更新服务器代码并重启服务。"
        )
        self.update_live_stats()
        self.update_timing_stats({})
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
        self.algorithm_choice.currentIndexChanged.connect(self.algorithm_changed)

    def algorithm_changed(self, *_):
        self.refresh_remote_controls()
        self.depth_options_changed()

    def update_remote_fields(self, *_):
        self.refresh_remote_controls()
        if hasattr(self, "near_choice"):
            self.depth_options_changed()

    def refresh_remote_controls(self):
        sgbm = self.algorithm_choice.currentData() == "sgbm"
        remote = self.location_choice.currentData() == "remote"
        scope = "服务器" if remote else "本机"
        self.backend_choice.setToolTip(
            f"此选项控制{scope}的模型执行方式；auto 的实际选择取决于该机器的验证记录和引擎。"
        )
        self.remote_hint.setText(
            f"当前推理后端作用于{scope}。远程时相机、校正、深度和点云仍在本机；连接失败不会切回本机 GPU。"
        )
        for control in (self.server_address, self.server_timeout, self.connection_test):
            control.setEnabled(remote and not sgbm and self.live is None)
        self.backend_choice.setEnabled(not sgbm and self.live is None)
        self.location_choice.setEnabled(not sgbm and self.live is None)
        if sgbm:
            self.remote_hint.setText(
                "SGBM 始终使用本机 CPU，不使用模型权重或 SSH。分辨率和深度范围仍可设置；第 05 页复用最后有效帧，原始图重建沿用此算法。"
            )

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

    def apply_depth_options(self):
        near, far = self.depth_settings
        if not 100 <= near < far <= 50000:
            raise ValueError("深度范围无效：请满足 0.10 m ≤ 最近距离 < 最远距离 ≤ 50 m。")
        scale = self.scale_choice.currentData()
        sgbm = self.algorithm_choice.currentData() == "sgbm"
        if self.model is not None:
            size = tuple(round(v * scale) for v in self.model["size"])
            working = core.depth_model(self.model, size)
            search = disparity_limit(working["q"], near, size[0])
            if (
                self.backend_choice.currentData() == "tensorrt"
                and not sgbm
                and self.location_choice.currentData() == "local"
            ):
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
        if sgbm:
            get_engine().configure("auto", scale, algorithm="sgbm")
        elif self.location_choice.currentData() == "remote":
            get_engine().configure(
                self.backend_choice.currentData(),
                scale,
                location="remote",
                address=self.server_address.text(),
                timeout=self.server_timeout.value(),
            )
        else:
            get_engine().configure(self.backend_choice.currentData(), scale)
        return scale

    def inference_failed(self, message):
        if any(
            word in message.lower()
            for word in ("out of memory", "显存不足", "cuda_error_out_of_memory")
        ):
            self.status.setToolTip(message)
            remote = self.location_choice.currentData() == "remote"
            sgbm = self.algorithm_choice.currentData() == "sgbm"
            origin = (
                "本机 CPU"
                if self.algorithm_choice.currentData() == "sgbm"
                else ("服务器 GPU" if remote else "本机 GPU")
            )
            detail = "请检查服务器所选显卡的空闲显存。" if remote else ""
            message = (
                f"{origin} 内存不足，请减小 scale 后重新打开摄像头。"
                if sgbm
                else f"{origin} 显存不足，推理进程已释放。{detail}请减小 scale 或增大最近距离，然后重新打开摄像头。"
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
            self.live_stats.item(3, 1).setText(f"{fps:.2f} FPS" if fps else "—")
            self.live_stats.item(4, 1).setText(f"{result[3].mean():.1%}")
            self.live_stats.item(5, 1).setText(
                f"{timing.get('processing_ms', self.live.processing_ms):.0f} ms"
            )
            self.live_stats.item(6, 1).setText(
                f"{timing.get('display_latency_ms', self.live.latency_ms):.0f} ms"
            )
            info = timing.get("info", get_engine().last_info)
            prefix = "远程 · " if info.get("location") == "remote" else ""
            self.live_stats.item(7, 1).setText(prefix + info.get("backend", "—"))
            self.live_stats.item(7, 1).setToolTip(
                f"实际设备：{info.get('gpu', '未知；可更新服务器获取设备信息')}"
            )
            location = "服务器" if info.get("location") == "remote" else "本机"
            self.live_stats.item(8, 1).setText(f"{location} · {info.get('gpu', '未知设备')}")
            return
        model = self.model
        near, far = self.depth_settings
        self.fill_results(
            self.live_stats,
            [
                (
                    "采集/深度分辨率",
                    (
                        f"{model['size'][0]}×{model['size'][1]} / "
                        f"{round(model['size'][0] * self.scale_choice.currentData())}×{round(model['size'][1] * self.scale_choice.currentData())}"
                    )
                    if model
                    else "—",
                ),
                ("基线", f"{np.linalg.norm(model['t']):.1f} mm" if model else "—"),
                ("深度范围", f"{near / 1000:g} – {far / 1000:g} m"),
                ("深度帧率", "—"),
                ("有效像素", "—"),
                ("后台处理合计", "—"),
                ("结果提交延迟", "—"),
                ("推理后端", "—"),
                ("实际推理设备", "—"),
            ],
        )

    def update_timing_stats(self, timing):
        info = timing.get("info", {})
        remote = info.get("remote_timing", {})
        server = info.get("server_timing", {})
        entries = [
            (
                "本地校正/缩放",
                timing.get("preprocess_ms"),
                "完整左右图校正与缩放，不含传感器曝光。",
            ),
            (
                "推理调用合计",
                timing.get("inference_call_ms"),
                "包含本机进程通信，或远程打包、HTTP 往返与解包。",
            ),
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
        rows = [
            (name, f"{value:.1f} ms" if value is not None else "—") for name, value, _ in entries
        ]
        payload = (
            f"{remote['request_bytes'] / 1e6:.2f} / {remote['response_bytes'] / 1e6:.2f} MB"
            if "request_bytes" in remote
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
            self.algorithm_choice,
            self.scale_choice,
            self.backend_choice,
            self.near_choice,
            self.far_choice,
            self.location_choice,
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
        self.status.setText("等待摄像头与深度，首次加载或编译可能较慢。")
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
        self.live_stats.item(6, 1).setText(f"{timing['display_latency_ms']:.0f} ms")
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
            self.algorithm_choice,
            self.scale_choice,
            self.backend_choice,
            self.near_choice,
            self.far_choice,
            self.location_choice,
        ):
            control.setEnabled(True)
        self.refresh_remote_controls()
        if self.status.text().startswith(("深度 ", "等待摄像头")):
            self.status.setText("采集已停止。")
