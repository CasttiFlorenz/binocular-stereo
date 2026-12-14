"""实时深度与多视角重建共用的推理配置。"""

import os

from PySide6.QtWidgets import QLineEdit, QPushButton

from .. import core
from ..fast_stereo import disparity_limit
from ..inference import get_engine
from ..remote import RemoteEngine
from .widgets import ScrollSafeComboBox, ScrollSafeDoubleSpinBox, ScrollSafeSpinBox


class DepthOptions:
    def __init__(self, window, form):
        self.window = window
        self.form = form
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
        self.near_choice, self.far_choice = ScrollSafeDoubleSpinBox(), ScrollSafeDoubleSpinBox()
        for control, value in ((self.near_choice, 0.3), (self.far_choice, 3.0)):
            control.setRange(0.1, 50.0)
            control.setDecimals(2)
            control.setSingleStep(0.1)
            control.setSuffix(" m")
            control.setValue(value)
        form.addRow("最近距离", self.near_choice)
        form.addRow("最远距离", self.far_choice)
        self.mode_choice.currentIndexChanged.connect(self.refresh_mode_fields)
        self.location_choice.currentIndexChanged.connect(self.refresh_mode_fields)
        self.refresh_mode_fields()

    def set_enabled(self, enabled):
        for widget in (
            self.mode_choice, self.location_choice, self.scale_choice, *self.backends.values(),
            self.server_address, self.server_timeout, self.connection_test,
            self.near_choice, self.far_choice,
        ):
            widget.setEnabled(enabled)
            label = self.form.labelForField(widget)
            if label is not None:
                label.setEnabled(enabled)

    @property
    def limits(self):
        return self.near_choice.value() * 1000, self.far_choice.value() * 1000

    def copy_from(self, source):
        for field in ("mode_choice", "location_choice", "scale_choice"):
            getattr(self, field).setCurrentIndex(getattr(source, field).currentIndex())
        for mode, picker in self.backends.items():
            picker.setCurrentIndex(source.backends[mode].currentIndex())
        self.server_address.setText(source.server_address.text())
        self.server_timeout.setValue(source.server_timeout.value())
        self.near_choice.setValue(source.near_choice.value())
        self.far_choice.setValue(source.far_choice.value())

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

    def refresh_mode_fields(self):
        mode = self.inference_mode
        self.form.setRowVisible(self.scale_choice, True)
        self.form.setRowVisible(self.location_choice, mode != "sgbm")
        for key, picker in self.backends.items():
            self.form.setRowVisible(picker, mode == key)
        for field in (self.server_address, self.server_timeout, self.connection_test):
            self.form.setRowVisible(field, mode == "remote")

    def test_remote_connection(self):
        address, timeout = self.server_address.text(), self.server_timeout.value()

        def done(result):
            self.window.status.setText(
                "服务器连接正常（协议 1）；尚未验证 GPU 与模型，打开采集后以实际推理结果为准。"
            )

        self.window.run(lambda: RemoteEngine(address, timeout).health(), done)

    def configure(self, model):
        if self.window.scan_worker is not None:
            raise RuntimeError("引导拍摄正在结束深度计算，请稍后重试。")
        near, far = self.limits
        if not 100 <= near < far <= 50000:
            raise ValueError("深度范围无效：请满足 0.10 m ≤ 最近距离 < 最远距离 ≤ 50 m。")
        scale = self.depth_scale
        mode = self.inference_mode
        if model is not None:
            size = tuple(round(v * scale) for v in model["size"])
            working = core.depth_model(model, size)
            search = disparity_limit(working["q"], near, size[0])
            if mode == "local" and self.backends[mode].currentData() == "tensorrt":
                from ..acceleration import artifact_paths
                from ..fast_stereo import ITERATIONS, model_paths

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
