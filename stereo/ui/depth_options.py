"""Share inference settings between live depth and multiview reconstruction."""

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
        self.mode_choice.setSizeAdjustPolicy(ScrollSafeComboBox.SizeAdjustPolicy.AdjustToContents)
        form.addRow("Matcher", self.mode_choice)
        self.location_choice = ScrollSafeComboBox()
        self.location_choice.addItem("Local", "local")
        self.location_choice.addItem("Server", "remote")
        form.addRow("Run on", self.location_choice)
        self.scale_choice = ScrollSafeComboBox()
        for label, value in [
            ("1/3 (Fast)", 1 / 3),
            ("1/2 (Balanced)", 0.5),
            ("1 (Full size)", 1.0),
        ]:
            self.scale_choice.addItem(label, value)
        form.addRow("Depth scale", self.scale_choice)
        self.backends = {}
        default = os.environ.get("FFS_BACKEND", "auto").lower()
        for mode, label in (("local", "Local backend"), ("remote", "Server backend")):
            picker = ScrollSafeComboBox()
            for title, value in (
                ("Auto", "auto"),
                ("torch.compile", "compile"),
                ("TensorRT", "tensorrt"),
                ("PyTorch", "torch"),
            ):
                picker.addItem(title, value)
            picker.setCurrentIndex(max(0, picker.findData(default)))
            picker.setToolTip(
                "Automatically select a validated Fast-FoundationStereo backend on this device."
            )
            self.backends[mode] = picker
            form.addRow(label, picker)
        self.server_address = QLineEdit("http://127.0.0.1:8765")
        self.server_address.setPlaceholderText("http://127.0.0.1:port")
        form.addRow("Server URL", self.server_address)
        self.server_timeout = ScrollSafeSpinBox()
        self.server_timeout.setRange(5, 600)
        self.server_timeout.setValue(300)
        self.server_timeout.setSuffix(" s")
        form.addRow("Timeout", self.server_timeout)
        self.connection_test = QPushButton("Test connection")
        self.connection_test.clicked.connect(self.test_remote_connection)
        form.addRow(self.connection_test)
        self.server_address.setMinimumWidth(0)
        self.server_address.setToolTip("Start the SSH tunnel and enter its local URL.")
        self.connection_test.setToolTip(
            "Test connectivity. The first inference checks the GPU and model."
        )
        self.near_choice, self.far_choice = ScrollSafeDoubleSpinBox(), ScrollSafeDoubleSpinBox()
        for control, value in ((self.near_choice, 0.3), (self.far_choice, 3.0)):
            control.setRange(0.1, 50.0)
            control.setDecimals(2)
            control.setSingleStep(0.1)
            control.setSuffix(" m")
            control.setValue(value)
        form.addRow("Near limit", self.near_choice)
        form.addRow("Far limit", self.far_choice)
        self.mode_choice.currentIndexChanged.connect(self.refresh_mode_fields)
        self.location_choice.currentIndexChanged.connect(self.refresh_mode_fields)
        self.refresh_mode_fields()

    def set_enabled(self, enabled):
        for widget in (
            self.mode_choice,
            self.location_choice,
            self.scale_choice,
            *self.backends.values(),
            self.server_address,
            self.server_timeout,
            self.connection_test,
            self.near_choice,
            self.far_choice,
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
                "Connected (protocol 1). The first inference will check the GPU and model."
            )

        self.window.run(lambda: RemoteEngine(address, timeout).health(), done)

    def configure(self, model):
        if self.window.scan_worker is not None:
            raise RuntimeError("Capture is finishing a depth calculation. Try again shortly.")
        near, far = self.limits
        if not 100 <= near < far <= 50000:
            raise ValueError("Choose a near limit below the far limit, both within 0.10 to 50 m.")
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
                        "No TensorRT engine matches this size and near limit. Build one or select Auto or torch.compile."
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
