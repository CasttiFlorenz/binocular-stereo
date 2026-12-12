"""Generate and export an interactive color point cloud."""

from pathlib import Path
from uuid import uuid4

import numpy as np
from PySide6.QtWidgets import QFileDialog, QGroupBox, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout

from ... import core
from ..point_cloud import PointCloudView
from ..widgets import ImagePreview


class DepthPage:
    def build_depth_page(self):
        form, workspace = self.page("深度与点云")
        self.cloud_input_dir = None
        self.button(form, "选择图对目录…", self.choose_cloud_pair)
        self.cloud_input_label = self.text_row(form)
        self.cloud_input_label.setText("默认使用最近拍摄的图对或最后一帧实时深度。")
        self.button(form, "输出三维点云", self.calculate)
        depth_group = QGroupBox("深度图")
        depth_layout = QVBoxLayout(depth_group)
        self.cloud_depth = ImagePreview("输出点云后显示")
        self.cloud_depth.setFixedHeight(180)
        depth_layout.addWidget(self.cloud_depth)
        form.addRow(depth_group)
        self.cloud_stats = self.result_table(("重建指标", "数值"))
        form.addRow(self.cloud_stats)
        self.update_cloud_stats()
        controls = QHBoxLayout()
        controls.addWidget(QLabel("左键旋转，右键平移，滚轮缩放"), 1)
        reset = QPushButton("重置视角")
        controls.addWidget(reset)
        workspace.addLayout(controls)
        self.cloud_preview = PointCloudView()
        self.cloud_preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        reset.clicked.connect(self.cloud_preview.reset_view)
        workspace.addWidget(self.cloud_preview, 1)

    def update_cloud_stats(self, result=None):
        count = coverage = median = "—"
        if result is not None:
            _, depth, _, valid, _ = result
            count = f"{valid.sum():,}"
            coverage = f"{valid.mean():.1%}"
            median = f"{np.median(depth[valid]) / 1000:.3f} m"
        self.fill_results(self.cloud_stats, [
            ("有效点数", count), ("有效像素", coverage), ("中位深度", median)])

    def choose_cloud_pair(self):
        directory = QFileDialog.getExistingDirectory(
            self, "选择包含左右图片的目录", str(self.cloud_input_dir or self.capture_dir)
        )
        if not directory:
            return
        folder = Path(directory)
        if not all((folder / name).is_file() for name in ("left.png", "right.png")):
            self.status.setText("该目录需要包含 left.png 和 right.png。")
            return
        self.clear_cloud_result()
        self.cloud_input_dir = folder
        self.cloud_input_label.setText(folder.name)
        self.cloud_input_label.setToolTip(str(folder))
        return True

    def clear_cloud_result(self):
        self.cloud_input_dir = None
        self.cloud_input_label.setText("默认使用最近拍摄的图对或最后一帧实时深度。")
        self.cloud_input_label.setToolTip("")
        self.cloud_depth.setText("输出点云后显示")
        self.cloud_preview.clear_cloud()
        self.update_cloud_stats()

    def calculate(self):
        captured = self.cloud_input_dir or self.last_capture
        if self.model is None or (captured is None and self.output is None):
            self.status.setText("请先保存左右图或采集有效深度。")
            return
        search, near, far = self.depth_settings
        model, previous = self.model, self.output
        live_pair = self.valid_pair
        folder = self.root / "reconstructions" / f"cloud_{uuid4().hex[:8]}"

        def work():
            if captured is None and live_pair is None:
                images, result = previous
            else:
                pair = live_pair if captured is None else [
                    core.read(captured / name) for name in ("left.png", "right.png")
                ]
                images = core.rectify(pair, model)
                result = core.reconstruct(
                    images, model, core.matcher(search), near, far,
                    reverse_engine=core.matcher(search, minimum=1-search),
                )
            if not result[3].any() and captured is None and previous is not None:
                images, result = previous
            if not result[3].any():
                raise ValueError("没有有效三维点。请拍摄有纹理且在 0.3–3 m 范围内的物体。")
            core.export(folder, images, result)
            np.savez(folder / "calibration.npz", **{k: v for k, v in model.items() if k != "maps"})
            return images, result

        def done(value):
            self.update_cloud_stats(value[1])
            if captured is not None:
                self.cloud_input_label.setText(captured.name)
                self.cloud_input_label.setToolTip(str(captured))
            else:
                width, height = value[0][0].shape[1::-1]
                self.cloud_input_label.setText(f"最近有效深度帧   {width} × {height}")
            images, (_, _, xyz, valid, preview) = value
            self.show_image(self.cloud_depth, preview)
            self.cloud_preview.set_cloud(xyz, images[0], valid)
            self.status.setText(f"已导出 {np.count_nonzero(valid):,} 个彩色点：{folder / 'cloud_m.ply'}")

        self.run(work, done)
