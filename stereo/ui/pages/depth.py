"""深度与点云 page of the shared desktop window."""

from pathlib import Path
from uuid import uuid4

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QPushButton
from ... import core
from ..point_cloud import PointCloudView
from ..widgets import ImagePreview


class DepthPage:
    def build_depth_page(self):
        form = self.page("深度与点云", "选同一时刻、与标定尺寸一致的测试图对。留空时使用导入图的首对。")
        self.test_left = self.path_row(form, "左测试图")
        self.test_right = self.path_row(form, "右测试图")
        self.near = self.number(form, "最近深度（mm）", 400, 1, 50000)
        self.far = self.number(form, "最远深度（mm）", 3000, 1, 50000)
        self.search = self.number(form, "视差搜索范围（16 的倍数）", 512, 16, 2048, 16)
        actions = QHBoxLayout()
        for title, action in (
            ("重建测试图对", self.calculate),
            ("查看当前深度的点云", self.show_cloud),
            ("导出结果", self.save),
        ):
            button = QPushButton(title)
            button.clicked.connect(action)
            actions.addWidget(button)
        actions.addStretch()
        form.addRow(actions)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("左键拖拽旋转 · 右键拖拽平移 · 滚轮缩放"), 1)
        reset = QPushButton("重置视角")
        controls.addWidget(reset)
        form.addRow(controls)
        views = QHBoxLayout()
        self.depth_preview = ImagePreview("深度图")
        self.depth_preview.setFixedWidth(220)
        self.cloud_preview = PointCloudView()
        reset.clicked.connect(self.cloud_preview.reset_view)
        views.addWidget(self.depth_preview)
        views.addWidget(self.cloud_preview, 1)
        form.addRow(views)

    def calculate(self):
        if self.model is None:
            self.status.setText("请先完成双目标定。")
            return
        files = self.test_left.text(), self.test_right.text()
        near, far, search = self.near.value(), self.far.value(), self.search.value()
        if bool(files[0]) != bool(files[1]) or near >= far or search % 16 or search >= self.model["size"][0]:
            self.status.setText("请提供完整图对，检查深度范围和视差搜索范围。")
            return

        def work():
            images = core.rectify([core.read(p) for p in (files if files[0] else self.data[0])], self.model)
            return images, core.reconstruct(
                images, self.model, core.matcher(search), near, far,
                reverse_engine=core.matcher(search, minimum=1-search),
            )

        def done(value):
            self.output = value
            self.show_cloud()

        self.run(work, done)

    def show_cloud(self):
        if self.output is None:
            self.status.setText("请先生成单帧深度，或在实时深度页采集一帧。")
            return
        images, result = self.output
        _, _, xyz, valid, preview = result
        self.show_image(self.depth_preview, preview, 220, 250)
        self.cloud_preview.set_cloud(xyz, images[0], valid)
        self.status.setText(f"彩色点云 · {np.count_nonzero(valid):,} 个有效点，可导出 PLY。")

    def save(self):
        if self.output is None:
            self.status.setText("请先生成深度结果。")
            return
        path = QFileDialog.getExistingDirectory(self, "选择导出父目录")
        if not path:
            return
        folder = Path(path) / f"reconstruction_{uuid4().hex[:8]}"

        def work():
            core.export(folder, *self.output)
            np.savez(folder / "calibration.npz", **{k: v for k, v in self.model.items() if k != "maps"})
            return folder

        self.run(work, lambda value: self.status.setText(f"已导出到 {value}"))
