"""深度与点云 page of the shared desktop window."""

from pathlib import Path
from uuid import uuid4

import numpy as np
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QPushButton, QSizePolicy
from ... import core
from ..point_cloud import PointCloudView
from ..widgets import ImagePreview


class DepthPage:
    def build_depth_page(self):
        form, workspace = self.page("深度与点云", "选同一时刻、与标定尺寸一致的测试图对。留空时使用导入图的首对。")
        self.test_left = self.path_row(form, "左测试图")
        self.test_right = self.path_row(form, "右测试图")
        self.button(form, "选择已拍摄图对文件夹", self.choose_capture_pair)
        self.near = self.number(form, "最近深度（mm）", 400, 1, 50000)
        self.far = self.number(form, "最远深度（mm）", 3000, 1, 50000)
        self.search = self.number(form, "视差搜索范围（16 的倍数）", 512, 16, 2048, 16)
        for title, action in (
            ("重建测试图对", self.calculate),
            ("查看当前深度的点云", self.show_cloud),
            ("导出结果", self.save),
        ):
            button = QPushButton(title)
            button.clicked.connect(action)
            form.addRow(button)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("左键拖拽旋转 · 右键拖拽平移 · 滚轮缩放"), 1)
        reset = QPushButton("重置视角")
        controls.addWidget(reset)
        workspace.addLayout(controls)
        self.depth_preview = ImagePreview("深度图")
        self.cloud_preview = PointCloudView()
        self.cloud_preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        reset.clicked.connect(self.cloud_preview.reset_view)
        form.addRow(self.depth_preview)
        workspace.addWidget(self.cloud_preview, 1)

    def choose_capture_pair(self):
        selected = QFileDialog.getExistingDirectory(self, "选择含左右照片的文件夹", str(self.capture_dir))
        if not selected:
            return
        folder = Path(selected)
        pair = folder / "left.png", folder / "right.png"
        if not all(path.is_file() for path in pair):
            self.status.setText("请选包含 left.png 和 right.png 的拍摄编号文件夹。")
            return
        self.test_left.setText(str(pair[0]))
        self.test_right.setText(str(pair[1]))
        self.status.setText(f"已选择 {folder.name} 的左右照片，可以重建点云。")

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
