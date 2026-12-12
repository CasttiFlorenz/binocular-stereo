"""深度与点云 page of the shared desktop window."""

from pathlib import Path
from uuid import uuid4

import numpy as np
from PySide6.QtWidgets import QFileDialog
from ... import core


class DepthPage:
    def build_depth_page(self):
        form = self.page("深度与点云", "选同一时刻、与标定尺寸一致的测试图对。留空时使用导入图的首对。")
        self.test_left = self.path_row(form, "左测试图")
        self.test_right = self.path_row(form, "右测试图")
        self.near = self.number(form, "最近深度（mm）", 400, 1, 50000)
        self.far = self.number(form, "最远深度（mm）", 3000, 1, 50000)
        self.search = self.number(form, "视差搜索范围（16 的倍数）", 512, 16, 2048, 16)
        self.button(form, "生成视差、深度与点云", self.calculate)
        self.button(form, "导出当前结果", self.save)
        self.depth_preview = self.preview_row(form)
        self.cloud_preview = self.preview_row(form)
        self.angle = self.number(form, "点云旋转角度", 25, -180, 180, 5)
        self.angle.valueChanged.connect(self.show_cloud)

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
            self.show_image(self.depth_preview, value[1][-1], 210)
            self.show_cloud()
            self.status.setText(f"有效深度像素 {value[1][3].mean():.1%}，可导出 PLY。")

        self.run(work, done)

    def show_cloud(self):
        if self.output is None:
            self.cloud_preview.clear()
            return
        images, result = self.output
        _, _, xyz, valid, _ = result
        points = xyz[::5, ::5][valid[::5, ::5]]
        colors = images[0][::5, ::5][valid[::5, ::5]]
        canvas = np.full((250, 650, 3), 24, np.uint8)
        if len(points):
            angle = np.deg2rad(self.angle.value())
            x, y, z = (points - np.median(points, axis=0)).T
            horizontal = x*np.cos(angle) + z*np.sin(angle)
            distance = z*np.cos(angle) - x*np.sin(angle)
            scale = min(305/max(abs(horizontal).max(), 1), 115/max(abs(y).max(), 1))
            cols = np.rint(325 + horizontal*scale).astype(int)
            rows = np.rint(125 + y*scale).astype(int)
            for index in np.argsort(distance)[::-1]:
                canvas[rows[index], cols[index]] = colors[index]
        self.show_image(self.cloud_preview, canvas, 150)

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
