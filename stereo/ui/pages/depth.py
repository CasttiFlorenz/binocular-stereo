"""Generate and export an interactive color point cloud."""

from uuid import uuid4

import numpy as np
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy

from ... import core
from ..point_cloud import PointCloudView


class DepthPage:
    def build_depth_page(self):
        form, workspace = self.page("深度与点云")
        self.button(form, "输出三维点云", self.calculate)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("左键旋转，右键平移，滚轮缩放"), 1)
        reset = QPushButton("重置视角")
        controls.addWidget(reset)
        workspace.addLayout(controls)
        self.cloud_preview = PointCloudView()
        self.cloud_preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        reset.clicked.connect(self.cloud_preview.reset_view)
        workspace.addWidget(self.cloud_preview, 1)

    def calculate(self):
        if self.model is None or (self.last_capture is None and self.output is None):
            self.status.setText("请先保存左右图或采集有效深度。")
            return
        search, near, far = self.depth_settings
        captured, model, previous = self.last_capture, self.model, self.output
        folder = self.root / "reconstructions" / f"cloud_{uuid4().hex[:8]}"

        def work():
            if captured is None:
                images, result = previous
            else:
                pair = [core.read(captured / name) for name in ("left.png", "right.png")]
                images = core.rectify(pair, model)
                result = core.reconstruct(
                    images, model, core.matcher(search), near, far,
                    reverse_engine=core.matcher(search, minimum=1-search),
                )
            if not result[3].any():
                raise ValueError("没有有效三维点。请拍摄有纹理且在 0.4–3 m 范围内的物体。")
            core.export(folder, images, result)
            np.savez(folder / "calibration.npz", **{k: v for k, v in model.items() if k != "maps"})
            return images, result

        def done(value):
            self.output = value
            images, (_, _, xyz, valid, _) = value
            self.cloud_preview.set_cloud(xyz, images[0], valid)
            self.status.setText(f"已导出 {np.count_nonzero(valid):,} 个彩色点：{folder / 'cloud_m.ply'}")

        self.run(work, done)
