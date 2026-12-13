"""管理单帧点云重建、历史结果和点云显示。"""

import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from ... import core
from ...inference import get_engine
from ..point_cloud import PointCloudView
from ..widgets import ImagePreview


class DepthPage:
    def build_depth_page(self):
        form, workspace = self.page("深度与点云")
        self.cloud_input_dir = None
        self.add_cloud_action(
            form, "从原始左右图重建", self.choose_cloud_pair,
            "选择原始图对所在的文件夹。",
            "1. 在第 04 步选择推理模式和深度范围。\n\n"
            "2. 回到第 05 步，选择包含 left.png 和 right.png 的原始图对目录，点击“输出三维点云”。图像须与标定分辨率一致，且未经校正。\n\n"
            "3. 在右侧查看点云。程序会将点云和深度图保存至 reconstructions 下的新文件夹。",
        )
        self.add_cloud_action(
            form, "打开已有点云", self.open_existing_cloud,
            "选择 PLY 文件，直接查看已生成的点云。",
            "1. 选择已有的 PLY 文件，例如重建结果文件夹中的 cloud_m.ply。程序将直接加载点云，无需重新计算深度。\n\n"
            "2. 若同一文件夹中包含 calibration.npz，程序会恢复相机视角。若包含 depth.png，左侧会显示对应的深度图。",
        )
        self.cloud_input_label = self.text_row(form)
        self.cloud_input_label.setText("优先使用最近有效深度帧，其次使用已保存的图对。")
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
        controls.addWidget(QLabel("Open3D 点云"), 1)
        reset = QPushButton("恢复正视角")
        controls.addWidget(reset)
        workspace.addLayout(controls)
        self.cloud_preview = PointCloudView()
        self.cloud_preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        reset.clicked.connect(self.cloud_preview.reset_view)
        workspace.addWidget(self.cloud_preview, 1)

    def add_cloud_action(self, form, title, callback, tooltip, instructions):
        row = QHBoxLayout()
        row.setSpacing(6)
        action = QPushButton(title + "…")
        action.setToolTip(tooltip)
        action.clicked.connect(callback)
        help_button = QPushButton("?")
        help_button.setFixedWidth(34)
        heading = title + "使用说明"
        help_button.setAccessibleName(heading)
        help_button.setToolTip(heading)
        help_button.clicked.connect(lambda: QMessageBox.information(self, heading, instructions))
        row.addWidget(action, 1)
        row.addWidget(help_button)
        form.addRow(row)

    def open_existing_cloud(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "打开已有点云 PLY", str(self.root / "reconstructions"), "点云 (*.ply)"
        )
        if not path:
            return
        folder = Path(path).parent
        calibration = folder / "calibration.npz"
        self.cloud_preview.set_cloud_path(path, calibration if calibration.is_file() else None)
        self.cloud_input_label.setText("历史点云：" + Path(path).name)
        self.cloud_input_label.setToolTip(path)
        self.update_cloud_stats()
        preview = folder / "depth.png"
        if preview.is_file():
            self.show_image(self.cloud_depth, core.read(preview))
        else:
            self.cloud_depth.setText("该点云没有配套深度预览")
        self.status.setText(
            "已打开历史点云；不重新推理。"
            + ("" if calibration.is_file() else " 无配套标定，使用默认正视角。")
        )

    def update_cloud_stats(self, result=None):
        count = coverage = median = "—"
        if result is not None:
            _, depth, _, valid, _ = result
            count = f"{valid.sum():,}"
            coverage = f"{valid.mean():.1%}"
            median = f"{np.median(depth[valid]) / 1000:.3f} m"
        self.fill_results(
            self.cloud_stats, [("有效点数", count), ("有效像素", coverage), ("中位深度", median)]
        )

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
        if (folder / "cloud_m.ply").is_file() or (folder / "calibration_original.npz").is_file():
            self.status.setText(
                "这是已重建的输出目录，请用“打开已有点云”选择其中的 PLY；此处只接受原始左右图。"
            )
            return
        try:
            if self.model is not None and any(
                core.read(folder / name).shape[1::-1] != tuple(self.model["size"])
                for name in ("left.png", "right.png")
            ):
                raise ValueError("原始图尺寸与当前标定不一致，请选择原始相机图或重新标定。")
        except (ValueError, OSError) as error:
            self.status.setText(str(error))
            return
        self.clear_cloud_result()
        self.cloud_input_dir = folder
        self.cloud_input_label.setText(f"{folder.name} · {self.mode_label}")
        self.cloud_input_label.setToolTip(str(folder))
        return True

    def clear_cloud_result(self):
        self.cloud_input_dir = None
        self.cloud_input_label.setText("优先使用最近有效深度帧，其次使用已保存的图对。")
        self.cloud_input_label.setToolTip("")
        self.cloud_depth.setText("输出点云后显示")
        self.cloud_preview.clear_cloud()
        self.update_cloud_stats()

    def calculate(self):
        snapshot = self.last_depth_snapshot
        if snapshot is not None and snapshot["source_model"] is not self.model:
            snapshot = None
        captured = self.cloud_input_dir or (None if snapshot is not None else self.last_capture)
        previous = snapshot["output"] if snapshot is not None else self.output
        if self.model is None or (captured is None and previous is None):
            self.status.setText("请先保存左右图或采集有效深度。")
            return
        near, far = self.depth_settings
        try:
            scale = (
                self.apply_depth_options()
                if captured is not None
                else self.depth_scale
            )
        except (ValueError, RuntimeError) as error:
            self.inference_failed(str(error))
            return
        model = self.model
        inference_info = (
            dict(snapshot["info"]) if captured is None and snapshot is not None else None
        )
        folder = self.root / "reconstructions" / f"cloud_{uuid4().hex[:8]}"

        def work():
            if captured is None and previous is not None:
                images, result = previous
                working_model = (
                    snapshot["model"]
                    if snapshot is not None
                    else core.depth_model(model, images[0].shape[1::-1])
                )
            else:
                pair = [core.read(captured / name) for name in ("left.png", "right.png")]
                images, working_model = core.prepare_depth(core.rectify(pair, model), model, scale)
                result = core.reconstruct(
                    images,
                    working_model,
                    near,
                    far,
                    engine=get_engine(),
                )
            if not result[3].any():
                raise ValueError(
                    f"没有有效三维点。请拍摄有纹理且在 {near / 1000:g}–{far / 1000:g} m 范围内的物体。"
                )
            core.export(folder, images, result)
            np.savez(folder / "calibration.npz", **working_model)
            np.savez(
                folder / "calibration_original.npz",
                **{k: v for k, v in model.items() if k != "maps"},
            )
            (folder / "inference.json").write_text(
                json.dumps(
                    inference_info if inference_info is not None else get_engine().last_info,
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            return images, result

        def done(value):
            self.update_cloud_stats(value[1])
            if captured is not None:
                self.cloud_input_label.setText(captured.name)
                self.cloud_input_label.setToolTip(str(captured))
            else:
                width, height = value[0][0].shape[1::-1]
                self.cloud_input_label.setText(f"最近有效深度帧   {width} × {height}")
                if snapshot is not None:
                    frame_near, frame_far = snapshot["depth_range"]
                    self.cloud_input_label.setText(
                        f"最近有效深度帧  {width} × {height} · 原范围 {frame_near / 1000:g}–{frame_far / 1000:g} m"
                    )
                    self.cloud_input_label.setToolTip(
                        "复用该帧的深度、标定和原始筛选范围，不重新请求模型。之后修改的参数不作用于此历史帧。"
                    )
            images, (_, _, xyz, valid, preview) = value
            self.show_image(self.cloud_depth, preview)
            self.cloud_preview.set_cloud_path(folder / "cloud_m.ply", folder / "calibration.npz")
            self.status.setText(
                f"已导出 {np.count_nonzero(valid):,} 个彩色点：{folder / 'cloud_m.ply'}"
            )

        self.run(work, done)
