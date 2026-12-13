"""管理单帧点云重建、历史结果和点云显示。"""

import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from ... import core
from ..point_cloud import PointCloudView
from ..widgets import ImagePreview


class DepthPage:
    def build_depth_page(self):
        form, workspace = self.page("深度与点云")
        self.cloud_input_dir = None
        self.output_algorithm = None
        self.output_info = {}
        self.cloud_algorithm = self.algorithm_picker(form)
        self.cloud_algorithm.currentIndexChanged.connect(self.reset_cloud_preview)
        self.add_cloud_action(
            form, "从原始左右图重建", self.choose_cloud_pair,
            "选择原始图对所在的文件夹。",
            "1. 选择包含 left.png（左图）和 right.png（右图）的文件夹。两张图须为同步采集、未经校正的原图，分辨率须与标定图像一致。\n\n"
            "2. 确认深度算法，点击“输出三维点云”。\n\n"
            "3. 在右侧查看点云。程序会将点云和深度图保存至 reconstructions 下的新文件夹。",
        )
        self.add_cloud_action(
            form, "打开已有点云", self.open_existing_cloud,
            "选择 PLY 文件，直接查看已生成的点云。",
            "1. 选择已有的 PLY 文件，例如重建结果文件夹中的 cloud_m.ply。程序将直接加载点云，无需重新计算深度。\n\n"
            "2. 若同一文件夹中包含 calibration.npz，程序会恢复相机视角。若包含 depth.png，左侧会显示对应的深度图。",
        )
        self.cloud_input_label = self.text_row(form)
        self.cloud_input_label.setText("")
        export = self.button(form, "输出三维点云", self.calculate)
        export.setToolTip("未选目录时使用最近拍摄的图对或最近有效深度帧。结果保存到 reconstructions。")
        depth_group = QGroupBox("深度图")
        depth_layout = QVBoxLayout(depth_group)
        self.cloud_depth = ImagePreview("暂无深度图")
        self.cloud_depth.setFixedHeight(180)
        depth_layout.addWidget(self.cloud_depth)
        form.addRow(depth_group)
        self.cloud_stats = self.result_table(("重建指标", "数值"))
        form.addRow(self.cloud_stats)
        self.update_cloud_stats()
        controls = QHBoxLayout()
        controls.addStretch()
        self.expand_cloud = QPushButton("放大查看")
        self.expand_cloud.setToolTip("使用 Open3D 打开完整点云。Shift + 左键平移，F 或 R 恢复正视角。")
        self.expand_cloud.setEnabled(False)
        controls.addWidget(self.expand_cloud)
        gestures = "左键拖动旋转，右键拖动平移，滚轮缩放。"
        reset = QPushButton("恢复相机正视角")
        reset.setToolTip(gestures)
        controls.addWidget(reset)
        workspace.addLayout(controls)
        self.cloud_preview = PointCloudView()
        self.cloud_preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.expand_cloud.clicked.connect(self.cloud_preview.open_cloud)
        self.cloud_preview.error.connect(self.status.setText)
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

    def set_viewer_source(self, path, calibration):
        self.cloud_preview.close_viewer()
        self.cloud_preview.cloud_path = path.resolve()
        self.cloud_preview.calibration_path = calibration.resolve() if calibration.is_file() else None
        self.expand_cloud.setEnabled(True)

    def open_existing_cloud(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "打开已有点云 PLY", str(self.root / "reconstructions"), "点云 (*.ply)"
        )
        if not path:
            return
        folder = Path(path).parent
        calibration = folder / "calibration.npz"
        try:
            self.cloud_preview.load_preview(path)
        except (ValueError, KeyError, OSError, ImportError, IndexError, TypeError) as error:
            self.status.setText(f"无法读取 PLY 文件：{error}")
            return
        self.set_viewer_source(Path(path), calibration)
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
        self.cloud_input_label.setText(folder.name)
        self.cloud_input_label.setToolTip(str(folder))
        return True

    def clear_cloud_result(self):
        self.cloud_input_dir = None
        self.cloud_input_label.setText("")
        self.cloud_input_label.setToolTip("")
        self.reset_cloud_preview()

    def reset_cloud_preview(self):
        self.cloud_depth.setText("暂无深度图")
        self.cloud_preview.clear_cloud()
        self.expand_cloud.setEnabled(False)
        self.update_cloud_stats()

    def calculate(self):
        captured = self.cloud_input_dir or self.last_capture
        if self.model is None or (captured is None and self.output is None):
            self.status.setText("请先保存左右图或采集有效深度。")
            return
        near, far = self.depth_settings
        algorithm = self.cloud_algorithm.currentData()
        reuse = captured is None and self.output is not None and algorithm == self.output_algorithm
        if not reuse and captured is None and self.valid_pair is None:
            self.status.setText("请重新采集或选择原始左右图。")
            return
        try:
            if not reuse:
                scale, engine = self.apply_depth_options(algorithm)
        except (ValueError, RuntimeError) as error:
            self.inference_failed(str(error))
            return
        model, previous = self.model, self.output
        live_pair = self.valid_pair
        folder = self.root / "reconstructions" / f"cloud_{uuid4().hex[:8]}"

        def work():
            if reuse:
                images, result = previous
                working_model = core.depth_model(model, images[0].shape[1::-1])
            else:
                pair = (
                    live_pair
                    if captured is None
                    else [core.read(captured / name) for name in ("left.png", "right.png")]
                )
                images, working_model = core.prepare_depth(core.rectify(pair, model), model, scale)
                result = core.reconstruct(
                    images,
                    working_model,
                    near,
                    far,
                    engine=engine,
                )
            if not result[3].any():
                raise ValueError("没有有效三维点。请拍摄有纹理且在 所选深度 范围内的物体。")
            core.export(folder, images, result)
            np.savez(folder / "calibration.npz", **working_model)
            np.savez(
                folder / "calibration_original.npz",
                **{k: v for k, v in model.items() if k != "maps"},
            )
            (folder / "inference.json").write_text(
                json.dumps(self.output_info if reuse else engine.last_info, ensure_ascii=False, indent=2), encoding="utf-8"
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
            images, (_, _, xyz, valid, preview) = value
            self.show_image(self.cloud_depth, preview)
            self.cloud_preview.set_cloud(xyz, images[0], valid)
            self.set_viewer_source(folder / "cloud_m.ply", folder / "calibration.npz")
            self.status.setText(
                f"已导出 {np.count_nonzero(valid):,} 个彩色点：{folder / 'cloud_m.ply'}"
            )

        self.run(work, done)
