"""Manage single-frame reconstruction, saved results, and point cloud display."""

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
        form, workspace = self.page("Point Cloud")
        self.cloud_input_dir = None
        self.add_cloud_action(
            form,
            "Select raw stereo pair",
            self.choose_cloud_pair,
            "Choose a folder containing the original stereo images.",
            "1. Choose the matcher and depth range in step 04.\n\n"
            "2. In step 05, select a folder with raw left.png and right.png at the calibrated size. Click Export point cloud.\n\n"
            "3. Inspect the cloud on the right. The cloud and depth map are saved under reconstructions.",
        )
        self.add_cloud_action(
            form,
            "Open point cloud",
            self.open_existing_cloud,
            "View a saved PLY without computing depth.",
            "1. Select a saved PLY such as cloud_m.ply. The viewer opens it directly.\n\n"
            "2. The viewer uses calibration.npz and depth.png from the same folder if available.",
        )
        self.cloud_input_label = self.text_row(form)
        self.cloud_input_label.setText("Uses the last valid depth frame or the last saved pair.")
        self.button(form, "Export point cloud", self.calculate)
        depth_group = QGroupBox("Depth map")
        depth_layout = QVBoxLayout(depth_group)
        self.cloud_depth = ImagePreview("Export a cloud to see its depth map")
        self.cloud_depth.setFixedHeight(180)
        depth_layout.addWidget(self.cloud_depth)
        form.addRow(depth_group)
        self.cloud_stats = self.result_table(("Cloud metrics", "Value"))
        form.addRow(self.cloud_stats)
        self.update_cloud_stats()
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Open3D viewer"), 1)
        reset = QPushButton("Reset view")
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
        heading = title + " help"
        help_button.setAccessibleName(heading)
        help_button.setToolTip(heading)
        help_button.clicked.connect(lambda: QMessageBox.information(self, heading, instructions))
        row.addWidget(action, 1)
        row.addWidget(help_button)
        form.addRow(row)

    def open_existing_cloud(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open a saved point cloud",
            str(self.root / "reconstructions"),
            "Point clouds (*.ply)",
        )
        if not path:
            return
        folder = Path(path).parent
        calibration = folder / "calibration.npz"
        self.cloud_preview.set_cloud_path(path, calibration if calibration.is_file() else None)
        self.cloud_input_label.setText("Saved cloud: " + Path(path).name)
        self.cloud_input_label.setToolTip(path)
        self.update_cloud_stats()
        preview = folder / "depth.png"
        if preview.is_file():
            self.show_image(self.cloud_depth, core.read(preview))
        else:
            self.cloud_depth.setText("No depth preview available")
        self.status.setText(
            "Saved cloud opened."
            + ("" if calibration.is_file() else " No calibration found. Using the default view.")
        )

    def update_cloud_stats(self, result=None):
        count = coverage = median = "—"
        if result is not None:
            _, depth, _, valid, _ = result
            count = f"{valid.sum():,}"
            coverage = f"{valid.mean():.1%}"
            median = f"{np.median(depth[valid]) / 1000:.3f} m"
        self.fill_results(
            self.cloud_stats,
            [("Valid points", count), ("Valid pixels", coverage), ("Median depth", median)],
        )

    def choose_cloud_pair(self):
        directory = QFileDialog.getExistingDirectory(
            self, "Select a raw stereo pair folder", str(self.cloud_input_dir or self.capture_dir)
        )
        if not directory:
            return
        folder = Path(directory)
        if not all((folder / name).is_file() for name in ("left.png", "right.png")):
            self.status.setText("The folder must contain left.png and right.png.")
            return
        if (folder / "cloud_m.ply").is_file() or (folder / "calibration_original.npz").is_file():
            self.status.setText(
                "This folder contains processed images. Use Open point cloud to view its PLY."
            )
            return
        try:
            if self.model is not None and any(
                core.read(folder / name).shape[1::-1] != tuple(self.model["size"])
                for name in ("left.png", "right.png")
            ):
                raise ValueError(
                    "Image size differs from calibration. Select original frames or recalibrate."
                )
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
        self.cloud_input_label.setText("Uses the last valid depth frame or the last saved pair.")
        self.cloud_input_label.setToolTip("")
        self.cloud_depth.setText("Export a cloud to see its depth map")
        self.cloud_preview.clear_cloud()
        self.update_cloud_stats()

    def calculate(self):
        snapshot = self.last_depth_snapshot
        if snapshot is not None and snapshot["source_model"] is not self.model:
            snapshot = None
        captured = self.cloud_input_dir or (None if snapshot is not None else self.last_capture)
        previous = snapshot["output"] if snapshot is not None else self.output
        if self.model is None or (captured is None and previous is None):
            self.status.setText("Save a stereo pair or capture a valid depth frame first.")
            return
        near, far = self.depth_settings
        try:
            scale = self.apply_depth_options() if captured is not None else self.depth_scale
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
                    f"No valid points. Capture a textured object between {near / 1000:g} and {far / 1000:g} m."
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
                self.cloud_input_label.setText(f"Last valid frame: {width} x {height}")
                if snapshot is not None:
                    frame_near, frame_far = snapshot["depth_range"]
                    self.cloud_input_label.setText(
                        f"Last valid frame: {width} x {height}, {frame_near / 1000:g} to {frame_far / 1000:g} m"
                    )
                    self.cloud_input_label.setToolTip(
                        "Uses the saved depth, calibration, and depth limits. Changes to inference settings apply to new frames only."
                    )
            images, (_, _, xyz, valid, preview) = value
            self.show_image(self.cloud_depth, preview)
            self.cloud_preview.set_cloud_path(folder / "cloud_m.ply", folder / "calibration.npz")
            self.status.setText(
                f"Exported {np.count_nonzero(valid):,} colored points to {folder / 'cloud_m.ply'}"
            )

        self.run(work, done)
