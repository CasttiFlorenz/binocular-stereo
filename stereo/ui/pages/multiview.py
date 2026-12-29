"""Guide multiview capture and manage reconstruction results."""

import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

import cv2 as cv
from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
)

from ... import core, multiview
from ...inference import get_engine
from ..depth_options import DepthOptions
from ..native_camera import open_stereo_module
from ..point_cloud import PointCloudView
from ..widgets import ScrollSafeComboBox, ScrollSafeDoubleSpinBox
from ..workers import Live
from .scan_automation import ScanAutomation


class ScanPage(ScanAutomation):
    def build_scan_pages(self):
        form, stage = self.page("Guided Capture")
        self.scan_tab = self.tabs.count() - 1
        self.scan_camera = None
        self.scan_worker = None
        self.scan_depth_frame = None
        self.scan_timer = QTimer(self)
        self.scan_timer.timeout.connect(self.preview_scan)
        self.scan_base = self.root / "captures" / "scans"
        self.scan_form = form
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.capture_mode = ScrollSafeComboBox()
        self.capture_mode.addItem("Live matching", "live")
        self.capture_mode.addItem("Stereo video", "video")
        form.addRow("Capture mode", self.capture_mode)
        groups = QHBoxLayout()
        groups.setSpacing(8)
        for title, action in (("New scan", self.new_scan), ("Open scan...", self.open_scan)):
            button = QPushButton(title)
            button.clicked.connect(action)
            groups.addWidget(button)
        form.addRow(groups)
        self.camera_button = self.button(form, "Open camera", self.toggle_scan_camera)
        self.build_scan_automation(form)
        self.scan_progress = QLabel()
        self.scan_progress.setWordWrap(True)
        stage.addWidget(self.scan_progress)
        self.depth_panels_scan = []
        previews = self.scan_grid = QGridLayout()
        self.scan_raw = []
        self.scan_depth = []
        for col, eye in enumerate(("Left", "Right")):
            panel, view = self.live_view(f"{eye} image", "Waiting for camera")
            previews.addWidget(panel, 0, col)
            self.scan_raw.append(view)
            title = "Left depth" if col == 0 else "Projected right depth"
            panel, view = self.live_view(title, "Depth appears during capture")
            previews.addWidget(panel, 1, col)
            self.scan_depth.append(view)
            self.depth_panels_scan.append(panel)
            previews.setColumnStretch(col, 1)
            previews.setRowStretch(col, 1)
        stage.addLayout(previews, 1)
        sidebar, stage = self.page("Reconstruction")
        settings = QGroupBox("Reconstruction settings")
        sidebar.addRow(settings)
        form = QFormLayout(settings)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.scan_summary = QLabel()
        form.addRow(self.scan_summary)
        self.button(form, "Select scan...", self.open_scan).setObjectName("")
        self.reuse_keyframe_depth = QCheckBox("Reuse cached keyframe depth")
        self.reuse_keyframe_depth.setChecked(True)
        self.reuse_keyframe_depth.setToolTip(
            "Requires matching calibration, size, depth range, and algorithm. Clear this option after changing weights."
        )
        form.addRow(self.reuse_keyframe_depth)
        settings.setObjectName("rebuildOptions")
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(8)
        self.rebuild_options = DepthOptions(self, form)
        self.custom_depth = False
        self.rebuild_options.set_enabled(False)
        self.reuse_keyframe_depth.toggled.connect(self.toggle_depth_reuse)
        self.add_registration_controls(form)
        self.voxel = ScrollSafeDoubleSpinBox()
        self.voxel.setRange(0.5, 20)
        self.voxel.setValue(3)
        self.voxel.setSuffix(" mm")
        form.addRow("Fusion voxel", self.voxel)
        self.fusion = ScrollSafeComboBox()
        self.fusion.addItem("Ball Pivoting", "bpa")
        self.fusion.addItem("TSDF Fusion", "tsdf")
        form.addRow("Surface method", self.fusion)
        self.tracking_mode.currentIndexChanged.connect(self.tracking_changed)
        self.rebuild_button = self.button(form, "Register and reconstruct", self.start_rebuild)
        results = QGroupBox("Model files")
        sidebar.addRow(results)
        form = QFormLayout(results)
        self.button(form, "Open model...", self.load_geometry).setObjectName("")
        self.scan_result = self.text_row(form)
        self.export_result = self.button(form, "Export model...", self.export_geometry)
        self.export_result.setObjectName("")
        self.export_all = self.button(form, "Export bundle...", self.export_bundle)
        self.export_all.setObjectName("")
        self.open_result = self.button(form, "Open output folder", self.show_scan_folder)
        self.open_result.setObjectName("")
        self.geometry_choice = ScrollSafeComboBox()
        self.geometry_choice.currentIndexChanged.connect(self.show_geometry)
        stage.addWidget(self.geometry_choice)
        self.scan_cloud = PointCloudView()
        stage.addWidget(self.scan_cloud, 1)
        self.capture_mode.currentIndexChanged.connect(self.refresh_capture_mode)
        self.tabs.currentChanged.connect(self.scan_page_changed)
        self.scan_message.connect(self.status.setText)
        self.new_scan()

    def tracking_changed(self, index):
        self.fusion.setCurrentIndex(int(index == 2))
        self.voxel.setValue(1 if index == 2 else 3)
        self.refresh_capture_mode()
        if index == 2:
            self.quality_label.setText("Automatic tabletop segmentation enabled.")
        else:
            self.quality_label.setText("Mark the target before checking live frames.")

    def new_scan(self):
        if self.scan_camera is not None:
            self.stop_scan_camera()
        self.scan_dir = self.scan_base / f"scan_{uuid4().hex[:8]}"
        self.scan_views = {}
        self.reset_scan_automation()
        self.refresh_scan_group()

    def open_scan(self):
        path = QFileDialog.getExistingDirectory(self, "Select a scan", str(self.scan_base))
        if not path:
            return
        folder = Path(path)
        try:
            views = multiview.view_paths(folder)
            if not views:
                raise ValueError(
                    "This scan has no saved pairs. Start a new scan to capture keyframes."
                )
            multiview.read_model(folder)
            sequence = folder / "sequence.json"
            settings = json.loads(sequence.read_text(encoding="utf-8")) if sequence.exists() else {}
            scene = bool(settings.get("scene", False))
            tolerance = float(settings.get("tolerance_mm", 60 if scene else 9))
            limits = settings.get("depth_mm") if settings.get("tabletop") else None
            if limits is not None:
                near, far = map(float, limits)
                if not 100 <= near < far <= 50000:
                    raise ValueError("Invalid saved depth limits.")
        except (OSError, ValueError, KeyError, cv.error, TypeError, AttributeError) as error:
            self.status.setText(f"Cannot open scan: {error}")
            return
        self.stop_scan_camera()
        self.reset_scan_automation()
        self.tracking_mode.setCurrentIndex(2 if settings.get("tabletop") else int(scene))
        self.match_limit.setValue(tolerance)
        if limits is not None:
            self.table_limits[0].setValue(near / 1000)
            self.table_limits[1].setValue(far / 1000)
            if not self.custom_depth:
                self.rebuild_options.copy_from(self.live_options)
        self.scan_dir, self.scan_views = folder, views
        self.refresh_scan_group()

    def refresh_scan_group(self):
        count = len(self.scan_views)
        legacy = count and not (self.scan_dir / "sequence.json").is_file()
        unit = "saved pairs" if legacy else "keyframes"
        summary = f"{self.scan_dir.name} · {count} {unit}"
        self.scan_progress.setText(summary)
        self.scan_summary.setText(f"{count} {unit}" if count else "No scan selected")
        self.scan_summary.setToolTip(str(self.scan_dir) if count else "")
        self.rebuild_button.setToolTip(
            "At least 3 valid pairs required" if count < 3 else str(self.scan_dir)
        )
        self.rebuild_button.setEnabled(count >= 3)
        self.clear_geometry()
        self.refresh_capture_mode()
        if self.scan_camera is None:
            self.preview_last_scan()

    def preview_last_scan(self):
        for view in self.scan_depth:
            view.setText("Waiting for depth")
        for view, name in zip(self.scan_raw, ("left.png", "right.png")):
            if not self.scan_views:
                view.setText("Waiting for camera")
                continue
            try:
                self.show_image(view, core.read(self.scan_views[max(self.scan_views)] / name))
            except (OSError, ValueError, cv.error) as error:
                view.setText(str(error))

    def scan_page_changed(self, index):
        if index != self.scan_tab:
            self.stop_scan_camera()
        else:
            self.preview_last_scan()
        if index == self.scan_tab + 1 and not self.custom_depth:
            self.rebuild_options.copy_from(self.live_options)

    def toggle_depth_reuse(self, reuse):
        self.rebuild_options.set_enabled(not reuse)
        if not reuse:
            self.custom_depth = True

    def toggle_scan_camera(self):
        if self.scan_camera is not None:
            self.stop_scan_camera()
            self.preview_last_scan()
            return
        try:
            model = self.scan_model()
            width, height = model["size"]
            self.scan_camera = open_stereo_module((width * 2, height), self)
        except (ValueError, RuntimeError, OSError, cv.error) as error:
            self.status.setText(str(error))
            return
        self.scan_camera.failed.connect(self.scan_failed)
        self.scan_camera.frame_ready.connect(self.on_record_frame)
        self.camera_button.setText("Close camera")
        for view in self.scan_raw:
            view.setText("Waiting for camera")
        for view in self.scan_depth:
            view.setText("Waiting for depth")
        self.refresh_capture_mode()
        if self.raw_only:
            for view in self.scan_depth:
                view.setText("Depth is computed on import")
            self.scan_timer.start(60)
            self.scan_camera.start()
            return
        try:
            scale = self.apply_depth_options(model)
        except (RuntimeError, ValueError, OSError) as error:
            self.scan_depth_failed(str(error))
        else:
            self.scan_worker = Live(
                model,
                *self.depth_settings,
                self,
                native=self.scan_camera,
                scale=scale,
                engine=get_engine(),
            )
            self.scan_worker.failure.connect(self.scan_depth_failed)
            self.scan_worker.finished.connect(self.scan_worker_finished)
            self.scan_worker.start()
        self.scan_timer.start(60)
        self.scan_camera.start()

    def scan_model(self):
        if self.scan_views:
            return multiview.read_model(self.scan_dir)
        if self.model is None:
            raise ValueError("Complete stereo calibration before starting a scan.")
        return self.model

    def scan_failed(self, message):
        self.stop_scan_camera()
        self.preview_last_scan()
        self.status.setText(message)

    def scan_depth_failed(self, message):
        if self.scan_camera is not None:
            for view in self.scan_depth:
                view.setText("Depth unavailable. Check step 04.")
            self.status.setText(f"Depth preview failed: {message}")

    def scan_worker_finished(self):
        if self.scan_camera is None:
            self.scan_worker.native.deleteLater()
        self.scan_worker.deleteLater()
        self.scan_worker = None
        self.camera_button.setEnabled(True)
        self.refresh_capture_mode()

    def stop_scan_camera(self):
        if self.recorder is not None:
            self.recorder.stop()
        self.scan_timer.stop()
        self.scan_depth_frame = None
        if self.scan_camera is not None:
            self.scan_generation += 1
            self.checked_frame = None
            camera, self.scan_camera = self.scan_camera, None
            if self.scan_worker is not None:
                self.scan_worker.requestInterruption()
                self.camera_button.setEnabled(False)
            else:
                camera.deleteLater()
            camera.stop()
        self.camera_button.setText("Open camera")
        self.refresh_capture_mode()

    def preview_scan(self):
        if self.scan_camera is None:
            return
        latest = self.scan_camera.latest
        if latest is None or monotonic() - latest[1] > 1:
            self.shutter.setEnabled(False)
            return
        frame = latest[0]
        mid = frame.shape[1] // 2
        for view, raw in zip(self.scan_raw, (frame[:, :mid], frame[:, mid:])):
            image = raw.copy()
            h, w = image.shape[:2]
            cv.rectangle(image, (w // 10, h // 10), (w * 9 // 10, h * 9 // 10), (100, 220, 130), 3)
            self.show_image(view, image)
        preview = self.scan_worker.latest_preview if self.scan_worker is not None else None
        if preview is not None and preview is not self.scan_depth_frame:
            self.scan_depth_frame = preview
            _, (_, result), right, _ = preview
            self.show_image(self.scan_depth[0], result[-1])
            self.show_image(self.scan_depth[1], right)
            self.schedule_scan_check(preview)

    def start_rebuild(self):
        if (
            self.scan_worker is not None
            or self.scan_quality_task is not None
            or self.recorder is not None
        ):
            self.status.setText(
                "Wait for depth processing, keyframe checks, and recording to finish."
            )
            return
        try:
            paths = multiview.view_paths(self.scan_dir)
            if len(paths) < 3:
                raise ValueError("Capture at least 3 valid pairs in step 06.")
            model = multiview.read_model(self.scan_dir)
            scale = self.rebuild_options.configure(model)
            limits = self.rebuild_options.limits
        except (OSError, ValueError, RuntimeError, cv.error) as error:
            self.status.setText(str(error))
            return
        voxel = self.voxel.value() / 1000
        engine = get_engine()
        use_cache = self.reuse_keyframe_depth.isChecked()
        scene, tolerance = self.selector.scene, self.selector.tolerance
        table, fusion = self.tabletop_mode, self.fusion.currentData()

        def work():
            return multiview.rebuild(
                self.scan_dir,
                paths,
                model,
                engine,
                scale,
                limits,
                voxel,
                self.scan_message.emit,
                use_cache=use_cache, scene=scene, tolerance=tolerance,
                table=table, fusion=fusion,
            )

        def done(result):
            folder, points, faces = result
            self.set_geometry(folder / "mesh_m.ply", True)
            self.scan_result.setText(f"{folder.name} | {points:,} points | {faces:,} triangles")

        self.run(work, done)

    def clear_geometry(self):
        self.scan_cloud.clear_cloud()
        self.geometry_choice.clear()
        self.scan_result.clear()
        self.scan_result.setToolTip("")
        self.scan_result.hide()
        self.scan_cloud.message.setText("Select a scan to reconstruct or open a cloud or mesh.")
        self.geometry_choice.hide()
        self.export_all.hide()
        self.export_result.setEnabled(False)
        self.open_result.setEnabled(False)

    def set_geometry(self, file, is_mesh):
        self.scan_output = file.parent
        self.geometry_choice.blockSignals(True)
        self.geometry_choice.clear()
        self.geometry_choice.addItem("Colored mesh" if is_mesh else "Fused cloud", file)
        other = file.with_name("cloud_m.ply" if is_mesh else "mesh_m.ply")
        paired = file.name == ("mesh_m.ply" if is_mesh else "cloud_m.ply") and other.is_file()
        if paired:
            self.geometry_choice.addItem("Fused cloud" if is_mesh else "Colored mesh", other)
        self.geometry_choice.blockSignals(False)
        self.geometry_choice.setVisible(paired)
        self.export_result.setEnabled(True)
        self.export_all.setVisible(paired)
        self.open_result.setEnabled(True)
        self.scan_result.show()
        self.scan_result.setText(file.parent.name if paired else file.name)
        self.show_geometry()

    def load_geometry(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open a point cloud or triangle mesh", str(self.scan_base), "PLY models (*.ply)"
        )
        if not path:
            return
        file = Path(path)

        def inspect():
            import open3d as o3d

            kind = o3d.io.read_file_geometry_type(str(file))
            mesh = bool(kind & o3d.io.CONTAINS_TRIANGLES)
            geometry = (o3d.io.read_triangle_mesh if mesh else o3d.io.read_point_cloud)(str(file))
            if geometry.is_empty() or (mesh and not geometry.has_triangles()):
                raise ValueError("Empty or unreadable PLY file.")
            return mesh

        self.run(inspect, lambda mesh: self.set_geometry(file, mesh))

    def show_geometry(self):
        file = self.geometry_choice.currentData()
        if file:
            self.scan_cloud.set_cloud_path(file)
            self.scan_result.setToolTip(str(file))

    def export_geometry(self):
        source = self.geometry_choice.currentData()
        path, _ = QFileDialog.getSaveFileName(
            self, "Export current model", source.name, "PLY models (*.ply)"
        )
        if not path:
            return
        target = Path(path)
        if target.suffix.lower() != ".ply":
            target = Path(path + ".ply")
            if target.exists():
                self.status.setText("File already exists. Choose a different name.")
                return
        if target.resolve() == source.resolve():
            self.status.setText("The model is already saved here.")
            return

        def export():
            with TemporaryDirectory(dir=target.parent) as tmp:
                staged = Path(tmp) / target.name
                copyfile(source, staged)
                staged.replace(target)
            return target

        self.run(export, self.export_finished)

    def export_bundle(self):
        directory = QFileDialog.getExistingDirectory(self, "Choose export folder")
        if not directory:
            return
        source = self.scan_output
        target = Path(directory) / f"model_{uuid4().hex[:8]}"

        def export():
            with TemporaryDirectory(dir=directory) as tmp:
                stage = Path(tmp) / "result"
                stage.mkdir()
                for name in ("mesh_m.ply", "cloud_m.ply", "poses.json"):
                    if name != "poses.json" or (source / name).is_file():
                        copyfile(source / name, stage / name)
                stage.rename(target)
            return target

        self.run(export, self.export_finished)

    def export_finished(self, path):
        self.status.setText(f"Exported to {path}")
        self.status.setToolTip(str(path))

    def show_scan_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.scan_output)))
