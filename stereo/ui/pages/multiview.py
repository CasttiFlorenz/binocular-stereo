"""引导环绕采集和物体重建。"""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

import cv2 as cv
from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton,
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
        form, stage = self.page("引导拍摄")
        self.scan_tab = self.tabs.count() - 1
        self.scan_camera = None
        self.scan_worker = None
        self.scan_depth_frame = None
        self.scan_timer = QTimer(self)
        self.scan_timer.timeout.connect(self.preview_scan)
        self.scan_base = self.root / "captures" / "scans"
        self.scan_form = form
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        self.capture_mode = ScrollSafeComboBox()
        self.capture_mode.addItem("实时自动匹配", "live")
        self.capture_mode.addItem("双目视频", "video")
        form.addRow("采集方式", self.capture_mode)
        groups = QHBoxLayout()
        for title, action in (("新建拍摄组", self.new_scan), ("打开拍摄组…", self.open_scan)):
            button = QPushButton(title)
            button.clicked.connect(action)
            groups.addWidget(button)
        form.addRow(groups)
        self.camera_button = self.button(form, "打开摄像头", self.toggle_scan_camera)
        self.build_scan_automation(form)
        self.scan_progress = QLabel()
        stage.addWidget(self.scan_progress)
        self.depth_panels_scan = []
        previews = self.scan_grid = QGridLayout()
        self.scan_raw = []
        self.scan_depth = []
        for col, eye in enumerate(("左目", "右目")):
            panel, view = self.live_view(f"{eye}原图", "等待摄像头画面")
            previews.addWidget(panel, 0, col)
            self.scan_raw.append(view)
            title = "左目深度" if col == 0 else "右目深度（左目重投影）"
            panel, view = self.live_view(title, "拍摄时显示深度")
            previews.addWidget(panel, 1, col)
            self.scan_depth.append(view)
            self.depth_panels_scan.append(panel)
            previews.setColumnStretch(col, 1)
            previews.setRowStretch(col, 1)
        stage.addLayout(previews, 1)
        sidebar, stage = self.page("物体重建")
        settings = QGroupBox("重建设置")
        sidebar.addRow(settings)
        form = QFormLayout(settings)
        self.scan_summary = QLabel()
        form.addRow(self.scan_summary)
        self.button(form, "选择拍摄组…", self.open_scan).setObjectName("")
        self.reuse_keyframe_depth = QCheckBox("复用关键帧深度缓存")
        self.reuse_keyframe_depth.setChecked(True)
        self.reuse_keyframe_depth.setToolTip(
            "仅复用标定、尺寸、深度范围、算法匹配的缓存；更换模型权重后应取消勾选以重新推理。"
        )
        form.addRow(self.reuse_keyframe_depth)
        settings.setObjectName("rebuildOptions")
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(8)
        self.rebuild_options = DepthOptions(self, form)
        self.custom_depth = False
        self.rebuild_options.set_enabled(False)
        self.reuse_keyframe_depth.toggled.connect(self.toggle_depth_reuse)
        self.voxel = ScrollSafeDoubleSpinBox()
        self.voxel.setRange(0.5, 20)
        self.voxel.setValue(3)
        self.voxel.setSuffix(" mm")
        form.addRow("融合体素", self.voxel)
        self.rebuild_button = self.button(form, "配准并重建", self.start_rebuild)
        results = QGroupBox("模型文件")
        sidebar.addRow(results)
        form = QFormLayout(results)
        self.button(form, "加载已有模型…", self.load_geometry).setObjectName("")
        self.scan_result = self.text_row(form)
        self.export_result = self.button(form, "导出当前模型…", self.export_geometry)
        self.export_result.setObjectName("")
        self.export_all = self.button(form, "导出整组结果…", self.export_bundle)
        self.export_all.setObjectName("")
        self.open_result = self.button(form, "打开输出目录", self.show_scan_folder)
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

    def new_scan(self):
        if self.scan_camera is not None:
            self.stop_scan_camera()
        self.scan_dir = self.scan_base / f"scan_{uuid4().hex[:8]}"
        self.scan_views = {}
        self.reset_scan_automation()
        self.refresh_scan_group()

    def open_scan(self):
        path = QFileDialog.getExistingDirectory(self, "选择拍摄组", str(self.scan_base))
        if not path:
            return
        folder = Path(path)
        try:
            views = multiview.view_paths(folder)
            if not views:
                raise ValueError(
                    "本组尚未保存有效图对，请新建拍摄组后采集；无需读取空组的标定文件。"
                )
            multiview.read_model(folder)
        except (OSError, ValueError, KeyError, cv.error) as error:
            self.status.setText(f"无法读取拍摄组：{error}")
            return
        self.stop_scan_camera()
        self.reset_scan_automation()
        self.scan_dir, self.scan_views = folder, views
        self.refresh_scan_group()

    def refresh_scan_group(self):
        count = len(self.scan_views)
        legacy = count and not (self.scan_dir / "sequence.json").is_file()
        unit = "组历史图对" if legacy else "个关键帧"
        summary = f"{self.scan_dir.name} · {count} {unit}"
        self.scan_progress.setText(summary)
        self.scan_summary.setText(f"{count} {unit}" if count else "尚未选择拍摄组")
        self.scan_summary.setToolTip(str(self.scan_dir) if count else "")
        self.rebuild_button.setToolTip("至少需要 3 组有效图对" if count < 3 else str(self.scan_dir))
        self.rebuild_button.setEnabled(count >= 3)
        self.clear_geometry()
        self.refresh_capture_mode()
        if self.scan_camera is None:
            self.preview_last_scan()

    def preview_last_scan(self):
        for view in self.scan_depth:
            view.setText("等待深度结果")
        for view, name in zip(self.scan_raw, ("left.png", "right.png")):
            if not self.scan_views:
                view.setText("等待摄像头画面")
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
        self.camera_button.setText("关闭摄像头")
        for view in self.scan_raw:
            view.setText("等待摄像头画面")
        for view in self.scan_depth:
            view.setText("等待深度结果")
        self.refresh_capture_mode()
        if self.raw_only:
            for view in self.scan_depth:
                view.setText("仅采集原图/视频；导入视频时计算深度")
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
            raise ValueError("新建拍摄组前请先完成双目标定。")
        return self.model

    def scan_failed(self, message):
        self.stop_scan_camera()
        self.preview_last_scan()
        self.status.setText(message)

    def scan_depth_failed(self, message):
        if self.scan_camera is not None:
            for view in self.scan_depth:
                view.setText("深度不可用，请检查第 04 步的推理设置")
            self.status.setText(f"深度预览失败：{message}")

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
        self.camera_button.setText("打开摄像头")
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
            self.status.setText("请等待相机深度、关键帧预检和视频保存结束，再开始重建。")
            return
        try:
            paths = multiview.view_paths(self.scan_dir)
            if len(paths) < 3:
                raise ValueError("请先在 06 采集至少 3 组有效图对。")
            model = multiview.read_model(self.scan_dir)
            scale = self.rebuild_options.configure(model)
            limits = self.rebuild_options.limits
        except (OSError, ValueError, RuntimeError, cv.error) as error:
            self.status.setText(str(error))
            return
        voxel = self.voxel.value() / 1000
        engine = get_engine()
        use_cache = self.reuse_keyframe_depth.isChecked()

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
                use_cache=use_cache,
            )

        def done(result):
            folder, points, faces = result
            self.set_geometry(folder / "mesh_m.ply", True)
            self.scan_result.setText(f"{folder.name} · {points:,} 个点 · {faces:,} 个三角面")

        self.run(work, done)

    def clear_geometry(self):
        self.scan_cloud.clear_cloud()
        self.geometry_choice.clear()
        self.scan_result.clear()
        self.scan_result.setToolTip("")
        self.scan_result.hide()
        self.scan_cloud.message.setText("选择拍摄组进行重建，或加载已有点云、网格。")
        self.geometry_choice.hide()
        self.export_all.hide()
        self.export_result.setEnabled(False)
        self.open_result.setEnabled(False)

    def set_geometry(self, file, is_mesh):
        self.scan_output = file.parent
        self.geometry_choice.blockSignals(True)
        self.geometry_choice.clear()
        self.geometry_choice.addItem("彩色网格" if is_mesh else "融合点云", file)
        other = file.with_name("cloud_m.ply" if is_mesh else "mesh_m.ply")
        paired = file.name == ("mesh_m.ply" if is_mesh else "cloud_m.ply") and other.is_file()
        if paired:
            self.geometry_choice.addItem("融合点云" if is_mesh else "彩色网格", other)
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
            self, "加载点云或三角网格", str(self.scan_base), "PLY 模型 (*.ply)"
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
                raise ValueError("PLY 文件为空或无法读取。")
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
            self, "导出当前模型", source.name, "PLY 模型 (*.ply)"
        )
        if not path:
            return
        target = Path(path)
        if target.suffix.lower() != ".ply":
            target = Path(path + ".ply")
            if target.exists():
                self.status.setText("目标文件已存在，请选择其他名称。")
                return
        if target.resolve() == source.resolve():
            self.status.setText("当前模型已保存在该位置。")
            return

        def export():
            with TemporaryDirectory(dir=target.parent) as tmp:
                staged = Path(tmp) / target.name
                copyfile(source, staged)
                staged.replace(target)
            return target

        self.run(export, self.export_finished)

    def export_bundle(self):
        directory = QFileDialog.getExistingDirectory(self, "选择导出位置")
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
        self.status.setText(f"已导出到 {path}")
        self.status.setToolTip(str(path))

    def show_scan_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.scan_output)))
