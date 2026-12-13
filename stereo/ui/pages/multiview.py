"""引导环绕采集和物体重建。"""

from pathlib import Path
from time import monotonic
from uuid import uuid4

import cv2 as cv
from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QCheckBox, QFileDialog, QGridLayout, QLabel, QPushButton

from ... import core, multiview
from ...inference import get_engine
from ..native_camera import open_stereo_module
from ..point_cloud import PointCloudView
from ..widgets import ScrollSafeComboBox, ScrollSafeDoubleSpinBox
from ..workers import Live


class ScanPage:
    def build_scan_pages(self):
        form, stage = self.page("引导拍摄")
        self.scan_tab = self.tabs.count() - 1
        self.scan_camera = None
        self.scan_worker = None
        self.scan_depth_frame = None
        self.scan_timer = QTimer(self)
        self.scan_timer.timeout.connect(self.preview_scan)
        self.scan_base = self.root / "captures" / "scans"
        self.scan_name = self.text_row(form)
        self.button(form, "新建拍摄组", self.new_scan).setObjectName("")
        self.button(form, "继续已有拍摄…", self.open_scan).setObjectName("")
        self.bottom = QCheckBox("翻面补拍底部 · 8 组")
        form.addRow(self.bottom)
        self.scan_progress = self.text_row(form)
        self.camera_button = self.button(form, "打开摄像头", self.toggle_scan_camera)
        self.shutter = self.button(form, "拍摄当前角度", self.capture_scan)
        self.import_shot = self.button(form, "导入此角度的原始图对…", self.import_scan_pair)
        self.import_shot.setObjectName("")
        self.guide = self.text_row(form)
        self.angle_title = QLabel()
        stage.addWidget(self.angle_title)
        previews = QGridLayout()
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
            previews.setColumnStretch(col, 1)
            previews.setRowStretch(col, 1)
        stage.addLayout(previews, 1)
        grid = QGridLayout()
        self.slot_buttons = []
        self.layer_labels = []
        for row, title in enumerate(("平视", "俯视 35°", "俯视 65°", "翻面 35°")):
            label = QLabel(title)
            self.layer_labels.append(label)
            grid.addWidget(label, row, 0)
            for col in range(8):
                slot = row * 8 + col
                button = QPushButton()
                button.clicked.connect(lambda checked=False, i=slot: self.select_slot(i))
                self.slot_buttons.append(button)
                grid.addWidget(button, row, col + 1)
        stage.addLayout(grid)
        form, stage = self.page("物体重建")
        self.scan_summary = self.text_row(form)
        self.scan_settings = self.text_row(form)
        self.voxel = ScrollSafeDoubleSpinBox()
        self.voxel.setRange(0.5, 20)
        self.voxel.setValue(3)
        self.voxel.setSuffix(" mm")
        form.addRow("融合体素", self.voxel)
        self.rebuild_button = self.button(form, "配准并重建", self.start_rebuild)
        self.scan_result = self.text_row(form)
        self.open_result = self.button(form, "打开输出目录", self.show_scan_folder)
        self.open_result.setObjectName("")
        self.geometry = ScrollSafeComboBox()
        self.geometry.addItem("彩色网格", "mesh_m.ply")
        self.geometry.addItem("融合点云", "cloud_m.ply")
        self.geometry.currentIndexChanged.connect(self.show_geometry)
        stage.addWidget(self.geometry)
        self.scan_cloud = PointCloudView()
        stage.addWidget(self.scan_cloud, 1)
        self.bottom.toggled.connect(self.scan_plan_changed)
        self.tabs.currentChanged.connect(self.scan_page_changed)
        self.scan_message.connect(self.status.setText)
        self.new_scan()

    def new_scan(self):
        self.stop_scan_camera()
        self.scan_dir = self.scan_base / f"scan_{uuid4().hex[:8]}"
        self.scan_views = {}
        self.slot = 0
        self.bottom.setChecked(False)
        self.scan_plan_changed()

    def open_scan(self):
        path = QFileDialog.getExistingDirectory(self, "选择拍摄组", str(self.scan_base))
        if not path:
            return
        folder = Path(path)
        try:
            views = multiview.view_paths(folder)
            multiview.read_model(folder)
            if not views:
                raise ValueError("此目录没有完整图对。")
        except (OSError, ValueError, KeyError, cv.error) as error:
            self.status.setText(f"无法读取拍摄组：{error}")
            return
        self.stop_scan_camera()
        self.scan_dir, self.scan_views = folder, views
        self.slot = 0
        self.bottom.setChecked(max(views) >= 24)
        self.scan_plan_changed()

    @property
    def scan_count(self):
        return 32 if self.bottom.isChecked() else 24

    def scan_plan_changed(self):
        self.scan_cloud.clear_cloud()
        self.geometry.setEnabled(False)
        self.scan_result.clear()
        self.open_result.setEnabled(False)
        self.select_slot(next((i for i in range(self.scan_count) if i not in self.scan_views), 0))

    def scan_page_changed(self, index):
        if index != self.scan_tab:
            self.stop_scan_camera()
        else:
            self.select_slot(self.slot)
        if index == self.scan_tab + 1:
            near, far = self.depth_settings
            self.scan_settings.setText(
                f"{self.mode_label} · {self.depth_scale:.0%}\n深度 {near/1000:g}–{far/1000:g} m · 在 04 调整"
            )

    def select_slot(self, slot):
        self.slot = slot
        layer, angle = divmod(slot, 8)
        self.scan_name.setText(self.scan_dir.name)
        total = self.scan_count
        done = sum(i in self.scan_views for i in range(total))
        self.scan_progress.setText(f"已拍摄 {done} / {total} 组")
        summary = f"{self.scan_dir.name} · {done} / {total} 组"
        if done < total:
            summary += " · 请先在 06 补齐视角"
        self.scan_summary.setText(summary)
        self.rebuild_button.setEnabled(done == total)
        self.layer_labels[3].setVisible(total == 32)
        for i, button in enumerate(self.slot_buttons):
            button.setVisible(i < total)
            button.setText(("✓ " if i in self.scan_views else "") + f"{i%8*45}°")
            button.setObjectName("primary" if i == slot else "")
            button.style().unpolish(button)
            button.style().polish(button)
        self.angle_title.setText(
            f"第 {slot+1:02} 组   ·   {self.layer_labels[layer].text()}   ·   方位 {angle*45}°"
        )
        self.guide.setText(
            "将刚性物体翻转，俯拍底部，同时保留平视时拍过的侧面纹理。每次绕行 45°。"
            if layer == 3 else
            "物体完整放入两侧绿框。可固定相机，每次将物体同向旋转约 45°，手离开后再拍摄。每层从正面开始。"
        )
        self.shutter.setText("重拍当前角度" if slot in self.scan_views else "拍摄当前角度")
        if self.scan_camera is None:
            self.shutter.setEnabled(False)
            for view in self.scan_depth:
                view.setText("拍摄时显示深度")
            for view, name in zip(self.scan_raw, ("left.png", "right.png")):
                if slot not in self.scan_views:
                    view.setText("打开摄像头或导入原始图对")
                    continue
                try:
                    self.show_image(view, core.read(self.scan_views[slot] / name))
                except (OSError, ValueError, cv.error) as error:
                    view.setText(str(error))

    def toggle_scan_camera(self):
        if self.scan_camera is not None:
            self.stop_scan_camera()
            self.select_slot(self.slot)
            return
        try:
            model = self.scan_model()
            width, height = model["size"]
            self.scan_camera = open_stereo_module((width*2, height), self)
        except (ValueError, RuntimeError, OSError, cv.error) as error:
            self.status.setText(str(error))
            return
        self.scan_camera.failed.connect(self.scan_failed)
        self.camera_button.setText("关闭摄像头")
        for view in self.scan_raw:
            view.setText("等待摄像头画面")
        for view in self.scan_depth:
            view.setText("等待深度结果")
        try:
            scale = self.apply_depth_options(model)
        except (RuntimeError, ValueError, OSError) as error:
            self.scan_depth_failed(str(error))
        else:
            self.scan_worker = Live(
                model, *self.depth_settings, self, native=self.scan_camera,
                scale=scale, engine=get_engine(),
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
        self.select_slot(self.slot)
        self.status.setText(message)

    def scan_depth_failed(self, message):
        if self.scan_camera is not None:
            for view in self.scan_depth:
                view.setText("深度不可用，仍可拍摄原图")
            self.status.setText(f"深度预览失败：{message}")

    def scan_worker_finished(self):
        if self.scan_camera is None:
            self.scan_worker.native.deleteLater()
        self.scan_worker.deleteLater()
        self.scan_worker = None
        self.camera_button.setEnabled(True)

    def stop_scan_camera(self):
        self.scan_timer.stop()
        self.scan_depth_frame = None
        if self.scan_camera is not None:
            camera, self.scan_camera = self.scan_camera, None
            if self.scan_worker is not None:
                self.scan_worker.requestInterruption()
                self.camera_button.setEnabled(False)
            else:
                camera.deleteLater()
            camera.stop()
        self.camera_button.setText("打开摄像头")
        self.shutter.setEnabled(False)

    def preview_scan(self):
        latest = self.scan_camera.latest
        if latest is None or monotonic() - latest[1] > 1:
            self.shutter.setEnabled(False)
            return
        frame = latest[0]
        mid = frame.shape[1] // 2
        for view, raw in zip(self.scan_raw, (frame[:, :mid], frame[:, mid:])):
            image = raw.copy()
            h, w = image.shape[:2]
            cv.rectangle(image, (w//10, h//10), (w*9//10, h*9//10), (100, 220, 130), 3)
            self.show_image(view, image)
        self.shutter.setEnabled(True)
        preview = self.scan_worker.latest_preview if self.scan_worker is not None else None
        if preview is not None and preview is not self.scan_depth_frame:
            self.scan_depth_frame = preview
            _, (_, result), right, _ = preview
            self.show_image(self.scan_depth[0], result[-1])
            self.show_image(self.scan_depth[1], right)

    def capture_scan(self):
        latest = self.scan_camera.latest
        if latest is None or monotonic() - latest[1] > 1:
            self.status.setText("请等待新的摄像头画面。")
            return
        frame = latest[0]
        mid = frame.shape[1] // 2
        self.save_scan_pair((frame[:, :mid], frame[:, mid:]))

    def import_scan_pair(self):
        folder = QFileDialog.getExistingDirectory(self, "选择原始图对目录", str(self.capture_dir))
        if folder:
            try:
                self.save_scan_pair([core.read(Path(folder)/name)
                                     for name in ("left.png", "right.png")])
            except (OSError, ValueError, cv.error) as error:
                self.status.setText(str(error))

    def save_scan_pair(self, pair):
        try:
            multiview.record_view(self.scan_dir, self.slot, pair, self.scan_model())
            self.scan_views = multiview.view_paths(self.scan_dir)
        except (ValueError, OSError, cv.error) as error:
            self.status.setText(str(error))
            return
        self.status.setText(f"已保存第 {self.slot+1} 组 · {self.scan_dir.name}")
        self.scan_plan_changed()
        if self.rebuild_button.isEnabled():
            self.stop_scan_camera()
            self.select_slot(self.slot)
            self.status.setText("拍摄完成，可进入 07 重建物体。")

    def start_rebuild(self):
        try:
            model = multiview.read_model(self.scan_dir)
            scale = self.apply_depth_options(model)
        except (OSError, ValueError, RuntimeError, cv.error) as error:
            self.status.setText(str(error))
            return
        paths = {i: self.scan_views[i] for i in range(self.scan_count)}
        voxel = self.voxel.value() / 1000
        engine = get_engine()

        def work():
            return multiview.rebuild(self.scan_dir, paths, model, engine, scale,
                                     self.depth_settings, voxel, self.scan_message.emit)

        def done(result):
            self.scan_output, points, faces = result
            self.geometry.setEnabled(True)
            self.show_geometry()
            self.scan_result.setText(f"{points:,} 个点 · {faces:,} 个三角面\ncloud_m.ply · mesh_m.ply")
            self.open_result.setEnabled(True)

        self.run(work, done)

    def show_geometry(self):
        self.scan_cloud.set_cloud_path(self.scan_output / self.geometry.currentData())

    def show_scan_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.scan_output)))
