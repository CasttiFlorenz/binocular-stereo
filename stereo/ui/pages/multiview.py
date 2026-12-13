"""引导环绕采集和物体重建。"""

from pathlib import Path
from time import monotonic
from uuid import uuid4

import cv2 as cv
from PySide6.QtCore import QSignalBlocker, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QCheckBox, QFileDialog, QGridLayout, QLabel, QPushButton

from ... import core, multiview
from ...inference import get_engine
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
        self.scan_name = self.text_row(form)
        self.button(form, "新建拍摄组", self.new_scan).setObjectName("")
        self.button(form, "继续已有拍摄…", self.open_scan).setObjectName("")
        self.plan_choice = ScrollSafeComboBox()
        for title, count in (
            ("8 组 · 平视", 8),
            ("16 组 · 平视 + 35°", 16),
            ("24 组 · 平视 + 35° + 65°", 24),
        ):
            self.plan_choice.addItem(title, count)
        self.plan_choice.setCurrentIndex(2)
        form.addRow("拍摄计划（每组含左右图）", self.plan_choice)
        self.bottom = QCheckBox("翻面补拍底部 · 8 组")
        form.addRow(self.bottom)
        self.scan_progress = self.text_row(form)
        self.camera_button = self.button(form, "打开摄像头", self.toggle_scan_camera)
        self.shutter = self.button(form, "拍摄当前角度", self.capture_scan)
        self.import_shot = self.button(form, "导入此角度的原始图对…", self.import_scan_pair)
        self.import_shot.setObjectName("")
        self.build_scan_automation(form)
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
        self.partial_scan = QCheckBox("仅使用已拍视角（至少 3 组左右图对）")
        self.partial_scan.setToolTip(
            "固定角度模式允许计划未拍齐时重建，只使用当前计划内已有图对；连续模式始终使用已有关键帧，无需勾选。至少需要 3 组。"
        )
        form.addRow(self.partial_scan)
        self.reuse_keyframe_depth = QCheckBox("复用关键帧深度缓存")
        self.reuse_keyframe_depth.setChecked(True)
        self.reuse_keyframe_depth.setToolTip(
            "仅复用标定、尺寸、深度范围、算法匹配的缓存；更换模型权重后应取消勾选以重新推理。"
        )
        form.addRow(self.reuse_keyframe_depth)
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
        self.plan_choice.currentIndexChanged.connect(self.scan_plan_changed)
        self.partial_scan.toggled.connect(self.scan_plan_changed)
        self.tabs.currentChanged.connect(self.scan_page_changed)
        self.scan_message.connect(self.status.setText)
        self.new_scan()

    def new_scan(self):
        self.stop_scan_camera()
        self.scan_dir = self.scan_base / f"scan_{uuid4().hex[:8]}"
        self.scan_views = {}
        self.reset_scan_automation()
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
        self.sequence_mode = (folder / "sequence.json").is_file()
        self.plan_choice.setEnabled(not self.sequence_mode)
        self.bottom.setEnabled(not self.sequence_mode)
        self.slot = 0
        front = [slot for slot in views if slot < 24]
        count = min(24, ((max(front, default=0) // 8) + 1) * 8)
        with QSignalBlocker(self.plan_choice), QSignalBlocker(self.bottom):
            self.plan_choice.setCurrentIndex(self.plan_choice.findData(count))
            self.bottom.setChecked(any(slot >= 24 for slot in views))
        self.scan_plan_changed()

    @property
    def scan_count(self):
        if self.sequence_mode:
            return len(self.scan_views)
        return len(self.scan_slots)

    @property
    def scan_slots(self):
        if self.sequence_mode:
            return sorted(self.scan_views)
        # 翻面视角固定保留原编号，切换拍摄层数不会覆盖或误认已有图像。
        return list(range(self.plan_choice.currentData())) + (
            list(range(24, 32)) if self.bottom.isChecked() else []
        )

    def selected_scan_paths(self):
        paths = {slot: self.scan_views[slot] for slot in self.scan_slots if slot in self.scan_views}
        if len(paths) < 3:
            raise ValueError("至少需要 3 组完整左右图对，且相邻视角应有重叠纹理。")
        if (
            not self.sequence_mode
            and not self.partial_scan.isChecked()
            and len(paths) != self.scan_count
        ):
            raise ValueError("拍摄计划尚未完成；可改选 8/16/24 组计划，或勾选“仅使用已拍视角”。")
        return paths

    def scan_plan_changed(self):
        self.scan_cloud.clear_cloud()
        self.geometry.setEnabled(False)
        self.scan_result.clear()
        self.open_result.setEnabled(False)
        if self.sequence_mode:
            self.select_slot(max(self.scan_views, default=-1) + 1)
            return
        self.select_slot(
            next((i for i in self.scan_slots if i not in self.scan_views), self.scan_slots[0])
        )

    def scan_page_changed(self, index):
        if index != self.scan_tab:
            self.stop_scan_camera()
        else:
            self.select_slot(self.slot)
        if index == self.scan_tab + 1:
            near, far = self.depth_settings
            self.scan_settings.setText(
                f"{self.mode_label} · {self.depth_scale:.0%}\n深度 {near / 1000:g}–{far / 1000:g} m · 在 04 调整"
            )

    def select_slot(self, slot):
        if not self.sequence_mode and slot not in self.scan_slots:
            slot = self.scan_slots[0]
        self.slot = slot
        layer, angle = divmod(slot, 8)
        self.scan_name.setText(self.scan_dir.name)
        self.partial_scan.setEnabled(not self.sequence_mode)
        total = self.scan_count
        done = sum(i in self.scan_views for i in self.scan_slots)
        self.scan_progress.setText(f"已拍摄 {done} / {total} 组")
        summary = f"{self.scan_dir.name} · {done} / {total} 组"
        if self.sequence_mode:
            self.scan_progress.setText(f"连续序列：已保存 {done} 个关键帧")
            summary = f"{self.scan_dir.name} · {done} 个连续关键帧"
        if done < total:
            summary += " · 可勾选仅使用已拍视角" if done >= 3 else " · 至少需要 3 组左右图对"
        summary += f" · 本次使用 {done} 组" if self.partial_scan.isChecked() else ""
        self.scan_summary.setText(summary)
        self.rebuild_button.setEnabled(
            done >= 3 and (done == total or self.partial_scan.isChecked())
        )
        for row, label in enumerate(self.layer_labels):
            label.setVisible(not self.sequence_mode and any(i // 8 == row for i in self.scan_slots))
        for i, button in enumerate(self.slot_buttons):
            button.setVisible(not self.sequence_mode and i in self.scan_slots)
            button.setText(("✓ " if i in self.scan_views else "") + f"{i % 8 * 45}°")
            button.setObjectName("primary" if i == slot else "")
            button.style().unpolish(button)
            button.style().polish(button)
        if self.sequence_mode:
            self.angle_title.setText(f"连续关键帧模式 · 下一帧 {slot + 1} · 不固定 45° 槽位")
        else:
            self.angle_title.setText(
                f"第 {slot + 1:02} 组   ·   {self.layer_labels[layer].text()}   ·   方位 {angle * 45}°"
            )
        self.guide.setText(
            "保持物体刚性、居中且有足够重叠，缓慢移动相机；等待预检通过后保存新视角。"
            if self.sequence_mode
            else "将刚性物体翻转，俯拍底部，同时保留平视时拍过的侧面纹理。每次绕行 45°。"
            if layer == 3
            else "物体完整放入两侧绿框。可绕静止物体移动相机，或固定相机转动物体；固定计划相邻约 45°。视频转场时可暂停录制，回到有效视角后继续。"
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
        self.raw_recording_only.setEnabled(False)
        if self.raw_recording_only.isChecked():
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
        self.raw_recording_only.setEnabled(True)
        if self.recorder is not None:
            self.recorder.stop()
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
        self.shutter.setEnabled(True)
        preview = self.scan_worker.latest_preview if self.scan_worker is not None else None
        if preview is not None and preview is not self.scan_depth_frame:
            self.scan_depth_frame = preview
            _, (_, result), right, _ = preview
            self.show_image(self.scan_depth[0], result[-1])
            self.show_image(self.scan_depth[1], right)
            self.schedule_scan_check(preview)

    def capture_scan(self):
        if self.precheck.isChecked():
            self.capture_checked_frame()
            return
        if self.sequence_mode:
            self.status.setText("连续序列请先开启预检测并标注目标。")
            return
        latest = self.scan_camera.latest
        if latest is None or monotonic() - latest[1] > 1:
            self.status.setText("请等待新的摄像头画面。")
            return
        frame = latest[0]
        mid = frame.shape[1] // 2
        self.save_scan_pair((frame[:, :mid], frame[:, mid:]))

    def import_scan_pair(self):
        if self.sequence_mode:
            self.status.setText(
                "连续序列请使用预检拍摄或视频筛选；普通原图导入请新建固定角度拍摄组。"
            )
            return
        folder = QFileDialog.getExistingDirectory(self, "选择原始图对目录", str(self.capture_dir))
        if folder:
            try:
                self.save_scan_pair(
                    [core.read(Path(folder) / name) for name in ("left.png", "right.png")]
                )
            except (OSError, ValueError, cv.error) as error:
                self.status.setText(str(error))

    def save_scan_pair(self, pair):
        try:
            multiview.record_view(self.scan_dir, self.slot, pair, self.scan_model())
            self.scan_views = multiview.view_paths(self.scan_dir)
        except (ValueError, OSError, cv.error) as error:
            self.status.setText(str(error))
            return
        self.status.setText(f"已保存第 {self.slot + 1} 组 · {self.scan_dir.name}")
        self.scan_plan_changed()
        if not self.sequence_mode and all(slot in self.scan_views for slot in self.scan_slots):
            self.stop_scan_camera()
            self.select_slot(self.slot)
            self.status.setText("拍摄完成，可进入 07 重建物体。")

    def start_rebuild(self):
        if (
            self.scan_worker is not None
            or self.scan_quality_task is not None
            or self.recorder is not None
        ):
            self.status.setText("请等待相机深度、关键帧预检和视频保存结束，再开始重建。")
            return
        try:
            paths = self.selected_scan_paths()
            model = multiview.read_model(self.scan_dir)
            scale = self.apply_depth_options(model)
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
                self.depth_settings,
                voxel,
                self.scan_message.emit,
                use_cache=use_cache,
            )

        def done(result):
            self.scan_output, points, faces = result
            self.geometry.setEnabled(True)
            self.show_geometry()
            self.scan_result.setText(
                f"{points:,} 个点 · {faces:,} 个三角面\ncloud_m.ply · mesh_m.ply"
            )
            self.open_result.setEnabled(True)

        self.run(work, done)

    def show_geometry(self):
        self.scan_cloud.set_cloud_path(self.scan_output / self.geometry.currentData())

    def show_scan_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.scan_output)))
