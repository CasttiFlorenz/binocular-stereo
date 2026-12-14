"""第 06 页的目标标注、后台预检、自动关键帧和双目视频入口。"""

import json
from pathlib import Path
from time import monotonic
from uuid import uuid4

import cv2 as cv
from PySide6.QtCore import QSignalBlocker, QTimer
from PySide6.QtWidgets import QCheckBox, QDialog, QFileDialog, QFormLayout, QGroupBox, QProgressDialog, QPushButton

from ... import core, multiview
from ...inference import get_engine
from ...keyframes import KeyframeSelector, inspect_target, load_frame_cache, save_frame_cache
from ...video import StereoRecorder, video_timestamps
from ..mask_editor import TargetMaskDialog
from ..widgets import ScrollSafeComboBox, ScrollSafeDoubleSpinBox, ScrollSafeSpinBox
from ..workers import Task


class ScanAutomation:
    def build_scan_automation(self, form):
        self.scan_generation = 0
        self.scan_quality_task = None
        self.checked_frame = None
        self.mask_seed = None
        self.selector = KeyframeSelector()
        self.last_checked_preview = None
        self.scan_check_time = 0.0
        self.recorder = None
        self.raw_recording_only = QCheckBox("仅录制视频，稍后筛选")
        self.raw_recording_only.setChecked(True)
        self.raw_recording_only.toggled.connect(self.refresh_capture_mode)
        form.addRow(self.raw_recording_only)
        self.mark_target = QPushButton("标注目标前景 / 背景…")
        self.mark_target.clicked.connect(self.mark_scan_target)
        form.addRow(self.mark_target)
        self.auto_keyframes = QCheckBox("自动保存匹配的关键帧")
        form.addRow(self.auto_keyframes)
        self.shutter = QPushButton("保存通过预检的关键帧")
        self.shutter.clicked.connect(self.capture_checked_frame)
        form.addRow(self.shutter)
        self.quality_label = self.text_row(form)
        self.sharpness = ScrollSafeDoubleSpinBox()
        self.sharpness.setRange(0, 500)
        self.sharpness.setValue(20)
        form.addRow("清晰度下限", self.sharpness)
        self.keyframe_limit = ScrollSafeSpinBox()
        self.keyframe_limit.setRange(3, 300)
        self.keyframe_limit.setValue(80)
        form.addRow("关键帧上限", self.keyframe_limit)
        self.record_group = QGroupBox("视频录制")
        form.addRow(self.record_group)
        recording = QFormLayout(self.record_group)
        self.codec = ScrollSafeComboBox()
        self.codec.addItem("MJPG（兼容）", "MJPG")
        self.codec.addItem("FFV1（无损）", "FFV1")
        recording.addRow("视频编码", self.codec)
        self.record_fps = ScrollSafeSpinBox()
        self.record_fps.setRange(1, 30)
        self.record_fps.setValue(5)
        self.record_fps.setSuffix(" FPS")
        self.record_fps.setToolTip("录制时按此上限抽取原始双目帧，不缩小图像；与导入采样间隔独立。")
        recording.addRow("帧率上限", self.record_fps)
        self.record_limit_mb = ScrollSafeSpinBox()
        self.record_limit_mb.setRange(64, 4096)
        self.record_limit_mb.setSingleStep(64)
        self.record_limit_mb.setValue(512)
        self.record_limit_mb.setSuffix(" MB")
        recording.addRow("文件上限", self.record_limit_mb)
        self.record_minutes = ScrollSafeSpinBox()
        self.record_minutes.setRange(1, 60)
        self.record_minutes.setValue(5)
        self.record_minutes.setSuffix(" 分钟")
        recording.addRow("时长上限", self.record_minutes)
        self.record_button = QPushButton("开始录制")
        self.record_button.setObjectName("primary")
        self.record_button.clicked.connect(self.toggle_scan_recording)
        recording.addRow(self.record_button)
        self.pause_recording = QPushButton("暂停录制")
        self.pause_recording.setEnabled(False)
        self.pause_recording.clicked.connect(self.toggle_recording_pause)
        recording.addRow(self.pause_recording)
        self.record_status = self.text_row(recording)
        self.record_status.setText("录制左右拼接原图，转场时可暂停。")
        self.video_interval = ScrollSafeDoubleSpinBox()
        self.video_interval.setRange(0.2, 5)
        self.video_interval.setValue(0.5)
        self.video_interval.setSuffix(" 秒")
        self.video_interval.setToolTip(
            "只控制导入后的候选帧间隔，不改变录制文件大小；减小文件请调整录制帧率。"
        )
        form.addRow("采样间隔", self.video_interval)
        self.video_import = QPushButton("导入双目视频并筛选…")
        self.video_import.clicked.connect(self.import_scan_video)
        form.addRow(self.video_import)
        self.record_timer = QTimer(self)
        self.record_timer.setInterval(200)
        self.record_timer.timeout.connect(self.poll_recording)
        self.auto_keyframes.toggled.connect(self.auto_capture_changed)

    @property
    def raw_only(self):
        return self.capture_mode.currentData() == "video" and self.raw_recording_only.isChecked()

    def refresh_capture_mode(self):
        video = self.capture_mode.currentData() == "video"
        opened = self.scan_camera is not None
        busy = opened or self.recorder is not None or self.scan_worker is not None
        legacy = bool(self.scan_views) and not (self.scan_dir / "sequence.json").exists()
        self.capture_mode.setEnabled(not busy)
        self.raw_recording_only.setEnabled(not busy)
        stopping = self.recorder is not None and self.recorder.stopping.is_set()
        self.record_button.setEnabled(opened and not stopping)
        self.video_import.setEnabled(not busy and self.scan_quality_task is None)
        for field in (self.raw_recording_only, self.record_group, self.video_interval, self.video_import):
            self.scan_form.setRowVisible(field, video)
        self.pause_recording.setVisible(self.recorder is not None)
        self.scan_grid.setRowStretch(1, 0 if self.raw_only else 1)
        for panel in self.depth_panels_scan:
            panel.setVisible(not self.raw_only)
        for field in (self.mark_target, self.auto_keyframes, self.quality_label):
            self.scan_form.setRowVisible(field, not self.raw_only)
        self.mark_target.setEnabled(opened and not legacy)
        self.auto_keyframes.setEnabled(not legacy)
        self.scan_form.setRowVisible(self.shutter, not self.raw_only and not self.auto_keyframes.isChecked())
        self.shutter.setEnabled(opened and self.checked_frame is not None and not legacy)
        if legacy:
            self.quality_label.setText("历史图对可直接重建。继续匹配请新建拍摄组。")

    def reset_scan_automation(self):
        self.scan_generation += 1
        self.checked_frame = None
        self.mask_seed = None
        self.selector = KeyframeSelector()
        self.last_checked_preview = None
        with QSignalBlocker(self.auto_keyframes):
            self.auto_keyframes.setChecked(True)
        self.quality_label.setStyleSheet("")
        self.quality_label.setText("打开摄像头，标注目标后缓慢环绕拍摄。")

    def ensure_sequence(self):
        self.scan_dir.mkdir(parents=True, exist_ok=True)
        (self.scan_dir / "sequence.json").write_text(
            json.dumps({"mode": "keyframes", "version": 1}), encoding="utf-8"
        )

    def auto_capture_changed(self):
        self.scan_generation += 1
        self.checked_frame = None
        self.refresh_capture_mode()

    def mark_scan_target(self):
        if self.raw_only:
            self.status.setText("仅原图模式不运行实时预检，可在录制后导入视频时标注目标。")
            return
        try:
            preview = self.scan_worker.latest_preview if self.scan_worker is not None else None
            if preview is not None:
                image = preview[1][0][0]
            elif self.scan_camera is not None and self.scan_camera.latest is not None:
                frame = self.scan_camera.latest[0]
                mid = frame.shape[1] // 2
                model = self.scan_model()
                image = core.prepare_depth(
                    core.rectify((frame[:, :mid], frame[:, mid:]), model), model, self.depth_scale
                )[0][0]
            else:
                raise ValueError("请先打开摄像头；导入视频时会单独弹出目标标注。")
            dialog = TargetMaskDialog(image, self)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self.ensure_sequence()
                self.mask_seed = dialog.canvas.seed.copy()
                self.scan_generation += 1
                self.checked_frame = None
                self.shutter.setEnabled(False)
                self.quality_label.setText("目标提示已更新，等待后台检查下一帧；请保持目标居中。")
        except (OSError, ValueError, cv.error) as error:
            self.status.setText(str(error))

    def schedule_scan_check(self, preview):
        if (
            self.raw_only
            or not self.mark_target.isEnabled()
            or self.scan_quality_task is not None
            or preview is self.last_checked_preview
        ):
            return
        if self.mask_seed is None:
            self.quality_label.setText("请先标注目标，再缓慢环绕拍摄。")
            return
        if monotonic() - self.scan_check_time < 1:
            return
        self.last_checked_preview = preview
        self.scan_check_time = monotonic()
        pair, (images, result), _, timing = preview
        model, scale, limits = self.scan_model(), self.depth_scale, self.depth_settings
        selector, seed, generation = self.selector, self.mask_seed.copy(), self.scan_generation
        folder, slot = self.scan_dir, max(self.scan_views, default=-1) + 1
        existing = dict(self.scan_views)
        automatic = self.auto_keyframes.isChecked()
        limit, sharpness = self.keyframe_limit.value(), self.sharpness.value()
        voxel = self.voxel.value() / 1000
        if automatic and len(existing) >= limit:
            self.quality_label.setText("已达到关键帧上限，可停止采集并进入 07 重建。")
            return

        def work():
            if not selector.references and existing:
                for path in list(existing.values())[-3:]:
                    cached = load_frame_cache(
                        path, model, scale, limits, getattr(get_engine(), "algorithm", None)
                    )
                    mask_file = path / "target_mask.png"
                    if cached is not None and mask_file.is_file():
                        selector.accept(
                            multiview.object_view(
                                *cached, voxel, cv.imread(str(mask_file), cv.IMREAD_GRAYSCALE)
                            )
                        )
                if not selector.references:
                    raise ValueError(
                        "已有照片缺少当前参数的关键帧缓存，请恢复采集参数或新建自动拍摄组。"
                    )
            verdict = selector.assess(images, result, seed, voxel, sharpness)
            data = dict(
                pair=pair,
                images=images,
                result=result,
                model=model,
                scale=scale,
                limits=limits,
                info=dict(timing.get("info", {})),
                verdict=verdict,
                generation=generation,
                folder=folder,
                slot=slot,
            )
            if automatic and verdict["accepted"] and generation == self.scan_generation:
                self.write_checked_frame(data)
                data["saved"] = True
            return data

        self.start_quality_task(work, self.scan_check_done)

    def start_quality_task(self, work, done):
        generation = self.scan_generation
        task = Task(work, self)
        self.scan_quality_task = task
        self.shutter.setEnabled(False)
        task.result.connect(done)

        def failed(error):
            if generation != self.scan_generation:
                return
            self.checked_frame = None
            self.quality_label.setText("预检失败：" + error)

        task.failure.connect(failed)

        def finished():
            self.scan_quality_task = None
            task.deleteLater()
            if self.scan_dir.exists() and generation != self.scan_generation:
                views = multiview.view_paths(self.scan_dir)
                if views != self.scan_views:
                    self.scan_views = views
                    self.refresh_scan_group()
            self.refresh_capture_mode()

        task.finished.connect(finished)
        task.start()

    def scan_check_done(self, data):
        if data["generation"] != self.scan_generation:
            return
        verdict = data["verdict"]
        self.checked_frame = data if verdict["accepted"] else None
        color = "#147d37" if verdict["accepted"] else "#a56500"
        self.quality_label.setStyleSheet(f"color: {color};")
        self.quality_label.setText(verdict["reason"] + f" 目标特征：{verdict.get('features', 0)}")
        shown = data["result"][-1].copy()
        shown[verdict["mask"] == 0] //= 4
        self.show_image(self.scan_depth[0], shown)
        if data.get("saved"):
            self.checked_frame = None
            self.selector.accept(verdict["view"])
            self.scan_views = multiview.view_paths(self.scan_dir)
            self.refresh_scan_group()
            self.status.setText(f"已自动保存第 {len(self.scan_views)} 个合格关键帧。")

    @staticmethod
    def write_checked_frame(data):
        verdict = data["verdict"]
        shot = multiview.record_view(
            data["folder"], data["slot"], data["pair"], data["model"], publish=False
        )
        save_frame_cache(
            shot,
            data["model"],
            data["scale"],
            data["limits"],
            data["images"],
            data["result"],
            verdict["mask"],
            data["info"],
        )
        report = {
            key: verdict[key]
            for key in ("accepted", "reason", "features", "sharpness", "foreground_fraction")
            if key in verdict
        }
        (shot / "quality.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        multiview.publish_view(data["folder"], data["slot"], shot)

    def capture_checked_frame(self):
        data = self.checked_frame
        if (
            data is None
            or data["generation"] != self.scan_generation
            or self.scan_quality_task is not None
        ):
            self.status.setText("请等待当前视角预检通过，再拍摄；预检未通过不会保存为有效关键帧。")
            return
        data = dict(data, slot=max(self.scan_views, default=-1) + 1)

        def work():
            self.write_checked_frame(data)
            return data

        def done(saved):
            if saved["generation"] != self.scan_generation:
                return
            self.selector.accept(saved["verdict"]["view"])
            self.checked_frame = None
            self.scan_views = multiview.view_paths(self.scan_dir)
            self.refresh_scan_group()
            self.status.setText("已保存通过预检的图对、目标掩码和深度缓存。")

        self.start_quality_task(work, done)

    def on_record_frame(self, frame, timestamp):
        if self.recorder is not None:
            self.recorder.enqueue(frame, timestamp)

    def toggle_scan_recording(self):
        if self.recorder is not None:
            self.recorder.stop()
            self.record_button.setEnabled(False)
            self.pause_recording.setEnabled(False)
            return
        if self.scan_camera is None:
            self.status.setText("请先打开摄像头；录制不依赖深度推理速度。")
            return
        folder = self.root / "captures/videos" / f"video_{uuid4().hex[:8]}"
        try:
            model = self.scan_model()
            multiview.save_model(folder, model)
        except (ValueError, OSError, cv.error) as error:
            self.status.setText(str(error))
            return
        self.recorder = StereoRecorder(
            folder,
            (model["size"][0] * 2, model["size"][1]),
            self.codec.currentData(),
            self.record_fps.value(),
            max_mb=self.record_limit_mb.value(),
            max_seconds=self.record_minutes.value() * 60,
        )
        for control in (self.codec, self.record_fps, self.record_limit_mb, self.record_minutes):
            control.setEnabled(False)
        self.pause_recording.setEnabled(True)
        self.pause_recording.setText("暂停录制")
        self.record_button.setText("停止并保存")
        self.record_timer.start()
        self.refresh_capture_mode()

    def toggle_recording_pause(self):
        if self.recorder is None or self.recorder.stopping.is_set():
            return
        if self.recorder.paused.is_set():
            self.recorder.resume()
            self.pause_recording.setText("暂停录制")
        else:
            self.recorder.pause()
            self.pause_recording.setText("继续录制")

    def poll_recording(self):
        if self.recorder is None:
            self.record_timer.stop()
            return
        recorder = self.recorder
        state = "已暂停" if recorder.paused.is_set() else "录制中"
        self.record_status.setText(
            f"{state} · {recorder.frames} 帧 · {recorder.bytes_written / 1024**2:.1f} MB"
            f" · 编码队列丢帧 {recorder.dropped}；录制上限 {recorder.fps} FPS。"
        )
        if not recorder.thread.is_alive():
            self.status.setText(
                "录制失败：" + recorder.error
                if recorder.error
                else f"{recorder.stop_reason}，视频已保存：{recorder.folder}；{recorder.frames} 帧，丢帧 {recorder.dropped}。"
            )
            self.recorder = None
            self.pause_recording.setEnabled(False)
            self.record_status.setText(recorder.error or f"已保存 {recorder.frames} 帧 · 丢帧 {recorder.dropped}")
            self.record_status.setToolTip(str(recorder.folder))
            for control in (self.codec, self.record_fps, self.record_limit_mb, self.record_minutes):
                control.setEnabled(True)
            self.record_button.setText("开始录制")
            self.refresh_capture_mode()
            self.record_timer.stop()

    def import_scan_video(self):
        if (
            self.live is not None
            or self.scan_camera is not None
            or self.scan_worker is not None
            or self.scan_quality_task is not None
            or self.recorder is not None
        ):
            self.status.setText("请先关闭摄像头，等待深度/预检和视频录制结束，再导入视频。")
            return
        name, _ = QFileDialog.getOpenFileName(
            self,
            "选择左右拼接双目视频",
            str(self.root / "captures/videos"),
            "视频 (*.avi *.mkv *.mp4)",
        )
        if not name:
            return
        file = Path(name)
        capture = cv.VideoCapture(str(file))
        ok, first = capture.read()
        capture.release()
        try:
            model = (
                multiview.read_model(file.parent)
                if (file.parent / "calibration.npz").is_file()
                else self.scan_model()
            )
            if not ok or first.shape[:2] != (model["size"][1], model["size"][0] * 2):
                raise ValueError(
                    "视频必须是原始标定尺寸的左右拼接双目视频，不能是单目视频或带边框的屏幕录像。"
                )
            mid = first.shape[1] // 2
            scale = self.depth_scale
            image = core.prepare_depth(
                core.rectify((first[:, :mid], first[:, mid:]), model), model, scale
            )[0][0]
            editor = TargetMaskDialog(image, self)
            if editor.exec() != QDialog.DialogCode.Accepted:
                return
            scale = self.apply_depth_options(model)
        except (ValueError, OSError, RuntimeError, cv.error) as error:
            self.status.setText(str(error))
            return
        self.new_scan()
        self.ensure_sequence()
        self.mask_seed = editor.canvas.seed.copy()
        seed, folder = self.mask_seed.copy(), self.scan_dir
        limits, voxel = self.depth_settings, self.voxel.value() / 1000
        limit, sharpness = self.keyframe_limit.value(), self.sharpness.value()
        interval, engine = self.video_interval.value(), get_engine()
        timestamps = video_timestamps(file)
        progress = QProgressDialog("筛选视频关键帧…", "取消", 0, 0, self)
        progress.setMinimumDuration(0)
        progress.canceled.connect(lambda: self.task.requestInterruption() if self.task else None)

        def work():
            reader = cv.VideoCapture(str(file))
            fps = reader.get(cv.CAP_PROP_FPS)
            stride = max(1, round((fps if fps > 0 else 30) * interval))
            selector = KeyframeSelector()
            reports = []
            index, saved, next_sample = 0, 0, 0.0
            try:
                while saved < limit and not self.task.isInterruptionRequested():
                    ok, frame = reader.read()
                    if not ok:
                        break
                    current = index
                    index += 1
                    if timestamps is not None and current < len(timestamps):
                        if timestamps[current] < next_sample:
                            continue
                        next_sample = timestamps[current] + interval
                    elif current % stride:
                        continue
                    if frame.shape != first.shape:
                        raise ValueError("视频帧尺寸不一致。")
                    pair = (frame[:, :mid].copy(), frame[:, mid:].copy())
                    images, working = core.prepare_depth(core.rectify(pair, model), model, scale)
                    inspection = inspect_target(images[0], seed, sharpness)
                    verdict = inspection
                    if inspection["candidate"]:
                        result = core.reconstruct(images, working, *limits, engine=engine)
                        verdict = selector.assess(
                            images, result, seed, voxel, sharpness, inspection=inspection
                        )
                    reports.append(
                        dict(frame=current, accepted=verdict["accepted"], reason=verdict["reason"])
                    )
                    if verdict["accepted"]:
                        data = dict(
                            folder=folder,
                            slot=saved,
                            pair=pair,
                            model=model,
                            scale=scale,
                            limits=limits,
                            images=images,
                            result=result,
                            verdict=verdict,
                            info=dict(engine.last_info),
                        )
                        self.write_checked_frame(data)
                        selector.accept(verdict["view"])
                        saved += 1
                    self.scan_message.emit(
                        f"视频第 {current} 帧：已选 {saved} 个关键帧；{verdict['reason']}"
                    )
            finally:
                reader.release()
                (folder / "video_selection.json").write_text(
                    json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            return saved

        def done(saved):
            progress.close()
            self.scan_views = multiview.view_paths(folder)
            self.refresh_scan_group()
            self.status.setText(
                f"视频筛选完成，保留 {saved} 组关键帧；至少 3 组后可进入 07。原视频未修改。"
            )

        self.run(work, done)

        def finished():
            progress.close()
            # 推理失败或取消也保留已落盘的关键帧，避免界面误显示为空组。
            self.scan_views = multiview.view_paths(folder)
            self.refresh_scan_group()

        self.task.finished.connect(finished)
