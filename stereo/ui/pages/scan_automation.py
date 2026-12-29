"""Coordinate target annotation, keyframe selection, and stereo video capture."""

import json
from pathlib import Path
from time import monotonic
from uuid import uuid4

import cv2 as cv
from PySide6.QtCore import QSignalBlocker, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QProgressDialog,
    QPushButton,
)

from ... import core, multiview, tabletop
from ...reconstruction import depth_model
from ...inference import get_engine
from ...keyframes import KeyframeSelector, inspect_target, load_frame_cache, save_frame_cache
from ...video import StereoRecorder, video_timestamps
from ..mask_editor import TargetMaskDialog
from ..widgets import ScrollSafeComboBox, ScrollSafeDoubleSpinBox, ScrollSafeSpinBox
from ..workers import Task


class ScanAutomation:
    def add_registration_controls(self, form):
        mode = ScrollSafeComboBox()
        mode.addItems(["Object only", "Static scene", "Tabletop Reconstruction"])
        form.addRow("Track using", mode)
        tolerance = ScrollSafeDoubleSpinBox()
        tolerance.setRange(1, 150)
        tolerance.setDecimals(1)
        tolerance.setSuffix(" mm")
        tolerance.setValue(9)
        tolerance.setToolTip("Maximum 3D match error. Larger values can admit false matches.")
        form.addRow("Match tolerance", tolerance)
        hint = self.text_row(form)

        def describe(index):
            if index == 2:
                hint.setText(
                    "Circle one fixed object on a light rectangular mat over a darker table. "
                    "Keep the edges visible. Automatic mask. Depth limits are shared with step 04."
                )
                return
            hint.setText(
                "Move the camera around a fixed object. Static surroundings help align views. "
                "Only the marked object is fused."
                if index else "Use for a turntable or moving object. Only the marked region is tracked."
            )

        describe(0)
        mode.currentIndexChanged.connect(describe)
        if not hasattr(self, "tracking_mode"):
            self.tracking_mode, self.match_limit = mode, tolerance
            mode.currentIndexChanged.connect(lambda i: tolerance.setValue([9, 60, 3][i]))
            tolerance.valueChanged.connect(self.reset_tracking)
        else:
            mode.currentIndexChanged.connect(self.tracking_mode.setCurrentIndex)
            self.tracking_mode.currentIndexChanged.connect(mode.setCurrentIndex)
            tolerance.valueChanged.connect(self.match_limit.setValue)
            self.match_limit.valueChanged.connect(tolerance.setValue)
            self.rebuild_tracking, self.rebuild_limit = mode, tolerance

    @property
    def tabletop_mode(self):
        return self.tracking_mode.currentIndex() == 2

    def reset_tracking(self, *_):
        # Drop references collected under a different tracking region or distance gate.
        self.scan_generation += 1
        self.checked_frame = None
        self.shutter.setEnabled(False)
        self.selector = KeyframeSelector(
            self.tracking_mode.currentIndex() == 1, self.match_limit.value() / 1000
        )

    def build_scan_automation(self, form):
        self.scan_generation = 0
        self.scan_quality_task = None
        self.checked_frame = None
        self.mask_seed = None
        self.last_checked_preview = None
        self.scan_check_time = 0.0
        self.recorder = None
        self.raw_recording_only = QCheckBox("Record only, process later")
        self.raw_recording_only.setChecked(True)
        self.raw_recording_only.toggled.connect(self.refresh_capture_mode)
        form.addRow(self.raw_recording_only)
        self.mark_target = QPushButton("Mark object and background...")
        self.mark_target.clicked.connect(self.mark_scan_target)
        form.addRow(self.mark_target)
        self.auto_keyframes = QCheckBox("Auto-save matched keyframes")
        form.addRow(self.auto_keyframes)
        self.shutter = QPushButton("Save approved keyframe")
        self.shutter.clicked.connect(self.capture_checked_frame)
        form.addRow(self.shutter)
        self.add_registration_controls(form)
        self.tracking_mode.currentIndexChanged.connect(self.reset_tracking)
        self.reset_tracking()
        self.table_limits = []
        for label, source in (("Near limit", self.live_options.near_choice),
                              ("Far limit", self.live_options.far_choice)):
            control = ScrollSafeDoubleSpinBox()
            control.setRange(source.minimum(), source.maximum())
            control.setSuffix(" m")
            control.setSingleStep(0.01)
            control.setValue(source.value())
            control.valueChanged.connect(source.setValue)
            source.valueChanged.connect(control.setValue)
            form.addRow(label, control)
            self.table_limits.append(control)
        self.quality_label = self.text_row(form)
        self.sharpness = ScrollSafeDoubleSpinBox()
        self.sharpness.setRange(0, 500)
        self.sharpness.setValue(20)
        form.addRow("Min. sharpness", self.sharpness)
        self.keyframe_limit = ScrollSafeSpinBox()
        self.keyframe_limit.setRange(3, 300)
        self.keyframe_limit.setValue(80)
        form.addRow("Keyframe limit", self.keyframe_limit)
        self.record_group = QGroupBox("Video recording")
        form.addRow(self.record_group)
        recording = QFormLayout(self.record_group)
        self.codec = ScrollSafeComboBox()
        self.codec.addItem("MJPG (Lossy)", "MJPG")
        self.codec.addItem("FFV1 (Lossless)", "FFV1")
        recording.addRow("Codec", self.codec)
        self.record_fps = ScrollSafeSpinBox()
        self.record_fps.setRange(1, 30)
        self.record_fps.setValue(5)
        self.record_fps.setSuffix(" FPS")
        self.record_fps.setToolTip(
            "Limit recording frequency while keeping full resolution. Import sampling is independent."
        )
        recording.addRow("Max rate", self.record_fps)
        self.record_limit_mb = ScrollSafeSpinBox()
        self.record_limit_mb.setRange(64, 4096)
        self.record_limit_mb.setSingleStep(64)
        self.record_limit_mb.setValue(512)
        self.record_limit_mb.setSuffix(" MB")
        recording.addRow("File limit", self.record_limit_mb)
        self.record_minutes = ScrollSafeSpinBox()
        self.record_minutes.setRange(1, 60)
        self.record_minutes.setValue(5)
        self.record_minutes.setSuffix(" min")
        recording.addRow("Time limit", self.record_minutes)
        self.record_button = QPushButton("Start recording")
        self.record_button.setObjectName("primary")
        self.record_button.clicked.connect(self.toggle_scan_recording)
        recording.addRow(self.record_button)
        self.pause_recording = QPushButton("Pause")
        self.pause_recording.setEnabled(False)
        self.pause_recording.clicked.connect(self.toggle_recording_pause)
        recording.addRow(self.pause_recording)
        self.record_status = self.text_row(recording)
        self.record_status.setText("Records side-by-side images. Pause while repositioning.")
        self.video_interval = ScrollSafeDoubleSpinBox()
        self.video_interval.setRange(0.2, 5)
        self.video_interval.setValue(0.5)
        self.video_interval.setSuffix(" s")
        self.video_interval.setToolTip(
            "Minimum time between candidates. Static scene and tabletop modes spread the keyframe budget over the video."
        )
        form.addRow("Sample interval", self.video_interval)
        self.video_import = QPushButton("Import and filter video...")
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
        for field in (self.tracking_mode, self.match_limit, self.rebuild_tracking, self.rebuild_limit):
            field.setEnabled(not busy and self.scan_quality_task is None)
        for control in self.table_limits:
            self.scan_form.setRowVisible(control, self.tabletop_mode)
            control.setEnabled(not busy)
        self.capture_mode.setEnabled(not busy)
        self.raw_recording_only.setEnabled(not busy)
        stopping = self.recorder is not None and self.recorder.stopping.is_set()
        self.record_button.setEnabled(opened and not stopping)
        self.video_import.setEnabled(not busy and self.scan_quality_task is None)
        for field in (
            self.raw_recording_only,
            self.record_group,
            self.video_interval,
            self.video_import,
        ):
            self.scan_form.setRowVisible(field, video)
        self.pause_recording.setVisible(self.recorder is not None)
        self.scan_grid.setRowStretch(1, 0 if self.raw_only else 1)
        for panel in self.depth_panels_scan:
            panel.setVisible(not self.raw_only)
        for field in (self.mark_target, self.auto_keyframes, self.quality_label):
            self.scan_form.setRowVisible(field, not self.raw_only)
        self.scan_form.setRowVisible(self.mark_target, not self.raw_only and not self.tabletop_mode)
        self.mark_target.setEnabled(opened and not legacy)
        self.auto_keyframes.setEnabled(not legacy)
        self.scan_form.setRowVisible(
            self.shutter, not self.raw_only and not self.auto_keyframes.isChecked()
        )
        self.shutter.setEnabled(opened and self.checked_frame is not None and not legacy)
        if legacy:
            self.quality_label.setText(
                "Reconstruct saved pairs directly. Start a new scan for live matching."
            )

    def reset_scan_automation(self):
        self.mask_seed = None
        self.reset_tracking()
        self.last_checked_preview = None
        with QSignalBlocker(self.auto_keyframes):
            self.auto_keyframes.setChecked(True)
        self.quality_label.setStyleSheet("")
        self.quality_label.setText(
            "Automatic tabletop segmentation enabled." if self.tabletop_mode
            else "Open the camera, mark the target, then move slowly around it."
        )

    def ensure_sequence(self):
        self.scan_dir.mkdir(parents=True, exist_ok=True)
        (self.scan_dir / "sequence.json").write_text(
            json.dumps({
                "mode": "keyframes", "version": 1,
                "depth_mm": self.depth_settings,
                "tabletop": self.tabletop_mode, "scene": self.selector.scene, "tolerance_mm": self.match_limit.value(),
            }), encoding="utf-8"
        )

    def auto_capture_changed(self):
        self.scan_generation += 1
        self.checked_frame = None
        self.refresh_capture_mode()

    def mark_scan_target(self):
        if self.raw_only:
            self.status.setText("Recording only. Mark the target when importing the video.")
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
                raise ValueError("Open the camera first. Video import has a separate mask editor.")
            dialog = TargetMaskDialog(image, self)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self.ensure_sequence()
                self.mask_seed = dialog.canvas.seed.copy()
                self.scan_generation += 1
                self.checked_frame = None
                self.shutter.setEnabled(False)
                self.quality_label.setText(
                    "Mask updated. Keep the target centered while the next frame is checked."
                )
        except (OSError, ValueError, cv.error) as error:
            self.status.setText(str(error))

    def schedule_scan_check(self, preview):
        """Check at most one preview at a time and discard stale results after a session change."""
        if (
            self.raw_only
            or not self.mark_target.isEnabled()
            or self.scan_quality_task is not None
            or preview is self.last_checked_preview
        ):
            return
        table = self.tabletop_mode
        if self.mask_seed is None and not table:
            self.quality_label.setText("Mark the target, then move slowly around it.")
            return
        if monotonic() - self.scan_check_time < 1:
            return
        self.last_checked_preview = preview
        self.scan_check_time = monotonic()
        pair, (images, result), _, timing = preview
        model, scale, limits = self.scan_model(), self.depth_scale, self.depth_settings
        selector, generation = self.selector, self.scan_generation
        seed = None if table else self.mask_seed.copy()
        if table and not self.scan_views and not (self.scan_dir / "sequence.json").exists():
            self.ensure_sequence()
        intrinsic = depth_model(model, images[0].shape[1::-1])["p_left"][:, :3] if table else None
        folder, slot = self.scan_dir, max(self.scan_views, default=-1) + 1
        existing = dict(self.scan_views)
        automatic = self.auto_keyframes.isChecked()
        limit, sharpness = self.keyframe_limit.value(), self.sharpness.value()
        voxel = self.voxel.value() / 1000
        if automatic and len(existing) >= limit:
            self.quality_label.setText(
                "Keyframe limit reached. Stop capture and continue to step 07."
            )
            return

        def work():
            if table and not selector.references and existing:
                last = load_frame_cache(list(existing.values())[-1], model, scale, limits)
                if last is None:
                    raise ValueError("Restore the previous depth settings or start a new scan.")
                selector.accept(tabletop.extract(last[0][0], last[1], intrinsic)[0])
            if not table and not selector.references and existing:
                paths = list(existing.values())
                restored = {}
                for index in multiview.reference_indices(len(paths), selector.scene):
                    path = paths[index]
                    cached = load_frame_cache(
                        path, model, scale, limits, getattr(get_engine(), "algorithm", None)
                    )
                    mask_file = path / "target_mask.png"
                    if cached is None or not mask_file.is_file():
                        raise ValueError(
                            "Missing reference cache. Restore depth settings or start a new scan."
                        )
                    restored[index] = multiview.object_view(
                        *cached, voxel, cv.imread(str(mask_file), cv.IMREAD_GRAYSCALE),
                        scene=selector.scene, tracking_only=True,
                    )
                selector.references = restored
                selector.count = len(paths)
            if table:
                previous = next(iter(selector.references.values()), None)
                verdict = tabletop.assess(images, result, intrinsic, previous, sharpness)
            else:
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
            self.quality_label.setText("Check failed: " + error)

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
        self.quality_label.setText(verdict["reason"] + (f" Features: {verdict['features']}" if "features" in verdict else ""))
        shown = data["result"][-1].copy()
        shown[verdict["mask"] == 0] //= 4
        self.show_image(self.scan_depth[0], shown)
        if data.get("saved"):
            self.checked_frame = None
            self.selector.accept(verdict["view"])
            self.scan_views = multiview.view_paths(self.scan_dir)
            self.refresh_scan_group()
            self.status.setText(f"Saved keyframe {len(self.scan_views)}.")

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
            for key in ("accepted", "reason", "features", "sharpness", "foreground_fraction", "reference")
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
            self.status.setText("Wait for the current view to pass the quality check.")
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
            self.status.setText("Saved the stereo pair, target mask, and depth cache.")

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
            self.status.setText("Open the camera before recording.")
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
        self.pause_recording.setText("Pause")
        self.record_button.setText("Stop and save")
        self.record_timer.start()
        self.refresh_capture_mode()

    def toggle_recording_pause(self):
        if self.recorder is None or self.recorder.stopping.is_set():
            return
        if self.recorder.paused.is_set():
            self.recorder.resume()
            self.pause_recording.setText("Pause")
        else:
            self.recorder.pause()
            self.pause_recording.setText("Resume")

    def poll_recording(self):
        if self.recorder is None:
            self.record_timer.stop()
            return
        recorder = self.recorder
        state = "Paused" if recorder.paused.is_set() else "Recording"
        self.record_status.setText(
            f"{state} | {recorder.frames} frames | {recorder.bytes_written / 1024**2:.1f} MB"
            f" | Dropped {recorder.dropped} | Limit {recorder.fps} FPS"
        )
        if not recorder.thread.is_alive():
            self.status.setText(
                "Recording failed: " + recorder.error
                if recorder.error
                else f"{recorder.stop_reason}. Saved {recorder.frames} frames to {recorder.folder}. Dropped {recorder.dropped}."
            )
            self.recorder = None
            self.pause_recording.setEnabled(False)
            self.record_status.setText(
                recorder.error or f"Saved {recorder.frames} frames | Dropped {recorder.dropped}"
            )
            self.record_status.setToolTip(str(recorder.folder))
            for control in (self.codec, self.record_fps, self.record_limit_mb, self.record_minutes):
                control.setEnabled(True)
            self.record_button.setText("Start recording")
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
            self.status.setText(
                "Close the camera and wait for processing and recording to finish before importing video."
            )
            return
        name, _ = QFileDialog.getOpenFileName(
            self,
            "Choose a side-by-side stereo video",
            str(self.root / "captures/videos"),
            "Videos (*.avi *.mkv *.mp4)",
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
                    "Use side-by-side video at the original calibration size, without borders or overlays."
                )
            mid = first.shape[1] // 2
            table = self.tabletop_mode
            if not table:
                image = core.prepare_depth(
                    core.rectify((first[:, :mid], first[:, mid:]), model), model, self.depth_scale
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
        self.mask_seed = None if table else editor.canvas.seed.copy()
        seed, folder = self.mask_seed, self.scan_dir
        limits, voxel = self.depth_settings, self.voxel.value() / 1000
        limit, sharpness = self.keyframe_limit.value(), self.sharpness.value()
        interval, engine = self.video_interval.value(), get_engine()
        scene, tolerance = self.selector.scene, self.selector.tolerance
        timestamps = video_timestamps(file)
        progress = QProgressDialog("Selecting video keyframes...", "Cancel", 0, 0, self)
        progress.setMinimumDuration(0)
        progress.canceled.connect(lambda: self.task.requestInterruption() if self.task else None)

        def work():
            reader = cv.VideoCapture(str(file))
            fps = reader.get(cv.CAP_PROP_FPS)
            stride = max(1, round((fps if fps > 0 else 30) * interval))
            selector = KeyframeSelector(scene, tolerance)
            # Reserve slots for the return leg instead of spending the limit on the first arc.
            frames = int(reader.get(cv.CAP_PROP_FRAME_COUNT))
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
                    if (scene or table) and saved and frames > 1:
                        fraction = (
                            timestamps[current] / timestamps[-1]
                            if timestamps and len(timestamps) == frames and current < frames
                            else current / (frames - 1)
                        )
                        if saved >= 1 + int(fraction * limit):
                            continue
                    if frame.shape != first.shape:
                        raise ValueError("Video frame dimensions changed.")
                    pair = (frame[:, :mid].copy(), frame[:, mid:].copy())
                    images, working = core.prepare_depth(core.rectify(pair, model), model, scale)
                    if table:
                        result = core.reconstruct(images, working, *limits, engine=engine)
                        previous = next(iter(selector.references.values()), None)
                        inspection = tabletop.assess(
                            images, result, working["p_left"][:, :3], previous, sharpness
                        )
                    else:
                        inspection = inspect_target(images[0], seed, sharpness)
                    verdict = inspection
                    if not table and inspection["candidate"]:
                        result = core.reconstruct(images, working, *limits, engine=engine)
                        verdict = selector.assess(
                            images, result, seed, voxel, sharpness, inspection=inspection
                        )
                    reports.append(
                        dict(
                            frame=current, accepted=verdict["accepted"], reason=verdict["reason"],
                            features=verdict.get("features", 0), reference=verdict.get("reference"),
                            tolerance_mm=tolerance * 1000, scene=scene, tabletop=table,
                        )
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
                    self.scan_message.emit(f"Frame {current} | {saved} saved | {verdict['reason']}")
            finally:
                reader.release()
                (folder / "video_selection.json").write_text(
                    json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            return saved

        def done(saved):
            if saved < 3:
                self.status.setText(
                    f"Only {saved} keyframes. Check the mask, tracking mode and match tolerance. "
                    "See video_selection.json in the scan folder."
                )
            else:
                self.status.setText(f"Selected {saved} keyframes. Continue to step 07.")

        self.run(work, done)

        def finished():
            progress.close()
            # Refresh saved frames even when inference fails or the user cancels the import.
            self.scan_views = multiview.view_paths(folder)
            self.refresh_scan_group()

        self.task.finished.connect(finished)
