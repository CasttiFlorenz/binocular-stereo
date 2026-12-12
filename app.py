"""Guided calibration and reconstruction desktop application."""
from pathlib import Path
from time import monotonic
from uuid import uuid4

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
    QAbstractItemView, QGroupBox, QHeaderView, QLabel, QLineEdit, QPushButton,
    QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget,
    QVBoxLayout, QWidget,
)

from stereo import core


class Task(QThread):
    result = Signal(object)
    failure = Signal(str)

    def __init__(self, work, parent):
        super().__init__(parent)
        self.work = work

    def run(self):
        try:
            self.result.emit(self.work())
        except Exception as error:
            self.failure.emit(str(error))


class Live(QThread):
    failure = Signal(str)

    def __init__(self, source, model, search, near, far, parent):
        super().__init__(parent)
        self.source = source
        self.model = model
        self.settings = search, near, far
        self.latest = None
        self.fps = 0.0

    def run(self):
        camera = cv.VideoCapture()
        try:
            if isinstance(self.source, int):
                camera.open(self.source, cv.CAP_DSHOW)
                width, height = self.model["size"]
                camera.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))
                camera.set(cv.CAP_PROP_FRAME_WIDTH, width * 2)
                camera.set(cv.CAP_PROP_FRAME_HEIGHT, height)
            else:
                camera.open(self.source)
            if not camera.isOpened():
                raise ValueError("无法打开输入。请检查设备编号、录像路径，并关闭占用相机的软件。")
            search, near, far = self.settings
            # Half-size matching. Q expects full-size pixel centers and disparities.
            transform = np.diag([2.0, 2.0, 2.0, 1.0])
            transform[:2, 3] = 0.5
            preview_model = dict(self.model, q=self.model["q"] @ transform)
            preview_search = (search + 31) // 32 * 16
            if preview_search >= self.model["size"][0] // 2:
                raise ValueError("实时视差搜索范围过大，请减小搜索范围。")
            engine = core.matcher(preview_search)
            start, count = monotonic(), 0
            while not self.isInterruptionRequested():
                ok, frame = camera.read()
                if not ok:
                    if isinstance(self.source, int) or self.latest is None:
                        raise ValueError("没有读到拼接画面。")
                    break
                width, height = self.model["size"]
                if frame.shape[:2] != (height, width * 2):
                    raise ValueError(f"实际输入 {frame.shape[1]}×{frame.shape[0]}，需要 {width*2}×{height} 左右拼接画面。")
                images = core.rectify((frame[:, :width], frame[:, width:]), self.model)
                images = [cv.resize(image, (width//2, height//2), interpolation=cv.INTER_AREA)
                          for image in images]
                self.latest = images, core.reconstruct(images, preview_model, engine, near, far)
                count += 1
                elapsed = monotonic() - start
                if elapsed >= 1:
                    self.fps = count / elapsed
                    start, count = monotonic(), 0
        except Exception as error:
            self.failure.emit(str(error))
        finally:
            camera.release()


class App(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("双目视觉 · 标定与重建")
        self.resize(1100, 740)
        self.task = self.data = self.mono = self.model = self.output = None
        self.live = None
        self.pending_mono = None
        self.pair_index = 0
        self.root = Path(__file__).resolve().parent
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        self.status = QLabel("按顺序完成导入、标定和重建。")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        form = self.page("导入图对", "选择两个目录。同名图像组成一对，原始图像无需手动去畸变。")
        existing = self.root / "assets"
        if not (existing / "left").is_dir() or not (existing / "right").is_dir():
            existing = self.root.parent / "CameraCalibration"
        self.left = self.path_row(form, "左图目录", existing / "left", directory=True)
        self.right = self.path_row(form, "右图目录", existing / "right", directory=True)
        self.button(form, "检查并导入图对", self.import_pairs)
        navigation = QHBoxLayout()
        self.previous_pair = QPushButton("← 上一对")
        self.next_pair = QPushButton("下一对 →")
        self.pair_position = QLabel("等待导入")
        self.pair_position.setAlignment(Qt.AlignmentFlag.AlignCenter)
        navigation.addWidget(self.previous_pair)
        navigation.addWidget(self.pair_position, 1)
        navigation.addWidget(self.next_pair)
        form.addRow(navigation)
        self.previous_pair.setEnabled(False)
        self.next_pair.setEnabled(False)
        self.previous_pair.clicked.connect(lambda: self.browse_pair(-1))
        self.next_pair.clicked.connect(lambda: self.browse_pair(1))
        preview_row = QHBoxLayout()
        self.import_titles = []
        self.import_views = []
        for side in ("Left", "Right"):
            column = QVBoxLayout()
            title = QLabel(side)
            view = QLabel()
            for label in (title, view):
                label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                column.addWidget(label)
            preview_row.addLayout(column, 1)
            self.import_titles.append(title)
            self.import_views.append(view)
        form.addRow(preview_row)

        form = self.page("单目标定", "使用导入图对分别估计左右相机的内参与畸变。")
        settings = QGroupBox("棋盘格参数")
        settings_row = QHBoxLayout(settings)
        self.cols = QSpinBox()
        self.rows = QSpinBox()
        for field, default in ((self.cols, 9), (self.rows, 6)):
            field.setRange(3, 30)
            field.setValue(default)
        self.square = QDoubleSpinBox()
        self.square.setRange(0.1, 1000)
        self.square.setValue(22.2)
        self.square.setSuffix(" mm")
        for text, field in (("横向内角点", self.cols), ("纵向内角点", self.rows), ("单格边长", self.square)):
            label = QLabel(text)
            label.setBuddy(field)
            settings_row.addWidget(label)
            settings_row.addWidget(field)
        settings_row.addStretch()
        calibrate = QPushButton("开始单目标定")
        calibrate.clicked.connect(self.calibrate_mono)
        settings_row.addWidget(calibrate)
        form.addRow(settings)
        form.addRow(QLabel("内角点是黑白格交点；边长请填写打印后单格的实测尺寸。"))

        panels = QHBoxLayout()
        summary = QGroupBox("标定摘要")
        summary_layout = QVBoxLayout(summary)
        self.mono_info = QLabel("完成标定后显示左右相机的参数。")
        self.mono_info.setWordWrap(True)
        self.mono_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        summary_layout.addWidget(self.mono_info)
        self.mono_table = self.result_table(("参数", "左相机", "右相机"))
        summary_layout.addWidget(self.mono_table)
        summary_layout.addStretch()
        panels.addWidget(summary, 2)
        details = QGroupBox("逐图检查")
        details_layout = QVBoxLayout(details)
        results = QHBoxLayout()
        self.result_eye = QComboBox()
        self.result_eye.addItems(["Left · 左相机", "Right · 右相机"])
        self.result_photo = QComboBox()
        self.result_eye.setEnabled(False)
        self.result_photo.setEnabled(False)
        results.addWidget(self.result_eye)
        results.addWidget(self.result_photo, 1)
        details_layout.addLayout(results)
        self.result_info = QLabel("标定后选择相机与照片，查看角点和单图误差。")
        self.result_info.setWordWrap(True)
        details_layout.addWidget(self.result_info)
        self.mono_preview = QLabel()
        self.mono_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        details_layout.addWidget(self.mono_preview, 1)
        panels.addWidget(details, 3)
        form.addRow(panels)
        self.accept_mono = QPushButton("确认使用已检出图像")
        self.accept_mono.setEnabled(False)
        self.accept_mono.clicked.connect(self.confirm_mono)
        summary_layout.addWidget(self.accept_mono)
        self.result_eye.currentIndexChanged.connect(self.load_mono_results)
        self.result_photo.currentIndexChanged.connect(self.show_mono_result)

        form = self.page("双目标定", "固定已求出的内参，用左右均检出棋盘格的图对求相对位姿。")
        self.button(form, "联合标定并预览校正", self.calibrate_stereo)
        self.stereo_table = self.result_table(("指标", "结果"))
        form.addRow(self.stereo_table)
        rect_controls = QHBoxLayout()
        self.previous_rect = QPushButton("← 上一对")
        self.next_rect = QPushButton("下一对 →")
        self.rect_pair = QComboBox()
        self.rect_mode = QComboBox()
        self.rect_mode.addItems(["校正后 · 含参考线", "原始图对"])
        for widget in (self.previous_rect, self.rect_pair, self.next_rect, self.rect_mode):
            rect_controls.addWidget(widget)
            widget.setEnabled(False)
        self.previous_rect.clicked.connect(lambda: self.rect_pair.setCurrentIndex(self.rect_pair.currentIndex()-1))
        self.next_rect.clicked.connect(lambda: self.rect_pair.setCurrentIndex(self.rect_pair.currentIndex()+1))
        self.rect_pair.currentIndexChanged.connect(self.show_rect_pair)
        self.rect_mode.currentIndexChanged.connect(self.show_rect_pair)
        form.addRow("查看图对", rect_controls)
        self.rect_caption = self.text_row(form)
        self.rect_preview = self.preview_row(form)

        form = self.page("深度与点云", "选同一时刻、与标定尺寸一致的测试图对。留空时使用导入图的首对。")
        self.test_left = self.path_row(form, "左测试图")
        self.test_right = self.path_row(form, "右测试图")
        self.near = self.number(form, "最近深度（mm）", 400, 1, 50000)
        self.far = self.number(form, "最远深度（mm）", 3000, 1, 50000)
        self.search = self.number(form, "视差搜索范围（16 的倍数）", 512, 16, 2048, 16)
        self.button(form, "生成视差、深度与点云", self.calculate)
        self.button(form, "导出当前结果", self.save)
        self.depth_preview = self.preview_row(form)
        self.cloud_preview = self.preview_row(form)
        self.angle = self.number(form, "点云旋转角度", 25, -180, 180, 5)
        self.angle.valueChanged.connect(self.show_cloud)

        form = self.page("连续深度", "输入同步模组编号或选择一段原始左右拼接录像。分辨率需与标定一致。")
        self.live_path = self.path_row(form, "录像路径（留空使用相机）", video=True)
        self.device = self.number(form, "相机编号", 1, 0, 31)
        self.live_button = QPushButton("开始连续深度")
        self.live_button.clicked.connect(self.toggle_live)
        form.addRow(self.live_button)
        self.button(form, "导出最后一帧（停止后）", self.save)
        self.live_preview = self.preview_row(form)
        self.live_timer = QTimer(self)
        self.live_timer.setInterval(100)
        self.live_timer.timeout.connect(self.refresh_live)

    def page(self, title, hint):
        tab = QWidget()
        self.tabs.addTab(tab, title)
        form = QFormLayout(tab)
        form.setContentsMargins(20, 20, 20, 20)
        form.addRow(QLabel(hint))
        return form

    def path_row(self, form, title, default="", directory=False, video=False):
        field = QLineEdit(str(default))
        row = QHBoxLayout()
        row.addWidget(field)
        button = QPushButton("浏览…")
        row.addWidget(button)
        form.addRow(title, row)

        def browse():
            path = (QFileDialog.getExistingDirectory(self, title) if directory else
                    QFileDialog.getOpenFileName(self, title, filter=(
                        "录像 (*.mp4 *.mkv *.avi *.mov)" if video else "图像 (*.png *.jpg *.jpeg *.bmp)"
                    ))[0])
            if path:
                field.setText(path)
        button.clicked.connect(browse)
        return field

    def button(self, form, title, callback):
        button = QPushButton(title)
        button.setMinimumHeight(36)
        button.clicked.connect(callback)
        form.addRow(button)

    def number(self, form, label, value, low, high, step=1):
        field = QSpinBox()
        field.setRange(low, high)
        field.setSingleStep(step)
        field.setValue(value)
        form.addRow(label, field)
        return field

    def text_row(self, form):
        label = QLabel()
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow(label)
        return label

    def result_table(self, headers):
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        table.verticalHeader().hide()
        table.verticalHeader().setDefaultSectionSize(23)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.hide()
        return table

    def fill_results(self, table, rows):
        table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            for column, value in enumerate(row):
                item = QTableWidgetItem(value)
                if column:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                table.setItem(row_index, column, item)
        table.setFixedHeight(table.horizontalHeader().sizeHint().height()
                             + table.verticalHeader().length() + 2 * table.frameWidth() + 2)
        table.show()

    def preview_row(self, form):
        label = self.text_row(form)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        return label

    def show_image(self, label, image, height_limit=None, width_limit=None):
        h, w = image.shape[:2]
        qt_image = QImage(image.data, w, h, image.strides[0], QImage.Format.Format_BGR888)
        label.setPixmap(QPixmap.fromImage(qt_image).scaled(
            width_limit or max(360, self.width()-76), height_limit or max(220, self.height()-350),
            Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def run(self, work, done):
        if self.live is not None:
            self.status.setText("请先停止连续深度。")
            return
        self.tabs.setEnabled(False)
        self.status.setText("正在处理…")
        self.task = Task(work, self)

        def success(value):
            self.status.setText("完成")
            done(value)

        def finished():
            self.tabs.setEnabled(True)
            self.task.deleteLater()
            self.task = None

        self.task.result.connect(success)
        self.task.failure.connect(self.status.setText)
        self.task.finished.connect(finished)
        self.task.start()

    def import_pairs(self):
        left, right = self.left.text(), self.right.text()

        def work():
            data = core.pairs(left, right)
            return data, [core.read(p) for p in data[0]]

        def done(value):
            self.data, sample = value
            self.mono = self.model = self.output = None
            self.pending_mono = None
            self.accept_mono.setEnabled(False)
            self.load_mono_results()
            self.mono_table.hide()
            self.stereo_table.hide()
            self.reset_rect_browser()
            for label in (self.mono_info, self.mono_preview, self.rect_preview, self.depth_preview):
                label.clear()
            self.pair_index = 0
            self.show_import_pair(sample)
            self.status.setText(f"已导入 {len(self.data)} 对。下一步打开「单目标定」。")

        self.run(work, done)

    def browse_pair(self, offset):
        index = self.pair_index + offset
        if self.data is None or not 0 <= index < len(self.data):
            return
        try:
            images = [core.read(path) for path in self.data[index]]
        except (OSError, ValueError, cv.error) as error:
            self.status.setText(str(error))
            return
        self.pair_index = index
        self.show_import_pair(images)

    def show_import_pair(self, images):
        paths = self.data[self.pair_index]
        width = max(160, (self.width() - 100) // 2)
        for side, title, view, path, image in zip(
            ("Left", "Right"), self.import_titles, self.import_views, paths, images
        ):
            title.setText(f"{side} · {path.name}")
            self.show_image(view, image, 310, width)
        self.pair_position.setText(f"编号 {paths[0].stem} · {self.pair_index + 1} / {len(self.data)}")
        self.previous_pair.setEnabled(self.pair_index > 0)
        self.next_pair.setEnabled(self.pair_index + 1 < len(self.data))

    def calibrate_mono(self):
        if self.data is None:
            self.status.setText("请先导入校准图对。")
            return
        pattern, square = (self.cols.value(), self.rows.value()), self.square.value()

        def done(value):
            self.mono = None
            self.pending_mono = value
            self.result_pattern = pattern
            self.model = self.output = None
            self.stereo_table.hide()
            self.reset_rect_browser()
            for label in (self.rect_preview, self.depth_preview):
                label.clear()
            self.mono_info.clear()
            labels = ("使用图像", "重投影 RMS（px）", "焦距 fx（px）", "焦距 fy（px）",
                      "主点 cx（px）", "主点 cy（px）", "径向 k1", "径向 k2",
                      "径向 k3", "切向 p1", "切向 p2")
            columns = []
            for rms, k, d, points, _ in value[2]:
                focal_and_center = (k[0, 0], k[1, 1], k[0, 2], k[1, 2])
                coefficients = d.ravel()[[0, 1, 4, 2, 3]]
                columns.append([f"{len(points)} / {len(self.data)}", f"{rms:.3f}",
                                *(f"{v:.2f}" for v in focal_and_center),
                                *(f"{v:+.5f}" for v in coefficients)])
            self.fill_results(self.mono_table, list(zip(labels, *columns)))
            missing = [
                (side, index, pair[side].name)
                for side in (0, 1) for index, pair in enumerate(self.data)
                if pair[side].stem not in value[2][side][3]
            ]
            self.load_mono_results()
            if missing:
                side, index, _ = missing[0]
                self.result_eye.setCurrentIndex(side)
                self.result_photo.setCurrentIndex(index)
                summary = "、".join(f"{('Left', 'Right')[side]} {name}" for side, _, name in missing)
                self.mono_info.setText(f"待检查：{summary}")
                self.status.setText("有照片未检出。请查看标记的原图，再确认是否使用其余照片。")
                self.accept_mono.setEnabled(True)
            else:
                self.confirm_mono()

        self.run(lambda: core.mono(self.data, pattern, square), done)

    def confirm_mono(self):
        if self.pending_mono is None:
            return
        self.mono, self.pending_mono = self.pending_mono, None
        self.accept_mono.setEnabled(False)
        self.status.setText("单目标定结果已确认，可以进行双目标定。")

    def load_mono_results(self):
        result = self.pending_mono or self.mono
        ready = result is not None
        self.result_eye.setEnabled(ready)
        self.result_photo.setEnabled(ready)
        self.result_photo.blockSignals(True)
        self.result_photo.clear()
        if ready:
            eye = self.result_eye.currentIndex()
            corners = result[2][eye][3]
            for pair in self.data:
                path = pair[eye]
                status = "已标定" if path.stem in corners else "未检出"
                self.result_photo.addItem(f"{path.name} · {status}", path)
        self.result_photo.blockSignals(False)
        self.show_mono_result()

    def show_mono_result(self):
        path = self.result_photo.currentData()
        result = self.pending_mono or self.mono
        if result is None or path is None:
            self.result_info.clear()
            self.mono_preview.clear()
            return
        side = self.result_eye.currentIndex()
        _, _, _, corners, diagnostics = result[2][side]
        try:
            image = core.read(path)
        except (OSError, ValueError, cv.error) as error:
            self.mono_preview.clear()
            self.result_info.setText(str(error))
            return
        if path.stem in corners:
            measured = corners[path.stem]
            projected, rms = diagnostics[path.stem]
            cv.drawChessboardCorners(image, self.result_pattern, measured, True)
            for x, y in np.rint(projected.reshape(-1, 2)).astype(int):
                cv.drawMarker(image, (int(x), int(y)), (255, 255, 255), markerSize=10)
            self.result_info.setText(
                f"{path.name} · {len(measured)} 个角点 · 单图 RMS {rms:.3f} px"
                "\n彩色点为检测位置，白色十字为模型预测位置。"
            )
        else:
            self.result_info.setText(f"{path.name} · 未检出完整棋盘格 · 未用于拟合")
        self.show_image(self.mono_preview, image, 300, max(280, self.width() * 53 // 100))

    def calibrate_stereo(self):
        if self.mono is None:
            self.status.setText("请先在单目标定页检查漏检图并确认结果。"
                                if self.pending_mono is not None else "请先完成单目标定。")
            return

        def done(model):
            self.model = model
            self.output = None
            self.depth_preview.clear()
            m = self.model
            rotation_vector, _ = cv.Rodrigues(m["r"])
            rotation_angle = np.degrees(np.linalg.norm(rotation_vector))
            self.fill_results(self.stereo_table, [
                ("使用图对", str(m["count"])),
                ("联合重投影 RMS（px）", f"{m['rms']:.3f}"),
                ("基线长度（mm）", f"{np.linalg.norm(m['t']):.2f}"),
                ("相对旋转角（°）", f"{rotation_angle:.3f}"),
                ("标定图校正后纵差 P95（px）", f"{m['vertical']:.3f}"),
                ("平移 Tx, Ty, Tz（mm）", ", ".join(f"{v:+.3f}" for v in m["t"].ravel())),
            ])
            self.rect_pair.blockSignals(True)
            self.rect_pair.clear()
            for index, (left, _) in enumerate(self.data, start=1):
                self.rect_pair.addItem(f"编号 {left.stem} · {index} / {len(self.data)}")
            self.rect_mode.setCurrentIndex(0)
            self.rect_pair.blockSignals(False)
            self.rect_pair.setEnabled(True)
            self.rect_mode.setEnabled(True)
            self.show_rect_pair()

        self.run(lambda: core.stereo(self.mono), done)

    def reset_rect_browser(self):
        self.rect_pair.clear()
        self.rect_caption.clear()
        for widget in (self.previous_rect, self.next_rect, self.rect_pair, self.rect_mode):
            widget.setEnabled(False)

    def show_rect_pair(self):
        index = self.rect_pair.currentIndex()
        if self.model is None or index < 0:
            return
        self.previous_rect.setEnabled(index > 0)
        self.next_rect.setEnabled(index + 1 < self.rect_pair.count())
        paths = self.data[index]
        calibrated = self.rect_mode.currentIndex() == 0
        try:
            images = [core.read(path) for path in paths]
            if calibrated:
                images = core.rectify(images, self.model)
            preview = np.hstack(images)
        except (OSError, ValueError, cv.error) as error:
            self.rect_preview.clear()
            self.rect_caption.setText(str(error))
            return
        if calibrated:
            for row in range(80, preview.shape[0], 80):
                cv.line(preview, (0, row), (preview.shape[1]-1, row), (0, 240, 130), 2)
        caption = "绿色参考线用于对照对应点的高度。" if calibrated else "原始画面，尚未去畸变或对齐。"
        self.rect_caption.setText(f"Left · {paths[0].name}    |    Right · {paths[1].name}\n{caption}")
        self.show_image(self.rect_preview, preview, 250)

    def calculate(self):
        if self.model is None:
            self.status.setText("请先完成双目标定。")
            return
        files = self.test_left.text(), self.test_right.text()
        near, far, search = self.near.value(), self.far.value(), self.search.value()
        if bool(files[0]) != bool(files[1]) or near >= far or search % 16 or search >= self.model["size"][0]:
            self.status.setText("请提供完整图对，检查深度范围和视差搜索范围。")
            return

        def work():
            images = core.rectify([core.read(p) for p in (files if files[0] else self.data[0])], self.model)
            return images, core.reconstruct(images, self.model, core.matcher(search), near, far)

        def done(value):
            self.output = value
            self.show_image(self.depth_preview, value[1][-1], 210)
            self.show_cloud()
            self.status.setText(f"有效深度像素 {value[1][3].mean():.1%}，可导出 PLY。")

        self.run(work, done)

    def show_cloud(self):
        if self.output is None:
            self.cloud_preview.clear()
            return
        images, result = self.output
        _, _, xyz, valid, _ = result
        points = xyz[::5, ::5][valid[::5, ::5]]
        colors = images[0][::5, ::5][valid[::5, ::5]]
        canvas = np.full((250, 650, 3), 24, np.uint8)
        if len(points):
            angle = np.deg2rad(self.angle.value())
            x, y, z = (points - np.median(points, axis=0)).T
            horizontal = x*np.cos(angle) + z*np.sin(angle)
            distance = z*np.cos(angle) - x*np.sin(angle)
            scale = min(305/max(abs(horizontal).max(), 1), 115/max(abs(y).max(), 1))
            cols = np.rint(325 + horizontal*scale).astype(int)
            rows = np.rint(125 + y*scale).astype(int)
            for index in np.argsort(distance)[::-1]:
                canvas[rows[index], cols[index]] = colors[index]
        self.show_image(self.cloud_preview, canvas, 150)

    def toggle_live(self):
        if self.live is not None:
            self.live.requestInterruption()
            self.live_button.setEnabled(False)
            return
        if self.model is None:
            self.status.setText("请先完成双目标定。")
            return
        search, near, far = self.search.value(), self.near.value(), self.far.value()
        if search % 16 or search >= self.model["size"][0] or near >= far:
            self.status.setText("请先在「深度与点云」页检查视差搜索和深度范围。")
            return
        self.live = Live(self.live_path.text().strip() or self.device.value(),
                         self.model, search, near, far, self)
        self.output = None
        self.live_preview.clear()
        self.live.failure.connect(self.status.setText)
        self.live.finished.connect(self.live_finished)
        for index in range(4):
            self.tabs.setTabEnabled(index, False)
        self.live_button.setText("停止连续深度")
        self.status.setText("等待拼接画面…")
        self.live_timer.start()
        self.live.start()

    def refresh_live(self):
        latest = self.live.latest
        if latest is not None and latest is not self.output:
            self.output = latest
            self.show_image(self.live_preview, latest[1][-1])
            height, width = latest[1][1].shape
            if self.live.isRunning():
                self.status.setText(f"连续深度 · {width} × {height} · 输出 {self.live.fps:.1f} FPS")

    def live_finished(self):
        self.refresh_live()
        self.live_timer.stop()
        self.live.deleteLater()
        self.live = None
        for index in range(4):
            self.tabs.setTabEnabled(index, True)
        self.live_button.setText("开始连续深度")
        self.live_button.setEnabled(True)
        if self.output is not None:
            self.status.setText("连续深度已结束，可导出最后一帧。")

    def save(self):
        if self.output is None:
            self.status.setText("请先生成深度结果。")
            return
        path = QFileDialog.getExistingDirectory(self, "选择导出父目录")
        if not path:
            return
        folder = Path(path) / f"reconstruction_{uuid4().hex[:8]}"

        def work():
            core.export(folder, *self.output)
            np.savez(folder / "calibration.npz", **{k: v for k, v in self.model.items() if k != "maps"})
            return folder

        self.run(work, lambda value: self.status.setText(f"已导出到 {value}"))

    def closeEvent(self, event):
        if self.task is not None or self.live is not None:
            if self.live is not None:
                self.live.requestInterruption()
            self.status.setText("正在处理。请等待当前步骤完成。")
            event.ignore()
        else:
            super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication([])
    window = App()
    window.show()
    app.exec()
