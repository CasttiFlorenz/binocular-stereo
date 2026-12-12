"""导入图对 page of the shared desktop window."""

import cv2 as cv
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QIcon, QImageReader, QPixmap
from PySide6.QtWidgets import QComboBox, QGroupBox, QHBoxLayout, QListWidget, QVBoxLayout
from ... import core
from ..widgets import ImagePreview, pager


class PairLayout(QHBoxLayout):
    """Use the larger fit for two landscape camera frames."""

    def setGeometry(self, rect):
        wide = rect.width() > 1.65 * rect.height()
        direction = self.Direction.LeftToRight if wide else self.Direction.TopToBottom
        if direction != self.direction():
            self.setDirection(direction)
        super().setGeometry(rect)


class ImportPage:
    def build_import_page(self):
        self.pair_list = QListWidget()
        self.pair_list.setObjectName("pairs")
        self.pair_list.setAccessibleName("图对缩略图")
        self.pair_list.setIconSize(QSize(76, 44))
        self.pair_list.setMinimumHeight(64)
        self.pair_list.currentRowChanged.connect(self.select_import_pair)
        self.pair_list.hide()
        form, workspace = self.page("导入图对", self.pair_list)
        existing = self.root / "assets"
        if not (existing / "left").is_dir() or not (existing / "right").is_dir():
            existing = self.root.parent / "CameraCalibration"
        self.left = self.path_row(form, "左图目录", existing / "left", directory=True)
        self.right = self.path_row(form, "右图目录", existing / "right", directory=True)
        self.button(form, "检查并导入图对", self.import_pairs)
        self.thumb_timer = QTimer(self)
        self.thumb_timer.timeout.connect(self.load_thumbnail)
        self.pair_picker = QComboBox()
        self.pair_picker.setPlaceholderText("选择图对")
        self.pair_picker.setAccessibleName("图对文件名")
        self.pair_picker.setEnabled(False)
        self.pair_picker.currentIndexChanged.connect(self.select_import_pair)
        workspace.addWidget(self.pair_picker)
        preview_row = PairLayout()
        preview_row.setSpacing(12)
        self.import_views = []
        for side in ("左目", "右目"):
            group = QGroupBox(side)
            column = QVBoxLayout(group)
            view = ImagePreview("等待导入")
            view.expand_viewport(85)
            column.addWidget(view)
            preview_row.addWidget(group, 1)
            self.import_views.append(view)
        row, self.previous_pair, self.next_pair = pager(preview_row, self.pair_picker)
        workspace.addLayout(row, 1)

    def import_pairs(self):
        left, right = self.left.text(), self.right.text()

        def work():
            data = core.pairs(left, right)
            return data, [core.read(p) for p in data[0]]

        def done(value):
            self.data, sample = value
            self.mono = self.model = self.output = None
            self.valid_pair = None
            self.mono_info.hide()
            self.capture_completed = False
            self.last_capture = None
            self.pending_mono = None
            self.accept_mono.setEnabled(False)
            self.accept_mono.hide()
            self.load_mono_results()
            self.clear_mono_table()
            self.stereo_table.hide()
            self.clear_cloud_result()
            self.reset_rect_browser()
            for label in (self.mono_info, self.mono_preview, self.rect_preview):
                label.clear()
            self.pair_index = 0
            self.pair_picker.blockSignals(True)
            self.pair_picker.clear()
            self.pair_picker.addItems([left.stem for left, _ in self.data])
            self.pair_picker.blockSignals(False)
            self.pair_picker.setEnabled(True)
            self.pair_list.blockSignals(True)
            self.pair_list.clear()
            self.pair_list.addItems([left.name for left, _ in self.data])
            for index in range(self.pair_list.count()):
                self.pair_list.item(index).setSizeHint(QSize(0, 54))
            self.pair_list.blockSignals(False)
            self.pair_list.show()
            self.thumb_index = 0
            self.thumb_timer.start(30)
            self.show_import_pair(sample)
            self.status.setText(f"已导入 {len(self.data)} 对。下一步打开「单目标定」。")

        self.run(work, done)

    def load_thumbnail(self):
        index = self.thumb_index
        reader = QImageReader(str(self.data[index][0]))
        size = reader.size().scaled(self.pair_list.iconSize(), Qt.AspectRatioMode.KeepAspectRatio)
        reader.setScaledSize(size)
        thumb = reader.read()
        if not thumb.isNull():
            self.pair_list.item(index).setIcon(QIcon(QPixmap.fromImage(thumb)))
        self.thumb_index += 1
        if self.thumb_index >= len(self.data):
            self.thumb_timer.stop()

    def browse_pair(self, offset):
        self.select_import_pair(self.pair_index + offset)

    def select_import_pair(self, index):
        if self.data is None or not 0 <= index < len(self.data):
            return
        try:
            images = [core.read(path) for path in self.data[index]]
        except (OSError, ValueError, cv.error) as error:
            self.status.setText(str(error))
            self.pair_picker.blockSignals(True)
            self.pair_picker.setCurrentIndex(self.pair_index)
            self.sync_pair_list()
            self.pair_picker.blockSignals(False)
            return
        self.pair_index = index
        self.show_import_pair(images)

    def show_import_pair(self, images):
        paths = self.data[self.pair_index]
        width = max(160, (self.width() - 100) // 2)
        for view, path, image in zip(self.import_views, paths, images):
            view.setToolTip(path.name)
            self.show_image(view, image, 310, width)
        self.pair_picker.blockSignals(True)
        self.pair_picker.setCurrentIndex(self.pair_index)
        self.pair_picker.blockSignals(False)
        self.sync_pair_list()
        self.previous_pair.setEnabled(self.pair_index > 0)
        self.next_pair.setEnabled(self.pair_index + 1 < len(self.data))

    def sync_pair_list(self):
        self.pair_list.blockSignals(True)
        self.pair_list.setCurrentRow(self.pair_index)
        self.pair_list.blockSignals(False)
