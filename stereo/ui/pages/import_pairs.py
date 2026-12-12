"""导入图对 page of the shared desktop window."""

import cv2 as cv
import numpy as np
from PySide6.QtWidgets import QComboBox, QGroupBox, QHBoxLayout, QPushButton, QVBoxLayout
from ... import core
from ..widgets import ImagePreview


class ImportPage:
    def build_import_page(self):
        form, workspace = self.page("导入图对")
        existing = self.root / "assets"
        if not (existing / "left").is_dir() or not (existing / "right").is_dir():
            existing = self.root.parent / "CameraCalibration"
        self.left = self.path_row(form, "左图目录", existing / "left", directory=True)
        self.right = self.path_row(form, "右图目录", existing / "right", directory=True)
        self.button(form, "检查并导入图对", self.import_pairs)
        navigation = QHBoxLayout()
        navigation.setSpacing(8)
        self.previous_pair = QPushButton("← 上一对")
        self.next_pair = QPushButton("下一对 →")
        for button in (self.previous_pair, self.next_pair):
            button.setMinimumWidth(86)
        self.pair_picker = QComboBox()
        self.pair_picker.setPlaceholderText("选择图对")
        self.pair_picker.setAccessibleName("图对文件名")
        self.pair_picker.setEnabled(False)
        self.pair_picker.currentIndexChanged.connect(self.select_import_pair)
        navigation.addWidget(self.previous_pair)
        navigation.addWidget(self.pair_picker, 1)
        navigation.addWidget(self.next_pair)
        workspace.addLayout(navigation)
        self.previous_pair.setEnabled(False)
        self.next_pair.setEnabled(False)
        self.previous_pair.clicked.connect(lambda: self.browse_pair(-1))
        self.next_pair.clicked.connect(lambda: self.browse_pair(1))
        preview_row = QHBoxLayout()
        preview_row.setSpacing(12)
        self.import_views = []
        for side in ("左目", "右目"):
            group = QGroupBox(side)
            column = QVBoxLayout(group)
            view = ImagePreview("等待导入")
            view.expand_viewport(210)
            column.addWidget(view)
            preview_row.addWidget(group, 1)
            self.import_views.append(view)
        workspace.addLayout(preview_row)

    def import_pairs(self):
        left, right = self.left.text(), self.right.text()

        def work():
            data = core.pairs(left, right)
            return data, [core.read(p) for p in data[0]]

        def done(value):
            self.data, sample = value
            self.mono = self.model = self.output = None
            self.capture_completed = False
            self.pending_mono = None
            self.accept_mono.setEnabled(False)
            self.accept_mono.hide()
            self.mono_settings_toggle.setChecked(True)
            self.load_mono_results()
            self.mono_table.hide()
            self.stereo_table.hide()
            self.cloud_preview.clear_cloud()
            self.reset_rect_browser()
            for label in (self.mono_info, self.mono_preview, self.rect_preview, self.depth_preview):
                label.clear()
            self.pair_index = 0
            self.pair_picker.blockSignals(True)
            self.pair_picker.clear()
            self.pair_picker.addItems([left.stem for left, _ in self.data])
            self.pair_picker.blockSignals(False)
            self.pair_picker.setEnabled(True)
            self.show_import_pair(sample)
            self.status.setText(f"已导入 {len(self.data)} 对。下一步打开「单目标定」。")

        self.run(work, done)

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
        self.previous_pair.setEnabled(self.pair_index > 0)
        self.next_pair.setEnabled(self.pair_index + 1 < len(self.data))
