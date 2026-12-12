"""Desktop window, shared state and common Qt controls."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView,
    QLabel, QLayout, QLineEdit, QListWidget, QPushButton, QScrollArea, QSpinBox,
    QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .pages.depth import DepthPage
from .pages.import_pairs import ImportPage
from .pages.live import LivePage
from .pages.monocular import MonocularPage
from .pages.stereo import StereoPage
from .workers import Task
from .widgets import ImagePreview, WorkspacePages


class App(ImportPage, MonocularPage, StereoPage, DepthPage, LivePage, QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("双目视觉 · 标定与重建")
        self.resize(1180, 780)
        self.setMinimumSize(760, 520)
        self.task = self.data = self.mono = self.model = self.output = None
        self.live = None
        self.pending_mono = None
        self.pair_index = 0
        self.root = Path(__file__).resolve().parents[2]
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 10)
        body = QHBoxLayout()
        body.setSpacing(14)
        sidebar = QVBoxLayout()
        title = QLabel("双目视觉")
        font = title.font()
        font.setPointSize(font.pointSize() + 5)
        font.setBold(True)
        title.setFont(font)
        self.navigation = QListWidget()
        self.navigation.setAccessibleName("实验步骤")
        self.navigation.setFixedWidth(155)
        self.navigation.setSpacing(4)
        sidebar.addWidget(title)
        sidebar.addWidget(self.navigation, 1)
        body.addLayout(sidebar)
        self.tabs = WorkspacePages(self.navigation)
        body.addWidget(self.tabs, 1)
        layout.addLayout(body, 1)
        footer = QHBoxLayout()
        self.status = QLabel("按顺序完成导入、标定和重建。")
        self.status.setWordWrap(True)
        footer.addWidget(self.status, 1)
        self.previous_step = QPushButton("上一步")
        self.next_step = QPushButton("下一步")
        self.previous_step.clicked.connect(lambda: self.move_step(-1))
        self.next_step.clicked.connect(lambda: self.move_step(1))
        footer.addWidget(self.previous_step)
        footer.addWidget(self.next_step)
        layout.addLayout(footer)

        self.build_import_page()
        self.build_monocular_page()
        self.build_stereo_page()
        self.build_live_page()
        self.build_depth_page()
        self.tabs.currentChanged.connect(self.update_step_controls)
        self.update_step_controls()

    def move_step(self, offset):
        target = self.tabs.currentIndex() + offset
        if self.task is None and self.tabs.isTabEnabled(target):
            self.tabs.setCurrentIndex(target)

    def update_step_controls(self):
        index = self.tabs.currentIndex()
        ready = self.task is None
        self.previous_step.setEnabled(ready and index > 0 and self.tabs.isTabEnabled(index - 1))
        self.next_step.setEnabled(ready and self.tabs.isTabEnabled(index + 1))

    def page(self, title, hint):
        tab = QWidget()
        self.tabs.addTab(tab, title)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 6, 8, 4)
        layout.setSpacing(10)
        heading = QLabel(title)
        font = heading.font()
        font.setPointSize(font.pointSize() + 6)
        font.setBold(True)
        heading.setFont(font)
        layout.addWidget(heading)
        description = QLabel(hint)
        description.setWordWrap(True)
        layout.addWidget(description)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)
        forms = []
        for name in ("操作与设置", None):
            panel = QWidget()
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(panel)
            splitter.addWidget(scroll)
            form = QFormLayout(panel)
            form.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
            form.setContentsMargins(12, 12, 12, 12)
            form.setVerticalSpacing(10)
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            if name:
                legend = QLabel(name)
                font = legend.font()
                font.setBold(True)
                legend.setFont(font)
                form.addRow(legend)
                scroll.setMinimumWidth(218)
            forms.append(form)
        splitter.setSizes([300, 700])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        return forms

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
        label = ImagePreview()
        form.addRow(label)
        return label

    def show_image(self, label, image, height_limit=None, width_limit=None):
        h, w = image.shape[:2]
        qt_image = QImage(image.data, w, h, image.strides[0], QImage.Format.Format_BGR888)
        if isinstance(label, ImagePreview):
            label.setFixedHeight(height_limit or 250)
            label.setPixmap(QPixmap.fromImage(qt_image))
            return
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
        self.navigation.setEnabled(False)
        self.update_step_controls()

        def success(value):
            self.status.setText("完成")
            done(value)

        def finished():
            self.tabs.setEnabled(True)
            self.task.deleteLater()
            self.task = None
            self.navigation.setEnabled(True)
            self.update_step_controls()

        self.task.result.connect(success)
        self.task.failure.connect(self.status.setText)
        self.task.finished.connect(finished)
        self.task.start()

    def closeEvent(self, event):
        if self.task is not None or self.live is not None:
            if self.live is not None:
                self.live.requestInterruption()
            self.status.setText("正在处理。请等待当前步骤完成。")
            event.ignore()
        else:
            super().closeEvent(event)
