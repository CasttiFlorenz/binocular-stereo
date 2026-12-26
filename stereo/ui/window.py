"""Assemble the main window and coordinate shared state, tasks, and navigation."""

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLayout,
    QLineEdit,
    QListView,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .pages.depth import DepthPage
from .pages.import_pairs import ImportPage
from .pages.live import LivePage
from .pages.monocular import MonocularPage
from .pages.multiview import ScanPage
from .pages.stereo import StereoPage
from .theme import STYLE, LensMark
from .widgets import ImagePreview, MetricTable, StepNavigation, WorkspacePages
from .workers import Task


class App(ImportPage, MonocularPage, StereoPage, DepthPage, LivePage, ScanPage, QWidget):
    scan_message = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("shell")
        self.setStyleSheet(STYLE)
        self.setWindowTitle("Stereo Calibration and 3D Reconstruction")
        self.resize(1180, 780)
        self.setMinimumSize(760, 520)
        self.task = self.data = self.mono = self.model = self.output = None
        self.live = None
        self.pending_mono = None
        self.capture_completed = False
        self.last_capture = None
        self.last_depth_snapshot = None
        self.depth_settings = (300, 3000)
        self.pair_index = 0
        self.root = Path(__file__).resolve().parents[2]
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 10)
        layout.setSpacing(0)
        bar = QWidget()
        bar.setObjectName("bar")
        header = QHBoxLayout(bar)
        header.setContentsMargins(8, 0, 8, 0)
        header.addWidget(LensMark())
        self.navigation = StepNavigation()
        self.navigation.setAccessibleName("Workflow")
        self.navigation.setFlow(QListView.Flow.LeftToRight)
        self.navigation.setWrapping(False)
        self.navigation.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.navigation.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.navigation.setFixedHeight(52)
        header.addWidget(self.navigation, 1)
        layout.addWidget(bar)
        self.tabs = WorkspacePages(self.navigation)
        layout.addWidget(self.tabs, 1)
        footer = QHBoxLayout()
        footer.setSpacing(8)
        footer.setContentsMargins(16, 0, 12, 0)
        self.status = QLabel("Import stereo pairs to begin.")
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        footer.addWidget(self.status, 1)
        self.previous_step = QPushButton("Back")
        self.next_step = QPushButton("Next")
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
        self.build_scan_pages()
        self.tabs.currentChanged.connect(self.update_step_controls)
        self.sync_workflow()

    def sync_workflow(self):
        imported = bool(self.data)
        monocular = imported and self.mono is not None
        calibrated = monocular and self.model is not None
        # Saved PLY files can be viewed without calibration or a connected camera.
        ready = (True, imported, monocular, calibrated, True, True, True)
        self.navigation.setEnabled(False)
        for index, allowed in enumerate(ready):
            self.tabs.setTabEnabled(
                index, allowed and (self.live is None or index == self.capture_tab)
            )
        self.navigation.setCurrentRow(self.tabs.currentIndex())
        self.navigation.setEnabled(self.task is None)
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

    def page(self, title, sidebar_tail=None):
        tab = QWidget()
        self.tabs.addTab(tab, title)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 10)
        layout.setSpacing(8)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(10)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)
        forms = []
        for name in ("Controls", None):
            panel = QWidget()
            panel.setObjectName("panel" if name else "stage")
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(panel)
            splitter.addWidget(scroll)
            if name is None:
                stage = QVBoxLayout(panel)
                stage.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
                stage.setContentsMargins(12, 12, 12, 12)
                stage.setSpacing(10)
                forms.append(stage)
                continue
            if sidebar_tail is None:
                form = QFormLayout(panel)
            else:
                column = QVBoxLayout(panel)
                column.setContentsMargins(0, 0, 0, 12)
                column.setSpacing(0)
                form = QFormLayout()
                column.addLayout(form)
                column.addWidget(sidebar_tail, 1)
            form.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
            form.setContentsMargins(12, 12, 12, 12)
            form.setVerticalSpacing(8 if name else 10)
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            if name:
                scroll.setMinimumWidth(350)
                scroll.setMaximumWidth(480)
            forms.append(form)
        splitter.setSizes([380, 760])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        return forms

    def path_row(self, form, title, default=""):
        field = QLineEdit(str(default))
        field.setMinimumWidth(0)
        field.setToolTip(field.text())
        field.textChanged.connect(field.setToolTip)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(field, 1)
        button = QPushButton("Browse...")
        button.setMinimumWidth(64)
        row.addWidget(button)
        form.addRow(title, row)

        def browse():
            path = QFileDialog.getExistingDirectory(self, title)
            if path:
                field.setText(path)

        button.clicked.connect(browse)
        return field

    def button(self, form, title, callback):
        button = QPushButton(title)
        if callback not in (self.choose_cloud_pair, self.load_saved_pair):
            button.setObjectName("primary")
        button.setMinimumHeight(30)
        button.clicked.connect(callback)
        form.addRow(button)
        return button

    def text_row(self, form):
        label = QLabel()
        label.setWordWrap(True)
        label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow(label)
        return label

    def result_table(self, headers):
        table = MetricTable(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        header = table.horizontalHeader()
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        table.verticalHeader().hide()
        table.verticalHeader().setMinimumSectionSize(27)
        table.verticalHeader().setDefaultSectionSize(27)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.hide()
        return table

    def fill_results(self, table, rows):
        table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            for column, value in enumerate(row):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                item.setToolTip(value)
                table.setItem(row_index, column, item)
        table.show()
        table.fit_columns()

    def show_image(self, label, image, height_limit=None, width_limit=None):
        # PySide requires contiguous storage even when a row stride is supplied.
        image = np.ascontiguousarray(image)
        h, w = image.shape[:2]
        qt_image = QImage(image.data, w, h, image.strides[0], QImage.Format.Format_BGR888)
        if isinstance(label, ImagePreview):
            label.setPixmap(QPixmap.fromImage(qt_image))
            return
        label.setPixmap(
            QPixmap.fromImage(qt_image).scaled(
                width_limit or max(360, self.width() - 76),
                height_limit or max(220, self.height() - 350),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def run(self, work, done):
        if self.live is not None:
            self.status.setText("Stop live depth first.")
            return
        self.tabs.setEnabled(False)
        self.status.setText("Processing...")
        self.task = Task(work, self)
        self.navigation.setEnabled(False)
        self.update_step_controls()

        def success(value):
            self.status.setText("Done")
            done(value)

        def finished():
            self.tabs.setEnabled(True)
            self.task.deleteLater()
            self.task = None
            self.sync_workflow()

        self.task.result.connect(success)
        self.task.failure.connect(self.inference_failed)
        self.task.finished.connect(finished)
        self.task.start()

    def closeEvent(self, event):
        self.stop_scan_camera()
        if self.scan_quality_task is not None or (
            self.recorder is not None and self.recorder.thread.is_alive()
        ):
            QTimer.singleShot(200, self.close)
            self.status.setText("Saving keyframes or video...")
            event.ignore()
            return
        if self.scan_worker is not None:
            self.scan_worker.finished.connect(self.close)
            self.status.setText("Stopping depth preview...")
            event.ignore()
            return
        if self.task is not None or self.live is not None:
            if self.live is not None:
                self.live.requestInterruption()
            self.status.setText("Wait for the current task to finish.")
            event.ignore()
        else:
            from ..inference import get_engine

            get_engine().close()
            self.cloud_preview.close_viewer()
            self.scan_cloud.close_viewer()
            super().closeEvent(event)
