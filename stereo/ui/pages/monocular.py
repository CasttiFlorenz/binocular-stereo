"""Configure the calibration board and estimate intrinsics for each camera."""

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from ... import core
from ..widgets import ImagePreview, pager


class MonocularPage:
    def build_monocular_page(self):
        form, workspace = self.page("Mono Calibration")
        settings = QGroupBox("Chessboard")
        settings_row = QFormLayout(settings)
        self.cols = QSpinBox()
        self.rows = QSpinBox()
        for field, default in ((self.cols, 9), (self.rows, 6)):
            field.setRange(3, 30)
            field.setValue(default)
        self.square = QDoubleSpinBox()
        self.square.setRange(0.1, 1000)
        self.square.setValue(22.2)
        for text, field in (
            ("Inner columns", self.cols),
            ("Inner rows", self.rows),
            ("Square (mm)", self.square),
        ):
            label = QLabel(text)
            label.setBuddy(field)
            settings_row.addRow(label, field)
        calibrate = QPushButton("Calibrate cameras")
        calibrate.setObjectName("primary")
        calibrate.clicked.connect(self.calibrate_mono)
        settings_row.addRow(calibrate)
        form.addRow(settings)
        for field in (self.cols, self.rows):
            field.setToolTip("Count internal intersections only. Exclude the outer border.")
        self.square.setToolTip("Measure one printed square.")

        summary = QGroupBox("Calibration")
        summary_layout = QVBoxLayout(summary)
        self.mono_info = QLabel()
        self.mono_info.hide()
        self.mono_info.setWordWrap(True)
        self.mono_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        summary_layout.addWidget(self.mono_info)
        self.mono_table = self.result_table(("Parameter", "Left", "Right"))
        summary_layout.addWidget(self.mono_table)
        self.clear_mono_table()
        summary_layout.addStretch()
        form.addRow(summary)
        details = QGroupBox("Inspect images")
        details_layout = QVBoxLayout(details)
        results = QHBoxLayout()
        self.result_eye = QComboBox()
        self.result_eye.addItems(["Left camera", "Right camera"])
        self.result_photo = QComboBox()
        self.result_eye.setEnabled(False)
        self.result_photo.setEnabled(False)
        results.addWidget(self.result_eye)
        results.addWidget(self.result_photo, 1)
        details_layout.addLayout(results)
        self.mono_preview = ImagePreview("Calibrate to view corners")
        self.mono_preview.expand_viewport(240)
        row, self.previous_mono, self.next_mono = pager(self.mono_preview, self.result_photo)
        details_layout.addLayout(row, 1)
        workspace.addWidget(details, 1)
        self.accept_mono = QPushButton("Use detected images")
        self.accept_mono.setEnabled(False)
        self.accept_mono.clicked.connect(self.confirm_mono)
        self.accept_mono.hide()
        summary_layout.insertWidget(1, self.accept_mono)
        self.result_eye.currentIndexChanged.connect(self.load_mono_results)
        self.result_photo.currentIndexChanged.connect(self.show_mono_result)

    mono_labels = (
        "Images used",
        "RMS (px)",
        "fx (px)",
        "fy (px)",
        "cx (px)",
        "cy (px)",
        "Radial k1",
        "Radial k2",
        "Radial k3",
        "Tangential p1",
        "Tangential p2",
    )

    def clear_mono_table(self):
        self.fill_results(self.mono_table, [(name, "", "") for name in self.mono_labels])

    def calibrate_mono(self):
        if self.data is None:
            self.status.setText("Import calibration pairs first.")
            return
        pattern, square = (self.cols.value(), self.rows.value()), self.square.value()

        def done(value):
            self.mono = None
            self.pending_mono = value
            self.accept_mono.hide()
            self.result_pattern = pattern
            self.model = self.output = None
            self.capture_completed = False
            self.last_capture = None
            self.stereo_table.hide()
            self.clear_cloud_result()
            self.reset_rect_browser()
            self.rect_preview.clear()
            self.mono_info.clear()
            self.mono_info.hide()
            columns = []
            for rms, k, d, points, _ in value[2]:
                focal_and_center = (k[0, 0], k[1, 1], k[0, 2], k[1, 2])
                coefficients = d.ravel()[[0, 1, 4, 2, 3]]
                columns.append(
                    [
                        f"{len(points)} / {len(self.data)}",
                        f"{rms:.3f}",
                        *(f"{v:.2f}" for v in focal_and_center),
                        *(f"{v:+.5f}" for v in coefficients),
                    ]
                )
            self.fill_results(self.mono_table, list(zip(self.mono_labels, *columns)))
            missing = [
                (side, index, pair[side].name)
                for side in (0, 1)
                for index, pair in enumerate(self.data)
                if pair[side].stem not in value[2][side][3]
            ]
            self.load_mono_results()
            if missing:
                side, index, _ = missing[0]
                self.result_eye.setCurrentIndex(side)
                self.result_photo.setCurrentIndex(index)
                summary = ", ".join(
                    f"{('Left', 'Right')[side]} {name}" for side, _, name in missing
                )
                self.mono_info.show()
                self.mono_info.setText(f"Review required: {summary}")
                self.status.setText(
                    "Some boards were missed. Review the flagged images before accepting the remaining ones."
                )
                self.accept_mono.setEnabled(True)
                self.accept_mono.show()
            else:
                self.confirm_mono()

        self.run(lambda: core.mono(self.data, pattern, square), done)

    def confirm_mono(self):
        if self.pending_mono is None:
            return
        self.mono, self.pending_mono = self.pending_mono, None
        self.sync_workflow()
        self.accept_mono.setEnabled(False)
        self.accept_mono.hide()
        self.status.setText("Camera intrinsics confirmed. Continue to stereo calibration.")

    def load_mono_results(self):
        result = self.pending_mono or self.mono
        ready = result is not None
        self.result_eye.setEnabled(ready)
        self.result_photo.setEnabled(ready)
        index = max(0, self.result_photo.currentIndex())
        self.result_photo.blockSignals(True)
        self.result_photo.clear()
        if ready:
            eye = self.result_eye.currentIndex()
            corners = result[2][eye][3]
            for pair in self.data:
                path = pair[eye]
                status = "Calibrated" if path.stem in corners else "Not detected"
                self.result_photo.addItem(f"{path.name} ({status})", path)
            self.result_photo.setCurrentIndex(min(index, self.result_photo.count() - 1))
        self.result_photo.blockSignals(False)
        self.show_mono_result()

    def show_mono_result(self):
        index = self.result_photo.currentIndex()
        self.previous_mono.setEnabled(index > 0)
        self.next_mono.setEnabled(0 <= index < self.result_photo.count() - 1)
        path = self.result_photo.currentData()
        result = self.pending_mono or self.mono
        if result is None or path is None:
            self.mono_preview.set_annotation("")
            self.mono_preview.clear()
            return
        side = self.result_eye.currentIndex()
        _, _, _, corners, diagnostics = result[2][side]
        try:
            image = core.read(path)
        except (OSError, ValueError, cv.error) as error:
            self.mono_preview.clear()
            self.status.setText(str(error))
            return
        if path.stem in corners:
            measured = corners[path.stem]
            projected, rms = diagnostics[path.stem]
            cv.drawChessboardCorners(image, self.result_pattern, measured, True)
            for x, y in np.rint(projected.reshape(-1, 2)).astype(int):
                cv.drawMarker(image, (int(x), int(y)), (255, 255, 255), markerSize=10)
            self.mono_preview.set_annotation(f"RMS {rms:.3f} px")
        else:
            self.mono_preview.set_annotation("")
        self.show_image(self.mono_preview, image, 380, max(280, self.width() * 53 // 100))
