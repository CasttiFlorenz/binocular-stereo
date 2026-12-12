"""Native Qt navigation and scalable image previews."""

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QLabel, QListWidget, QListWidgetItem, QSizePolicy, QStackedWidget, QTableWidget


class StepNavigation(QListWidget):
    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.count():
            width = self.viewport().width() // self.count()
            for index in range(self.count()):
                self.item(index).setSizeHint(QSize(width, 34))


class MetricTable(QTableWidget):
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_columns()

    def fit_columns(self):
        width = self.viewport().width()
        label_width = int(width * (0.28 if self.columnCount() == 3 else 0.43))
        self.setColumnWidth(0, label_width)
        width -= label_width
        base, remainder = divmod(width, self.columnCount() - 1)
        for column in range(1, self.columnCount()):
            self.setColumnWidth(column, base + int(column <= remainder))


class WorkspacePages(QStackedWidget):
    def __init__(self, navigation):
        super().__init__()
        self.navigation = navigation
        self.navigation.currentRowChanged.connect(self.select)
        self.currentChanged.connect(self.navigation.setCurrentRow)

    def addTab(self, widget, title):
        item = QListWidgetItem(title)
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        item.setSizeHint(QSize(112, 34))
        self.navigation.addItem(item)
        index = self.addWidget(widget)
        if index == 0:
            self.navigation.setCurrentRow(0)
        return index

    def select(self, index):
        if index >= 0 and self.isTabEnabled(index):
            self.setCurrentIndex(index)
        else:
            self.navigation.setCurrentRow(self.currentIndex())

    def isTabEnabled(self, index):
        if not 0 <= index < self.count():
            return False
        item = self.navigation.item(index)
        return item is not None and bool(item.flags() & Qt.ItemFlag.ItemIsEnabled)

    def setTabEnabled(self, index, enabled):
        item = self.navigation.item(index)
        flags = item.flags()
        item.setFlags(flags | Qt.ItemFlag.ItemIsEnabled if enabled else flags & ~Qt.ItemFlag.ItemIsEnabled)

    def tabText(self, index):
        return self.navigation.item(index).text()


class ImagePreview(QLabel):
    def __init__(self, text=""):
        super().__init__(text)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(140)
        self.annotation = ""

    def set_annotation(self, text):
        self.annotation = text
        self.update()

    def expand_viewport(self, minimum=180):
        self.setMaximumHeight(16777215)
        self.setMinimumHeight(minimum)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)

    def paintEvent(self, event):
        pixmap = self.pixmap()
        if pixmap is None or pixmap.isNull():
            super().paintEvent(event)
            return
        area = self.contentsRect()
        target = pixmap.size()
        target.scale(area.size(), Qt.AspectRatioMode.KeepAspectRatio)
        if target.isEmpty():
            return
        frame = pixmap.scaled(target, Qt.AspectRatioMode.KeepAspectRatio,
                              Qt.TransformationMode.SmoothTransformation)
        painter = QPainter(self)
        x = area.center().x() - frame.width() // 2
        y = area.center().y() - frame.height() // 2
        painter.drawPixmap(x, y, frame)
        if self.annotation:
            from PySide6.QtGui import QColor
            width = painter.fontMetrics().horizontalAdvance(self.annotation) + 16
            height = painter.fontMetrics().height() + 8
            left = x + max(0, frame.width() - width - 8)
            painter.fillRect(left, y + 8, width, height, QColor(0, 0, 0, 180))
            painter.setPen(QColor("white"))
            painter.drawText(left + 8, y + 12 + painter.fontMetrics().ascent(), self.annotation)
