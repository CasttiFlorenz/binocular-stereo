"""提供步骤导航、图像预览和指标表格等界面组件。"""

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QToolButton,
)


class IgnoreWheel:
    """将滚轮事件交还父级滚动区域，避免误改参数。"""

    def wheelEvent(self, event):
        event.ignore()


class ScrollSafeComboBox(IgnoreWheel, QComboBox):
    """保留点击与键盘选择，禁用控件本身的滚轮切换。"""


class ScrollSafeSpinBox(IgnoreWheel, QSpinBox):
    """保留输入与加减按钮，禁用整数参数的滚轮修改。"""


class ScrollSafeDoubleSpinBox(IgnoreWheel, QDoubleSpinBox):
    """保留输入与加减按钮，禁用小数参数的滚轮修改。"""


class Chevron(QToolButton):
    def __init__(self, step):
        super().__init__()
        self.step = step
        self.setFixedSize(28, 56)
        self.setToolTip("上一对" if step < 0 else "下一对")
        self.setAccessibleName(self.toolTip())
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            color = "#43454b" if self.underMouse() or self.hasFocus() else "#898b91"
            if not self.isEnabled():
                color = "#d3d4d7"
            p.setPen(QPen(QColor(color), 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            x = 14 + 4 * self.step
            for y in (20, 36):
                p.drawLine(28 - x, y, x, 28)


def pager(content, picker):
    layout = QHBoxLayout()
    layout.setSpacing(2)
    prev, nxt = Chevron(-1), Chevron(1)
    layout.addWidget(prev)
    if isinstance(content, QHBoxLayout):
        layout.addLayout(content, 1)
    else:
        layout.addWidget(content, 1)
    layout.addWidget(nxt)
    for button in (prev, nxt):
        button.clicked.connect(
            lambda checked=False, step=button.step: picker.setCurrentIndex(
                picker.currentIndex() + step
            )
        )

    def sync():
        prev.setEnabled(picker.currentIndex() > 0)
        nxt.setEnabled(0 <= picker.currentIndex() < picker.count() - 1)

    picker.currentIndexChanged.connect(sync)
    sync()
    return layout, prev, nxt


class StepNavigation(QListWidget):
    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.count():
            width = self.viewport().width() // self.count()
            for index in range(self.count()):
                self.item(index).setSizeHint(QSize(width, 52))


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
        item = QListWidgetItem(f"{self.count() + 1:02}   {title}")
        item.setData(Qt.ItemDataRole.UserRole, title)
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        item.setSizeHint(QSize(112, 52))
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
        item.setFlags(
            flags | Qt.ItemFlag.ItemIsEnabled if enabled else flags & ~Qt.ItemFlag.ItemIsEnabled
        )

    def tabText(self, index):
        return self.navigation.item(index).data(Qt.ItemDataRole.UserRole)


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
        with QPainter(self) as p:
            p.fillRect(self.rect(), QColor("#e9eaed"))
        pixmap = self.pixmap()
        if pixmap is None or pixmap.isNull():
            super().paintEvent(event)
            return
        area = self.contentsRect()
        target = pixmap.size()
        target.scale(area.size(), Qt.AspectRatioMode.KeepAspectRatio)
        if target.isEmpty():
            return
        frame = pixmap.scaled(
            target, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        painter = QPainter(self)
        x = area.center().x() - frame.width() // 2
        y = area.center().y() - frame.height() // 2
        painter.drawPixmap(x, y, frame)
        if self.annotation:
            width = painter.fontMetrics().horizontalAdvance(self.annotation) + 16
            height = painter.fontMetrics().height() + 8
            left = x + max(0, frame.width() - width - 8)
            painter.fillRect(left, y + 8, width, height, QColor(0, 0, 0, 180))
            painter.setPen(QColor("white"))
            painter.drawText(left + 8, y + 12 + painter.fontMetrics().ascent(), self.annotation)
