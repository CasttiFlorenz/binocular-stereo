"""在后台线程中执行标定任务与连续双目处理。"""

from time import monotonic

from PySide6.QtCore import QThread, Signal

from .. import core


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

    def __init__(
        self,
        model,
        near,
        far,
        parent,
        *,
        depth_enabled=True,
        native,
        scale=1 / 3,
        engine=None,
    ):
        super().__init__(parent)
        self.model = model
        self.settings = near, far
        self.latest = None
        self.latest_preview = None
        self.raw_pair = None
        self.depth_enabled = depth_enabled
        self.right_depth_enabled = True
        self.fps = 0.0
        self.processing_ms = self.latency_ms = 0.0
        self.native = native
        self.scale = scale
        self.engine = engine

    def run(self):
        try:
            width, height = self.model["size"]
            read_frame = self.native.read
            near, far = self.settings
            start, count = monotonic(), 0
            last_frame = start
            while not self.isInterruptionRequested():
                ok, frame = read_frame()
                if not ok:
                    if monotonic() - last_frame < 4:
                        continue
                    raise ValueError(
                        "相机 4 秒内未返回画面，请检查 USB 连接并关闭占用设备的其他程序。"
                    )
                last_frame = monotonic()
                source_timestamp = getattr(self.native, "last_read_timestamp", last_frame)
                if frame.shape[:2] != (height, width * 2):
                    raise ValueError(
                        f"实际输入 {frame.shape[1]}×{frame.shape[0]}，需要 {width * 2}×{height} 左右拼接画面。"
                    )
                pair = frame[:, :width].copy(), frame[:, width:].copy()
                self.raw_pair = pair
                if not self.depth_enabled or self.model is None:
                    start, count = monotonic(), 0
                    self.fps = 0.0
                    continue
                processing_start = monotonic()
                images, working_model = core.prepare_depth(
                    core.rectify(pair, self.model), self.model, self.scale
                )
                show_right = self.right_depth_enabled
                computed = core.reconstruct(
                    images,
                    working_model,
                    near,
                    far,
                    right_preview=show_right,
                    **({"engine": self.engine} if self.engine is not None else {}),
                )
                result, right_color = computed if show_right else (computed, None)
                self.latest = images, result
                self.latest_preview = pair, self.latest, right_color
                self.processing_ms = (monotonic() - processing_start) * 1000
                self.latency_ms = (monotonic() - source_timestamp) * 1000
                count += 1
                elapsed = monotonic() - start
                if elapsed >= 1:
                    self.fps = count / elapsed
                    start, count = monotonic(), 0
        except Exception as error:
            self.failure.emit(str(error))
