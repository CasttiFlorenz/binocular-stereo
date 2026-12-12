"""Background calibration jobs and continuous camera processing."""

from time import monotonic

import cv2 as cv
import numpy as np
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

    def __init__(self, source, model, search, near, far, parent, *, depth_enabled=True):
        super().__init__(parent)
        self.source = source
        self.model = model
        self.settings = search, near, far
        self.latest = None
        self.raw_pair = None
        self.depth_enabled = depth_enabled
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
                camera.set(cv.CAP_PROP_FPS, 30)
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
                    if isinstance(self.source, int) or self.raw_pair is None:
                        raise ValueError("没有读到拼接画面。")
                    break
                width, height = self.model["size"]
                if frame.shape[:2] != (height, width * 2):
                    raise ValueError(f"实际输入 {frame.shape[1]}×{frame.shape[0]}，需要 {width*2}×{height} 左右拼接画面。")
                pair = frame[:, :width].copy(), frame[:, width:].copy()
                self.raw_pair = pair
                if not self.depth_enabled:
                    start, count = monotonic(), 0
                    self.fps = 0.0
                    continue
                images = core.rectify(pair, self.model)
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
