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

    def __init__(self, source, model, search, near, far, parent, *, depth_enabled=True, native=None):
        super().__init__(parent)
        self.source = source
        self.model = model
        self.settings = search, near, far
        self.latest = None
        self.latest_preview = None
        self.raw_pair = None
        self.depth_enabled = depth_enabled
        self.right_depth_enabled = True
        self.fps = 0.0
        self.native = native

    def run(self):
        camera = None
        try:
            width, height = self.model["size"] if self.model is not None else (1920, 1080)
            if self.native is not None:
                read_frame = self.native.read
            else:
                camera = cv.VideoCapture()
                read_frame = camera.read
            if camera is not None and isinstance(self.source, int):
                camera.open(self.source, cv.CAP_DSHOW)
                camera.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))
                camera.set(cv.CAP_PROP_FRAME_WIDTH, width * 2)
                camera.set(cv.CAP_PROP_FRAME_HEIGHT, height)
                camera.set(cv.CAP_PROP_FPS, 30)
            elif camera is not None:
                camera.open(self.source)
            if camera is not None and not camera.isOpened():
                raise ValueError("无法打开输入。请检查设备编号、录像路径，并关闭占用相机的软件。")
            search, near, far = self.settings
            # Sample rectification maps at pixel centers on the preview grid.
            scale = 3 if width % 3 == height % 3 == 0 else 2
            transform = np.diag([scale, scale, scale, 1.0])
            transform[:2, 3] = (scale-1)/2
            preview_model = None if self.model is None else dict(self.model, q=self.model["q"] @ transform)
            preview_search = ((search-1) // (scale*16) + 1) * 16
            if preview_model is not None and scale == 3:
                preview_model['maps'] = [tuple(m[1::3, 1::3].copy() for m in maps)
                                         for maps in self.model['maps']]
            if preview_model is not None and preview_search >= width // scale:
                raise ValueError("实时视差搜索范围过大，请减小搜索范围。")
            engine = core.matcher(preview_search) if preview_model is not None else None
            reverse_engine = (core.matcher(preview_search, minimum=1-preview_search)
                              if preview_model is not None else None)
            start, count = monotonic(), 0
            last_frame = start
            while not self.isInterruptionRequested():
                ok, frame = read_frame()
                if not ok:
                    if self.native is not None and monotonic() - last_frame < 4:
                        continue
                    if self.native is not None:
                        raise ValueError("同步模组 4 秒内未返回画面，请关闭 OBS 后重插 USB 再试。")
                    if isinstance(self.source, int) or self.raw_pair is None:
                        raise ValueError("没有读到拼接画面。")
                    break
                last_frame = monotonic()
                if frame.shape[:2] != (height, width * 2):
                    raise ValueError(f"实际输入 {frame.shape[1]}×{frame.shape[0]}，需要 {width*2}×{height} 左右拼接画面。")
                pair = frame[:, :width].copy(), frame[:, width:].copy()
                self.raw_pair = pair
                if not self.depth_enabled or preview_model is None:
                    start, count = monotonic(), 0
                    self.fps = 0.0
                    continue
                images = core.rectify(pair, preview_model)
                if scale == 2:
                    images = [cv.resize(image, (width//2, height//2), interpolation=cv.INTER_AREA)
                              for image in images]
                show_right = self.right_depth_enabled
                computed = core.reconstruct(
                    images, preview_model, engine, near, far,
                    reverse_engine=reverse_engine, right_preview=show_right,
                )
                result, right_color = computed if show_right else (computed, None)
                self.latest = images, result
                self.latest_preview = pair, self.latest, right_color
                count += 1
                elapsed = monotonic() - start
                if elapsed >= 1:
                    self.fps = count / elapsed
                    start, count = monotonic(), 0
        except Exception as error:
            self.failure.emit(str(error))
        finally:
            if camera is not None:
                camera.release()
