"""Capture side-by-side frames from a USB stereo camera using Qt."""

from queue import Empty, Full, Queue
from time import monotonic

import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage
from PySide6.QtMultimedia import (
    QCamera,
    QMediaCaptureSession,
    QMediaDevices,
    QVideoFrameFormat,
    QVideoSink,
)


def stereo_device(devices):
    matches = [device for device in devices if b"vid_1bcf&pid_0b15" in bytes(device.id()).lower()]
    if matches:
        return matches[0]
    named = [device for device in devices if device.description().strip().lower() == "usb camera"]
    return named[0] if len(named) == 1 else None


class NativeCamera(QObject):
    failed = Signal(str)
    frame_ready = Signal(object, float)

    def __init__(self, device, size, parent=None):
        super().__init__(parent)
        self.frames = Queue(maxsize=1)
        self.latest = None
        self.last_read_timestamp = 0.0
        self.size = size
        self.camera = QCamera(device, self)
        self.session = QMediaCaptureSession(self)
        self.sink = QVideoSink(self)
        self.session.setCamera(self.camera)
        self.session.setVideoSink(self.sink)
        self.sink.videoFrameChanged.connect(self.receive)
        self.camera.errorOccurred.connect(lambda _, message: self.failed.emit(message))
        modes = [
            mode
            for mode in device.videoFormats()
            if (mode.resolution().width(), mode.resolution().height()) == size
        ]
        if not modes:
            raise ValueError(
                f"Windows cannot provide {size[0]} x {size[1]} video. Close other camera apps."
            )
        jpeg = QVideoFrameFormat.PixelFormat.Format_Jpeg
        mode = max(
            modes,
            key=lambda item: (
                item.minFrameRate() <= 30 <= item.maxFrameRate(),
                item.pixelFormat() == jpeg,
                item.maxFrameRate(),
            ),
        )
        self.camera.setCameraFormat(mode)

    def start(self):
        self.camera.start()

    def stop(self):
        self.camera.stop()
        self.session.setCamera(None)
        self.session.setVideoSink(None)
        self.latest = None

    def receive(self, frame):
        timestamp = monotonic()
        image = frame.toImage().convertToFormat(QImage.Format.Format_BGR888)
        if image.isNull():
            return
        height, width = image.height(), image.width()
        pixels = np.frombuffer(image.constBits(), np.uint8).reshape(height, image.bytesPerLine())
        bgr = pixels[:, : width * 3].reshape(height, width, 3).copy()
        self.latest = bgr, timestamp
        self.frame_ready.emit(bgr, timestamp)
        try:
            self.frames.put_nowait((bgr, timestamp))
        except Full:
            try:
                self.frames.get_nowait()
            except Empty:
                pass
            self.frames.put_nowait((bgr, timestamp))

    def read(self):
        try:
            frame, self.last_read_timestamp = self.frames.get(timeout=0.25)
            return True, frame
        except Empty:
            return False, None


def open_stereo_module(size, parent=None):
    device = stereo_device(QMediaDevices.videoInputs())
    if device is None:
        raise ValueError(
            "USB Camera (1BCF:0B15) not found. Check the USB cable and close other camera apps."
        )
    return NativeCamera(device, size, parent)
