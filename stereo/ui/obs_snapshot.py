"""Fetch one full-resolution camera-source image from local OBS Studio."""

import base64
import hashlib
import json

import cv2 as cv
import numpy as np
from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtWebSockets import QWebSocket


def source_pair(data):
    prefix, separator, payload = data.partition(",")
    if not separator or prefix != "data:image/png;base64":
        raise ValueError("OBS 未返回 PNG 来源截图。")
    frame = cv.imdecode(np.frombuffer(base64.b64decode(payload, validate=True), np.uint8), cv.IMREAD_COLOR)
    if frame is None:
        raise ValueError("无法解码 OBS 来源截图。")
    height, width = frame.shape[:2]
    if width % 2 or width < 2 * height:
        raise ValueError(f"OBS 来源输出 {width}×{height}。请选择未裁剪、左右并排的原始采集来源。")
    return frame[:, :width//2].copy(), frame[:, width//2:].copy()


class ObsSnapshot(QObject):
    captured = Signal(object)
    failed = Signal(str)

    def __init__(self, source, port, password, parent):
        super().__init__(parent)
        self.source, self.port, self.password = source, port, password
        self.socket = QWebSocket(parent=self)
        self.socket.textMessageReceived.connect(self.receive)
        self.socket.errorOccurred.connect(self.socket_error)
        self.socket.disconnected.connect(self.disconnected)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(lambda: self.finish(error="OBS 响应超时。请确认来源正在预览。"))
        self.done = False

    def start(self):
        self.timer.start(6000)
        self.socket.open(QUrl(f"ws://127.0.0.1:{self.port}"))

    def send(self, op, data):
        self.socket.sendTextMessage(json.dumps({"op": op, "d": data}))

    def receive(self, message):
        try:
            packet = json.loads(message)
            op, data = packet["op"], packet["d"]
            if op == 0:
                identify = {"rpcVersion": 1, "eventSubscriptions": 0}
                if challenge := data.get("authentication"):
                    secret = base64.b64encode(hashlib.sha256(
                        (self.password + challenge["salt"]).encode()).digest()).decode()
                    identify["authentication"] = base64.b64encode(hashlib.sha256(
                        (secret + challenge["challenge"]).encode()).digest()).decode()
                self.password = ""
                self.send(1, identify)
            elif op == 2:
                self.send(6, {"requestType": "GetSourceScreenshot", "requestId": "capture",
                              "requestData": {"sourceName": self.source, "imageFormat": "png"}})
            elif op == 7 and data.get("requestId") == "capture":
                status = data["requestStatus"]
                if not status["result"]:
                    raise ValueError(status.get("comment") or "OBS 拒绝了来源截图请求。")
                self.finish(pair=source_pair(data["responseData"]["imageData"]))
        except (KeyError, TypeError, ValueError, cv.error) as error:
            self.finish(error=str(error))

    def socket_error(self, _error):
        self.finish(error=f"连接 OBS 失败：{self.socket.errorString()}。请检查 OBS WebSocket 服务和端口。")

    def disconnected(self):
        self.finish(error="OBS 已断开。请确认 WebSocket 密码正确且 OBS 保持开启。")

    def finish(self, *, error=None, pair=None):
        if self.done:
            return
        self.done = True
        self.password = ""
        self.timer.stop()
        self.socket.close()
        if error is None:
            self.captured.emit(pair)
        else:
            self.failed.emit(error)
