"""提供无需 Qt 或 Open3D 的单 GPU 推理服务，供 SSH 本地转发访问。"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from time import perf_counter

import numpy as np

from .inference_process import InferenceProcess
from .remote import BACKENDS, MAX_BODY, decode_arrays, encode_arrays


class InferenceServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, engine=None):
        super().__init__(address, Handler)
        self.engine = engine or InferenceProcess()
        self.inference_lock = Lock()
        self.configuration = None

    def server_close(self):
        self.engine.close()
        super().server_close()


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, content_type="application/json", server_ms=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if server_ms is not None:
            self.send_header("X-FFS-Server-Ms", f"{server_ms:.3f}")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def error(self, status, message):
        self.reply(status, json.dumps({"error": str(message)}, ensure_ascii=False).encode())

    def do_GET(self):
        if self.path != "/health":
            self.error(404, "接口不存在。")
            return
        self.reply(
            200,
            json.dumps(
                {
                    "protocol": 1,
                    "status": "ready",
                    "backends": BACKENDS,
                    "note": "连接正常不代表权重或 GPU 已验证",
                }
            ).encode(),
        )

    def do_POST(self):
        if self.path != "/infer":
            self.error(404, "接口不存在。")
            return
        try:
            self.connection.settimeout(30)
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise ValueError("请求体大小无效。")
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError("请求体不完整。")
            received_at = perf_counter()
        except (ValueError, OSError) as error:
            self.error(400, error)
            return
        # 先读完有界请求体，避免未读数据导致 TCP 重置吞掉繁忙响应。
        if not self.server.inference_lock.acquire(blocking=False):
            self.error(429, "服务器正在推理，请等待当前请求完成，不会排队积压。")
            return
        try:
            data = decode_arrays(body)
            left, right, q = data["left"], data["right"], data["q"]
            near, scale, backend = (
                float(data["near"].item()),
                float(data["scale"].item()),
                str(data["backend"].item()),
            )
            if int(data["protocol"].item()) != 1:
                raise ValueError("客户端协议不匹配。")
            if (
                left.dtype != np.uint8
                or right.dtype != np.uint8
                or left.shape != right.shape
                or left.ndim != 3
                or left.shape[2] != 3
            ):
                raise ValueError("左右图必须是相同尺寸的 uint8 三通道图像。")
            if (
                not 1 <= left.shape[0] <= 4096
                or not 1 <= left.shape[1] <= 4096
                or q.shape != (4, 4)
                or not np.isfinite(q).all()
            ):
                raise ValueError("图像尺寸或 Q 矩阵无效。")
            if backend not in BACKENDS or scale not in (1 / 3, 0.5, 1) or not 100 <= near < 50000:
                raise ValueError("后端、缩放比例或最近距离无效。")
            configuration = (backend, scale, left.shape, near)
            if configuration != self.server.configuration:
                self.server.engine.configure(backend, scale)
                self.server.configuration = configuration
            compute_start = perf_counter()
            disparity = self.server.engine.compute(left, right, q, near)
            computed_at = perf_counter()
            info = dict(self.server.engine.last_info)
            info["server_timing"] = dict(
                preprocess_ms=(compute_start - received_at) * 1000,
                compute_ms=(computed_at - compute_start) * 1000,
            )
            body = encode_arrays(
                disparity=disparity.astype(np.float32),
                info=np.array(json.dumps(info)),
            )
            self.reply(200, body, "application/octet-stream", (perf_counter() - received_at) * 1000)
        except (ValueError, KeyError, OSError, EOFError) as error:
            self.error(400, error)
        except Exception as error:
            self.server.engine.close()
            self.server.configuration = None
            self.error(500, error)
        finally:
            self.server.inference_lock.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port", type=int, default=8765, help="监听本机回环端口，通过 SSH 隧道访问"
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("端口必须在 1–65535 之间。")
    with InferenceServer(("127.0.0.1", args.port)) as server:
        print(f"推理服务就绪：http://127.0.0.1:{args.port}；首次请求会加载模型。", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
