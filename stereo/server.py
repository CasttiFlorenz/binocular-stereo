"""Serve single-GPU disparity inference on loopback for SSH port forwarding."""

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
            self.error(404, "Unknown endpoint.")
            return
        self.reply(
            200,
            json.dumps(
                {
                    "protocol": 1,
                    "status": "ready",
                    "backends": BACKENDS,
                    "note": "The health check does not validate the weights or GPU.",
                }
            ).encode(),
        )

    def do_POST(self):
        if self.path != "/infer":
            self.error(404, "Unknown endpoint.")
            return
        try:
            self.connection.settimeout(30)
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise ValueError("Invalid request body size.")
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError("Incomplete request body.")
            received_at = perf_counter()
        except (ValueError, OSError) as error:
            self.error(400, error)
            return
        # Read the bounded body first so a TCP reset cannot hide a busy response.
        if not self.server.inference_lock.acquire(blocking=False):
            self.error(429, "Inference in progress. Retry after the current request finishes.")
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
                raise ValueError("Unsupported protocol version.")
            if (
                left.dtype != np.uint8
                or right.dtype != np.uint8
                or left.shape != right.shape
                or left.ndim != 3
                or left.shape[2] != 3
            ):
                raise ValueError("Expected two equally sized three-channel uint8 images.")
            if (
                not 1 <= left.shape[0] <= 4096
                or not 1 <= left.shape[1] <= 4096
                or q.shape != (4, 4)
                or not np.isfinite(q).all()
            ):
                raise ValueError("Invalid image dimensions or Q matrix.")
            if backend not in BACKENDS or scale not in (1 / 3, 0.5, 1) or not 100 <= near < 50000:
                raise ValueError("Invalid backend, scale, or minimum depth.")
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
    parser.add_argument("--port", type=int, default=8765, help="Loopback port for SSH forwarding")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535.")
    with InferenceServer(("127.0.0.1", args.port)) as server:
        print(
            f"Listening on http://127.0.0.1:{args.port}. The first inference request loads the model.",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
