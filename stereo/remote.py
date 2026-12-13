"""通过 HTTP 传输无损图像与视差，连接 SSH 隧道后的远程推理服务。"""

import io
import json
import socket
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np

MAX_BODY = 128 * 1024 * 1024
BACKENDS = ("auto", "compile", "tensorrt", "torch")


def encode_arrays(**arrays):
    stream = io.BytesIO()
    np.savez(stream, **arrays)
    return stream.getvalue()


def decode_arrays(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        return dict(archive)


class RemoteEngine:
    def __init__(self, address, timeout=300):
        parsed = urlsplit(address.strip())
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("服务地址须为 http(s)://主机:端口，不包含账号、查询或片段。")
        if parsed.path not in ("", "/"):
            raise ValueError("服务地址只填写主机和端口，不包含接口路径。")
        self.address = address.strip().rstrip("/")
        self.timeout = float(timeout)
        self.last_info = {}
        self.backend, self.scale = "auto", 1 / 3
        self.response_headers = {}

    def configure(self, backend, scale):
        if backend not in BACKENDS:
            raise ValueError("未知的推理后端。")
        self.backend, self.scale = backend, scale
        self.last_info = {}

    def request(self, path, data=None, timeout=None):
        request = Request(
            self.address + path, data=data, headers={"Content-Type": "application/octet-stream"}
        )
        try:
            with urlopen(request, timeout=timeout or self.timeout) as response:
                self.response_headers = dict(response.headers)
                body = response.read(MAX_BODY + 1)
                if len(body) > MAX_BODY:
                    raise RuntimeError("服务器响应超过大小上限。")
                return body
        except HTTPError as error:
            detail = error.read(4096).decode("utf-8", errors="replace")
            raise RuntimeError(f"远程推理失败（HTTP {error.code}）：{detail}") from None
        except (URLError, TimeoutError, socket.timeout, OSError) as error:
            raise RuntimeError(f"远程连接失败或超时，请检查服务与 SSH 隧道：{error}") from None

    def health(self):
        result = json.loads(self.request("/health", timeout=min(self.timeout, 5)))
        if result.get("protocol") != 1:
            raise ValueError("服务器协议不匹配，请更新两端仓库。")
        return result

    def compute(self, left, right, q, near):
        start = perf_counter()
        data = encode_arrays(
            left=left,
            right=right,
            q=q,
            near=np.array(near),
            scale=np.array(self.scale),
            backend=np.array(self.backend),
            protocol=np.array(1),
        )
        packed = perf_counter()
        response = self.request("/infer", data)
        received = perf_counter()
        result = decode_arrays(response)
        disparity = result["disparity"]
        if (
            disparity.shape != left.shape[:2]
            or disparity.dtype != np.float32
            or not np.isfinite(disparity).all()
        ):
            raise RuntimeError("服务器返回的视差尺寸、类型或数值无效。")
        self.last_info = json.loads(str(result["info"].item()))
        self.last_info["location"] = "remote"
        finished = perf_counter()
        headers = {key.lower(): value for key, value in self.response_headers.items()}
        server_ms = headers.get("x-ffs-server-ms")
        server_ms = float(server_ms) if server_ms is not None else None
        http_ms = (received - packed) * 1000
        self.last_info["remote_timing"] = dict(
            pack_ms=(packed - start) * 1000,
            http_ms=http_ms,
            unpack_ms=(finished - received) * 1000,
            server_total_ms=server_ms,
            transport_residual_ms=max(0.0, http_ms - server_ms) if server_ms is not None else None,
            request_bytes=len(data),
            response_bytes=len(response),
        )
        return disparity

    def close(self):
        pass
