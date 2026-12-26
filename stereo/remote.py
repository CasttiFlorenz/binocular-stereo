"""Exchange lossless stereo arrays and disparity maps over an HTTP connection."""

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
            raise ValueError(
                "Use http(s)://host:port without credentials, query parameters, or fragments."
            )
        if parsed.path not in ("", "/"):
            raise ValueError("Enter the server URL without an endpoint path.")
        self.address = address.strip().rstrip("/")
        self.timeout = float(timeout)
        self.last_info = {}
        self.backend, self.scale = "auto", 1 / 3
        self.response_headers = {}

    def configure(self, backend, scale):
        if backend not in BACKENDS:
            raise ValueError("Unknown inference backend.")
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
                    raise RuntimeError("Server response exceeds the size limit.")
                return body
        except HTTPError as error:
            detail = error.read(4096).decode("utf-8", errors="replace")
            raise RuntimeError(f"Remote inference failed (HTTP {error.code}): {detail}") from None
        except (URLError, TimeoutError, socket.timeout, OSError) as error:
            raise RuntimeError(
                f"Connection failed or timed out. Check the service and SSH tunnel. {error}"
            ) from None

    def health(self):
        result = json.loads(self.request("/health", timeout=min(self.timeout, 5)))
        if result.get("protocol") != 1:
            raise ValueError("Protocol mismatch. Update both the client and server.")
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
            raise RuntimeError("The server returned invalid disparity dimensions, type, or values.")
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
