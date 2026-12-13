"""统一选择本机或远程推理，保持深度重建接口一致。"""

from .inference_process import get_engine as get_local_engine
from .remote import RemoteEngine
from .sgbm import OpenCVStereo


class InferenceRouter:
    def __init__(self):
        self.engine = get_local_engine()

    @property
    def last_info(self):
        return self.engine.last_info

    def configure(
        self,
        backend,
        scale,
        *,
        location="local",
        address="http://127.0.0.1:8765",
        timeout=300,
        algorithm="ffs",
    ):
        if algorithm not in ("ffs", "sgbm"):
            raise ValueError("未知的深度算法。")
        if location not in ("local", "remote"):
            raise ValueError("推理位置必须为本机或远程服务器。")
        self.engine.close()
        self.algorithm = algorithm
        if algorithm == "sgbm":
            if location != "local":
                raise ValueError("SGBM 使用本机 CPU；远程服务仅支持 Fast-FoundationStereo。")
            self.engine = OpenCVStereo(scale=scale)
            return
        self.engine = RemoteEngine(address, timeout) if location == "remote" else get_local_engine()
        self.engine.configure(backend, scale)

    def compute(self, left, right, q, near):
        return self.engine.compute(left, right, q, near)

    def close(self):
        self.engine.close()


_engine = InferenceRouter()


def get_engine():
    return _engine
