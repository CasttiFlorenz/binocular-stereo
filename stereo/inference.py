"""Route disparity requests through a common interface for local and remote inference."""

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
            raise ValueError("Unknown stereo algorithm.")
        if location not in ("local", "remote"):
            raise ValueError("Choose local or remote inference.")
        self.engine.close()
        self.algorithm = algorithm
        if algorithm == "sgbm":
            if location != "local":
                raise ValueError(
                    "SGBM runs on the local CPU. Remote inference requires Fast-FoundationStereo."
                )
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
