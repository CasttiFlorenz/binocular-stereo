"""Isolate GPU inference in a worker process that can restart after failure."""

import atexit
import multiprocessing as mp
from threading import Lock


def _serve(connection, backend, scale):
    from .fast_stereo import FastStereoEngine

    engine = FastStereoEngine()
    engine.backend, engine.scale = backend, scale
    try:
        while True:
            payload = connection.recv()
            if payload is None:
                return
            try:
                disparity = engine.compute(*payload)
                connection.send(("ok", disparity, engine.last_info))
            except Exception as error:
                # Exiting releases the CUDA context, compiled graphs, and tensors held by the traceback.
                connection.send(("error", str(error)))
                return
    except (EOFError, BrokenPipeError):
        pass
    finally:
        connection.close()


class InferenceProcess:
    def __init__(self, target=_serve):
        self.target = target
        self.process = self.connection = None
        self.backend, self.scale = "auto", 1 / 3
        self.last_info = {}
        self.lock = Lock()

    def configure(self, backend, scale):
        if backend not in {"auto", "torch", "compile", "tensorrt"}:
            raise ValueError("Unknown inference backend.")
        with self.lock:
            self.close()
            self.backend, self.scale = backend, scale
            self.last_info = {}

    def close(self):
        process, self.process = self.process, None
        connection, self.connection = self.connection, None
        if process is not None:
            if process.is_alive():
                process.terminate()
            process.join(3)
            if process.is_alive():
                process.kill()
                process.join(2)
            process.close()
        if connection is not None:
            connection.close()

    def compute(self, left, right, q, near):
        with self.lock:
            try:
                if self.process is None or not self.process.is_alive():
                    self.close()
                    context = mp.get_context("spawn")
                    self.connection, child = context.Pipe()
                    self.process = context.Process(
                        target=self.target, args=(child, self.backend, self.scale), daemon=True
                    )
                    self.process.start()
                    child.close()
                self.connection.send((left, right, q, near))
                while not self.connection.poll(0.1):
                    if not self.process.is_alive():
                        raise RuntimeError("GPU worker stopped. Adjust the settings and retry.")
                response = self.connection.recv()
                if response[0] != "ok":
                    raise RuntimeError(response[1])
                self.last_info = response[2]
                return response[1]
            except (RuntimeError, EOFError, BrokenPipeError, OSError) as error:
                self.close()
                raise RuntimeError(str(error) or "GPU worker stopped. Reopen the camera.") from None


_engine = InferenceProcess()
atexit.register(_engine.close)


def get_engine():
    return _engine
