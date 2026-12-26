"""Run calibration and continuous stereo processing outside the GUI thread."""

from time import monotonic

from PySide6.QtCore import QThread, Signal

from .. import core


class TimedInference:
    """Measure one inference call and retain the backend details for the same frame."""

    def __init__(self, engine):
        self.engine = engine
        self.elapsed_ms = 0.0
        self.info = {}

    def compute(self, *args):
        start = monotonic()
        result = self.engine.compute(*args)
        self.elapsed_ms = (monotonic() - start) * 1000
        self.info = dict(self.engine.last_info)
        return result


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
    """Process the latest stereo pair and keep its raw images, depth, and timings together."""

    failure = Signal(str)

    def __init__(
        self,
        model,
        near,
        far,
        parent,
        *,
        depth_enabled=True,
        native,
        scale=1 / 3,
        engine=None,
    ):
        super().__init__(parent)
        self.model = model
        self.settings = near, far
        self.latest = None
        self.latest_preview = None
        self.raw_pair = None
        self.depth_enabled = depth_enabled
        self.right_depth_enabled = True
        self.fps = 0.0
        self.processing_ms = self.latency_ms = 0.0
        self.native = native
        self.scale = scale
        self.engine = engine

    def run(self):
        try:
            width, height = self.model["size"]
            read_frame = self.native.read
            near, far = self.settings
            start, count = monotonic(), 0
            last_frame = start
            while not self.isInterruptionRequested():
                ok, frame = read_frame()
                if not ok:
                    if monotonic() - last_frame < 4:
                        continue
                    raise ValueError(
                        "No frames for 4 seconds. Check USB and close other camera apps."
                    )
                last_frame = monotonic()
                source_timestamp = getattr(self.native, "last_read_timestamp", last_frame)
                if frame.shape[:2] != (height, width * 2):
                    raise ValueError(
                        f"Received {frame.shape[1]} x {frame.shape[0]}. Expected {width * 2} x {height} side-by-side video."
                    )
                pair = frame[:, :width].copy(), frame[:, width:].copy()
                self.raw_pair = pair
                if not self.depth_enabled or self.model is None:
                    start, count = monotonic(), 0
                    self.fps = 0.0
                    continue
                processing_start = monotonic()
                images, working_model = core.prepare_depth(
                    core.rectify(pair, self.model), self.model, self.scale
                )
                preprocessed = monotonic()
                timed_engine = TimedInference(self.engine) if self.engine is not None else None
                show_right = self.right_depth_enabled
                computed = core.reconstruct(
                    images,
                    working_model,
                    near,
                    far,
                    right_preview=show_right,
                    **({"engine": timed_engine} if timed_engine is not None else {}),
                )
                result, right_color = computed if show_right else (computed, None)
                completed = monotonic()
                self.processing_ms = (completed - processing_start) * 1000
                self.latency_ms = (completed - source_timestamp) * 1000
                count += 1
                elapsed = monotonic() - start
                if elapsed >= 1:
                    self.fps = count / elapsed
                    start, count = monotonic(), 0
                timing = dict(
                    preprocess_ms=(preprocessed - processing_start) * 1000,
                    inference_call_ms=timed_engine.elapsed_ms if timed_engine else 0.0,
                    postprocess_ms=(completed - preprocessed) * 1000
                    - (timed_engine.elapsed_ms if timed_engine else 0.0),
                    info=timed_engine.info if timed_engine else {},
                    completed_at=completed,
                    source_timestamp=source_timestamp,
                    processing_ms=self.processing_ms,
                    latency_ms=self.latency_ms,
                    fps=self.fps,
                )
                self.latest = images, result
                self.latest_preview = pair, self.latest, right_color, timing
        except Exception as error:
            self.failure.emit(str(error))
