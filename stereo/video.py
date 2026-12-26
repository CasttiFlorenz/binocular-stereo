"""Record synchronized side-by-side video with capture timestamps and drop counts."""

import json
import shutil
from math import isfinite
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic

import cv2 as cv


def video_timestamps(file):
    """Read elapsed capture times or return None to use the video frame rate."""
    file = Path(file)
    if file.name != "stereo.avi":
        return None
    try:
        data = json.loads((file.parent / "video.json").read_text(encoding="utf-8"))
        times = [float(value) for value in data["timestamps"]]
        if len(times) != data["frames"] or not times:
            return None
        if not all(isfinite(value) for value in times):
            return None
        if any(b <= a for a, b in zip(times, times[1:])):
            return None
        return [value - times[0] for value in times]
    except (OSError, ValueError, KeyError, TypeError):
        return None


class StereoRecorder:
    """Limit the recording rate before copying frames into a bounded encoder queue."""

    def __init__(self, folder, size, codec="FFV1", fps=5, *, max_mb=512, max_seconds=300):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.size, self.codec, self.fps = tuple(size), codec, fps
        if not 1 <= fps <= 30 or max_mb <= 0 or max_seconds <= 0:
            raise ValueError("Use 1 to 30 FPS and positive file and time limits.")
        self.max_bytes, self.max_seconds = int(max_mb * 1024**2), max_seconds
        self.paused = Event()
        self.last_enqueued = float("-inf")
        self.throttled = 0
        self.stop_reason = "Stopped manually"
        self.started_at = monotonic()
        self.queue = Queue(maxsize=4)
        self.stopping = Event()
        self.ready = Event()
        self.error = ""
        self.frames, self.dropped = 0, 0
        self.thread = Thread(target=self.run, daemon=True)
        self.thread.start()

    def enqueue(self, frame, timestamp):
        if self.stopping.is_set() or self.paused.is_set():
            return
        if timestamp - self.last_enqueued + 1e-9 < 1 / self.fps:
            self.throttled += 1
            return
        if self.queue.full():
            self.dropped += 1
            return
        try:
            self.queue.put_nowait((frame.copy(), timestamp))
            self.last_enqueued = timestamp
        except Full:
            self.dropped += 1

    def stop(self):
        self.stopping.set()

    def pause(self):
        self.paused.set()

    def resume(self):
        self.last_enqueued = float("-inf")
        self.paused.clear()

    @property
    def bytes_written(self):
        try:
            return (self.folder / "stereo.avi").stat().st_size
        except OSError:
            return 0

    def run(self):
        writer = None
        timestamps = []
        try:
            writer = cv.VideoWriter(
                str(self.folder / "stereo.avi"),
                cv.VideoWriter_fourcc(*self.codec),
                self.fps,
                self.size,
            )
            if not writer.isOpened():
                raise RuntimeError(f"Cannot create {self.codec} video. Choose a different codec.")
            self.ready.set()
            while not self.stopping.is_set() or not self.queue.empty():
                if self.bytes_written >= self.max_bytes:
                    self.stop_reason = "File limit reached"
                    self.stop()
                    break
                if monotonic() - self.started_at >= self.max_seconds:
                    self.stop_reason = "Time limit reached"
                    self.stop()
                    break
                if shutil.disk_usage(self.folder).free < 512 * 1024**2:
                    self.stop_reason = "Less than 512 MB free"
                    self.stop()
                    break
                try:
                    frame, timestamp = self.queue.get(timeout=0.1)
                except Empty:
                    continue
                if frame.shape[1::-1] != self.size:
                    raise ValueError("Recording stopped because the frame size changed.")
                writer.write(frame)
                timestamps.append(timestamp)
                self.frames += 1
        except Exception as error:
            self.error = str(error)
            self.stopping.set()
        finally:
            if writer is not None:
                writer.release()
            self.ready.set()
            metadata = dict(
                codec=self.codec,
                fps=self.fps,
                size=self.size,
                frames=self.frames,
                dropped=self.dropped,
                throttled=self.throttled,
                stop_reason=self.stop_reason,
                max_bytes=self.max_bytes,
                max_seconds=self.max_seconds,
                timestamps=timestamps,
                error=self.error,
                note="Timestamps use a monotonic clock. Dropped frames affect fixed-rate AVI playback duration.",
            )
            try:
                (self.folder / "video.json").write_text(
                    json.dumps(metadata, indent=2), encoding="utf-8"
                )
            except OSError as error:
                self.error = f"Could not save video metadata: {error}"
