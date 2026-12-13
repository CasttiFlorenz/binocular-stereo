"""后台录制同步左右拼接视频，并记录真实帧时间与丢帧统计。"""

import json
import shutil
from math import isfinite
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic

import cv2 as cv


def video_timestamps(file):
    """读取本应用录制的真实时间；外部视频使用容器帧率。"""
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
    def __init__(self, folder, size, codec="FFV1", fps=5, *, max_mb=512, max_seconds=300):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.size, self.codec, self.fps = tuple(size), codec, fps
        if not 1 <= fps <= 30 or max_mb <= 0 or max_seconds <= 0:
            raise ValueError("录制帧率须为 1–30 FPS，大小和时长限制须大于零。")
        self.max_bytes, self.max_seconds = int(max_mb * 1024**2), max_seconds
        self.paused = Event()
        self.last_enqueued = float("-inf")
        self.throttled = 0
        self.stop_reason = "手动结束"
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
                raise RuntimeError(f"无法创建 {self.codec} 视频，请选择另一编码格式。")
            self.ready.set()
            while not self.stopping.is_set() or not self.queue.empty():
                if self.bytes_written >= self.max_bytes:
                    self.stop_reason = "达到文件大小上限"
                    self.stop()
                    break
                if monotonic() - self.started_at >= self.max_seconds:
                    self.stop_reason = "达到录制时长上限"
                    self.stop()
                    break
                if shutil.disk_usage(self.folder).free < 512 * 1024**2:
                    self.stop_reason = "磁盘剩余空间不足 512 MB"
                    self.stop()
                    break
                try:
                    frame, timestamp = self.queue.get(timeout=0.1)
                except Empty:
                    continue
                if frame.shape[1::-1] != self.size:
                    raise ValueError("录制帧尺寸改变，已停止录制。")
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
                note="timestamps 为本机单调时钟；AVI 固定帧率，丢帧后的播放时间不等于真实时间。",
            )
            try:
                (self.folder / "video.json").write_text(
                    json.dumps(metadata, indent=2), encoding="utf-8"
                )
            except OSError as error:
                self.error = f"视频元数据写入失败：{error}"
