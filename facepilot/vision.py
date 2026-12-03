"""Camera perception. Head landmarks are a control signal, NOT screen gaze."""
from collections import deque
from dataclasses import dataclass
from datetime import datetime
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

import cv2
import numpy as np


@dataclass
class FaceSignal:
    valid: bool
    reason: str
    head: tuple[float, float] = (0.5, 0.5)
    mouth: float = 0.0
    blink_left: float = 0.0
    blink_right: float = 0.0


class FaceTracker:
    def __init__(self, model_path):
        import mediapipe as mp
        self.mp = mp
        self.last_ms = -1
        self.detector = mp.tasks.vision.FaceLandmarker.create_from_options(
            mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_faces=2,  # Reject multiple detected faces; smooth explicitly below.
                min_face_detection_confidence=0.6,
                min_face_presence_confidence=0.6,
                min_tracking_confidence=0.6,
                output_face_blendshapes=True,
            )
        )

    def process(self, frame_bgr, captured_at):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        stamp = max(self.last_ms + 1, int(captured_at * 1000))
        self.last_ms = stamp
        result = self.detector.detect_for_video(image, stamp)
        count = len(result.face_landmarks)
        if count != 1:
            return FaceSignal(False, "No face" if count == 0 else "Multiple faces")
        points = result.face_landmarks[0]
        if len(points) < 468 or not result.face_blendshapes:
            return FaceSignal(False, "Incomplete face result")
        # Outer eye corners and nasal bridge are less affected by jaw motion than lips.
        head = tuple((getattr(points[33], a) + getattr(points[263], a)
                      + 2 * getattr(points[168], a)) / 4 for a in ("x", "y"))
        width = abs(points[33].x - points[263].x)
        scores = {s.category_name: float(s.score) for s in result.face_blendshapes[0]}
        mouth = scores.get("jawOpen", float("nan"))
        if not all(math.isfinite(v) for v in (*head, mouth)):
            return FaceSignal(False, "Non-finite face result")
        if width < 0.055 or not (0.04 < head[0] < 0.96 and 0.04 < head[1] < 0.96):
            return FaceSignal(False, "Face too small or near camera edge")
        blink_left = scores.get("eyeBlinkLeft", float("nan"))
        blink_right = scores.get("eyeBlinkRight", float("nan"))
        return FaceSignal(True, "Tracking", head, mouth, blink_left, blink_right)

    def close(self):
        self.detector.close()


def _smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


class HeadMapper:
    """Neutral image position -> logical pointer coordinates, with time-based EMA.

    Dynamic sensitivity: the absolute head->screen mapping (``filtered``) stays the
    coarse reference, but each frame's movement is scaled by a speed-dependent gain.
    Slow movement (fine aiming, landmark jitter) moves the pointer at
    ``precision_gain``; fast movement gets the full gain. The resulting
    pointer-minus-absolute ``offset`` is held while the head is slow or still, so
    a fine adjustment does not creep back, and decays during fast movement, so
    the next large swing re-anchors the pointer to the head and nothing drifts.
    ``precision_gain=1`` restores the plain absolute mapping.
    """
    SLOW_SPEED = 0.10       # screen fractions per second at or below which gain is minimal
    FAST_SPEED = 0.80       # at or above which gain is full
    SPEED_SMOOTHING_S = 0.06
    RETURN_S = 0.30         # offset decay time constant while moving fast
    MAX_OFFSET = 0.25       # fraction of screen width/height

    def __init__(self, bounds, gain=1.0, smoothing_s=0.09, precision_gain=0.35):
        if not 0 < precision_gain <= 1:
            raise ValueError("precision_gain must be in (0, 1]")
        self.bounds = tuple(bounds)
        self.gain = gain
        self.smoothing_s = smoothing_s
        self.precision_gain = precision_gain
        self.neutral = None
        self.filtered = None
        self.offset = (0.0, 0.0)
        self.speed = 0.0
        self.last_t = None
        self.samples = []
        self.mouth_samples = []
        self.closed_mouth = []  # jawOpen during the accepted neutral window
        self.calibration_start = None

    def reset(self):
        self.neutral = self.filtered = self.last_t = None
        self.offset, self.speed = (0.0, 0.0), 0.0
        self.samples = []
        self.mouth_samples = []
        self.calibration_start = None

    def calibrate(self, head, now, mouth, closed_threshold, duration=1.5):
        # Require a continuous, quiet baseline, with no automatic open-mouth inference.
        if mouth >= closed_threshold:
            self.samples, self.mouth_samples = [], []
            self.calibration_start = None
            return 0.0
        if self.samples and math.dist(head, self.samples[0]) > 0.015:
            self.samples, self.mouth_samples = [], []
            self.calibration_start = None
        if self.calibration_start is None:
            self.calibration_start = now
        self.samples.append(head)
        self.mouth_samples.append(mouth)
        progress = min(1.0, (now - self.calibration_start) / duration)
        if progress >= 1 and len(self.samples) >= 10:
            self.neutral = tuple(float(v) for v in np.median(self.samples, axis=0))
            self.closed_mouth = list(self.mouth_samples)
            x, y, w, h = self.bounds
            self.filtered = (x + w / 2, y + h / 2)
            self.offset, self.speed = (0.0, 0.0), 0.0
            self.last_t = now
        return progress

    def map(self, head, now):
        if self.neutral is None:
            raise RuntimeError("尚未校准中立头部位置")
        x, y, w, h = self.bounds
        desired = (x + w * (0.5 + (head[0] - self.neutral[0]) * self.gain / 0.18),
                   y + h * (0.5 + (head[1] - self.neutral[1]) * self.gain / 0.14))
        dt = max(0.001, min(0.2, now - (self.last_t if self.last_t is not None else now)))
        alpha = 1.0 if self.smoothing_s <= 0 else 1 - math.exp(-dt / self.smoothing_s)
        previous = self.filtered
        if previous is None:
            self.filtered = desired
        else:
            self.filtered = tuple(a + alpha * (b - a) for a, b in zip(previous, desired))
        self.last_t = now
        if previous is not None and self.precision_gain < 1:
            self._update_offset(previous, dt)
        # Keep this UNCLIPPED for stability/cancellation: continued outward head
        # movement must not become an artificially stable screen-edge coordinate.
        return (self.filtered[0] + self.offset[0], self.filtered[1] + self.offset[1])

    def _update_offset(self, previous, dt):
        _, _, w, h = self.bounds
        dx = self.filtered[0] - previous[0]
        dy = self.filtered[1] - previous[1]
        instant = math.hypot(dx / w, dy / h) / dt
        beta = 1 - math.exp(-dt / self.SPEED_SMOOTHING_S)
        self.speed += beta * (instant - self.speed)
        fast = _smoothstep((self.speed - self.SLOW_SPEED) / (self.FAST_SPEED - self.SLOW_SPEED))
        gain = self.precision_gain + (1 - self.precision_gain) * fast
        decay = math.exp(-dt * fast / self.RETURN_S)
        ox = (self.offset[0] + (gain - 1) * dx) * decay
        oy = (self.offset[1] + (gain - 1) * dy) * decay
        limit_x, limit_y = w * self.MAX_OFFSET, h * self.MAX_OFFSET
        self.offset = (min(limit_x, max(-limit_x, ox)), min(limit_y, max(-limit_y, oy)))

    @staticmethod
    def clamp_output(point, bounds):
        x, y, w, h = bounds
        return (min(x + w - 1, max(x, point[0])),
                min(y + h - 1, max(y, point[1])))


class CameraRecording:
    """Encode raw frames on a worker that can finish independently of capture."""

    def __init__(self, directory, fps):
        self._directory = Path(directory)
        self._fps = fps
        # Drop the oldest pending frame if encoding falls behind capture.
        self._frames = deque(maxlen=30)
        self._ready = threading.Condition()
        self._closed = False
        self._thread = threading.Thread(target=self._write, daemon=True, name="camera-recording")
        self._thread.start()

    def submit(self, frame):
        with self._ready:
            if not self._closed:
                self._frames.append(frame)
                self._ready.notify()

    def _next_frame(self):
        with self._ready:
            self._ready.wait_for(lambda: self._frames or self._closed)
            return self._frames.popleft() if self._frames else None

    def _write(self):
        try:
            frame = self._next_frame()
            if frame is not None:
                self._save(frame)
        except (OSError, RuntimeError, cv2.error) as exc:
            print(f"摄像头录像失败：{exc}", file=sys.stderr)
        finally:
            with self._ready:
                self._closed = True
                self._frames.clear()

    def _save(self, frame):
        height, width = frame.shape[:2]
        self._directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        fd, path = tempfile.mkstemp(prefix=f"camera_{stamp}_", suffix=".mp4", dir=self._directory)
        os.close(fd)
        writer = None
        started = False
        try:
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), self._fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError(f"无法打开 MP4 写入器（{path}）")
            writer.write(frame)
            started = True
            print(f"摄像头录像：{path}", flush=True)
            while (frame := self._next_frame()) is not None:
                writer.write(frame)
        finally:
            try:
                if writer is not None:
                    writer.release()
            finally:
                if not started:
                    Path(path).unlink(missing_ok=True)

    def close(self):
        with self._ready:
            self._closed = True
            self._ready.notify()
        self._thread.join()


class LatestCamera:
    """Continuously drain the camera so processing uses the newest available frame."""
    def __init__(self, index=0, width=640, height=480, *, record_dir=None):
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        self.capture = cv2.VideoCapture(index, backend)
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError("无法打开摄像头。请检查摄像头权限和 --camera 编号。")
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        fps = 30
        self.capture.set(cv2.CAP_PROP_FPS, fps)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Backend may ignore this hint.
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.frame = None
        self.seq = 0
        self.error = None
        self.recording = None
        if record_dir is not None:
            reported_fps = self.capture.get(cv2.CAP_PROP_FPS)
            self.recording = CameraRecording(record_dir, reported_fps if 0 < reported_fps < math.inf else fps)
        self.thread = threading.Thread(target=self._read, daemon=True, name="latest-camera")
        self.thread.start()

    def _read(self):
        try:
            while not self.stop.is_set():
                ok, frame = self.capture.read()
                now = time.monotonic()
                if not ok:
                    self.error = "Camera read failed; check access or restart the app"
                    # A single capture failure need not permanently kill the source.
                    # Stale-frame protection in the consumer cancels intent meanwhile.
                    self.stop.wait(0.05)
                    continue
                self.error = None
                with self.lock:
                    self.seq += 1
                    self.frame = (self.seq, now, frame)
                if self.recording is not None:
                    self.recording.submit(frame)
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.capture.release()

    def snapshot(self):
        with self.lock:
            return self.frame

    def close(self):
        self.stop.set()
        try:
            self.thread.join(timeout=1.0)
        finally:
            if self.recording is not None:
                self.recording.close()
        if self.thread.is_alive():
            raise RuntimeError("摄像头后端卡在 read()，无法确认已释放。请退出进程。")
