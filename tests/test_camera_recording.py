"""Exercise the session's recording lifecycle with synthetic camera frames."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from facepilot import app
from facepilot.engine import Session
from facepilot.experiment import Practice


class CameraRecordingTests(unittest.TestCase):
    def run_session(self, directory, *options):
        model = directory.parent / "model.task"
        model.touch()
        args, cfg = app.arguments(["--model", str(model), "--log-dir", str(directory), *options])
        session = Session(args, cfg)
        raw = np.zeros((48, 64, 3), dtype=np.uint8)
        raw[:, :32, 2] = 192
        frames = iter((raw, raw, raw))
        captured = threading.Event()

        def read():
            frame = next(frames, None)
            if frame is None:
                captured.set()
            return frame is not None, frame

        capture = Mock()
        capture.get.return_value = 0  # Some camera backends do not report FPS.
        capture.read.side_effect = read
        stderr = StringIO()
        with (patch("facepilot.macos.MacMouse") as mouse, patch("facepilot.vision.FaceTracker"),
              patch("facepilot.vision.cv2.VideoCapture", return_value=capture),
              redirect_stdout(StringIO()), redirect_stderr(stderr)):
            mouse.return_value.bounds = Practice.AREA
            try:
                session.open()
                self.assertTrue(captured.wait(timeout=2))
                self.assertEqual(session.camera.snapshot()[0], 3)
                self.assertTrue(session.gate.paused)
            finally:
                session.close()
        capture.release.assert_called_once_with()
        return stderr.getvalue()

    def test_control_saves_playable_raw_video_on_close(self):
        with TemporaryDirectory() as temp:
            for options in ((), ("--no-log",)):
                with self.subTest(options=options):
                    directory = Path(temp) / ("no-log" if options else "with-log")
                    self.assertEqual(self.run_session(directory, "--control", *options), "")
                    self.assertEqual(bool(list(directory.glob("*.jsonl"))), not options)
                    videos = list(directory.glob("camera_*.mp4"))
                    self.assertEqual(len(videos), 1)
                    video = cv2.VideoCapture(str(videos[0]))
                    try:
                        self.assertAlmostEqual(video.get(cv2.CAP_PROP_FPS), 30)
                        for _ in range(3):
                            ok, frame = video.read()
                            self.assertTrue(ok)
                            self.assertEqual(frame.shape, (48, 64, 3))
                            self.assertGreater(frame[24, 16, 2], frame[24, 48, 2] + 100)
                        self.assertFalse(video.read()[0])
                    finally:
                        video.release()

    def test_opt_out_and_practice_leave_recording_directory_unused(self):
        with TemporaryDirectory() as temp:
            for options in ((), ("--control", "--no-record")):
                with self.subTest(options=options):
                    directory = Path(temp) / "recordings"
                    self.assertEqual(self.run_session(directory, "--no-log", *options), "")
                    self.assertFalse(directory.exists())

    def test_recording_failure_is_reported_without_stopping_capture(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp) / "recordings"
            directory.touch()
            self.assertIn("摄像头录像失败", self.run_session(directory, "--control", "--no-log"))
