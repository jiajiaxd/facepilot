"""Regression coverage for region-based grabbing and blink-motion filtering."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from facepilot import app, engine
from facepilot.blink import BlinkCalibrator, TripleBlink
from facepilot.drag import BlinkDrag
from facepilot.experiment import EventLog, Practice
from facepilot.interaction import GateConfig, IntentGate
from facepilot.vision import FaceSignal, HeadMapper


class BlinkDragTests(unittest.TestCase):
    def test_moving_inside_one_circle_and_jaw_spikes_still_grab(self):
        cfg = GateConfig()
        drag = BlinkDrag(cfg)
        gate = IntentGate(cfg, paused=False)
        practice = Practice("drag")
        x, y = practice.target
        points = [(x - 35, y), (x + 35, y), (x, y + 35)]
        events = []
        for i in range(55):
            phase, offset = divmod(i, 15)
            phase = min(phase, 2)
            closed = 6 <= offset < 12 and i < 45
            point = points[phase] if not closed else (x + 100, y)
            if not closed:
                drag.last_point = point
            score = .8 if closed else .04
            signal = FaceSignal(True, "", mouth=.70 if closed else .05, blink_left=score, blink_right=score)
            result = drag.update(i / 50, i / 50, point, signal, gate, practice.drag_region, virtual=True)
            events.extend(result.events)
        self.assertEqual(events, ["drag_start"])
        self.assertEqual(drag.pickup_point, points[-1])

    def test_crossing_window_boundaries_cannot_combine_blinks(self):
        detector = TripleBlink()
        for i in range(70):
            blink, phase = divmod(i, 15)
            score = .8 if 5 <= phase < 11 else .03
            region = (100, 1) if blink < 2 else (100, 2)
            self.assertFalse(detector.update(i / 50, score, score, lambda: region))
        self.assertEqual(detector.count, 2)

    def test_outside_blink_and_timeout_clear_progress(self):
        for outside in (True, False):
            detector = TripleBlink()
            for i in range(100):
                score = .8 if 5 <= i < 11 or (outside and 20 <= i < 26) else .03
                detector.update(i / 50, score, score, lambda: True if i < 15 else None)
                if i == 12:
                    self.assertEqual(detector.count, 1)
                if i == 26 and outside:
                    self.assertEqual(detector.reset_reason, "blink_outside_target")
            self.assertEqual(detector.count, 0)

    def test_calibration_keeps_comfortable_blinks_and_starts_with_same_time_window(self):
        calibrator = BlinkCalibrator()
        settings = None
        for i in range(400):
            now = i / 50
            blink = any(start <= now < start + .12
                        for start in (1.0, 1.3, 1.6, 3.0, 3.3, 3.6, 5.0, 5.3, 5.6))
            score = .39 if blink else .16
            settings = calibrator.update(now, score, score)
            if settings:
                break
        self.assertIsNotNone(settings)
        self.assertLessEqual(settings.close_threshold, calibrator.detector.settings.close_threshold)
        self.assertEqual(settings.sequence_s, 2.4)
        self.assertEqual(settings.gap_s, .8)

    def test_blink_frames_do_not_enter_head_smoothing(self):
        mapper = HeadMapper(Practice.AREA)
        mapper.neutral = (.5, .5)
        drag = BlinkDrag(GateConfig())
        point = drag.map_pointer(mapper, FaceSignal(True, ""), 0, (390, 390))
        for i, (head, score) in enumerate((((.55, .6), .3), ((.6, .6), .8), ((.55, .6), .03)), start=1):
            signal = FaceSignal(True, "", head, blink_left=score, blink_right=score)
            self.assertEqual(drag.map_pointer(mapper, signal, i / 50, point), point)
            self.assertEqual(mapper.filtered, point)
        signal = FaceSignal(True, "", (.5, .5), blink_left=.03, blink_right=.03)
        self.assertEqual(drag.map_pointer(mapper, signal, .08, point), point)
        signal.head = (.52, .5)
        self.assertGreater(drag.map_pointer(mapper, signal, .10, point)[0], point[0])

    def test_virtual_drag_completes_all_trials_through_engine(self):
        args, cfg = app.arguments(["--task", "drag", "--simulate", "--headless", "--no-log", "--max-seconds", "92"])
        session = engine.Session(args, cfg)
        session.open()
        clock = SimpleNamespace(now=0.0)

        def tick(_):
            clock.now = round(clock.now + .02, 6)

        try:
            with patch.object(engine, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=tick)):
                summary = session.run(interactive=False)
        finally:
            session.close()
        self.assertTrue(summary["completed"])
        self.assertEqual((summary["pickups"], summary["drops"], summary["hits"], summary["clicks"]), (15, 15, 15, 0))

    def test_desktop_engine_calibrates_mouth_and_blink_then_releases_drags(self):
        args, cfg = app.arguments(["--control", "--no-log", "--max-seconds", "17"])
        session = engine.Session(args, cfg)
        clock = SimpleNamespace(now=0.0)

        def tick(_):
            clock.now = round(clock.now + .02, 6)
            if clock.now == 4.2:
                # Calibration must not allow keyboard activation or output.
                session.request("toggle_pause")

        session.mapper = HeadMapper(Practice.AREA)
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        session.camera = SimpleNamespace(snapshot=lambda: (clock.now, clock.now, frame), error=None)

        def signal(*_):
            now = clock.now
            calibration_blinks = (4.4, 4.7, 5.0, 6.2, 6.5, 6.8, 8.0, 8.3, 8.6)
            drag_blinks = (13.0, 13.3, 13.6, 15.2, 15.5, 15.8)
            blink = .8 if any(t <= now < t + .12 for t in calibration_blinks + drag_blinks) else .03
            short_mouth = any(t <= now < t + .22 for t in (2.0, 2.5, 3.0, 14.4))
            mouth = .8 if short_mouth or 10.6 <= now < 12.6 else .03
            head = (.55, .58) if blink > .5 else (.5, .5)
            valid = not 16.3 <= now < 16.4
            return FaceSignal(valid, "Tracking" if valid else "No face", head, mouth, blink, blink)

        session.tracker = SimpleNamespace(process=signal)
        trace = []
        moves = []
        mouse = SimpleNamespace(where=(390, 397.5))

        def move(*point):
            mouse.where = point
            moves.append(clock.now)

        mouse.move = move
        mouse.position = lambda: mouse.where
        mouse.drag_region = lambda _: (15, 24)
        mouse.click = lambda *a, **k: trace.append(("click", clock.now))
        mouse.button_down = lambda *_: trace.append(("down", clock.now))
        mouse.button_up = lambda: trace.append(("up", clock.now))
        session.mouse = mouse
        session.logger = EventLog(None, {}, enabled=False)
        calibration_events = []

        def record(event, **_):
            if event.endswith("calibration_complete"):
                calibration_events.append((event, clock.now))

        session.logger.write = record
        session.output_ready.set()
        with patch.object(engine, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=tick)):
            session.run(interactive=False)
        self.assertEqual([event for event, _ in calibration_events],
                         ["calibration_complete", "mouth_calibration_complete", "blink_calibration_complete"])
        self.assertGreater(moves[0], calibration_events[-1][1])
        self.assertGreaterEqual(moves[0], round(10.6 + cfg.pause_hold_s, 6))
        self.assertEqual([kind for kind, _ in trace], ["down", "up", "down", "up"])
        self.assertEqual(trace[-1], ("up", 16.3))
