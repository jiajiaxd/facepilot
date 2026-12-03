"""引擎与 pywebview 前端之间的契约：页面内联、状态快照、命令与系统输出闸门。"""

import json
import re
import threading
import time
import unittest

import numpy as np

from facepilot import app, texts, webpage
from facepilot.engine import Session, TrackingGuard, build_snapshot
from facepilot.experiment import EventLog, Practice
from facepilot.gui import Bridge
from facepilot.interaction import GateResult
from facepilot.vision import FaceSignal, HeadMapper


def simulate_args(*extra):
    args, cfg = app.arguments(["--simulate", "--no-log", *extra])
    return args, cfg


class PageTests(unittest.TestCase):
    def test_pages_are_self_contained(self):
        for name in webpage.PAGES:
            with self.subTest(page=name):
                html = webpage.page(name)
                self.assertNotIn("<link", html)
                self.assertNotRegex(html, r'<script[^>]+src=')
                # 不加载任何外部资源（SVG 命名空间字符串除外）。
                self.assertEqual(re.findall(r'(?:src|href)="https?://', html), [])
                self.assertIn('lang="zh-CN"', html)

    def test_preview_state_is_embedded_and_escaped(self):
        html = webpage.page("main", preview={"message": "</script><b>x"})
        self.assertIn("window.FACEPILOT_PREVIEW", html)
        self.assertNotIn("</script><b>", html)

    def test_unknown_page_is_rejected(self):
        with self.assertRaises(ValueError):
            webpage.page("../secret")

    def test_render_preview_writes_html(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "preview.html"
            args, cfg = app.arguments(["--render-preview", str(out)])
            self.assertEqual(app.run(args, cfg), 0)
            html = out.read_text(encoding="utf-8")
            state = json.loads(re.search(r"window.FACEPILOT_PREVIEW = (.*?);</script>", html).group(1))
            self.assertTrue(state["simulated"])
            self.assertEqual(state["label"], texts.STATE_LABELS["ARMED"])


class SnapshotTests(unittest.TestCase):
    def snapshot(self, *extra, state="DWELLING", calibration=None, mouth=0.2):
        args, cfg = simulate_args(*extra)
        practice = Practice()
        result = GateResult(state, (100.0, 200.0), 0.5)
        return build_snapshot(args, cfg, practice, result, FaceSignal(True, "Tracking", mouth=mouth),
                              fps=29.94, calibration=calibration, message="消息", bounds=Practice.AREA,
                              paused=False)

    def test_snapshot_is_json_and_chinese(self):
        s = self.snapshot()
        json.dumps(s)
        self.assertEqual(s["label"], "保持不动")
        self.assertEqual(s["tracking_label"], "跟踪中")
        self.assertEqual(s["point"], [100.0, 200.0])
        self.assertEqual(s["practice"]["area"], list(Practice.AREA))
        self.assertFalse(s["emphasis"])

    def test_calibration_hides_pointer_and_thresholds(self):
        s = self.snapshot(calibration=0.4)
        self.assertEqual(s["label"], texts.CALIBRATING)
        self.assertIsNone(s["point"])
        self.assertFalse(s["show_thresholds"])
        self.assertEqual(s["progress"], 0.4)
        done = self.snapshot(calibration=1.0)
        self.assertEqual(done["label"], texts.CALIBRATED)
        self.assertTrue(done["show_thresholds"])

    def test_armed_is_emphasised_and_mouth_is_clamped(self):
        s = self.snapshot(state="ARMED", mouth=float("nan"))
        self.assertTrue(s["emphasis"])
        self.assertEqual(s["mouth"], 0.0)

    def test_every_state_has_a_chinese_label(self):
        for state in ("PAUSED", "READY", "DWELLING", "ARMED", "MOUTH_OPEN", "COOLDOWN", "WAIT_EXIT"):
            self.assertIn(state, texts.STATE_LABELS)
            self.assertIn(state, texts.CONTROL_STATE_LABELS)

    def test_snapshot_exposes_reason_rearmed_and_close_alert(self):
        args, cfg = simulate_args()
        result = GateResult("MOUTH_OPEN", (100.0, 200.0), 1.0,
                            reason="release_short_for_click_hold_long_for_pause")
        s = build_snapshot(args, cfg, Practice(), result, FaceSignal(True, "Tracking", mouth=0.6),
                           fps=30.0, calibration=None, message="消息", bounds=Practice.AREA,
                           paused=False, rearmed=False, close_alert=True)
        self.assertEqual(s["label"], "闭嘴即确认")
        self.assertEqual(s["reason"], "release_short_for_click_hold_long_for_pause")
        self.assertFalse(s["rearmed"])
        self.assertTrue(s["close_alert"])

    def test_tracking_guard_absorbs_transient_glitch_and_fails_closed_when_sustained(self):
        guard = TrackingGuard(grace_s=0.22)
        self.assertTrue(guard.should_hold(1.00, "Multiple faces", active=True))
        self.assertTrue(guard.should_hold(1.15, "Multiple faces", active=True))
        # Recovery before grace_s logs duration and clears without pausing.
        self.assertEqual(guard.on_valid(1.18), {"reason": "Multiple faces", "duration_s": 0.18})
        self.assertIsNone(guard.on_valid(1.20))
        # Sustained loss past grace_s fails closed.
        self.assertTrue(guard.should_hold(2.00, "No face", active=True))
        self.assertFalse(guard.should_hold(2.25, "No face", active=True))
        # Non-transient errors or inactive sessions fail closed immediately.
        self.assertFalse(guard.should_hold(3.00, "Frame too old", active=True))
        self.assertFalse(guard.should_hold(3.00, "Multiple faces", active=False))


class SessionTests(unittest.TestCase):
    def test_headless_simulation_completes(self):
        args, cfg = simulate_args("--headless", "--trials", "1", "--max-seconds", "10")
        session = Session(args, cfg)
        try:
            session.open()
            summary = session.run(interactive=False)
        finally:
            session.close()
        self.assertTrue(summary["completed"])
        self.assertEqual(summary["hits"], 1)

    def test_interactive_run_publishes_state_and_obeys_quit(self):
        args, cfg = simulate_args()
        session = Session(args, cfg)
        session.open()
        bridge = Bridge(session)
        thread = threading.Thread(target=session.run)
        thread.start()
        try:
            deadline = time.monotonic() + 3
            while bridge.state() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            state = bridge.state()
            self.assertIsNotNone(state)
            self.assertTrue(state["simulated"])
            self.assertEqual(bridge.frame(0), {"seq": 0, "src": None})  # 模拟模式没有画面
            self.assertFalse(bridge.command("rm -rf"))
            self.assertTrue(bridge.command("quit"))
            thread.join(3)
            self.assertFalse(thread.is_alive())
        finally:
            session.request("quit")
            thread.join(3)
            session.close()

    def test_frame_is_jpeg_and_only_sent_when_new(self):
        args, cfg = simulate_args()
        session = Session(args, cfg)
        session._frame = (3, np.zeros((480, 640, 3), dtype=np.uint8))
        bridge = Bridge(session)
        frame = bridge.frame(0)
        self.assertEqual(frame["seq"], 3)
        self.assertTrue(frame["src"].startswith("data:image/jpeg;base64,"))
        self.assertIsNone(bridge.frame(3)["src"])
        self.assertIsNotNone(bridge.frame("bad")["src"])  # 非法参数按 0 处理


class FakeMouse:
    def __init__(self):
        self.moves, self.clicks = [], []
        self.where = (0.0, 0.0)

    def move(self, x, y):
        self.moves.append((x, y))
        self.where = (x, y)

    def click(self, x, y, button="left", count=1):
        self.clicks.append((x, y, button, count))

    def scroll(self, lines):
        self.clicks.append(("scroll", lines))

    def position(self):
        return self.where

    def close(self):
        pass


class OutputGateTests(unittest.TestCase):
    def test_no_system_output_until_overlay_is_ready(self):
        args, cfg = simulate_args()
        args.control = True  # 只在测试里组合：合成输入 + 假鼠标
        session = Session(args, cfg)
        self.assertFalse(session.output_ready.is_set())
        mouse = FakeMouse()
        session.mouse = mouse
        session.mapper = HeadMapper(Practice.AREA)
        session.logger = EventLog(None, {}, enabled=False)
        session.gate.set_paused(False)
        thread = threading.Thread(target=session.run, daemon=True)
        thread.start()
        try:
            time.sleep(0.6)
            self.assertEqual(mouse.moves, [])
            self.assertEqual(mouse.clicks, [])
            session.output_ready.set()
            time.sleep(0.6)
            self.assertTrue(mouse.moves)
        finally:
            session.request("quit")
            thread.join(3)


if __name__ == "__main__":
    unittest.main()
