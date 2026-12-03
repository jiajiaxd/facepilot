"""语音输入：状态机、Chrome 焦点规则、监听器线程与引擎集成（全部不需要麦克风或 Chrome）。"""

import queue
import threading
import time
import unittest
import unittest.mock
from dataclasses import replace

import numpy as np

from facepilot import app
from facepilot.blink import BlinkSettings
from facepilot.chrome_focus import CHROME_EXECUTABLE, FocusResult, FocusWatcher, classify
from facepilot.dictation import (FINISHING, IDLE, LISTENING, WAITING, DictationConfig,
                                 DictationController, UndoOffer, backspaces_for, is_delete_command)
from facepilot.engine import Session
from facepilot.speech import Listener, SpeechEvent
from facepilot.vision import FaceSignal

# 无宽限期、出界一帧即算移动：基本状态机测试用。宽限、持续判定与听写宽半径另有专门测试。
CFG = DictationConfig(wait_s=2.0, end_silence_s=1.0, max_s=10.0, move_radius=50.0,
                      move_grace_s=0.0, move_hold_s=0.0, listening_move_radius=50.0)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.c = DictationController(CFG)

    def test_no_speech_times_out_and_discards(self):
        self.assertTrue(self.c.start(0.0, (100, 100)))
        self.assertFalse(self.c.start(0.1, (100, 100)))  # 已在进行中
        self.assertIsNone(self.c.update(1.9, (100, 100)))
        self.assertAlmostEqual(self.c.wait_progress(1.0), 0.5)
        self.assertEqual(self.c.update(2.0, (100, 100)), "no_speech")
        self.assertEqual(self.c.state, FINISHING)
        self.assertTrue(self.c.discarding)
        self.assertIsNone(self.c.update(3.0, (100, 100)))  # 只报告一次
        record = self.c.finish(3.1)
        self.assertEqual(record["reason"], "no_speech")
        self.assertEqual(self.c.state, IDLE)

    def test_head_move_while_waiting_cancels(self):
        self.c.start(0.0, (100, 100))
        self.assertIsNone(self.c.update(0.5, (140, 100)))  # 半径内的小晃动
        self.assertEqual(self.c.update(0.6, (151, 100)), "head_moved_cancel")
        self.assertTrue(self.c.discarding)

    def test_speech_then_silence_ends_and_keeps_text(self):
        self.c.start(0.0, (0, 0))
        self.c.speech(0.5, True)
        self.assertEqual(self.c.state, LISTENING)
        # 说话期间（尚未收到 speech_end）不会因静音结束，也不会因等待超时结束。
        self.assertIsNone(self.c.update(5.0, (0, 0)))
        self.c.speech(5.0, False)
        self.c.typed("你好。")
        self.assertIsNone(self.c.update(5.9, None))  # 跟踪无效时计时照走
        self.assertEqual(self.c.update(6.0, None), "silence")
        self.assertFalse(self.c.discarding)
        self.assertEqual(self.c.finish(6.2), {"reason": "silence", "chars": 3, "phrases": 1, "undone": 0,
                                                   "duration_s": 6.2})

    def test_head_move_while_listening_ends_but_keeps_text(self):
        self.c.start(0.0, (0, 0))
        self.c.speech(0.2, True)
        self.assertEqual(self.c.update(1.0, (0, 60)), "head_moved")
        self.assertFalse(self.c.discarding)

    def test_listening_uses_wider_move_radius_than_waiting(self):
        c = DictationController(DictationConfig(move_radius=130.0, move_grace_s=0.0, move_hold_s=0.0))
        c.start(0.0, (0, 0))
        # WAITING cancels past 130 px.
        self.assertEqual(c.update(0.5, (0, 150)), "head_moved_cancel")
        c.finish(0.6)
        # LISTENING tolerates moderate nods/glances (e.g. 180 px < 240.5 px) and ends past it.
        c.start(1.0, (0, 0))
        c.speech(1.2, True)
        self.assertIsNone(c.update(1.5, (0, 180)))
        self.assertEqual(c.update(1.6, (0, 250)), "head_moved")

    def test_max_duration(self):
        self.c.start(0.0, (0, 0))
        self.c.speech(0.2, True)
        self.assertEqual(self.c.update(10.0, (0, 0)), "max_duration")

    def test_outside_stop_reasons(self):
        self.c.start(0.0, (0, 0))
        self.assertTrue(self.c.request_stop("paused"))
        self.assertTrue(self.c.discarding)
        self.assertFalse(self.c.request_stop("manual"))  # 已在结束
        self.c.finish(1.0)
        self.c.start(2.0, (0, 0))
        self.c.request_stop("manual")
        self.assertFalse(self.c.discarding)

    def test_config_rejects_nonpositive(self):
        with self.assertRaises(ValueError):
            DictationConfig(wait_s=0)
        with self.assertRaises(ValueError):
            DictationConfig(undo_s=0)
        with self.assertRaises(ValueError):
            DictationConfig(move_hold_s=-0.1)
        DictationConfig(move_grace_s=0, move_hold_s=0)  # 这两项允许为 0

    def test_head_move_is_ignored_during_the_grace_period(self):
        c = DictationController(replace(CFG, move_grace_s=0.6))
        c.start(0.0, (100, 100))
        # 点击后的回弹：出界又回来，宽限期内不取消。
        self.assertIsNone(c.update(0.2, (200, 100)))
        self.assertIsNone(c.update(0.4, (110, 100)))
        self.assertIsNone(c.update(0.7, (110, 100)))
        # 宽限期内出界且到期时仍在界外：宽限一结束就取消。
        c = DictationController(replace(CFG, move_grace_s=0.6))
        c.start(0.0, (100, 100))
        self.assertIsNone(c.update(0.3, (200, 100)))
        self.assertEqual(c.update(0.6, (200, 100)), "head_moved_cancel")

    def test_head_move_must_stay_outside_for_the_hold_time(self):
        c = DictationController(replace(CFG, move_hold_s=0.25))
        c.start(0.0, (100, 100))
        self.assertIsNone(c.update(1.0, (200, 100)))   # 单帧抖动
        self.assertIsNone(c.update(1.1, (100, 100)))
        self.assertIsNone(c.update(1.2, (200, 100)))
        self.assertIsNone(c.update(1.4, None))         # 跟踪丢失不累计
        self.assertIsNone(c.update(1.5, (200, 100)))
        self.assertIsNone(c.update(1.7, (200, 100)))
        self.assertEqual(c.update(1.75, (200, 100)), "head_moved_cancel")

    def test_restart_after_undo_is_anchored_to_the_segment(self):
        self.c.start(0.0, (100, 100))
        self.assertEqual(self.c.last_anchor, (100.0, 100.0))
        self.c.request_stop("manual")
        self.c.finish(1.0)
        # 撤销按钮在下方 120：回看输入框、或停在两者之间都不算移动。
        self.assertTrue(self.c.start(2.0, (100, 220), also=self.c.last_anchor))
        self.assertEqual(self.c.last_anchor, (100.0, 100.0))  # 连续撤销仍以输入框为准
        for point in ((100, 100), (100, 160), (140, 130), (100, 60)):
            self.assertIsNone(self.c.update(2.5, point), point)
        self.assertEqual(self.c.update(2.6, (100, 280)), "head_moved_cancel")
        self.assertEqual(self.c.movement(2.6), {"move_px": 60.0, "max_move_px": 60.0, "outside_s": 0.0})

    def test_movement_diagnostics(self):
        c = DictationController(replace(CFG, move_hold_s=0.25))
        c.start(0.0, (0, 0))
        c.update(0.5, (30, 40))
        c.update(1.0, (0, 60))
        self.assertEqual(c.movement(1.1), {"move_px": 60.0, "max_move_px": 60.0, "outside_s": 0.1})
        c.update(1.2, (0, 10))
        self.assertEqual(c.movement(1.2), {"move_px": 10.0, "max_move_px": 60.0, "outside_s": 0.0})

    def test_undo_last_pops_phrases_newest_first(self):
        self.c.start(0.0, (0, 0))
        self.assertIsNone(self.c.undo_last())  # 还没输入就不删
        self.c.typed("你好，")
        self.c.typed("世界。")
        self.assertEqual(self.c.text, "你好，世界。")
        self.assertEqual(self.c.undo_last(), "世界。")
        self.assertEqual(self.c.text, "你好，")
        self.c.speech(0.1, True)
        self.c.speech(0.2, False)
        self.c.update(5.0, (0, 0))
        record = self.c.finish(5.0)
        self.assertEqual((record["chars"], record["phrases"], record["undone"]), (6, 2, 1))
        self.assertEqual(self.c.text, "")  # 新一轮从空开始


class DeleteCommandTests(unittest.TestCase):
    def test_whole_phrase_commands_with_recognizer_punctuation(self):
        for text in ["删掉。", "删掉", "撤销！", "删除上一句。", " 撤回 ", "Undo.", "删掉这句？"]:
            with self.subTest(text=text):
                self.assertTrue(is_delete_command(text))

    def test_sentences_that_only_contain_the_word_are_typed(self):
        for text in ["请删除这个文件。", "删掉了吗？我不知道", "撤销申请。", "", "。"]:
            with self.subTest(text=text):
                self.assertFalse(is_delete_command(text))

    def test_backspaces_count_user_visible_characters(self):
        cases = [("今天下午3点半。", 8), ("Hello, world.", 13), ("", 0),
                 ("e\u0301", 1),             # e + 组合重音
                 ("👍🏽好", 2),                  # 肤色修饰符
                 ("👨\u200d👩\u200d👧", 1),   # 零宽连接的家庭表情
                 ("❤\ufe0f", 1)]              # 变体选择符
        for text, count in cases:
            with self.subTest(text=text):
                self.assertEqual(backspaces_for(text), count)


class UndoOfferTests(unittest.TestCase):
    CFG = DictationConfig(undo_s=8.0, undo_radius=40.0, undo_offset=100.0)
    BOUNDS = (0, 0, 1440, 900)

    def test_placed_below_pointer_and_expires(self):
        offer = UndoOffer.place(10.0, (500, 300), self.BOUNDS, "你好。", self.CFG)
        self.assertEqual((offer.center, offer.radius, offer.count), ((500.0, 400.0), 40.0, 3))
        self.assertTrue(offer.contains((520, 420)))
        self.assertFalse(offer.contains((500, 300)))  # 不覆盖原来的输入框位置
        self.assertAlmostEqual(offer.left(14.0), 0.5)
        self.assertFalse(offer.expired(17.9))
        self.assertTrue(offer.expired(18.0))

    def test_flips_above_near_bottom_and_stays_on_screen(self):
        offer = UndoOffer.place(0.0, (1435, 880), self.BOUNDS, "好", self.CFG)
        self.assertEqual(offer.center, (1400.0, 780.0))
        offer = UndoOffer.place(0.0, (5, 5), (-100, 0, 1440, 900), "好", self.CFG)
        self.assertEqual(offer.center, (5.0, 105.0))

    def test_nothing_typed_means_no_offer(self):
        self.assertIsNone(UndoOffer.place(0.0, (500, 300), self.BOUNDS, "", self.CFG))


class FocusRuleTests(unittest.TestCase):
    """规则来自真实 Chrome 的辅助功能输出（见 chrome_focus 模块说明）。"""

    def test_classify(self):
        cases = [
            (("AXTextField", None, True), "text"),
            (("AXTextField", "AXSearchField", True), "text"),
            (("AXTextArea", None, True), "text"),          # textarea / contenteditable / role=textbox
            (("AXComboBox", None, True), "text"),
            (("AXTextField", "AXSecureTextField", True), "secure"),
            (("AXTextField", None, False), "readonly"),
            (("AXCheckBox", None, True), "other"),
            (("AXButton", None, False), "other"),
            (("AXWebArea", None, False), "unavailable"),
            ((None, None, False), "unavailable"),
        ]
        for args, kind in cases:
            with self.subTest(args=args):
                result = classify(*args)
                self.assertEqual(result.kind, kind)
                self.assertEqual(result.editable, kind == "text")

    def test_chrome_executable_paths(self):
        yes = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
               "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
               "/Users/x/Applications/Google Chrome Beta.app/Contents/MacOS/Google Chrome Beta"]
        no = ["/Applications/Safari.app/Contents/MacOS/Safari",
              "/Applications/Google Chrome.app/Contents/Frameworks/Google Chrome Framework.framework/Helpers/x",
              "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"]
        for path in yes:
            self.assertTrue(CHROME_EXECUTABLE.search(path), path)
        for path in no:
            self.assertFalse(CHROME_EXECUTABLE.search(path), path)


class ScriptedFocus:
    def __init__(self, results):
        self.results = list(results)
        self.calls = 0
        self.closed = False

    def check(self):
        self.calls += 1
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]

    def close(self):
        self.closed = True


def wait_for(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.01)
    return predicate()


class FocusWatcherTests(unittest.TestCase):
    def test_retries_until_chrome_exposes_the_field(self):
        focus = ScriptedFocus([FocusResult("unavailable"), FocusResult("unavailable"),
                               FocusResult("text", "AXTextField")])
        watcher = FocusWatcher(focus, delay_s=0.01, retry_s=0.01, give_up_s=1.0)
        try:
            watcher.request(7)
            results = wait_for(watcher.poll)
            self.assertEqual(results, [(7, FocusResult("text", "AXTextField"))])
            self.assertEqual(focus.calls, 3)
        finally:
            watcher.close()
        self.assertTrue(focus.closed)

    def test_gives_up_and_reports_unavailable(self):
        watcher = FocusWatcher(ScriptedFocus([FocusResult("unavailable")]), delay_s=0.01,
                               retry_s=0.01, give_up_s=0.1)
        try:
            watcher.request(1)
            self.assertEqual(wait_for(watcher.poll), [(1, FocusResult("unavailable"))])
        finally:
            watcher.close()

    def test_newer_request_supersedes_pending_one(self):
        watcher = FocusWatcher(ScriptedFocus([FocusResult("other", "AXButton")]), delay_s=0.1)
        try:
            watcher.request(1)
            watcher.request(2)
            results = wait_for(watcher.poll)
            self.assertEqual([token for token, _ in results], [2])
        finally:
            watcher.close()

    def test_extended_request_waits_past_default_give_up(self):
        # 5 unavailable checks take ~0.10 s (> give_up_s=0.04 s, < extended_give_up_s=0.4 s).
        focus = ScriptedFocus([FocusResult("unavailable")] * 4 + [FocusResult("text", "AXTextField")])
        watcher = FocusWatcher(focus, delay_s=0.01, retry_s=0.02, give_up_s=0.04, extended_give_up_s=0.4)
        try:
            watcher.request(9, extended=True)
            results = wait_for(watcher.poll)
            self.assertEqual(results, [(9, FocusResult("text", "AXTextField"))])
        finally:
            watcher.close()


class FakeRecognizer:
    window = 512

    def __init__(self):
        self.vad = FakeVad()

    def new_vad(self):
        return self.vad

    def transcribe(self, samples):
        return f"{len(samples)}个采样。"


class FakeVad:
    """把非零采样当作语音；遇到零采样就结束当前片段。"""

    def __init__(self):
        self.segments, self.current, self.flushed = [], [], False

    def accept_waveform(self, samples):
        if np.any(samples):
            self.current.extend(samples.tolist())
        elif self.current:
            self.segments.append(self.current)
            self.current = []

    def is_speech_detected(self):
        return bool(self.current)

    def empty(self):
        return not self.segments

    @property
    def front(self):
        return type("Segment", (), {"samples": self.segments[0]})

    def pop(self):
        self.segments.pop(0)

    def flush(self):
        self.flushed = True
        if self.current:
            self.segments.append(self.current)
            self.current = []


class FakeStream:
    """把预先排好的音块喂给回调，然后保持“麦克风开着”。"""

    def __init__(self, blocks):
        self.blocks = blocks
        self.closed = threading.Event()

    def __call__(self, callback):
        self.callback = callback
        return self

    def __enter__(self):
        for block in self.blocks:
            self.callback(block.reshape(-1, 1), len(block), None, None)
        return self

    def __exit__(self, *exc):
        self.closed.set()


def collect(listener, until="stopped", timeout=3.0):
    events, deadline = [], time.monotonic() + timeout
    while time.monotonic() < deadline:
        events += listener.poll()
        if any(e.kind == until for e in events):
            break
        time.sleep(0.01)
    return events


class ListenerTests(unittest.TestCase):
    def test_phrase_is_recognized_and_stop_flushes_the_rest(self):
        speech = np.full(1024, 0.1, dtype=np.float32)
        silence = np.zeros(1024, dtype=np.float32)
        stream = FakeStream([speech, silence, speech])
        listener = Listener(FakeRecognizer(), _open_stream=stream)
        listener.start()
        events = collect(listener, until="text")
        self.assertEqual([e.text for e in events if e.kind == "text"], ["1024个采样。"])
        listener.stop()
        events += collect(listener)
        kinds = [e.kind for e in events]
        self.assertEqual([e.text for e in events if e.kind == "text"], ["1024个采样。", "1024个采样。"])
        self.assertEqual(kinds[0], "audio_ready")
        self.assertEqual(set(events[0].info), {"open_s", "first_audio_s"})
        texts = [e for e in events if e.kind == "text"]
        self.assertEqual(texts[0].info["segment_s"], 0.064)  # 1024 / 16000
        self.assertGreaterEqual(texts[0].info["asr_s"], 0.0)
        self.assertEqual(kinds[-1], "stopped")
        self.assertEqual(kinds.count("speech_start"), kinds.count("speech_end"))
        self.assertTrue(stream.closed.is_set())
        self.assertFalse(listener.running or listener.level)

    def test_discard_drops_unrecognized_audio(self):
        stream = FakeStream([np.full(1024, 0.1, dtype=np.float32)])
        listener = Listener(FakeRecognizer(), _open_stream=stream)
        listener.start()
        collect(listener, until="speech_start")
        listener.discard()
        events = collect(listener)
        self.assertFalse([e for e in events if e.kind == "text"])
        self.assertEqual(events[-1].kind, "stopped")

    def test_silent_microphone_is_reported(self):
        with unittest.mock.patch("facepilot.speech.SILENT_MIC_S", 0.05):
            listener = Listener(FakeRecognizer(), _open_stream=FakeStream([np.zeros(1024, np.float32)] * 4))
            listener.start()
            events = collect(listener)
        self.assertEqual([(e.kind, e.detail) for e in events if e.kind != "audio_ready"],
                         [("error", "microphone_silent"), ("stopped", "")])

    def test_empty_recognition_is_still_reported_for_diagnostics(self):
        recognizer = FakeRecognizer()
        recognizer.transcribe = lambda samples: ""
        listener = Listener(recognizer, _open_stream=FakeStream([np.full(1024, 0.1, np.float32),
                                                                 np.zeros(1024, np.float32)]))
        listener.start()
        events = collect(listener, until="text")
        listener.stop()
        text = [e for e in events if e.kind == "text"]
        self.assertEqual([(e.text, e.info["segment_s"]) for e in text], [("", 0.064)])

    def test_open_failure_is_an_event_not_a_crash(self):
        def broken(callback):
            raise OSError("no input device")
        listener = Listener(FakeRecognizer(), _open_stream=broken)
        listener.start()
        events = collect(listener)
        self.assertEqual([e.kind for e in events], ["error", "stopped"])
        self.assertIn("no input device", events[0].detail)


# ---- 引擎集成：假摄像头 / 假人脸 / 假鼠标 / 假焦点检测 / 假麦克风 ----------------

class FakeCamera:
    error = None

    def __init__(self):
        self.seq = 0

    def snapshot(self):
        self.seq += 1
        return self.seq, time.monotonic(), np.zeros((4, 4, 3), dtype=np.uint8)

    def close(self):
        pass


class FakeTracker:
    mouth = 0.0

    def process(self, frame, captured):
        return FaceSignal(True, "Tracking", head=(0.5, 0.5), mouth=self.mouth)

    def close(self):
        pass


class FakeMapper:
    def __init__(self):
        self.neutral = None
        self.closed_mouth = []
        self.point = (400.0, 400.0)

    def calibrate(self, head, now, mouth, closed_threshold):
        self.neutral = (0.5, 0.5)
        return 1.0

    def map(self, head, now):
        return self.point

    def reset(self):
        self.neutral = None


class FakeMouse:
    def __init__(self):
        self.moves, self.clicks, self.typed = [], [], []
        self.where = (0.0, 0.0)

    def move(self, x, y):
        self.moves.append((x, y))
        self.where = (x, y)

    def click(self, x, y, button="left", count=1):
        self.clicks.append((x, y, button, count))

    def type_text(self, text):
        self.typed.append(text)

    def press_backspace(self, count):
        self.typed.append(("backspace", count))

    def position(self):
        return self.where

    def close(self):
        pass


class FakeWatcher:
    def __init__(self, result, hover_result=None):
        self.result, self.requests, self.pending = result, [], []
        self.hover_result, self.hover, self.probes = hover_result, None, 0

    def probe(self, point):
        self.probes += 1
        if self.hover_result is not None:
            self.hover = (tuple(point), self.hover_result, time.monotonic())

    def request(self, token):
        self.requests.append(token)
        self.pending.append((token, self.result))

    def poll(self):
        out, self.pending = self.pending, []
        return out

    def close(self):
        pass


class FakeListener:
    level = 0.3

    def __init__(self):
        self.events = queue.SimpleQueue()
        self.calls = []

    def start(self):
        self.calls.append("start")

    def stop(self):
        self.calls.append("stop")
        self.events.put(SpeechEvent("stopped", time.monotonic()))

    def discard(self):
        self.calls.append("discard")
        # 丢弃后才到达的识别结果不能被输出。
        self.events.put(SpeechEvent("text", time.monotonic(), "不该出现。"))
        self.events.put(SpeechEvent("stopped", time.monotonic()))

    def say(self, *events):
        for kind, text, *info in events:
            self.events.put(SpeechEvent(kind, time.monotonic(), text, info=info[0] if info else None))

    def poll(self):
        out = []
        while not self.events.empty():
            out.append(self.events.get())
        return out

    def close(self):
        pass


class RecordingLog:
    path = None

    def __init__(self):
        self.events = []

    def write(self, kind, **data):
        self.events.append((kind, data))

    def kinds(self):
        return [k for k, _ in self.events]

    def close(self):
        pass


class EngineDictationTests(unittest.TestCase):
    def make_session(self, focus, undo_s=8.0, mode="dwell", dwell="0.15", hover=None, wait_s=1.0):
        args, cfg = app.arguments(["--no-log", "--mode", mode, "--dwell", dwell,
                                   "--mouth-open", "0.5", "--mouth-close", "0.2"])
        args.control = True  # 只在测试里组合：假摄像头 + 假鼠标
        session = Session(args, cfg)
        session.camera, session.tracker, session.mapper = FakeCamera(), FakeTracker(), FakeMapper()
        session.mouse, session.logger = FakeMouse(), RecordingLog()
        session.bounds = (0, 0, 1440, 900)
        session.dictation = DictationController(DictationConfig(wait_s=wait_s, end_silence_s=0.3, move_radius=50,
                                                                undo_s=undo_s))
        session.listener = FakeListener()
        session.focus_watcher = FakeWatcher(focus, hover)
        session.output_ready.set()
        self.session = session
        self.thread = threading.Thread(target=session.run, daemon=True)
        # 听写使用已校准的系统鼠标，启动手势由拖拽集成测试覆盖。
        with (unittest.mock.patch("facepilot.engine.BlinkCalibrator") as blink,
              unittest.mock.patch("facepilot.engine.CALIBRATION_DONE_HOLD_S", 0)):
            blink.return_value.update.return_value = BlinkSettings()
            blink.return_value.progress = 1.0
            blink.return_value.rounds = []
            self.thread.start()
            self.addCleanup(self.stop)
            self.assertTrue(wait_for(lambda: (session.snapshot() or {}).get("calibration", 0) is None))
        self.assertTrue(session.gate.paused)
        session.request("toggle_pause")
        return session

    def stop(self):
        self.session.request("quit")
        self.thread.join(3)

    def state(self):
        return (self.session.snapshot() or {}).get("state")

    def test_click_on_text_field_waits_types_and_ends_on_silence(self):
        s = self.make_session(FocusResult("text", "AXTextField"))
        self.assertTrue(wait_for(lambda: self.state() == "DICTATION_WAIT"))
        self.assertEqual(len(s.mouse.clicks), 1)
        self.assertEqual(s.focus_watcher.requests, [1])
        self.assertEqual(s.listener.calls, ["start"])
        moves = len(s.mouse.moves)
        time.sleep(0.2)
        self.assertEqual(len(s.mouse.moves), moves)  # 听写期间指针冻结
        self.assertEqual(s.snapshot()["dictation"]["state"], WAITING)
        s.listener.say(("speech_start", ""), ("text", "今天下午3点半。"), ("speech_end", ""))
        self.assertTrue(wait_for(lambda: s.listener.calls == ["start", "stop"]))
        self.assertTrue(wait_for(lambda: "dictation_end" in s.logger.kinds()))
        self.assertEqual(s.mouse.typed, ["今天下午3点半。"])
        end = dict(s.logger.events)["dictation_end"]
        self.assertEqual((end["reason"], end["chars"]), ("silence", 8))
        # 日志只记字数，不记文字内容。
        self.assertNotIn("今天", repr(s.logger.events))
        # 停在原处不能再次停留点击同一个输入框。
        self.assertTrue(wait_for(lambda: self.state() == "WAIT_EXIT"))
        time.sleep(0.3)
        self.assertEqual(len(s.mouse.clicks), 1)
        snap = s.snapshot()
        self.assertEqual(snap["dictation"]["state"], IDLE)
        self.assertEqual(snap["dictation"]["text"], "今天下午3点半。")

    def test_head_move_cancels_waiting_and_drops_late_text(self):
        s = self.make_session(FocusResult("text", "AXTextArea"))
        self.assertTrue(wait_for(lambda: self.state() == "DICTATION_WAIT"))
        s.mapper.point = (400.0, 500.0)
        self.assertTrue(wait_for(lambda: "dictation_end" in s.logger.kinds()))
        self.assertEqual(s.listener.calls, ["start", "discard"])
        self.assertEqual(s.mouse.typed, [])
        self.assertEqual(dict(s.logger.events)["dictation_end"]["reason"], "head_moved_cancel")
        stop = dict(s.logger.events)["dictation_stop"]
        self.assertEqual(stop["reason"], "head_moved_cancel")
        self.assertGreater(stop["max_move_px"], 50)
        self.assertGreaterEqual(stop["outside_s"], 0.25)  # 默认需持续出界 0.25 秒

    def test_timing_diagnostics_are_logged_without_text(self):
        s = self.make_session(FocusResult("text", "AXTextField"))
        self.assertTrue(wait_for(lambda: self.state() == "DICTATION_WAIT"))
        s.listener.say(("audio_ready", "", {"open_s": 0.12, "first_audio_s": 0.19}),
                       ("speech_start", ""),
                       ("text", "", {"segment_s": 0.4, "asr_s": 0.02}),
                       ("text", "好的。", {"segment_s": 0.9, "asr_s": 0.05}),
                       ("speech_end", ""))
        self.assertTrue(wait_for(lambda: "dictation_end" in s.logger.kinds()))
        events = s.logger.events
        ready = dict(events)["dictation_mic_ready"]
        self.assertEqual((ready["open_s"], ready["first_audio_s"]), (0.12, 0.19))
        self.assertGreaterEqual(ready["latency_s"], 0)
        self.assertEqual([d for k, d in events if k == "speech_segment"],
                         [{"chars": 0, "segment_s": 0.4, "asr_s": 0.02},
                          {"chars": 3, "segment_s": 0.9, "asr_s": 0.05}])
        self.assertEqual([d["active"] for k, d in events if k == "speech"], [True, False])
        self.assertEqual(s.mouse.typed, ["好的。"])  # 空识别结果不输出
        self.assertNotIn("好的", repr(events))

    def test_password_field_does_not_start_dictation(self):
        s = self.make_session(FocusResult("secure", "AXTextField", "AXSecureTextField"))
        self.assertTrue(wait_for(lambda: s.focus_watcher.requests))
        time.sleep(0.3)
        self.assertEqual(s.listener.calls, [])
        self.assertIn("focus_check", s.logger.kinds())
        self.assertNotIn("dictation_wait", s.logger.kinds())

    def finish_session(self, s, *phrases):
        """点进输入框 → 依次说出 phrases → 静音结束。"""
        self.assertTrue(wait_for(lambda: self.state() == "DICTATION_WAIT"))
        s.listener.say(("speech_start", ""), *[("text", p) for p in phrases], ("speech_end", ""))
        self.assertTrue(wait_for(lambda: "dictation_end" in s.logger.kinds()))

    def test_voice_command_deletes_last_phrase_and_is_not_typed(self):
        s = self.make_session(FocusResult("text", "AXTextField"))
        self.finish_session(s, "今天下午3点。", "改到4点。", "删掉。", "删掉！", "删掉。", "明天见。")
        self.assertEqual(s.mouse.typed, ["今天下午3点。", "改到4点。", ("backspace", 5),
                                         ("backspace", 7), "明天见。"])
        deletes = [d["chars"] for k, d in s.logger.events if k == "dictation_delete"]
        self.assertEqual(deletes, [5, 7, 0])  # 第三次已经没有可删的
        self.assertEqual(dict(s.logger.events)["dictation_end"]["undone"], 2)
        self.assertEqual(s.snapshot()["dictation"]["text"], "明天见。")
        self.assertNotIn("明天", repr(s.logger.events))

    def test_undo_button_deletes_the_session_without_clicking(self):
        s = self.make_session(FocusResult("text", "AXTextField"))
        self.finish_session(s, "你好，", "世界。")
        self.assertTrue(wait_for(lambda: (s.snapshot()["dictation"] or {}).get("undo")))
        undo = s.snapshot()["dictation"]["undo"]
        self.assertEqual(undo["chars"], 6)
        self.assertFalse(undo["hover"])
        self.assertIn("撤销输入", s.snapshot()["message"])
        s.focus_watcher.result = FocusResult("other", "AXButton")  # 这里只验证撤销本身
        s.mapper.point = tuple(undo["point"])  # 头动移到按钮上，停留即确认
        self.assertTrue(wait_for(lambda: "dictation_undo" in s.logger.kinds()))
        self.assertEqual(s.mouse.typed, ["你好，", "世界。", ("backspace", 6)])
        self.assertEqual(len(s.mouse.clicks), 1)  # 只有最初点进输入框那一次
        # 撤销后检查一次焦点；焦点已不在输入框上就不重新待听。
        self.assertTrue(wait_for(lambda: s.focus_watcher.requests == [1, 2]))
        # 提示在执行撤销后的下一帧出现。
        self.assertTrue(wait_for(lambda: "已撤销" in s.snapshot()["message"]))
        snap = s.snapshot()
        self.assertIsNone(snap["dictation"]["undo"])
        self.assertEqual(snap["dictation"]["text"], "")
        self.assertEqual(s.listener.calls, ["start", "stop"])

    def test_undo_restarts_dictation_while_field_keeps_focus(self):
        s = self.make_session(FocusResult("text", "AXTextField"), wait_s=3.0)
        self.finish_session(s, "你好，", "世界。")
        self.assertTrue(wait_for(lambda: (s.snapshot()["dictation"] or {}).get("undo")))
        s.mapper.point = tuple(s.snapshot()["dictation"]["undo"]["point"])
        self.assertTrue(wait_for(lambda: s.listener.calls == ["start", "stop", "start"]))
        self.assertEqual([d["source"] for k, d in s.logger.events if k == "dictation_wait"],
                         ["chrome_text_field", "after_undo"])
        self.assertEqual(len(s.mouse.clicks), 1)  # 重新待听不发真实点击，光标留在原处
        self.assertTrue(wait_for(lambda: "已撤销 6 字，请重新说" in s.snapshot()["message"]))
        self.assertEqual(self.state(), "DICTATION_WAIT")
        # 从撤销按钮回看输入框（原听写起点）不算移动头部。
        s.mapper.point = (400.0, 400.0)
        time.sleep(0.9)  # 超过默认宽限期 + 持续判定
        self.assertEqual(self.state(), "DICTATION_WAIT")
        s.listener.say(("speech_start", ""), ("text", "你好。"), ("speech_end", ""))
        self.assertTrue(wait_for(lambda: s.mouse.typed[-1] == "你好。"))

    def test_dual_mode_mouth_on_undo_button_needs_no_dwell(self):
        # 停留 5 秒才锁定：撤销要是还走停留，测试期间根本不会发生。
        s = self.make_session(FocusResult("other", "AXButton"), mode="dual", dwell="5")
        self.assertTrue(wait_for(lambda: self.state() in ("READY", "DWELLING")))
        s.request("dictate")
        self.finish_session(s, "好的。")
        self.assertTrue(wait_for(lambda: (s.snapshot()["dictation"] or {}).get("undo")))
        s.mapper.point = tuple(s.snapshot()["dictation"]["undo"]["point"])
        self.assertTrue(wait_for(lambda: (self.state(), s.snapshot()["label"]) == ("ARMED", "张嘴即确认")))
        self.assertTrue(s.snapshot()["dictation"]["undo"]["hover"])
        s.tracker.mouth = 0.8
        time.sleep(0.3)
        s.tracker.mouth = 0.0
        self.assertTrue(wait_for(lambda: "dictation_undo" in s.logger.kinds()))
        self.assertEqual(s.mouse.typed, ["好的。", ("backspace", 3)])
        self.assertEqual(s.mouse.clicks, [])

    def test_hover_over_text_field_shows_voice_hint(self):
        s = self.make_session(FocusResult("other", "AXButton"), mode="dual", dwell="5",
                              hover=FocusResult("text", "AXTextField"))
        self.assertTrue(wait_for(lambda: self.state() == "DWELLING"))
        self.assertTrue(wait_for(lambda: (s.snapshot()["dictation"] or {}).get("hover")))
        self.assertIn("即可开始语音输入", s.snapshot()["message"])
        self.assertIn("hover_editable", s.logger.kinds())
        s.focus_watcher.hover_result = FocusResult("other", "AXButton")
        self.assertTrue(wait_for(lambda: not s.snapshot()["dictation"]["hover"]))

    def test_clicking_elsewhere_withdraws_the_undo_button(self):
        s = self.make_session(FocusResult("other", "AXButton"))
        self.assertTrue(wait_for(lambda: s.focus_watcher.requests))
        s.focus_watcher.result = FocusResult("text", "AXTextField")
        s.mapper.point = (800.0, 200.0)  # 点进另一个输入框
        self.finish_session(s, "好的。")
        self.assertTrue(wait_for(lambda: (s.snapshot()["dictation"] or {}).get("undo")))
        clicks = len(s.mouse.clicks)
        s.focus_watcher.result = FocusResult("other", "AXButton")
        s.mapper.point = (200.0, 200.0)  # 停在别处点击
        self.assertTrue(wait_for(lambda: len(s.mouse.clicks) > clicks))
        self.assertTrue(wait_for(lambda: s.snapshot()["dictation"]["undo"] is None))
        self.assertIn(("undo_offer_end", {"reason": "other_click"}), s.logger.events)
        self.assertNotIn(("backspace", 3), s.mouse.typed)

    def test_undo_button_times_out(self):
        s = self.make_session(FocusResult("text", "AXTextField"), undo_s=0.3)
        self.finish_session(s, "好的。")
        self.assertTrue(wait_for(lambda: (s.snapshot()["dictation"] or {}).get("undo")))
        self.assertTrue(wait_for(lambda: ("undo_offer_end", {"reason": "timeout"}) in s.logger.events))
        self.assertIsNone(s.snapshot()["dictation"]["undo"])
        self.assertEqual(s.mouse.typed, ["好的。"])

    def test_keyboard_pause_discards_dictation(self):
        s = self.make_session(FocusResult("text", "AXTextField"))
        self.assertTrue(wait_for(lambda: self.state() == "DICTATION_WAIT"))
        s.request("toggle_pause")
        self.assertTrue(wait_for(lambda: "dictation_end" in s.logger.kinds()))
        self.assertEqual(s.listener.calls, ["start", "discard"])
        self.assertEqual(dict(s.logger.events)["dictation_end"]["reason"], "paused")
        self.assertEqual(s.mouse.typed, [])

    def test_hover_editable_click_with_unavailable_focus_shows_retry_hint(self):
        s = self.make_session(FocusResult("unavailable", "AXWebArea"), mode="dwell", dwell="0.25",
                              hover=FocusResult("text", "AXTextField"))
        self.assertTrue(wait_for(lambda: "focus_check" in s.logger.kinds()))
        self.assertTrue(wait_for(lambda: "输入框尚未就绪" in (s.snapshot() or {}).get("message", "")))

    def test_control_session_summary_records_active_time_and_clicks(self):
        s = self.make_session(FocusResult("other", "AXButton"), mode="dwell", dwell="0.15")
        self.assertTrue(wait_for(lambda: len(s.mouse.clicks) >= 1))
        time.sleep(0.15)
        self.stop()
        self.assertEqual(s.summary["task"], "control")
        self.assertTrue(s.summary["completed"])
        self.assertGreater(s.summary["active_seconds"], 0.0)
        self.assertGreaterEqual(s.summary["clicks"], 1)


class CliTests(unittest.TestCase):
    def test_dictation_flags(self):
        args, _ = app.arguments(["--no-log", "--dictation", "--listen-wait", "4", "--dictation-radius", "90"])
        self.assertTrue(args.dictation)
        self.assertEqual((args.dictation_config.wait_s, args.dictation_config.move_radius), (4.0, 90.0))
        args, _ = app.arguments(["--no-log"])
        self.assertFalse(args.dictation)

    def test_dictation_needs_a_camera_and_the_model(self):
        with self.assertRaises(SystemExit):
            app.arguments(["--simulate", "--dictation"])
        with self.assertRaises(SystemExit):
            app.arguments(["--dictation", "--speech-model", "/nonexistent"])
        with self.assertRaises(SystemExit):
            app.arguments(["--listen-wait", "0"])


if __name__ == "__main__":
    unittest.main()
