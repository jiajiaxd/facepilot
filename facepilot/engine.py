"""感知 + 状态机 + 输出的主循环，与界面无关。

``Session`` 在一个线程里运行；界面线程只通过 ``snapshot()``、``frame_jpeg()``
读取状态，通过 ``request()`` 投递命令。命令在引擎线程里执行，避免竞争。
"""
from dataclasses import asdict, replace
import json
import math
import queue
import sys
import threading
import time

from . import __version__
from .blink import BlinkCalibrator
from .dictation import (WAITING, LISTENING, FINISHING, DictationController, UndoOffer,
                        backspaces_for, is_delete_command)
from .drag import BlinkDrag
from .experiment import EventLog, Practice
from .interaction import GateResult, IntentGate
from .mouth_calibration import MouthCalibrator
from . import texts

CALIBRATION_DONE_HOLD_S = 1.5
COMMANDS = ("toggle_pause", "recenter", "recalibrate_mouth", "recalibrate_blink", "dictate", "quit")
# GateResult.state shown while dictation owns the session (the gate is idle then).
DICTATION_RESULT_STATES = {WAITING: "DICTATION_WAIT", LISTENING: "DICTATING", FINISHING: "DICTATION_FINISH"}
NOTICE_S = 5.0
HINT_S = 2.5        # 听写中“已删除上一句”这类短提示
HOVER_FRESH_S = 0.6  # 指针下方输入框的命中结果多久内有效
HOVER_STATES = {("DWELLING", "keep_pointer_still"), ("ARMED", "open_then_close_to_click"),
                ("WAIT_EXIT", "move_outside_previous_dwell_region"),
                ("WAIT_EXIT", "idle_after_expire")}
# 单帧多人误检/瞬时丢脸的防抖宽限：必须小于 GateConfig.max_frame_gap_s（0.35 秒），
# 宽限期内冻结输出且不推进点击，超时则立即 fail-closed 暂停。
TRANSIENT_LOSS_REASONS = frozenset({"Multiple faces", "No face"})
TRACKING_GLITCH_GRACE_S = 0.22


class TrackingGuard:
    """瞬时丢脸/多人误检的短时防抖（宽限期内冻结输出，超时仍 fail-closed 暂停）。"""

    def __init__(self, grace_s: float = TRACKING_GLITCH_GRACE_S):
        self.grace_s = float(grace_s)
        self._since = None
        self._reason = ""

    def reset(self) -> None:
        self._since = None
        self._reason = ""

    def on_valid(self, now: float):
        if self._since is None:
            return None
        record = {"reason": self._reason, "duration_s": round(max(0.0, now - self._since), 3)}
        self.reset()
        return record

    def should_hold(self, now: float, reason: str, *, active: bool) -> bool:
        if not active or self.grace_s <= 0 or reason not in TRANSIENT_LOSS_REASONS:
            self.reset()
            return False
        if self._since is None:
            self._since = now
            self._reason = reason
            return True
        self._reason = reason
        if now - self._since < self.grace_s:
            return True
        self.reset()
        return False


class Session:
    def __init__(self, args, cfg):
        self.args, self.cfg = args, cfg
        self.practice = Practice(args.task, args.trials, args.target_radius, args.duration, args.seed)
        self.gate = IntentGate(cfg, paused=True)
        self.drag = BlinkDrag(cfg) if args.control or args.task == "drag" else None
        self.bounds = Practice.AREA
        self.mouse = self.tracker = self.camera = self.logger = self.mapper = None
        # 语音输入（--dictation）：状态机、麦克风监听器、Chrome 输入框检测。
        self.dictation = self.listener = self.focus_watcher = None
        self.summary = None
        self.summary_written = False
        self._commands = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._snapshot = None
        self._frame = (0, None)
        self._closed = False
        # 系统模式下由界面在叠加层确认点击穿透后放行；其他情况不需要等待。
        self.output_ready = threading.Event()
        if not args.control:
            self.output_ready.set()

    # ---- 界面线程可调用 -------------------------------------------------
    def request(self, command):
        if command not in COMMANDS:
            raise ValueError(f"未知命令：{command}")
        self._commands.put(command)

    def snapshot(self):
        with self._lock:
            return self._snapshot

    def frame_jpeg(self, since=0, width=320, quality=72):
        """返回 (seq, JPEG bytes)；画面没有更新时返回 (seq, None)。"""
        with self._lock:
            seq, frame = self._frame
        if frame is None or seq == since:
            return seq, None
        import cv2
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return seq, data.tobytes() if ok else None

    # ---- 生命周期 -------------------------------------------------------
    def open(self):
        args, cfg = self.args, self.cfg
        from .vision import FaceTracker, HeadMapper, LatestCamera
        if args.control:
            from .macos import MacMouse
            self.mouse = MacMouse()
            if not self.mouse.trusted():
                raise PermissionError(
                    "请先在 macOS 系统设置 → 隐私与安全性 → 辅助功能中允许启动 Python 的应用"
                    "（Terminal / iTerm / VS Code），完全退出并重新打开该应用，再运行 --control。"
                )
            self.bounds = self.mouse.bounds
        self.mapper = HeadMapper(self.bounds, args.gain, args.smoothing, args.precision_gain)
        if not args.simulate:
            if not args.model.is_file():
                raise RuntimeError("缺少模型文件。请运行：python scripts/download_model.py")
            self.tracker = FaceTracker(args.model)
            record_dir = args.log_dir if args.control and not args.no_record else None
            self.camera = LatestCamera(args.camera, record_dir=record_dir)
        else:
            self.gate.set_paused(False)
        if args.dictation:
            from .speech import Listener, Recognizer
            self.listener = Listener(Recognizer(args.speech_model, args.speech_language))
            self.dictation = DictationController(args.dictation_config)
            if args.control:
                from .chrome_focus import ChromeFocus, FocusWatcher
                self.focus_watcher = FocusWatcher(ChromeFocus())

        self.logger = EventLog(args.log_dir, {"version": __version__, "mode": args.mode,
            "task": "control" if args.control else args.task,
            "simulated": args.simulate, "control": args.control, "config": asdict(cfg),
            "action": args.action, "gain": args.gain, "smoothing_s": args.smoothing,
            "precision_gain": args.precision_gain,
            "target_radius": args.target_radius, "seed": args.seed,
            "profile": args.profile, "mouth_threshold_source": args.mouth_source,
            "ui": "headless" if args.headless else "pywebview",
            "dictation": asdict(args.dictation_config) if args.dictation else None,
            "speech_language": args.speech_language if args.dictation else None,
            "coordinate_units": "CGDisplayBounds global coordinates" if args.control else "practice canvas pixels",
            # 状态机诊断记录（dwell / mouth_gesture / armed_end）的格式版本；旧日志没有这一项。
            "gate_diagnostics": 1},
            enabled=not args.no_log)
        if self.logger.path:
            print(f"事件日志：{self.logger.path}")
        print("头动定位，不是眼动注视。短张嘴后闭嘴＝选择；长张嘴＝暂停/恢复。")
        if args.control:
            print(f"系统鼠标输出启动时处于暂停状态。先闭嘴，再持续张嘴 {cfg.pause_hold_s:g} 秒开始。")
        else:
            print("仅虚拟靶场，不会发送系统鼠标事件。")
        if self.focus_watcher:
            print("语音输入已开启：在 Chrome 里点进输入框后直接说话；移动头部取消。")
        elif self.listener:
            print("语音输入已开启：按 D 开始听写（虚拟靶场只显示识别结果，不输入到其他应用）。")

    def close(self):
        """释放资源。清理失败且没有其他异常在传播时抛出 RuntimeError。"""
        if self._closed:
            return
        self._closed = True
        error_in_flight = sys.exc_info()[0] is not None
        cleanup_errors = []
        # MacMouse 内部负责补发未完成的抬起事件。
        # 先关麦克风和 Chrome 辅助功能（恢复改动过的属性），再关其他资源。
        for resource in (self.listener, self.focus_watcher, self.mouse, self.camera, self.tracker, self.logger):
            if resource:
                try:
                    resource.close()
                except Exception as exc:
                    cleanup_errors.append(str(exc))
        if cleanup_errors:
            detail = "；".join(cleanup_errors)
            if not error_in_flight:
                raise RuntimeError(f"资源清理失败：{detail}")
            print(f"清理时还报告了：{detail}", file=sys.stderr)

    # ---- 主循环 ---------------------------------------------------------
    def run(self, stop=None, interactive=True):
        """运行到退出命令、``stop`` 被设置、超时或（无界面时）任务完成。"""
        import cv2
        from .vision import FaceSignal, HeadMapper

        args, gate, practice, mapper, logger = self.args, self.gate, self.practice, self.mapper, self.logger
        cfg = self.cfg
        bounds = self.bounds
        camera, tracker, mouse = self.camera, self.tracker, self.mouse
        drag = self.drag
        virtual_drag = practice.task == "drag"
        blink_cal = BlinkCalibrator(cfg.max_frame_gap_s) if drag is not None and not args.simulate else None
        mouse_region = getattr(mouse, "drag_region", None)
        stop = stop or threading.Event()

        start = previous = time.monotonic()
        previously_active = False
        seq = -1
        result = GateResult("PAUSED", (bounds[0] + bounds[2] / 2, bounds[1] + bounds[3] / 2))
        signal = None
        fps = 0.0
        last_processed = None
        last_state = None
        last_valid = False
        calibration = None if args.simulate else 0.0
        mouth_cal = MouthCalibrator() if args.calibrate_mouth else None
        if mouth_cal is None and not args.simulate:
            print(f"张嘴阈值（{args.mouth_source}）：张开 {cfg.mouth_open:g}，闭合 {cfg.mouth_close:g}")
        message = "请保持头部不动、闭嘴 1.5 秒，以设定中立位置。"
        selection = None
        selection_id = 0
        # 校准全部完成后留出时间提示，避免把校准动作当成操作。
        start_after = None
        blink_completed = False
        last_output = None
        takeover_since = None
        held_for_overlay = False
        # ---- 语音输入 ----
        dictation, listener, watcher = self.dictation, self.listener, self.focus_watcher
        live_point = None          # 最新的未冻结头动指针；跟踪无效时为 None
        focus_token = 0            # 只接受最近一次点击（或撤销）的输入框检测结果
        focus_source = "chrome_text_field"
        focus_undone = 0           # 撤销后重新检测焦点时，刚撤销的字数
        focus_was_hover_editable = False
        redo_chars = 0             # 本次待听是撤销 N 字后自动开始的
        hover_editable = False     # 指针正停在 Chrome 输入框上（只用于提示）
        dictation_text = ""        # 最近识别的文字，只给界面显示，不写日志
        undo = None                # 听写结束后的“撤销输入”虚拟按钮（UndoOffer）
        notice, notice_until = "", 0.0
        tracking_guard = TrackingGuard()
        control_active_s = 0.0
        control_clicks = 0

        def dictating():
            return dictation is not None and dictation.active

        def cancel_drag(reason):
            if drag is None:
                return
            if drag.dragging:
                if mouse:
                    mouse.button_up()
                else:
                    practice.cancel_drag()
                logger.write("os_drag_cancel" if mouse else "drag_cancel", reason=reason)
            drag.reset()

        def drag_region(point):
            if virtual_drag:
                return practice.drag_region(point)
            point = HeadMapper.clamp_output(point, bounds)
            if mouse_region and self.output_ready.is_set() and not (undo and undo.contains(point)):
                return mouse_region(point)
            return None

        def update_intent(now, captured, point, signal):
            if drag is not None:
                return drag.update(now, captured, point, signal, gate, drag_region, virtual=virtual_drag)
            return gate.update(now, point, signal.mouth)

        def start_dictation(now, source, undone=0):
            nonlocal dictation_text, redo_chars, notice_until
            if drag is not None and drag.dragging:
                return False
            if (dictation is None or dictation.active or live_point is None or gate.paused
                    or calibration is not None or start_after is not None or practice.done):
                return False
            withdraw_undo("new_dictation")
            redo_chars = undone
            if undone:
                notice_until = 0.0  # “已撤销”并入待听提示，不再盖住它
            # 撤销后重听：撤销按钮和原输入框之间都算“没动”，回看输入框不会取消。
            also = dictation.last_anchor if source == "after_undo" else None
            dictation.start(now, live_point, also)
            cancel_drag("dictation")
            gate.reset()
            listener.start()
            dictation_text = ""
            logger.write("dictation_wait", source=source)
            return True

        def stop_dictation(reason):
            if dictation is not None and dictation.request_stop(reason):
                (listener.discard if dictation.discarding else listener.stop)()
                logger.write("dictation_stop", reason=reason, **dictation.movement(time.monotonic()))

        def withdraw_undo(reason):
            nonlocal undo
            if undo is not None:
                logger.write("undo_offer_end", reason=reason)
                undo = None
                gate.set_instant_zone(None)

        def offer_undo(now):
            """听写结束：本次还留在输入框里的文字可以用虚拟按钮一次撤销。"""
            nonlocal undo
            if not mouse or gate.paused:
                return
            undo = UndoOffer.place(now, result.point, bounds, dictation.text, dictation.config)
            if undo is not None:
                logger.write("undo_offered", chars=undo.count)
                # 停留 + 张嘴模式：按钮上不用停留，张嘴即撤销。
                if args.mode == "dual":
                    gate.set_instant_zone(undo.center, undo.radius)

        def perform_undo(now):
            """退格删掉整次听写；返回删掉的字数（失败为 0）。"""
            nonlocal undo, dictation_text, notice, notice_until
            count, undo = undo.count, None
            gate.set_instant_zone(None)
            try:
                mouse.press_backspace(count)
            except (PermissionError, RuntimeError, ValueError) as exc:
                logger.write("dictation_error", detail=str(exc))
                notice, notice_until = texts.DICTATION_ERRORS["default"], now + NOTICE_S
                return 0
            logger.write("dictation_undo", chars=count)
            dictation_text = ""
            notice, notice_until = texts.undone(count), now + NOTICE_S
            return count

        def delete_last_phrase():
            """语音命令“删掉”：退格删去上一句（光标在听写期间不会移动）。"""
            nonlocal dictation_text, notice, notice_until
            phrase = dictation.undo_last()
            count = backspaces_for(phrase) if phrase is not None else 0
            if count and mouse:
                try:
                    mouse.press_backspace(count)
                except (PermissionError, RuntimeError, ValueError) as exc:
                    # 已从记录中去掉：之后的整段撤销只会少删，不会删到原有内容。
                    logger.write("dictation_error", detail=str(exc))
                    stop_dictation("error")
                    return
            logger.write("dictation_delete", chars=count)
            dictation_text = dictation.text[-120:]
            notice = texts.deleted(count) if phrase is not None else texts.NOTHING_TO_DELETE
            notice_until = time.monotonic() + HINT_S

        def deliver(text):
            """把一句识别结果输出到焦点控件（系统模式）或仅显示（靶场）。"""
            nonlocal dictation_text
            if is_delete_command(text):
                delete_last_phrase()
                return
            if mouse:
                try:
                    mouse.type_text(text)
                except (PermissionError, RuntimeError) as exc:
                    logger.write("dictation_error", detail=str(exc))
                    stop_dictation("error")
                    return
                logger.write("text_typed", chars=len(text))
            else:
                logger.write("practice_dictation", chars=len(text))
            dictation.typed(text)
            dictation_text = dictation.text[-120:]

        def apply_mouth_thresholds(thresholds):
            nonlocal cfg
            cfg = replace(cfg, mouth_open=thresholds.mouth_open, mouth_close=thresholds.mouth_close)
            self.cfg = cfg
            gate.config = cfg
            logger.write("mouth_calibration_complete", **thresholds.as_record())
            print(f"张嘴阈值（已校准）：张开 {cfg.mouth_open:g}，闭合 {cfg.mouth_close:g}；"
                  f"闭嘴 P95 {thresholds.closed_p95:g}，峰值 {', '.join(f'{p:g}' for p in thresholds.peaks)}")
            if args.profile_path is None:
                print("未保存。加上 --profile 名称，下次即可复用这组阈值。")
                return
            from .app import save_profile
            try:
                save_profile(args.profile_path, thresholds)
                print(f"已保存到 {args.profile_path}")
            except OSError as exc:
                print(f"无法保存个人档案：{exc}", file=sys.stderr)
                logger.write("profile_save_failed", error=str(exc))

        def restart_mouth_calibration():
            nonlocal mouth_cal, start_after
            start_after = None
            mouth_cal = MouthCalibrator()
            if mapper.neutral is not None:
                mouth_cal.begin(mapper.closed_mouth)
            gate.set_paused(True)
            cancel_drag("recalibration")
            logger.write("mouth_recalibration_requested")
            return 0.0

        while not stop.is_set():
            # ---- 界面命令（原先的键盘处理） ----
            quit_requested = False
            while True:
                try:
                    command = self._commands.get_nowait()
                except queue.Empty:
                    break
                if command == "quit":
                    quit_requested = True
                elif command == "toggle_pause" and calibration is None and not practice.done:
                    cancel_drag("keyboard_pause")
                    tracking_guard.reset()
                    gate.set_paused(not gate.paused)
                    logger.write("pause" if gate.paused else "resume", reason="keyboard")
                    if gate.paused:
                        stop_dictation("paused")
                        withdraw_undo("paused")
                elif command == "recenter" and not args.simulate:
                    cancel_drag("recalibration")
                    tracking_guard.reset()
                    stop_dictation("recalibration")
                    withdraw_undo("recalibration")
                    start_after = None
                    mapper.reset()
                    gate.set_paused(True)
                    calibration = 0.0
                    logger.write("recalibration_requested")
                elif command == "recalibrate_mouth" and not args.simulate:
                    tracking_guard.reset()
                    stop_dictation("recalibration")
                    withdraw_undo("recalibration")
                    calibration = restart_mouth_calibration()
                elif command == "recalibrate_blink" and drag is not None and not args.simulate and not practice.done:
                    stop_dictation("recalibration")
                    withdraw_undo("recalibration")
                    cancel_drag("recalibration")
                    blink_cal = BlinkCalibrator(cfg.max_frame_gap_s)
                    start_after, calibration = None, 0.0
                    gate.set_paused(True)
                    logger.write("blink_calibration_started")
                elif command == "dictate" and dictation is not None:
                    # 手动开始/结束（协助者用键盘测试）；结束时已说的话照常输出。
                    if dictation.active:
                        stop_dictation("manual")
                    elif not start_dictation(time.monotonic(), "keyboard"):
                        notice, notice_until = texts.DICTATION_UNAVAILABLE, time.monotonic() + NOTICE_S
            if quit_requested:
                break

            now = time.monotonic()
            wall = now - start
            if args.max_seconds and wall >= args.max_seconds:
                break

            # ---- 语音输入事件：识别结果、说话起止、麦克风结束 ----
            if listener is not None:
                for event in listener.poll():
                    if event.kind == "audio_ready":
                        # 诊断：从开始待听到收到第一块音频（麦克风真正可用）用了多久。
                        if dictation.active and dictation.started_at is not None:
                            logger.write("dictation_mic_ready",
                                         latency_s=round(event.time - dictation.started_at, 3),
                                         **(event.info or {}))
                    elif event.kind in ("speech_start", "speech_end"):
                        if dictation.active:
                            logger.write("speech", active=event.kind == "speech_start")
                        was = dictation.state
                        dictation.speech(event.time, event.kind == "speech_start")
                        if was == WAITING and dictation.state == LISTENING:
                            logger.write("dictation_listening")
                    elif event.kind == "text":
                        if dictation.active and not dictation.discarding:
                            if event.info:
                                # 只记时长和字数，不记文字内容。
                                logger.write("speech_segment", chars=len(event.text), **event.info)
                            if event.text:
                                deliver(event.text)
                    elif event.kind == "error":
                        logger.write("dictation_error", detail=event.detail)
                        print(f"语音输入出错：{event.detail}", file=sys.stderr)
                        notice = texts.DICTATION_ERRORS.get(event.detail, texts.DICTATION_ERRORS["default"])
                        notice_until = now + NOTICE_S
                        stop_dictation("error")
                    elif event.kind == "stopped" and dictation.active:
                        dictation.request_stop("error")  # 未经请求就结束时按出错处理
                        offer_undo(now)
                        logger.write("dictation_end", **dictation.finish(now))
                        # 停在输入框上不能再次停留点击（否则会重新聚焦、再次开始听写）。
                        if live_point is not None:
                            gate.require_exit(live_point)
                        else:
                            gate.reset()
            if watcher is not None:
                for token, focus in watcher.poll():
                    logger.write("focus_check", **focus.as_record())
                    if token == focus_token:
                        if focus.editable:
                            start_dictation(now, focus_source, undone=focus_undone)
                        elif focus_was_hover_editable and focus.kind == "unavailable":
                            notice, notice_until = texts.FOCUS_RETRY_HINT, now + HINT_S
                        focus_was_hover_editable = False
            processed = False
            received_frame = False
            holding_glitch = False
            frame = None
            if args.simulate:
                phase = wall % (6.0 if virtual_drag else 5.0)
                target = practice.target
                blend = min(1.0, phase / 0.8)
                live_point = (390 + blend * (target[0] - 390), 395 + blend * (target[1] - 395))
                mouth = 0.85 if 2.1 <= phase <= 2.45 else 0.05
                blink = 0.0
                if virtual_drag:
                    blink = .85 if any(t <= phase < t + .12 for t in (1.0, 1.3, 1.6)) else .03
                    travel = min(1.0, max(0.0, (phase - 2.0) / 1.5))
                    live_point = tuple(a + travel * (b - a) for a, b in zip(target, practice.destination))
                    mouth = .85 if 4.2 <= phase < 4.5 else .05
                    drag.last_point = live_point
                signal = FaceSignal(True, "Synthetic signals", mouth=mouth, blink_left=blink, blink_right=blink)
                result = update_intent(now, now, live_point, signal)
                processed = True
                received_frame = True
                message = "模拟输入：只演示软件流程，不衡量摄像头识别精度。"
            else:
                item = camera.snapshot()
                if item is not None and item[0] != seq:
                    seq, captured, raw = item
                    frame = cv2.flip(raw, 1) if not args.no_mirror else raw
                    signal = tracker.process(frame, captured)
                    now = time.monotonic()
                    if now - captured > cfg.max_frame_gap_s:
                        signal.valid, signal.reason = False, "Frame too old"
                    processed = True
                    received_frame = True
                    if signal.valid and mapper.neutral is None:
                        tracking_guard.reset()
                        calibration = mapper.calibrate(signal.head, now, signal.mouth, cfg.mouth_close)
                        result = GateResult("PAUSED", result.point, calibration)
                        if mapper.neutral is not None:
                            logger.write("calibration_complete")
                            if mouth_cal is not None:
                                # 第 2 步：闭嘴基线取自中立校准窗口。
                                mouth_cal.begin(mapper.closed_mouth)
                                calibration = 0.0
                            else:
                                calibration = 0.0 if blink_cal is not None else None
                                # 靶场校准后直接开始；真实桌面需要明确的开始手势。
                                gate.set_paused(blink_cal is not None or args.control or practice.done)
                    elif signal.valid and mouth_cal is not None:
                        tracking_guard.reset()
                        # 这里不更新状态机，因此不会产生点击或暂停。
                        thresholds = mouth_cal.update(now, signal.mouth)
                        calibration = mouth_cal.progress
                        result = GateResult("PAUSED", result.point, calibration)
                        if thresholds is not None:
                            apply_mouth_thresholds(thresholds)
                            mouth_cal = None
                            blink_completed = False
                            calibration = 0.0 if blink_cal is not None else 1.0
                            start_after = None if blink_cal is not None else now + CALIBRATION_DONE_HOLD_S
                    elif signal.valid and blink_cal is not None:
                        settings = blink_cal.update(captured, signal.blink_left, signal.blink_right)
                        calibration = blink_cal.progress
                        result = GateResult("PAUSED", result.point, calibration)
                        if settings is not None:
                            drag.blinks.settings = settings
                            drag.reset()
                            logger.write("blink_calibration_complete", **settings.as_record(), rounds=blink_cal.rounds)
                            blink_cal = None
                            calibration = 1.0
                            blink_completed = True
                            start_after = now + CALIBRATION_DONE_HOLD_S
                    elif signal.valid and start_after is not None:
                        tracking_guard.reset()
                        result = GateResult("PAUSED", result.point, 1.0)
                        if now >= start_after:
                            start_after = calibration = None
                            gate.set_paused(args.control or practice.done)
                    elif signal.valid:
                        glitch = tracking_guard.on_valid(now)
                        if glitch is not None:
                            logger.write("tracking_glitch_recovered", **glitch)
                        live_point = (drag.map_pointer(mapper, signal, now, result.point)
                                      if drag is not None and not gate.paused and not dictating()
                                      else mapper.map(signal.head, now))
                        if dictating():
                            # 说话会让下巴大幅运动：听写期间不更新状态机，指针冻结。
                            result = GateResult(DICTATION_RESULT_STATES[dictation.state], result.point,
                                                dictation.wait_progress(now), reason="dictation")
                        else:
                            result = update_intent(now, captured, live_point, signal)
                    else:
                        cancel_drag("tracking_lost")
                        if blink_cal is not None:
                            blink_cal.interrupt()
                        live_point = None
                        can_debounce = (not gate.paused and calibration is None and start_after is None
                                        and not dictating() and not practice.done)
                        if tracking_guard.should_hold(now, signal.reason, active=can_debounce):
                            holding_glitch = True
                            result = replace(result, events=(), records=())
                        else:
                            if mapper.neutral is None:
                                mapper.reset()
                                calibration = 0.0
                            elif mouth_cal is not None:
                                mouth_cal.restart()
                                calibration = 0.0
                            result = gate.update(now, result.point, 0.0, valid=False)
                elif item is None or now - item[1] > cfg.max_frame_gap_s:
                    cancel_drag("tracking_lost")
                    if blink_cal is not None:
                        blink_cal.interrupt()
                    tracking_guard.reset()
                    live_point = None
                    signal = FaceSignal(False, camera.error or "Waiting for fresh camera frame")
                    result = gate.update(now, result.point, 0.0, valid=False)
                    # 摄像头断档期间绝不推进校准计时。
                    if mapper.neutral is None:
                        mapper.reset()
                        calibration = 0.0
                    elif mouth_cal is not None:
                        mouth_cal.restart()
                        calibration = 0.0
                    processed = True

                if start_after is not None:
                    complete = ("三轮眨眼校准完成。" if blink_completed
                                else f"张嘴校准完成：张开 {cfg.mouth_open:.2f}，闭合 {cfg.mouth_close:.2f}。")
                    message = (complete +
                               f"请闭嘴，{max(0.0, start_after - now):.1f} 秒后开始。")
                elif calibration is not None and mapper.neutral is not None and mouth_cal is not None:
                    done = len(mouth_cal.peaks)
                    message = (texts.MOUTH_ERRORS.get(mouth_cal.error, "") if mouth_cal.error and not done else
                               f"张嘴校准：像平时轻松确认那样张嘴再闭上，不必用力张大（{done}/{mouth_cal.gestures}）。")
                elif calibration is not None and mapper.neutral is not None and blink_cal is not None:
                    message = blink_cal.message
                elif calibration is not None:
                    message = "中立头姿校准：保持头部不动、闭嘴 1.5 秒。"
                elif holding_glitch and signal is not None:
                    reason = texts.face_reason(signal.reason)
                    message = f"{reason}（短暂中断，指针已冻结，恢复后自动继续）。"
                elif signal is not None and not signal.valid:
                    reason = texts.face_reason(signal.reason)
                    message = (f"{reason}。控制已暂停。" if camera.error else
                               f"{reason}。已暂停：恢复跟踪后，先闭嘴，再长张嘴继续。")
                elif gate.paused:
                    if gate.close_alert:
                        message = "未先闭嘴复位，这次张嘴不计数：请先完全闭嘴片刻，再重新长张嘴恢复！"
                    elif result.reason == "keep_holding_to_resume":
                        message = f"继续张嘴，满 {cfg.pause_hold_s:g} 秒即恢复。"
                    else:
                        message = f"已暂停：先闭嘴，再持续张嘴 {cfg.pause_hold_s:g} 秒恢复。"
                elif result.state == "ARMED" and result.reason == "mouth_too_short_retry":
                    message = "张嘴太短，没有选择。目标仍锁定：闭嘴后再短暂张嘴一次即可；移开即取消。"
                elif result.state == "ARMED":
                    message = (f"目标已锁定：短暂张嘴（{cfg.mouth_min_s:g}–{cfg.mouth_max_s:g} 秒）后闭嘴确认；"
                               "移开即取消。")
                elif result.state == "MOUTH_OPEN" and result.reason == "close_mouth_to_rearm":
                    message = ("未先闭嘴复位，这次张嘴不计数：请先完全闭嘴片刻，再重新张嘴！"
                               if gate.close_alert else "这次张嘴不计数：请先完全闭嘴片刻，再重新张嘴。")
                elif result.state == "MOUTH_OPEN" and result.reason == "keep_holding_to_pause":
                    message = f"现在闭嘴不会选择；继续张嘴到 {cfg.pause_hold_s:g} 秒即暂停。"
                elif result.state == "MOUTH_OPEN" and result.reason == "hold_long_for_pause":
                    message = f"还没有锁定目标，闭嘴不会选择；持续张嘴 {cfg.pause_hold_s:g} 秒会暂停。"
                elif result.state == "MOUTH_OPEN":
                    message = (f"持续张嘴 {cfg.pause_hold_s:g} 秒会暂停；闭嘴则取消。" if args.mode == "dwell"
                               else f"现在闭嘴即可确认选择；继续张嘴到 {cfg.pause_hold_s:g} 秒会暂停。")
                elif result.state == "WAIT_EXIT" and result.reason == "idle_after_expire":
                    message = "已静置待机：移开指针（或轻张嘴一次）即可重新瞄准。"
                elif result.state == "WAIT_EXIT":
                    message = "停留选择已完成。移出上一次的目标区域后才能再次选择。"
                else:
                    message = ("转动头部瞄准。短暂张嘴后闭嘴即选择。" if args.mode == "mouth"
                               else "转动头部瞄准。让指针停稳，留意进度环。")

            if drag is not None and not gate.paused and calibration is None and signal and signal.valid and not dictating():
                if result.state == "DRAGGING":
                    message = ("把圆形拖进虚线圈，短张嘴再闭嘴放下。" if virtual_drag
                               else "拖拽中：短张嘴再闭嘴放下，长张嘴暂停并松开鼠标。")
                elif virtual_drag or drag.blinks.count:
                    region = "圆内" if virtual_drag else "同一个窗口内"
                    message = f"在{region}连续眨眼三次抓取（{drag.blinks.count}/3）。"

            # 只裁剪输出坐标；状态机仍使用未裁剪的实时点，以便检测边缘移动并取消意图。
            result = replace(result, point=HeadMapper.clamp_output(result.point, bounds))

            # 指针停在 Chrome 输入框上时提示“张嘴即可语音输入”（命中检测在焦点线程里跑）。
            was_hover_editable = hover_editable
            hovering = False
            if (watcher is not None and not dictating() and not gate.paused and calibration is None
                    and live_point is not None and (result.state, result.reason) in HOVER_STATES):
                watcher.probe(result.point)
                hit = watcher.hover
                hovering = (hit is not None and hit[1].editable and now - hit[2] <= HOVER_FRESH_S
                            and math.dist(hit[0], result.point) <= 2 * cfg.stable_radius)
                if hovering:
                    message = texts.hover_editable(result.state, args.mode)
            if hovering != hover_editable:
                hover_editable = hovering
                if hovering:
                    logger.write("hover_editable", state=result.state)

            # 听写计时：待听超时、说完静音、移动头部。跟踪无效时只走计时。
            if dictating():
                reason = dictation.update(now, live_point)
                if reason is not None:
                    (listener.discard if dictation.discarding else listener.stop)()
                    logger.write("dictation_stop", reason=reason, **dictation.movement(now))
                message = (notice if notice and now < notice_until else
                           texts.dictation_message(dictation.state,
                                                   dictation.wait_progress(now) * dictation.config.wait_s,
                                                   auto=watcher is not None, undone=redo_chars))
            elif notice and now < notice_until:
                message = notice
            if undo is not None:
                if undo.expired(now):
                    withdraw_undo("timeout")
                elif gate.paused or calibration is not None:
                    withdraw_undo("paused")
                elif not (notice and now < notice_until):
                    message = texts.undo_message(undo.count, undo.until - now, args.mode)

            # 先计入上一段时间，再处理可能结束本轮的点击。
            # 与跟踪失效、暂停或听写相邻的时间段不计入。
            dt_step = max(0, now - previous)
            active = (not gate.paused and calibration is None and signal is not None and signal.valid
                      and not dictating())
            if args.control:
                if previously_active and active:
                    control_active_s += dt_step
            else:
                practice.advance(dt_step, previously_active and active)
            previous = now

            if processed:
                if received_frame and last_processed is not None:
                    rate = 1 / max(0.001, now - last_processed)
                    fps = rate if fps == 0 else fps * .9 + rate * .1
                if received_frame:
                    last_processed = now
                elif signal is not None and not signal.valid:
                    fps = 0.0
                valid = signal is not None and signal.valid
                if not holding_glitch:
                    if last_valid and not valid:
                        logger.write("tracking_lost", reason=signal.reason)
                    last_valid = valid
                # 状态机诊断记录只写一次：写完即从结果里移除，避免下一帧重复。
                for record in result.records:
                    fields = dict(record)
                    logger.write(fields.pop("event"), **fields)
                if result.records:
                    result = replace(result, records=())
                if result.state != last_state:
                    logger.write("state", state=result.state, reason=result.reason)
                    last_state = result.state

                # 叠加层尚未确认点击穿透时，不发送任何系统事件。
                output_allowed = self.output_ready.is_set()
                if mouse and not output_allowed and not held_for_overlay:
                    logger.write("os_output_held", reason="overlay_not_ready")
                    held_for_overlay = True
                # 物理鼠标离开上一次注入的位置时暂停输出。
                # 需要持续不一致，给 Quartz 时间送达我们自己的上一个事件。
                if mouse and output_allowed and not gate.paused and last_output is not None:
                    distance = math.dist(mouse.position(), last_output)
                    if distance > 50:
                        output_allowed = False
                        takeover_since = now if takeover_since is None else takeover_since
                        # 判断是真正接管还是自身事件延迟送达期间，不覆盖外部移动。
                        cancel_drag("external_pointer_move")
                        gate.reset()
                        result = GateResult("PAUSED", result.point, reason="checking_external_pointer")
                        if now - takeover_since > .18:
                            gate.set_paused(True)
                            stop_dictation("external_pointer_move")
                            result = GateResult("PAUSED", result.point, reason="external_pointer_move")
                            logger.write("pause", reason="external_pointer_move")
                            message = "检测到外部鼠标移动，面部控制已暂停。"
                    else:
                        takeover_since = None
                if mouse and gate.paused:
                    last_output = None
                    takeover_since = None
                if drag is not None and drag.dragging and (not output_allowed or dictating()):
                    cancel_drag("output_unavailable")
                if mouse and output_allowed and not gate.paused and valid and calibration is None and not dictating():
                    mouse.move(*result.point)
                    last_output = result.point
                if virtual_drag and drag.dragging and valid:
                    practice.move_drag(result.point)

                for event in result.events:
                    if event == "drag_cancel":
                        cancel_drag(result.reason)
                        continue
                    if event in ("drag_start", "drag_drop"):
                        if gate.paused or not output_allowed or not valid or calibration is not None or dictating():
                            continue
                        if event == "drag_start":
                            if mouse and drag_region(result.point) == drag.pickup_region:
                                mouse.button_down(*result.point)
                                withdraw_undo("drag_start")
                                focus_token = 0
                                drag.dragging = True
                                logger.write("os_drag_start", point=list(result.point))
                            elif virtual_drag and practice.begin_drag(result.point):
                                drag.dragging = True
                                logger.write("drag_start", point=list(result.point), trial=practice.hits + 1)
                            else:
                                drag.reset()
                        elif drag.dragging:
                            if mouse:
                                mouse.button_up()
                                logger.write("os_drag_drop", point=list(result.point))
                            else:
                                data = practice.drop(result.point)
                                logger.write("practice_drop", **data)
                                selection_id += 1
                                selection = {"id": selection_id, "point": data["point"], "hit": data["hit"]}
                            drag.reset()
                        continue
                    if event != "click":
                        logger.write(event, reason=result.reason)
                        continue
                    if gate.paused or not output_allowed or not valid or calibration is not None:
                        continue
                    if mouse and undo is not None:
                        # 叠加层点击穿透：确认点落在“撤销输入”按钮上就退格，不发真实点击。
                        if undo.contains(result.point):
                            undone = perform_undo(now)
                            selection_id += 1
                            selection = {"id": selection_id, "point": list(result.point), "hit": None}
                            if undone and watcher is not None:
                                # 撤销通常是因为识别错了：输入框仍有焦点就直接重新待听。
                                focus_token, focus_source, focus_undone = selection_id, "after_undo", undone
                                focus_was_hover_editable = False
                                watcher.request(focus_token)
                            continue
                        withdraw_undo("other_click")
                    if mouse:
                        if args.action == "double":
                            mouse.click(*result.point, count=2)
                        elif args.action in ("scroll-up", "scroll-down"):
                            mouse.scroll(3 if args.action == "scroll-up" else -3)
                        else:
                            mouse.click(*result.point, button=args.action)
                        control_clicks += 1
                        logger.write("os_event_posted", action=args.action, point=result.point)
                        selection_id += 1
                        selection = {"id": selection_id, "point": list(result.point), "hit": None}
                        if watcher is not None and args.action == "left":
                            # 点击后检查 Chrome 焦点；落在可编辑输入框上就自动待听。
                            focus_token, focus_source, focus_undone = selection_id, "chrome_text_field", 0
                            editable_hint = was_hover_editable or hover_editable
                            focus_was_hover_editable = editable_hint
                            if editable_hint:
                                try:
                                    watcher.request(focus_token, extended=True)
                                except TypeError:
                                    watcher.request(focus_token)
                            else:
                                watcher.request(focus_token)
                    else:
                        data = practice.click(result.point)
                        if data:
                            logger.write("practice_click", **data)
                            selection_id += 1
                            selection = {"id": selection_id, "point": list(result.point),
                                         "hit": data["hit"] if args.task == "targets" else None}

            if practice.done and not args.control and not self.summary_written:
                gate.set_paused(True)
                result = GateResult("PAUSED", result.point, reason="session_complete")
                logger.write("session_summary", **practice.summary(), wall_seconds=round(wall, 3))
                self.summary_written = True
            previously_active = (not gate.paused and calibration is None and signal is not None and signal.valid)

            if interactive:
                dictation_state = None
                if dictation is not None:
                    dictation_state = {"state": dictation.state, "auto": watcher is not None,
                                       "hover": hover_editable,
                                       "level": round(listener.level, 3), "text": dictation_text,
                                       "progress": round(dictation.wait_progress(now), 4),
                                       "undo": None if undo is None else {
                                           "point": [round(v, 2) for v in undo.center],
                                           "radius": undo.radius, "chars": undo.count,
                                           "left": round(undo.left(now), 4),
                                           "hover": undo.contains(result.point)}}
                self._publish(result, signal, frame, fps, calibration, message, selection, dictation_state)
            elif practice.done:
                break
            time.sleep(0.008 if not args.simulate else 0.015)

        cancel_drag("quit")
        if dictating():
            stop_dictation("quit")
            logger.write("dictation_end", **dictation.finish(time.monotonic()))
        if args.control:
            self.summary = {
                "task": "control",
                "completed": True,
                "active_seconds": round(control_active_s, 3),
                "clicks": control_clicks,
                "hits": None,
                "misses": None,
                "hit_rate_per_click": None,
                "median_trial_active_s": None,
                "unintended_clicks_per_active_minute": None,
            }
        else:
            self.summary = practice.summary()
        if not self.summary_written:
            logger.write("session_summary", **self.summary, wall_seconds=round(time.monotonic() - start, 3))
            self.summary_written = True
        return self.summary

    def _publish(self, result, signal, frame, fps, calibration, message, selection, dictation=None):
        state = build_snapshot(self.args, self.cfg, self.practice, result, signal, fps=fps,
                               calibration=calibration, message=message, bounds=self.bounds,
                               paused=self.gate.paused, selection=selection, dictation=dictation,
                               rearmed=self.gate.rearmed, close_alert=self.gate.close_alert)
        if self.drag is not None:
            state["blink_count"] = self.drag.blinks.count
            state["dragging"] = self.drag.dragging
        with self._lock:
            self._snapshot = state
            if frame is not None:
                self._frame = (self._frame[0] + 1, frame)


def build_snapshot(args, cfg, practice, result, signal, *, fps, calibration, message, bounds,
                   paused, selection=None, dictation=None, rearmed=True, close_alert=False):
    """界面所需的全部状态，均为可 JSON 序列化的值。``dictation`` 为 None 表示未开启语音输入。"""
    calibrated = calibration is not None and calibration >= 1
    labels = texts.CONTROL_STATE_LABELS if args.control else texts.STATE_LABELS
    if calibrated:
        label = texts.CALIBRATED
    elif calibration is not None:
        label = texts.CALIBRATING
    else:
        label = texts.reason_label(result.state, result.reason) or labels.get(result.state, result.state)
    point = None
    if calibration is None and all(math.isfinite(v) for v in result.point):
        point = [round(result.point[0], 2), round(result.point[1], 2)]
    mouth = signal.mouth if signal is not None and math.isfinite(signal.mouth) else 0.0
    state = {
        "control": bool(args.control),
        "simulated": bool(args.simulate),
        "mode": args.mode,
        "mode_label": texts.MODES.get(args.mode, args.mode),
        "action_label": texts.ACTIONS.get(args.action, args.action),
        "state": result.state,
        "reason": result.reason,
        "label": label,
        "emphasis": result.state in ("ARMED", "MOUTH_OPEN", "DRAGGING") and calibration is None,
        "rearmed": bool(rearmed),
        "close_alert": bool(close_alert),
        "progress": round(calibration if calibration is not None else result.progress, 4),
        "calibration": calibration,
        "paused": bool(paused),
        "point": point,
        "bounds": list(bounds),
        "tracking": bool(signal is not None and signal.valid),
        "tracking_label": texts.face_reason(signal.reason) if signal is not None else "",
        "mouth": round(min(1.0, max(0.0, mouth)), 4),
        "mouth_open": cfg.mouth_open,
        "mouth_close": cfg.mouth_close,
        "show_thresholds": calibration is None or calibrated,
        "fps": round(fps, 1),
        "message": message,
        "dwell_s": cfg.dwell_s,
        "pause_hold_s": cfg.pause_hold_s,
        "selection": selection,
        "dictation": dictation,
        "practice": {
            "task": practice.task, "target": list(practice.target), "radius": practice.radius,
            "hits": practice.hits, "trials": practice.trials, "misses": practice.misses,
            "clicks": practice.clicks, "elapsed": round(practice.elapsed, 2),
            "duration": practice.duration, "done": practice.done, "area": list(Practice.AREA),
        },
    }
    if practice.task == "drag":
        state["practice"].update(object=list(practice.drag_point), destination=list(practice.destination),
                                 destination_radius=practice.destination_radius)
    return state


def dumps(state):
    return json.dumps(state, ensure_ascii=False, separators=(",", ":"))
