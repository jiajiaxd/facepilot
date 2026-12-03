"""命令行入口：虚拟靶场与 macOS 系统鼠标演示。"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

from . import __version__
from .dictation import DictationConfig
from .interaction import GateConfig
from .speech import LANGUAGES, missing_model_files

ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = ROOT / "profiles"


def read_settings(path, parser, flag):
    """Read a JSON object of GateConfig fields; keys starting with '_' are metadata."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        parser.error(f"{flag} 必须是一个 JSON 对象。")
    return {k: v for k, v in data.items() if not k.startswith("_")}


def save_profile(path, thresholds):
    """Merge calibrated thresholds into a profile, atomically."""
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    record = thresholds.as_record()
    data["mouth_open"] = record.pop("mouth_open")
    data["mouth_close"] = record.pop("mouth_close")
    record["calibrated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    data["_mouth_calibration"] = record
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def arguments(argv=None):
    p = argparse.ArgumentParser(description="FacePilot 面部指针：头动定位 + 仅用摄像头的有意选择")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--control", action="store_true", help="控制真实的 macOS 鼠标；默认只运行虚拟靶场")
    p.add_argument("--mode", choices=("dual", "dwell", "mouth"), help="确认方式：停留+张嘴 / 仅停留 / 仅张嘴")
    p.add_argument("--task", choices=("targets", "drag", "idle"), default="targets",
                   help="靶场任务：点选目标 / 拖拽训练 / 无点击观察")
    p.add_argument("--action", choices=("left", "right", "double", "scroll-up", "scroll-down"), default="left",
                   help="系统模式下每次确认执行的动作")
    p.add_argument("--camera", type=int, default=0, help="摄像头编号")
    p.add_argument("--no-record", action="store_true", help="关闭系统模式默认开启的摄像头录像")
    p.add_argument("--model", type=Path, default=ROOT / "models" / "face_landmarker.task", help="人脸模型路径")
    p.add_argument("--config", type=Path, help="JSON 配置文件，键名与 GateConfig 字段一致")
    p.add_argument("--profile", help="个人档案名：读取/保存 profiles/名称.json（张嘴阈值）")
    p.add_argument("--recalibrate-mouth", action="store_true", help="即使已有阈值也重新做张嘴校准")
    p.add_argument("--dwell", type=float, help="覆盖停留时间（秒）")
    p.add_argument("--mouth-open", type=float, help="覆盖 jawOpen 张开阈值")
    p.add_argument("--mouth-close", type=float, help="覆盖 jawOpen 闭合阈值")
    p.add_argument("--gain", type=float, default=1.0, help="头动增益")
    p.add_argument("--smoothing", type=float, default=0.09, help="头动平滑时间常数（秒）")
    p.add_argument("--precision-gain", type=float, default=0.35,
                   help="动态灵敏度：缓慢小幅移动时的增益倍率（0.1–1；1 关闭，即大小移动同一灵敏度）")
    p.add_argument("--no-mirror", action="store_true", help="不镜像摄像头画面")
    p.add_argument("--no-overlay", action="store_true", help="系统模式下不显示桌面叠加层")
    p.add_argument("--trials", type=int, default=15, help="目标数量")
    p.add_argument("--target-radius", type=int, default=40, help="目标半径（靶场像素）")
    p.add_argument("--duration", type=float, default=60, help="无点击观察任务的有效时长（秒）")
    p.add_argument("--seed", type=int, default=7, help="随机种子；各方式使用相同的目标顺序")
    p.add_argument("--log-dir", type=Path, default=ROOT / "logs", help="事件日志和摄像头录像的目录")
    p.add_argument("--no-log", action="store_true", help="不写事件日志")
    p.add_argument("--simulate", action="store_true", help="使用标注为模拟的合成信号，不用摄像头、不输出系统事件")
    p.add_argument("--headless", action="store_true", help="无窗口运行模拟")
    p.add_argument("--max-seconds", type=float, default=0, help="运行到指定的墙钟时长后自动停止")
    p.add_argument("--render-preview", type=Path,
                   help="把一帧标注为模拟的界面预览写成独立 HTML 文件后退出（可用任意浏览器打开）")
    voice = p.add_argument_group("语音输入（本地 SenseVoice 识别）")
    voice.add_argument("--dictation", action="store_true",
                       help="开启语音输入：系统模式下点进 Chrome 输入框自动待听；虚拟靶场按 D 测试识别")
    voice.add_argument("--speech-model", type=Path, default=ROOT / "models" / "speech", help="语音模型目录")
    voice.add_argument("--speech-language", choices=LANGUAGES, default="zh", help="识别语言（默认普通话）")
    voice.add_argument("--listen-wait", type=float, default=DictationConfig.wait_s,
                       help="点进输入框后等待开口的时间（秒），没说话就退出")
    voice.add_argument("--dictation-silence", type=float, default=DictationConfig.end_silence_s,
                       help="说完后再静音多久结束听写（秒，另加约 0.5 秒断句）")
    voice.add_argument("--dictation-radius", type=float, default=DictationConfig.move_radius,
                       help="头动指针离开起点多远即取消/结束听写（与指针坐标同单位）")
    voice.add_argument("--undo-window", type=float, default=DictationConfig.undo_s,
                       help="听写结束后“撤销输入”按钮保留多久（秒）")
    args = p.parse_args(argv)
    if args.control and (args.simulate or args.render_preview or args.headless):
        p.error("模拟/无窗口模式不能控制系统鼠标。")
    if args.dictation and (args.simulate or args.headless):
        p.error("--dictation 需要摄像头，不能与 --simulate/--headless 一起使用。")
    try:
        args.dictation_config = DictationConfig(args.listen_wait, args.dictation_silence, 60.0,
                                                args.dictation_radius, undo_s=args.undo_window)
    except ValueError:
        p.error("--listen-wait、--dictation-silence、--dictation-radius、--undo-window 必须是正数。")
    if args.dictation:
        missing = missing_model_files(args.speech_model)
        if missing:
            p.error(f"缺少语音模型文件 {', '.join(missing)}（{args.speech_model}）。请先运行：pdm run speech-model")
    if args.headless and not args.simulate:
        p.error("--headless 只能与 --simulate 一起使用。")
    if args.control and args.task != "targets":
        p.error("--task drag/idle 是虚拟评估任务，请去掉 --control。")
    if not (0.1 <= args.gain <= 8 and 0 <= args.smoothing <= 1 and 0.1 <= args.precision_gain <= 1
            and args.trials > 0
            and 8 <= args.target_radius <= 80 and args.duration > 0 and args.max_seconds >= 0):
        p.error("增益、平滑、目标数量、目标半径或时长无效。")
    cfg = read_settings(args.config, p, "--config") if args.config else {}
    # Where mouth thresholds come from; later sources override earlier ones.
    source = "config" if "mouth_open" in cfg else None
    args.profile_path = None
    if args.profile is not None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", args.profile) or args.profile == "default":
            p.error("--profile 须为 1–40 个字母、数字、'_' 或 '-'，且不能是 'default'。")
        args.profile_path = PROFILE_DIR / f"{args.profile}.json"
        if args.profile_path.exists():
            profile = read_settings(args.profile_path, p, "--profile")
            cfg.update(profile)
            if "mouth_open" in profile:
                source = "profile"
    args.mode = args.mode or cfg.get("mode", "dual")
    cfg["mode"] = args.mode
    if args.mode == "dwell" and "dwell_s" not in cfg and args.dwell is None:
        cfg["dwell_s"] = 0.8
    for arg, field in ((args.dwell, "dwell_s"), (args.mouth_open, "mouth_open"), (args.mouth_close, "mouth_close")):
        if arg is not None:
            cfg[field] = arg
    explicit_cli = args.mouth_open is not None or args.mouth_close is not None
    if explicit_cli:
        if args.recalibrate_mouth:
            p.error("--recalibrate-mouth 不能与 --mouth-open/--mouth-close 同时使用。")
        source = "cli"
    args.calibrate_mouth = (source is None or args.recalibrate_mouth) and not args.simulate
    args.mouth_source = "calibration" if args.calibrate_mouth else (source or "default")
    return args, GateConfig(**cfg)


def main(argv=None):
    try:
        args, cfg = arguments(argv)
        return run(args, cfg)
    except KeyboardInterrupt:
        print("\n已停止。")
        return 130
    except (OSError, ValueError, TypeError, RuntimeError, ImportError) as exc:
        print(f"FacePilot：{exc}", file=sys.stderr)
        return 1


def preview_state(args, cfg):
    """固定的模拟状态，用于离线检查界面布局。"""
    from .engine import build_snapshot
    from .experiment import Practice
    from .interaction import GateResult
    from .vision import FaceSignal

    practice = Practice(args.task, args.trials, args.target_radius, args.duration, args.seed)
    result = GateResult("ARMED", practice.target, 1)
    return build_snapshot(args, cfg, practice, result, FaceSignal(True, "Synthetic signals", mouth=.12),
                          fps=30, calibration=None, bounds=Practice.AREA, paused=False,
                          message=("模拟预览：在圆内连续眨眼三次抓取。" if args.task == "drag"
                                   else "模拟预览：停稳后张嘴再闭嘴即可选择。"))


def render_preview(args, cfg):
    from .webpage import page
    state = preview_state(args, cfg)
    state["simulated"] = True
    args.render_preview.parent.mkdir(parents=True, exist_ok=True)
    args.render_preview.write_text(page("main", preview=state), encoding="utf-8")
    print(args.render_preview)
    return 0


def run(args, cfg):
    if args.render_preview:
        return render_preview(args, cfg)
    from .engine import Session

    session = Session(args, cfg)
    try:
        session.open()
        if args.headless:
            summary = session.run(interactive=False)
        else:
            from . import gui
            summary = gui.run(session)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
