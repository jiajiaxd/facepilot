"""界面与终端使用的中文文案。

日志里的状态名、原因代码和 FaceSignal.reason 保持英文原值，便于与旧日志对比；
这里只负责把它们翻译成给人看的中文。
"""

STATE_LABELS = {
    "PAUSED": "已暂停",
    "READY": "移向目标",
    "DWELLING": "保持不动",
    "ARMED": "可以确认",
    "MOUTH_OPEN": "张嘴中",
    "COOLDOWN": "已发送选择",
    "DRAG_READY": "三连眨抓取",
    "DRAGGING": "拖拽中",
    "DRAG_DROPPED": "已放下",
    "WAIT_EXIT": "移向下一个目标",
    "DICTATION_WAIT": "请说话",
    "DICTATING": "听写中",
    "DICTATION_FINISH": "正在识别",
}
CONTROL_STATE_LABELS = {**STATE_LABELS, "READY": "就绪", "WAIT_EXIT": "移出上一次位置"}
# 同一状态下、需要立刻让人看懂“这次张嘴会怎样”的原因，覆盖状态标签（指针旁胶囊和侧栏）。
REASON_LABELS = {
    ("ARMED", "mouth_too_short_retry"): "太短，再张一次",
    ("ARMED", "instant_zone"): "张嘴即确认",
    ("MOUTH_OPEN", "release_short_for_click_hold_long_for_pause"): "闭嘴即确认",
    ("MOUTH_OPEN", "close_mouth_to_rearm"): "不计数，先闭嘴",
    ("MOUTH_OPEN", "keep_holding_to_pause"): "继续张嘴 → 暂停",
    ("MOUTH_OPEN", "hold_long_for_pause"): "未锁定，不会选择",
    ("PAUSED", "keep_holding_to_resume"): "继续张嘴 → 恢复",
    ("WAIT_EXIT", "idle_after_expire"): "静置待机",
}


def reason_label(state, reason):
    return REASON_LABELS.get((state, reason), "")
CALIBRATING = "校准中"
CALIBRATED = "校准完成"

# FaceSignal.reason 与摄像头错误（日志保留英文原文）。
FACE_REASONS = {
    "Tracking": "跟踪中",
    "No face": "未检测到人脸",
    "Multiple faces": "画面中有多人",
    "Incomplete face result": "人脸结果不完整",
    "Non-finite face result": "人脸数据无效",
    "Face too small or near camera edge": "人脸太小或太靠近画面边缘",
    "Frame too old": "画面延迟过大",
    "Waiting for fresh camera frame": "正在等待摄像头画面",
    "Camera read failed; check access or restart the app": "摄像头读取失败，请检查权限或重启程序",
    "Synthetic signals": "合成信号",
}

ACTIONS = {
    "left": "左键单击",
    "right": "右键单击",
    "double": "双击",
    "scroll-up": "向上滚动",
    "scroll-down": "向下滚动",
}

MODES = {"dual": "停留 + 张嘴", "dwell": "仅停留", "mouth": "仅张嘴"}

MOUTH_ERRORS = {
    "openings_too_small": "张嘴幅度和闭嘴太接近，请张大一点，重新开始。",
    "invalid_scores": "张嘴数据无法使用，重新开始。",
    "no_openings": "没有检测到张嘴，重新开始。",
}


DICTATION_UNAVAILABLE = "现在不能开始语音输入：请先完成校准，并在未暂停、人脸跟踪正常时再试。"
DICTATION_ERRORS = {
    "microphone_silent": ("麦克风没有声音：请在 系统设置 → 隐私与安全性 → 麦克风 中允许启动 Python 的应用"
                          "（Terminal / iTerm / VS Code），并重启该应用。"),
    "default": "语音输入出错，已停止听写；详情见终端。",
}


def dictation_message(state, wait_left_s, auto, undone=0):
    """``undone``：这次待听是撤销 N 字后自动开始的（重说一遍）。"""
    if state == "WAITING":
        lead = f"已撤销 {undone} 字，请重新说" if undone else "直接说话"
        return f"{lead}，说完自动输入。{wait_left_s:.0f} 秒内没开口就退出；移动头部取消。"
    if state == "LISTENING":
        return "听写中：单独说“删掉”撤销上一句；说完停顿约 2 秒自动结束，移动头部也会结束。"
    if state == "FINISHING":
        return "正在识别最后一句…"
    return ("在 Chrome 里点进输入框即可语音输入。" if auto else "按 D 开始语音输入。")


NOTHING_TO_DELETE = "这次听写还没有输入内容，没有可删除的。"
FOCUS_RETRY_HINT = "输入框尚未就绪，可再点一次开始语音输入。"


def deleted(chars):
    return f"已删除上一句（{chars} 字）。"


def undone(chars):
    return f"已撤销刚才输入的 {chars} 字。"


def undo_message(chars, left_s, mode="dual"):
    how = "张嘴即可撤销并重新说" if mode == "dual" else "确认即可撤销并重新说"
    return (f"刚才输入了 {chars} 字。把指针移到“撤销输入”上，{how}；"
            f"{max(0.0, left_s):.0f} 秒后消失，点别处也会取消。")


def hover_editable(state, mode):
    """指针停在 Chrome 输入框上（辅助功能命中检测）时的提示。"""
    if state == "WAIT_EXIT":
        return "刚在这个输入框里听写过：稍微移开再移回来，即可继续语音输入。"
    if mode == "mouth":
        return "指针在输入框上：短暂张嘴后闭嘴，即可开始语音输入。"
    if mode == "dwell":
        return "指针在输入框上：保持不动，停留完成即开始语音输入。"
    if state == "ARMED":
        return "输入框已锁定：短暂张嘴后闭嘴，即可开始语音输入；移开即取消。"
    return "指针在输入框上：保持不动，锁定后短暂张嘴即可开始语音输入。"


def face_reason(reason):
    return FACE_REASONS.get(reason, reason)
