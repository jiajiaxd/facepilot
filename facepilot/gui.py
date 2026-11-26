"""pywebview 前端：主窗口（靶场 / 状态面板）与系统模式下的桌面叠加层。

线程模型：pywebview 必须占用主线程；引擎 ``Session.run`` 在 pywebview 启动后的
工作线程里运行。页面通过 JS API 轮询状态并投递命令。引擎结束时由工作线程
关闭所有窗口，``webview.start()`` 随之返回。
"""
import base64
import sys
import threading

from . import webpage

OVERLAY_SETUP_TIMEOUT_S = 10.0


class _DaemonThread(threading.Thread):
    """pywebview 每次 JS API 调用都开一个线程，再用 evaluate_js 把结果送回页面。

    页面约每 12 ms 轮询一次状态，所以退出时总有调用在途。窗口销毁后，这些线程
    会永远卡在 evaluate_js 的信号量上；它们默认是非守护线程，解释器退出时要等
    它们结束，于是 Esc / Ctrl+C 之后进程迟迟不退。改为守护线程后可以直接丢弃。
    """

    def __init__(self, *args, **kwargs):
        kwargs["daemon"] = True
        super().__init__(*args, **kwargs)


class Bridge:
    """暴露给页面的 JS API。

    pywebview 会递归暴露公开属性，因此内部对象一律用下划线开头。
    """

    def __init__(self, session):
        self._session = session

    def state(self):
        return self._session.snapshot()

    def frame(self, since=0):
        try:
            since = int(since)
        except (TypeError, ValueError):
            since = 0
        seq, data = self._session.frame_jpeg(since)
        if data is None:
            return {"seq": seq, "src": None}
        return {"seq": seq, "src": "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")}

    def command(self, name):
        try:
            self._session.request(str(name))
        except ValueError:
            return False
        return True


def _configure_overlay(window):
    """在主线程把叠加层放进无边框、点击穿透、置顶并覆盖主显示器的面板，返回该面板。

    FacePilot 是普通应用（有 Dock 图标），它的普通 NSWindow 即使设置了
    CanJoinAllSpaces | FullScreenAuxiliary，也不会出现在其他应用的全屏空间里
    （例如浏览器全屏看视频）。不激活的 NSPanel 可以。pywebview 只会创建 NSWindow，
    因此把它的 WKWebView 移进我们自己的面板，原窗口隐藏不用；JS 桥接在 WKWebView
    上，不受影响。

    主显示器取 ``NSScreen.screens()[0]``（带菜单栏、原点为全局坐标原点的屏幕），
    与 ``CGMainDisplayID`` / ``CGDisplayBounds`` 是同一块屏幕。
    """
    import AppKit
    from PyObjCTools import AppHelper

    done = threading.Event()
    errors = []
    result = []

    def configure():
        panel = None
        try:
            ns = window.native
            if ns is None:
                raise RuntimeError("叠加层原生窗口尚未创建")
            webview = ns.contentView()
            if webview is None or not webview.isKindOfClass_(AppKit.NSClassFromString("WKWebView")):
                raise RuntimeError("叠加层页面尚未载入")
            screens = AppKit.NSScreen.screens()
            if not screens:
                raise RuntimeError("找不到主显示器")
            panel = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
                screens[0].frame(),
                AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel,
                AppKit.NSBackingStoreBuffered, False,
            )
            panel.setReleasedWhenClosed_(False)
            panel.setFloatingPanel_(True)
            panel.setHidesOnDeactivate_(False)
            panel.setBecomesKeyOnlyIfNeeded_(True)
            # 关键：系统点击会落在光标所在位置，叠加层必须让鼠标事件穿透到下面的应用。
            panel.setIgnoresMouseEvents_(True)
            panel.setOpaque_(False)
            panel.setHasShadow_(False)
            panel.setBackgroundColor_(AppKit.NSColor.clearColor())
            panel.setLevel_(AppKit.NSScreenSaverWindowLevel)
            panel.setCollectionBehavior_(
                AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
                | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
                | AppKit.NSWindowCollectionBehaviorStationary
                | AppKit.NSWindowCollectionBehaviorIgnoresCycle
            )
            ns.orderOut_(None)
            panel.setContentView_(webview)
            panel.setFrame_display_(screens[0].frame(), True)
            panel.orderFrontRegardless()
            if not panel.ignoresMouseEvents():
                raise RuntimeError("叠加层未能设置为点击穿透")
            result.append(panel)
        except Exception as exc:  # 交给工作线程处理
            if panel is not None:
                panel.orderOut_(None)
            errors.append(exc)
        finally:
            done.set()

    AppHelper.callAfter(configure)
    if not done.wait(OVERLAY_SETUP_TIMEOUT_S):
        raise RuntimeError("叠加层设置超时")
    if errors:
        raise errors[0]
    return result[0]


def _close_panel(panel):
    from PyObjCTools import AppHelper
    AppHelper.callAfter(panel.close)


def run(session):
    """显示界面并在工作线程运行引擎；返回引擎的任务汇总。"""
    try:
        import webview
    except ImportError as exc:
        raise ImportError("缺少 pywebview。请运行：pdm install（或 pip install -r requirements.txt）") from exc

    args = session.args
    bridge = Bridge(session)
    title = "FacePilot 面部指针"
    if args.control:
        title += " · 系统鼠标"
    elif args.simulate:
        title += " · 模拟输入"
    main = webview.create_window(
        title, html=webpage.page("main"), js_api=bridge,
        width=1180, height=800, min_size=(900, 640), background_color="#F1F5F3",
    )
    overlay = None
    if args.control and not args.no_overlay:
        overlay = webview.create_window(
            "FacePilot 叠加层", html=webpage.page("overlay"), js_api=bridge,
            width=400, height=300, frameless=True, easy_drag=False, transparent=True,
            focus=False, hidden=True, on_top=True, resizable=False,
        )
    else:
        session.output_ready.set()

    stop = threading.Event()
    finished = threading.Event()
    outcome = {}

    def on_closing():
        # 关闭窗口或 Cmd+Q：先让引擎正常收尾（写汇总、释放摄像头），再由工作线程关窗。
        if not stop.is_set():
            session.request("quit")
            return False
        return None

    main.events.closing += on_closing

    panel = None

    def worker():
        nonlocal panel
        try:
            # 等页面加载完再开始计时，避免首次启动 WebKit 的停顿被状态机当成断帧而暂停。
            main.events.loaded.wait(OVERLAY_SETUP_TIMEOUT_S)
            if overlay is not None:
                # 要等页面载入：载入完成后 WKWebView 才成为窗口内容，之后才能移进面板。
                if not overlay.events.loaded.wait(OVERLAY_SETUP_TIMEOUT_S):
                    raise RuntimeError("叠加层窗口未能启动")
                try:
                    panel = _configure_overlay(overlay)
                    session.logger.write("overlay_ready")
                except Exception as exc:
                    # 无法确认点击穿透时绝不保留叠加层：宁可没有叠加层，也不能挡住点击。
                    print(f"叠加层不可用，已关闭：{exc}", file=sys.stderr)
                    session.logger.write("overlay_failed", error=str(exc))
                    overlay.destroy()
                session.output_ready.set()
            outcome["summary"] = session.run(stop)
        except BaseException as exc:
            outcome["error"] = exc
        finally:
            stop.set()
            if panel is not None:
                _close_panel(panel)
            for window in list(webview.windows):
                try:
                    window.destroy()
                except Exception:
                    pass
            finished.set()

    import webview.util
    webview.util.Thread = _DaemonThread
    try:
        # 终端 Ctrl+C 由 AppKit 转成“退出应用”，会触发上面的 on_closing，走正常收尾。
        webview.start(worker, private_mode=True)
    finally:
        # 先停引擎并等它释放摄像头，再让调用方清理资源。
        stop.set()
        finished.wait(5.0)
    if "error" in outcome:
        raise outcome["error"]
    if "summary" not in outcome:
        # GUI 先于引擎退出（例如系统强制结束）；引擎会在下一轮循环检测到 stop。
        raise RuntimeError("界面已关闭，但引擎没有正常结束。")
    return outcome["summary"]
