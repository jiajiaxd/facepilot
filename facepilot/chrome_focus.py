"""Detect an editable text control focused in Google Chrome (macOS Accessibility API).

After FacePilot posts a left click, ``FocusWatcher`` asks ``ChromeFocus`` what the
frontmost app focused. Only Google Chrome (stable/Beta/Dev/Canary) is supported.

Rules, checked on a real Chrome (see docs/MAC_TEST_PLAN_zh.md):

- Chrome builds its web accessibility tree on demand when an assistive client
  queries it, so input fields are usually visible without changing anything.
- Chrome does not support ``AXManualAccessibility`` (that is Electron's flag;
  Chrome returns kAXErrorAttributeUnsupported). If only the opaque web area is
  visible, ``AXEnhancedUserInterface`` is set as a fallback and restored on close.
- Editable = role AXTextField / AXTextArea / AXComboBox, not a password field
  (subrole AXSecureTextField), and AXValue settable (excludes ``readonly``).
  ``contenteditable`` and ``role=textbox`` report AXTextArea in Chrome.

Hover hint: ``check_at(x, y)`` hit-tests the frontmost Chrome's own application
element (so FacePilot's click-through overlay above it never answers) and walks up
to ``HIT_PARENT_LEVELS`` ancestors, so the text or placeholder inside a field
counts as the field. ``FocusWatcher.probe(point)`` runs it on the same worker.

Only roles are read, never field contents. Importing is safe on any platform.
"""
from __future__ import annotations

from dataclasses import dataclass
import ctypes
import queue
import re
import sys
import threading
import time
from typing import Any, Optional

CHROME_EXECUTABLE = re.compile(r"/Google Chrome(?: (?:Beta|Dev|Canary))?\.app/Contents/MacOS/[^/]+$")
TEXT_ROLES = frozenset({"AXTextField", "AXTextArea", "AXComboBox"})
SECURE_SUBROLE = "AXSecureTextField"
# Focus reported on these means Chrome has not exposed the page's own elements.
OPAQUE_ROLES = frozenset({"AXWebArea", "AXScrollArea"})
ENHANCED_UI = "AXEnhancedUserInterface"
HIT_PARENT_LEVELS = 2
_AX_SUCCESS = 0
_UTF8 = 0x08000100
_MESSAGING_TIMEOUT_S = 0.3


@dataclass(frozen=True)
class FocusResult:
    """``kind``: text, secure, readonly, other, not_chrome, or unavailable."""
    kind: str
    role: str = ""
    subrole: str = ""

    @property
    def editable(self) -> bool:
        return self.kind == "text"

    def as_record(self) -> dict:
        # "kind" is EventLog.write's own parameter name; use "focus" in log records.
        return {"focus": self.kind, "role": self.role, "subrole": self.subrole}


def classify(role: Optional[str], subrole: Optional[str], value_settable: bool) -> FocusResult:
    """Pure rule shared by the adapter and the tests."""
    role, subrole = role or "", subrole or ""
    if not role or role in OPAQUE_ROLES:
        return FocusResult("unavailable", role, subrole)
    if role not in TEXT_ROLES:
        return FocusResult("other", role, subrole)
    if subrole == SECURE_SUBROLE:
        return FocusResult("secure", role, subrole)
    if not value_settable:
        return FocusResult("readonly", role, subrole)
    return FocusResult("text", role, subrole)


def _bind(library: Any, name: str, argtypes: list, restype: Any) -> None:
    function = getattr(library, name)
    function.argtypes = argtypes
    function.restype = restype


class ChromeFocus:
    """Read-only focus queries plus the one reversible Chrome flag described above.

    Not thread-safe: use it from one thread (FocusWatcher's worker), then close().
    ``_libraries`` (ax, cf, libc) is a dependency-injection seam for mock tests.
    """

    def __init__(self, *, _libraries: tuple[Any, Any, Any] | None = None) -> None:
        if _libraries is None:
            if sys.platform != "darwin":
                raise RuntimeError("Chrome 输入框检测只支持 macOS。")
            try:
                _libraries = (
                    ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"),
                    ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"),
                    ctypes.CDLL("/usr/lib/libSystem.B.dylib"),
                )
            except OSError as exc:
                raise RuntimeError(f"无法加载辅助功能框架：{exc}") from exc
            # The system-wide AXFocusedApplication query fails (kAXErrorCannotComplete)
            # until the process is connected to the window server. pywebview creates
            # the same shared NSApplication later; construct this on the main thread.
            import AppKit
            AppKit.NSApplication.sharedApplication()
        self._ax, self._cf, self._libc = _libraries
        self._bind_functions()
        self._strings: dict[str, int] = {}
        self._enhanced: set[int] = set()
        self._closed = False
        self._system = self._ax.AXUIElementCreateSystemWide()
        if not self._system:
            raise RuntimeError("无法创建系统级辅助功能对象。")
        self._ax.AXUIElementSetMessagingTimeout(self._system, _MESSAGING_TIMEOUT_S)
        self._true = ctypes.c_void_p.in_dll(self._cf, "kCFBooleanTrue")
        self._false = ctypes.c_void_p.in_dll(self._cf, "kCFBooleanFalse")

    def _bind_functions(self) -> None:
        p = ctypes.c_void_p
        err = ctypes.c_int32
        _bind(self._ax, "AXUIElementCreateSystemWide", [], p)
        _bind(self._ax, "AXUIElementCreateApplication", [ctypes.c_int], p)
        _bind(self._ax, "AXUIElementSetMessagingTimeout", [p, ctypes.c_float], err)
        _bind(self._ax, "AXUIElementCopyAttributeValue", [p, p, ctypes.POINTER(p)], err)
        _bind(self._ax, "AXUIElementSetAttributeValue", [p, p, p], err)
        _bind(self._ax, "AXUIElementIsAttributeSettable", [p, p, ctypes.POINTER(ctypes.c_ubyte)], err)
        _bind(self._ax, "AXUIElementGetPid", [p, ctypes.POINTER(ctypes.c_int)], err)
        _bind(self._ax, "AXUIElementCopyElementAtPosition",
              [p, ctypes.c_float, ctypes.c_float, ctypes.POINTER(p)], err)
        _bind(self._cf, "CFStringCreateWithCString", [p, ctypes.c_char_p, ctypes.c_uint32], p)
        _bind(self._cf, "CFStringGetCString", [p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32], ctypes.c_ubyte)
        _bind(self._cf, "CFGetTypeID", [p], ctypes.c_ulong)
        _bind(self._cf, "CFStringGetTypeID", [], ctypes.c_ulong)
        _bind(self._cf, "CFRelease", [p], None)
        _bind(self._libc, "proc_pidpath", [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32], ctypes.c_int)

    # ---- CoreFoundation helpers ------------------------------------------
    def _key(self, name: str) -> int:
        if name not in self._strings:
            ref = self._cf.CFStringCreateWithCString(None, name.encode(), _UTF8)
            if not ref:
                raise RuntimeError("无法创建 CFString。")
            self._strings[name] = ref
        return self._strings[name]

    def _copy(self, element: int, name: str) -> Optional[int]:
        """Owned reference to an attribute value, or None. Caller releases it."""
        out = ctypes.c_void_p()
        if self._ax.AXUIElementCopyAttributeValue(element, self._key(name), ctypes.byref(out)) != _AX_SUCCESS:
            return None
        return out.value or None

    def _string(self, element: int, name: str) -> Optional[str]:
        ref = self._copy(element, name)
        if ref is None:
            return None
        try:
            if self._cf.CFGetTypeID(ref) != self._cf.CFStringGetTypeID():
                return None
            buffer = ctypes.create_string_buffer(256)
            if not self._cf.CFStringGetCString(ref, buffer, len(buffer), _UTF8):
                return None
            return buffer.value.decode("utf-8", "replace")
        finally:
            self._cf.CFRelease(ref)

    def _settable(self, element: int, name: str) -> bool:
        flag = ctypes.c_ubyte(0)
        ok = self._ax.AXUIElementIsAttributeSettable(element, self._key(name), ctypes.byref(flag))
        return ok == _AX_SUCCESS and bool(flag.value)

    # ---- queries -----------------------------------------------------------
    def frontmost_pid(self) -> Optional[int]:
        app = self._copy(self._system, "AXFocusedApplication")
        if app is None:
            return None
        try:
            pid = ctypes.c_int(0)
            if self._ax.AXUIElementGetPid(app, ctypes.byref(pid)) != _AX_SUCCESS:
                return None
            return pid.value
        finally:
            self._cf.CFRelease(app)

    def is_chrome(self, pid: int) -> bool:
        buffer = ctypes.create_string_buffer(4096)
        length = self._libc.proc_pidpath(pid, buffer, len(buffer))
        return length > 0 and bool(CHROME_EXECUTABLE.search(buffer.value.decode("utf-8", "replace")))

    def _enable_enhanced(self, app: int, pid: int) -> None:
        if pid in self._enhanced:
            return
        if self._ax.AXUIElementSetAttributeValue(app, self._key(ENHANCED_UI), self._true) == _AX_SUCCESS:
            self._enhanced.add(pid)

    def _classify(self, element: int) -> FocusResult:
        return classify(self._string(element, "AXRole"), self._string(element, "AXSubrole"),
                        self._settable(element, "AXValue"))

    def _chrome_app(self) -> tuple[Optional[int], Optional[int], Optional[FocusResult]]:
        """(app element, pid, None) for the frontmost Chrome, else (None, None, result)."""
        if self._closed:
            raise RuntimeError("ChromeFocus 已关闭。")
        pid = self.frontmost_pid()
        if pid is None:
            return None, None, FocusResult("unavailable")
        if not self.is_chrome(pid):
            return None, None, FocusResult("not_chrome")
        app = self._ax.AXUIElementCreateApplication(pid)
        if not app:
            return None, None, FocusResult("unavailable")
        self._ax.AXUIElementSetMessagingTimeout(app, _MESSAGING_TIMEOUT_S)
        return app, pid, None

    def check(self) -> FocusResult:
        app, pid, early = self._chrome_app()
        if app is None:
            return early
        try:
            focused = self._copy(app, "AXFocusedUIElement")
            if focused is None:
                result = FocusResult("unavailable")
            else:
                try:
                    result = self._classify(focused)
                finally:
                    self._cf.CFRelease(focused)
            if result.kind == "unavailable":
                self._enable_enhanced(app, pid)
            return result
        finally:
            self._cf.CFRelease(app)

    def check_at(self, x: float, y: float) -> FocusResult:
        """Classify the frontmost Chrome's element under global point (x, y).

        Read-only: unlike ``check()`` it never sets AXEnhancedUserInterface, so a
        hover cannot change Chrome; only a click's focus check may do that.
        """
        app, _pid, early = self._chrome_app()
        if app is None:
            return early
        try:
            out = ctypes.c_void_p()
            if (self._ax.AXUIElementCopyElementAtPosition(app, float(x), float(y), ctypes.byref(out))
                    != _AX_SUCCESS or not out.value):
                return FocusResult("unavailable")
            element, first = out.value, None
            try:
                for level in range(HIT_PARENT_LEVELS + 1):
                    result = self._classify(element)
                    if result.role in TEXT_ROLES:
                        return result
                    first = first or result
                    if level == HIT_PARENT_LEVELS:
                        break
                    parent = self._copy(element, "AXParent")
                    if parent is None:
                        break
                    self._cf.CFRelease(element)
                    element = parent
            finally:
                self._cf.CFRelease(element)
            return first
        finally:
            self._cf.CFRelease(app)

    @property
    def enhanced_pids(self) -> frozenset[int]:
        return frozenset(self._enhanced)

    def close(self) -> None:
        """Restore AXEnhancedUserInterface on every Chrome FacePilot changed."""
        if self._closed:
            return
        self._closed = True
        for pid in sorted(self._enhanced):
            app = self._ax.AXUIElementCreateApplication(pid)
            if app:
                try:
                    self._ax.AXUIElementSetAttributeValue(app, self._key(ENHANCED_UI), self._false)
                finally:
                    self._cf.CFRelease(app)
        self._enhanced.clear()
        for ref in self._strings.values():
            self._cf.CFRelease(ref)
        self._strings.clear()
        self._cf.CFRelease(self._system)


class FocusWatcher:
    """Run focus checks off the engine thread; AX calls into a busy app can block.

    ``request(token)`` schedules one check ``delay_s`` later (Chrome moves focus on
    mouse-up). A newer request supersedes an older pending one. While Chrome has
    not exposed the field yet (``unavailable``), it retries until ``give_up_s``.
    ``poll()`` returns finished ``(token, FocusResult)`` pairs.

    ``probe(point)`` asks what is under the pointer; only the latest point is kept
    and it is checked when no focus check is pending, at most every ``hover_s``.
    ``hover`` is the latest ``(point, FocusResult, clock time)`` or None.
    """

    def __init__(self, focus: Any, delay_s: float = 0.25, retry_s: float = 0.12,
                 give_up_s: float = 1.0, hover_s: float = 0.15, sleep=time.sleep,
                 clock=time.monotonic, extended_give_up_s: float = 1.8) -> None:
        self._focus = focus
        self._delay, self._retry, self._give_up = delay_s, retry_s, give_up_s
        self._extended_give_up = max(give_up_s, extended_give_up_s)
        self._hover_s = hover_s
        self._sleep, self._clock = sleep, clock
        self._requests: queue.SimpleQueue = queue.SimpleQueue()
        self._results: queue.SimpleQueue = queue.SimpleQueue()
        self._probe_lock = threading.Lock()
        self._probe_point: Optional[tuple[float, float]] = None
        self.hover: Optional[tuple[tuple[float, float], FocusResult, float]] = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="chrome-focus", daemon=True)
        self._thread.start()

    def request(self, token: int, *, extended: bool = False) -> None:
        self._requests.put((token, bool(extended)))

    def probe(self, point: tuple[float, float]) -> None:
        with self._probe_lock:
            self._probe_point = (float(point[0]), float(point[1]))

    def _run_probe(self) -> None:
        with self._probe_lock:
            point, self._probe_point = self._probe_point, None
        if point is None or not hasattr(self._focus, "check_at"):
            return
        try:
            result = self._focus.check_at(*point)
        except Exception as exc:  # report, never kill the worker
            result = FocusResult("unavailable", subrole=f"error: {exc}")
        self.hover = (point, result, self._clock())

    def poll(self) -> list[tuple[int, FocusResult]]:
        out = []
        while True:
            try:
                out.append(self._results.get_nowait())
            except queue.Empty:
                return out

    def _latest(self, item: Optional[tuple[int, bool]]) -> Optional[tuple[int, bool]]:
        while True:
            try:
                item = self._requests.get_nowait()
            except queue.Empty:
                return item

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._requests.get(timeout=self._hover_s)
            except queue.Empty:
                self._run_probe()
                continue
            if item is None:
                break
            token, extended = item
            started = self._clock()
            self._sleep(self._delay)
            latest = self._latest((token, extended))
            if latest is None:
                break
            token, extended = latest
            enhanced_before = len(getattr(self._focus, "enhanced_pids", ()))
            while True:
                try:
                    result = self._focus.check()
                except Exception as exc:  # report, never kill the worker
                    result = FocusResult("unavailable", subrole=f"error: {exc}")
                newer = self._latest(None)
                if self._stop.is_set():
                    return
                if newer is not None:
                    token, extended = newer
                    started = self._clock()
                    enhanced_before = len(getattr(self._focus, "enhanced_pids", ()))
                    self._sleep(self._delay)
                    continue
                newly_enhanced = len(getattr(self._focus, "enhanced_pids", ())) > enhanced_before
                limit = self._extended_give_up if (extended or newly_enhanced) else self._give_up
                if result.kind != "unavailable" or self._clock() - started >= limit:
                    break
                self._sleep(self._retry)
            self._results.put((token, result))

    def close(self) -> None:
        self._stop.set()
        self._requests.put(None)
        self._thread.join(timeout=2.0)
        self._focus.close()
