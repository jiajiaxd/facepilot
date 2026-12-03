"""Small macOS mouse adapter using only Python's standard library.

All positions use Core Graphics global display coordinates, with the origin at
the main display's upper-left. Do not multiply these values by a Retina scale.
This demo deliberately limits movement to the main display.

Importing this module is safe on other platforms. Frameworks are loaded only by
MacMouse(), and construction never posts an event or prompts for permissions.

Apple API references checked for this implementation:
https://developer.apple.com/documentation/coregraphics/cgdisplaybounds(_:)
https://developer.apple.com/documentation/coregraphics/cgevent/init(mouseeventsource:mousetype:mousecursorposition:mousebutton:)
https://developer.apple.com/documentation/coregraphics/cgeventcreatescrollwheelevent
https://developer.apple.com/documentation/applicationservices/1460720-axisprocesstrusted

CGEventPost has no success return value: permission checks and allocation errors
are detectable, but an application consuming the posted event is not guaranteed.
"""

from __future__ import annotations

import ctypes
import math
import operator
import os
import sys
import threading
import time
from typing import Any


# Modern Intel and Apple Silicon macOS both use 64-bit CGFloat == double.
CGFloat = ctypes.c_double


class CGPoint(ctypes.Structure):
    _fields_ = [("x", CGFloat), ("y", CGFloat)]


class CGSize(ctypes.Structure):
    _fields_ = [("width", CGFloat), ("height", CGFloat)]


class CGRect(ctypes.Structure):
    _fields_ = [("origin", CGPoint), ("size", CGSize)]


_K_CG_HID_EVENT_TAP = 0
_K_CG_EVENT_MOUSE_MOVED = 5
_K_CG_EVENT_LEFT_MOUSE_DRAGGED = 6
_K_CG_MOUSE_EVENT_CLICK_STATE = 1
_K_CG_SCROLL_EVENT_UNIT_LINE = 1
# Core Graphics window levels: normal (0), floating (3), modal (8), utility (19),
# status/Control Center popovers (25), popup menus (101).
# Excluded: Dock (20), MainMenu/Menubar (24), Dragging (500), ScreenSaver (1000)+.
_IGNORED_OVERLAY_LAYERS = frozenset({20, 24})
_MAX_DRAG_WINDOW_LAYER = 500
_IGNORED_WINDOW_OWNERS = frozenset({"Window Server"})
_BUTTONS = {
    "left": (0, 1, 2),
    "right": (1, 3, 4),
    "middle": (2, 25, 26),
}
_PERMISSION_MESSAGE = (
    "控制鼠标需要 macOS 辅助功能权限。请打开 系统设置 → 隐私与安全性 → 辅助功能，"
    "允许启动 Python 的应用（例如 Terminal、iTerm 或 VS Code），"
    "然后重启该应用和 FacePilot。"
)


# Apps read at most about 20 UTF-16 units from one Unicode key event.
_UNICODE_CHUNK = 16
# kVK_Delete (the backspace key) from HIToolbox/Events.h.
_K_VK_DELETE = 51
# One dictation session is at most 60 s of speech; this is a safety ceiling.
_MAX_BACKSPACES = 2000


def _utf16_chunks(text: str, size: int) -> list[list[int]]:
    """Split text into UTF-16 code-unit lists, keeping surrogate pairs whole."""
    chunks: list[list[int]] = []
    current: list[int] = []
    for char in text:
        data = char.encode("utf-16-le")
        units = [int.from_bytes(data[i:i + 2], "little") for i in range(0, len(data), 2)]
        if current and len(current) + len(units) > size:
            chunks.append(current)
            current = []
        current.extend(units)
    if current:
        chunks.append(current)
    return chunks


def _drag_region_from_windows(
    windows: Any,
    point: tuple[float, float],
    *,
    display_bounds: tuple[float, float, float, float],
    own_pid: int,
) -> tuple[int, int] | None:
    """Return the topmost draggable window identity ``(pid, number)`` at ``point``.

    Accepts normal app windows (layer 0) and interactive floating/modal/status/
    menu-bar popovers (0 < layer < 500), while skipping system shells (Dock,
    Menubar, Window Server), full-screen non-normal backdrop containers, and
    this process's own click-through overlay. Hitting this process's own normal
    window still stops the search so drags cannot pass through it.
    """
    x, y = point
    _, origin_y, display_w, display_h = display_bounds
    for window in windows or ():
        layer = window.get("kCGWindowLayer")
        if layer is None or layer < 0 or layer >= _MAX_DRAG_WINDOW_LAYER:
            continue
        if not window.get("kCGWindowAlpha"):
            continue
        bounds = window.get("kCGWindowBounds")
        if not bounds:
            continue
        wx, wy = bounds["X"], bounds["Y"]
        width, height = bounds["Width"], bounds["Height"]
        if width < 2 or height < 2:
            continue
        if not (wx <= x < wx + width and wy <= y < wy + height):
            continue
        owner = window.get("kCGWindowOwnerName") or ""
        if owner in _IGNORED_WINDOW_OWNERS:
            continue
        pid = window.get("kCGWindowOwnerPID")
        number = window.get("kCGWindowNumber")
        if layer == 0:
            return (pid, number) if pid and pid != own_pid and number else None
        if layer in _IGNORED_OVERLAY_LAYERS or pid == own_pid:
            continue
        if width >= display_w * 0.95 and height >= display_h * 0.95:
            continue
        if height <= 44 and width >= display_w * 0.9 and wy <= origin_y + 4:
            continue
        if pid and number:
            return (pid, number)
    return None


def _bind(library: Any, name: str, argtypes: list[Any], restype: Any) -> None:
    function = getattr(library, name)
    function.argtypes = argtypes
    function.restype = restype


class MacMouse:
    """Permission-aware native mouse output, without PyObjC.

    Missing Accessibility permission is reported by trusted() and raises
    PermissionError on every operation that would inject an event. Read-only
    position/bounds queries do not require that permission. close() is idempotent.

    ``_libraries`` is a private dependency-injection seam for mock tests; normal
    callers should simply construct ``MacMouse()``. No mock library is provided
    by the application itself.
    """

    def __init__(self, *, _libraries: tuple[Any, Any, Any] | None = None) -> None:
        if _libraries is None:
            if sys.platform != "darwin":
                raise RuntimeError(
                    "原生鼠标控制只支持 macOS，本平台请使用虚拟靶场或预览模式。"
                )
            if ctypes.sizeof(ctypes.c_void_p) != 8:
                raise RuntimeError("FacePilot 需要 64 位的 macOS Python。")
            try:
                _libraries = tuple(
                    ctypes.CDLL(
                        f"/System/Library/Frameworks/{name}.framework/{name}"
                    )
                    for name in (
                        "CoreGraphics", "ApplicationServices", "CoreFoundation"
                    )
                )
            except OSError as exc:
                raise RuntimeError(f"无法加载 macOS 鼠标相关框架：{exc}") from exc

        self._cg, self._ax, self._cf = _libraries
        self._lock = threading.RLock()
        self._closed = False
        # Own the preallocated mouse-up while a button is held or release needs a retry.
        self._pending_up: Any | None = None
        self._dragging = False
        self._bind_functions()
        self._read_bounds()  # Validate the display without creating input events.

    def _bind_functions(self) -> None:
        pointer = ctypes.c_void_p
        uint32 = ctypes.c_uint32
        _bind(self._cg, "CGMainDisplayID", [], uint32)
        _bind(self._cg, "CGDisplayBounds", [uint32], CGRect)
        _bind(self._cg, "CGEventCreate", [pointer], pointer)
        _bind(self._cg, "CGEventGetLocation", [pointer], CGPoint)
        _bind(self._cg, "CGEventSetLocation", [pointer, CGPoint], None)
        _bind(
            self._cg, "CGEventCreateMouseEvent",
            [pointer, uint32, CGPoint, uint32], pointer,
        )
        _bind(
            self._cg, "CGEventSetIntegerValueField",
            [pointer, uint32, ctypes.c_int64], None,
        )
        _bind(self._cg, "CGEventPost", [uint32, pointer], None)
        _bind(self._cg, "CGEventCreateKeyboardEvent", [pointer, ctypes.c_uint16, ctypes.c_bool], pointer)
        _bind(
            self._cg, "CGEventKeyboardSetUnicodeString",
            [pointer, ctypes.c_ulong, ctypes.POINTER(ctypes.c_uint16)], None,
        )
        _bind(self._cg, "CGEventSetFlags", [pointer, ctypes.c_uint64], None)
        # This function is variadic, but wheel1 is its FOURTH fixed argument.
        # Explicit fixed argtypes are required by the Apple Silicon variadic ABI.
        # One-axis scrolling supplies no optional variadic arguments.
        _bind(
            self._cg, "CGEventCreateScrollWheelEvent",
            [pointer, uint32, uint32, ctypes.c_int32], pointer,
        )
        # AX's Boolean is an unsigned byte, not an int or a pointer. c_ubyte is
        # ABI-correct for this Carbon typedef; bool(...) exposes a Python bool.
        _bind(self._ax, "AXIsProcessTrusted", [], ctypes.c_ubyte)
        _bind(self._cf, "CFRelease", [pointer], None)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("macOS 鼠标适配器已关闭。")

    def _read_bounds(self) -> tuple[float, float, float, float]:
        rect = self._cg.CGDisplayBounds(self._cg.CGMainDisplayID())
        result = (
            float(rect.origin.x), float(rect.origin.y),
            float(rect.size.width), float(rect.size.height),
        )
        if not all(math.isfinite(value) for value in result):
            raise RuntimeError("macOS 返回了无效的显示器范围。")
        if result[2] < 1 or result[3] < 1:
            raise RuntimeError("在 macOS 上找不到可用的主显示器。")
        return result

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Current main-display (x, y, width, height), in global coordinates."""
        with self._lock:
            self._ensure_open()
            return self._read_bounds()

    def trusted(self) -> bool:
        """Return Accessibility authorization without displaying a prompt."""
        with self._lock:
            self._ensure_open()
            return bool(self._ax.AXIsProcessTrusted())

    def position(self) -> tuple[float, float]:
        """Read the current global pointer location; never synthesize a move."""
        with self._lock:
            self._ensure_open()
            event = self._cg.CGEventCreate(None)
            if not event:
                raise RuntimeError("macOS 无法创建指针查询事件。")
            try:
                point = self._cg.CGEventGetLocation(event)
                result = (float(point.x), float(point.y))
                if not all(math.isfinite(value) for value in result):
                    raise RuntimeError("macOS 返回了无效的指针位置。")
                return result
            finally:
                self._cf.CFRelease(event)

    def _prepare_to_post(self) -> None:
        self._ensure_open()
        if not self._ax.AXIsProcessTrusted():
            raise PermissionError(_PERMISSION_MESSAGE)
        if self._pending_up is not None and not self._dragging:
            event = self._pending_up
            self._cg.CGEventPost(_K_CG_HID_EVENT_TAP, event)
            self._pending_up = None
            self._cf.CFRelease(event)

    def _point(self, x: float, y: float) -> CGPoint:
        x, y = float(x), float(y)
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("鼠标坐标必须是有限数值。")
        origin_x, origin_y, width, height = self._read_bounds()
        return CGPoint(
            min(max(x, origin_x), origin_x + width - 1),
            min(max(y, origin_y), origin_y + height - 1),
        )

    def _mouse_event(self, kind: int, point: CGPoint, button: int) -> Any:
        event = self._cg.CGEventCreateMouseEvent(None, kind, point, button)
        if not event:
            raise RuntimeError(f"macOS 无法创建鼠标事件（类型 {kind}）。")
        return event

    def move(self, x: float, y: float) -> None:
        """Move within the main display, preserving a held left button."""
        with self._lock:
            self._prepare_to_post()
            point = self._point(x, y)
            kind = _K_CG_EVENT_MOUSE_MOVED
            if self._dragging:
                kind = _K_CG_EVENT_LEFT_MOUSE_DRAGGED
            event = self._mouse_event(kind, point, 0)
            try:
                if self._dragging:
                    self._cg.CGEventSetLocation(self._pending_up, point)
                self._cg.CGEventPost(_K_CG_HID_EVENT_TAP, event)
            finally:
                self._cf.CFRelease(event)

    def drag_region(self, point):
        """Return the topmost draggable window's identity at a global point."""
        import Quartz

        with self._lock:
            self._ensure_open()
            display_bounds = self._read_bounds()
        options = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
        windows = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID)
        return _drag_region_from_windows(
            windows, point, display_bounds=display_bounds, own_pid=os.getpid()
        )

    def button_down(self, x: float, y: float) -> None:
        """Begin a left drag with a release event allocated before pressing."""
        with self._lock:
            self._prepare_to_post()
            if self._dragging:
                return
            point = self._point(x, y)
            button, down_kind, up_kind = _BUTTONS["left"]
            down = self._mouse_event(down_kind, point, button)
            try:
                up = self._mouse_event(up_kind, point, button)
                self._pending_up = up
                self._dragging = True
                try:
                    self._cg.CGEventSetIntegerValueField(down, _K_CG_MOUSE_EVENT_CLICK_STATE, 1)
                    self._cg.CGEventSetIntegerValueField(up, _K_CG_MOUSE_EVENT_CLICK_STATE, 1)
                    self._cg.CGEventPost(_K_CG_HID_EVENT_TAP, down)
                except BaseException:
                    self.button_up()
                    raise
            finally:
                self._cf.CFRelease(down)

    def button_up(self) -> None:
        """Release a drag even if permission changed. Keep failed events for retry."""
        with self._lock:
            self._ensure_open()
            self._dragging = False
            if self._pending_up is not None:
                event = self._pending_up
                self._cg.CGEventPost(_K_CG_HID_EVENT_TAP, event)
                if not self._ax.AXIsProcessTrusted():
                    raise PermissionError(_PERMISSION_MESSAGE)
                self._pending_up = None
                self._cf.CFRelease(event)

    def click(
        self, x: float, y: float, button: str = "left", count: int = 1
    ) -> None:
        """Post one click or a double-click, with matched down/up events.

        Every event is allocated before pressing a button. A finally clause
        attempts mouse-up even after KeyboardInterrupt or a posting exception.
        If that attempt raises, its event is retained for close() to retry.
        """
        if button not in _BUTTONS:
            raise ValueError("button 必须是 'left'、'right' 或 'middle'。")
        if isinstance(count, bool):
            raise ValueError("count 必须是 1 或 2。")
        try:
            count = operator.index(count)
        except TypeError as exc:
            raise ValueError("count 必须是 1 或 2。") from exc
        if count not in (1, 2):
            raise ValueError("count 必须是 1 或 2。")
        with self._lock:
            if self._dragging:
                self.button_up()
            self._prepare_to_post()
            point = self._point(x, y)
            button_id, down_kind, up_kind = _BUTTONS[button]
            events: list[Any] = []
            pairs: list[tuple[Any, Any]] = []
            try:
                for click_number in range(1, count + 1):
                    down = self._mouse_event(down_kind, point, button_id)
                    events.append(down)
                    up = self._mouse_event(up_kind, point, button_id)
                    events.append(up)
                    for event in (down, up):
                        self._cg.CGEventSetIntegerValueField(
                            event, _K_CG_MOUSE_EVENT_CLICK_STATE, click_number
                        )
                    pairs.append((down, up))
                for index, (down, up) in enumerate(pairs):
                    if index:
                        time.sleep(0.08)
                    # Set before posting: a raised wrapper may already have
                    # passed the down event to Core Graphics.
                    self._pending_up = up
                    try:
                        self._cg.CGEventPost(_K_CG_HID_EVENT_TAP, down)
                        time.sleep(0.01)
                    finally:
                        self._cg.CGEventPost(_K_CG_HID_EVENT_TAP, up)
                        self._pending_up = None
            finally:
                for event in events:
                    if event != self._pending_up:
                        self._cf.CFRelease(event)

    def scroll(self, lines: int) -> None:
        """Post vertical line scrolling (positive up, negative down).

        Small values such as +3 or -3 are intended. The target application and
        the user's scrolling configuration determine the visible displacement.
        """
        if isinstance(lines, bool):
            raise ValueError("lines 必须是整数。")
        try:
            lines = operator.index(lines)
        except TypeError as exc:
            raise ValueError("lines 必须是整数。") from exc
        if not -(2**31) <= lines < 2**31:
            raise ValueError("lines 必须在 32 位有符号整数范围内。")
        with self._lock:
            self._prepare_to_post()
            if lines == 0:
                return
            event = self._cg.CGEventCreateScrollWheelEvent(
                None, _K_CG_SCROLL_EVENT_UNIT_LINE, 1, lines
            )
            if not event:
                raise RuntimeError("macOS 无法创建滚动事件。")
            try:
                self._cg.CGEventPost(_K_CG_HID_EVENT_TAP, event)
            finally:
                self._cf.CFRelease(event)

    def type_text(self, text: str) -> None:
        """Insert ``text`` into the focused control as Unicode key events.

        The string rides on the events themselves (CGEventKeyboardSetUnicodeString),
        so Chinese text needs no input method and the clipboard is untouched.
        Events carry no modifier flags. Text is split into chunks of at most
        _UNICODE_CHUNK UTF-16 units, never inside a surrogate pair.
        """
        if not isinstance(text, str):
            raise ValueError("text 必须是字符串。")
        with self._lock:
            self._prepare_to_post()
            for chunk in _utf16_chunks(text, _UNICODE_CHUNK):
                units = (ctypes.c_uint16 * len(chunk))(*chunk)
                for key_down in (True, False):
                    event = self._cg.CGEventCreateKeyboardEvent(None, 0, key_down)
                    if not event:
                        raise RuntimeError("macOS 无法创建键盘事件。")
                    try:
                        self._cg.CGEventSetFlags(event, 0)
                        self._cg.CGEventKeyboardSetUnicodeString(event, len(chunk), units)
                        self._cg.CGEventPost(_K_CG_HID_EVENT_TAP, event)
                    finally:
                        self._cf.CFRelease(event)
                # Let the target app consume each chunk in order.
                time.sleep(0.004)

    def press_backspace(self, count: int) -> None:
        """Press the Delete (backspace) key ``count`` times, without modifiers.

        Used to take back text this program typed itself. Every key event is
        created before the first one is posted, so an allocation failure
        deletes nothing instead of deleting only part of a phrase.
        """
        if isinstance(count, bool):
            raise ValueError("count 必须是非负整数。")
        try:
            count = operator.index(count)
        except TypeError as exc:
            raise ValueError("count 必须是非负整数。") from exc
        if not 0 <= count <= _MAX_BACKSPACES:
            raise ValueError(f"count 必须在 0 到 {_MAX_BACKSPACES} 之间。")
        with self._lock:
            self._prepare_to_post()
            if count == 0:
                return
            events: list[Any] = []
            try:
                for key_down in (True, False):
                    event = self._cg.CGEventCreateKeyboardEvent(None, _K_VK_DELETE, key_down)
                    if not event:
                        raise RuntimeError("macOS 无法创建键盘事件。")
                    events.append(event)
                    self._cg.CGEventSetFlags(event, 0)
                down, up = events
                for _ in range(count):
                    self._cg.CGEventPost(_K_CG_HID_EVENT_TAP, down)
                    self._cg.CGEventPost(_K_CG_HID_EVENT_TAP, up)
                    time.sleep(0.004)
            finally:
                for event in events:
                    self._cf.CFRelease(event)

    def close(self) -> None:
        """Retry a failed mouse-up if needed, release its reference, and close.

        Ordinary operation never leaves a button held. An OS failure or revoked
        permission cannot be overcome here; the error is reported to the caller.
        """
        with self._lock:
            if self._closed:
                return
            try:
                if self._pending_up is not None:
                    event = self._pending_up
                    try:
                        # Always attempt the release, even if permission was
                        # revoked after the corresponding down was posted.
                        self._cg.CGEventPost(_K_CG_HID_EVENT_TAP, event)
                        if not self._ax.AXIsProcessTrusted():
                            raise PermissionError(_PERMISSION_MESSAGE)
                    finally:
                        self._pending_up = None
                        self._cf.CFRelease(event)
            finally:
                self._closed = True
