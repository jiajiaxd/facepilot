"""Mock contract tests, not macOS hardware/integration tests."""

import ctypes
import types
import unittest
from unittest.mock import patch

from facepilot.macos import CGRect, CGPoint, CGSize, MacMouse, _drag_region_from_windows


class Function:
    """Callable fake with ctypes-style argtypes/restype attributes."""

    def __init__(self, implementation):
        self.implementation = implementation

    def __call__(self, *args):
        return self.implementation(*args)


class FakeFrameworks:
    def __init__(self):
        self.events = {}
        self.released = []
        self.posted = []
        self.authorized = True
        self.fail_creation_number = None
        self.fail_post_type = None
        self.creation_count = 0
        self.display = CGRect(CGPoint(0, 0), CGSize(1440, 900))
        self.cg = types.SimpleNamespace(
            CGMainDisplayID=Function(lambda: 1),
            CGDisplayBounds=Function(lambda display: self.display),
            CGEventCreate=Function(lambda source: self.new_event("query")),
            CGEventGetLocation=Function(lambda event: CGPoint(125.5, 250.25)),
            CGEventSetLocation=Function(self.set_location),
            CGEventCreateMouseEvent=Function(self.mouse_event),
            CGEventSetIntegerValueField=Function(self.set_field),
            CGEventPost=Function(self.post),
            CGEventCreateScrollWheelEvent=Function(self.scroll_event),
            CGEventCreateKeyboardEvent=Function(self.keyboard_event),
            CGEventKeyboardSetUnicodeString=Function(self.set_unicode),
            CGEventSetFlags=Function(self.set_flags),
        )
        self.ax = types.SimpleNamespace(
            AXIsProcessTrusted=Function(lambda: self.authorized)
        )
        self.cf = types.SimpleNamespace(CFRelease=Function(self.release))

    @property
    def libraries(self):
        return self.cg, self.ax, self.cf

    def new_event(self, kind, **attributes):
        self.creation_count += 1
        if self.creation_count == self.fail_creation_number:
            return None
        event = 1000 + self.creation_count
        self.events[event] = {"kind": kind, **attributes}
        return event

    def mouse_event(self, source, kind, point, button):
        return self.new_event(kind, x=point.x, y=point.y, button=button)

    def scroll_event(self, source, unit, wheel_count, lines):
        return self.new_event("scroll", unit=unit, wheel_count=wheel_count, lines=lines)

    def keyboard_event(self, source, keycode, key_down):
        return self.new_event("key", keycode=keycode, down=key_down)

    def set_unicode(self, event, length, units):
        self.events[event]["units"] = [units[i] for i in range(length)]

    def set_flags(self, event, flags):
        self.events[event]["flags"] = flags

    def set_field(self, event, field, value):
        self.events[event]["click_state"] = value

    def set_location(self, event, point):
        self.events[event].update(x=point.x, y=point.y)

    def post(self, tap, event):
        self.posted.append(dict(self.events[event]))
        if self.events[event]["kind"] == self.fail_post_type:
            self.fail_post_type = None  # Fail one attempt; cleanup can retry.
            raise RuntimeError("simulated post failure")

    def release(self, event):
        if event in self.released:
            raise AssertionError("CFRelease called twice for the same event")
        self.released.append(event)


class MacMouseTests(unittest.TestCase):
    def setUp(self):
        self.frameworks = FakeFrameworks()
        self.mouse = MacMouse(_libraries=self.frameworks.libraries)
        self.sleep_patch = patch("facepilot.macos.time.sleep")
        self.sleep_patch.start()

    def tearDown(self):
        self.mouse.close()
        self.sleep_patch.stop()

    def test_constructor_is_read_only_and_coordinates_are_not_retina_scaled(self):
        self.assertEqual(self.mouse.bounds, (0, 0, 1440, 900))
        self.assertEqual(self.frameworks.events, {})
        self.assertEqual(self.frameworks.posted, [])
        self.assertEqual(self.mouse.position(), (125.5, 250.25))
        self.assertEqual(len(self.frameworks.released), 1)
        self.frameworks.display = CGRect(CGPoint(-100, 20), CGSize(1440, 900))
        self.mouse.move(2000, -5)
        self.assertEqual(self.frameworks.posted[-1]["x"], 1339)
        self.assertEqual(self.frameworks.posted[-1]["y"], 20)

    def test_held_drag_posts_dragged_events_and_releases_at_latest_position(self):
        self.mouse.button_down(100, 200)
        self.mouse.move(300, 400)
        self.mouse.button_up()
        self.mouse.button_up()
        self.assertEqual([event["kind"] for event in self.frameworks.posted], [1, 6, 2])
        self.assertEqual([(event["x"], event["y"]) for event in self.frameworks.posted],
                         [(100, 200), (300, 400), (300, 400)])
        self.assertEqual(len(self.frameworks.released), 3)

    def test_close_retries_a_failed_drag_release(self):
        self.mouse.button_down(100, 200)
        self.frameworks.fail_post_type = 2
        with self.assertRaisesRegex(RuntimeError, "simulated post failure"):
            self.mouse.button_up()
        self.mouse.close()
        self.assertEqual([event["kind"] for event in self.frameworks.posted], [1, 2, 2])
        self.assertEqual(len(self.frameworks.released), 2)

    def test_permission_denial_posts_nothing(self):
        self.frameworks.authorized = False
        self.assertFalse(self.mouse.trusted())
        for action in (
            lambda: self.mouse.move(1, 1),
            lambda: self.mouse.click(1, 1),
            lambda: self.mouse.scroll(3),
            lambda: self.mouse.type_text("你好"),
        ):
            with self.assertRaisesRegex(PermissionError, "辅助功能"):
                action()
        self.assertEqual(self.frameworks.events, {})
        self.assertEqual(self.frameworks.posted, [])

    def test_type_text_posts_unicode_key_pairs_without_modifiers(self):
        text = "你好，FacePilot 语音输入测试。"
        self.mouse.type_text(text)
        posted = self.frameworks.posted
        self.assertEqual(len(posted) % 2, 0)
        self.assertEqual([p["down"] for p in posted[:2]], [True, False])
        self.assertTrue(all(p["kind"] == "key" and p["flags"] == 0 for p in posted))
        downs = [p for p in posted if p["down"]]
        self.assertTrue(all(len(p["units"]) <= 16 for p in downs))
        units = [u for p in downs for u in p["units"]]
        self.assertEqual(bytes().join(u.to_bytes(2, "little") for u in units).decode("utf-16-le"), text)
        self.assertEqual(sorted(self.frameworks.released), sorted(self.frameworks.events))

    def test_type_text_never_splits_a_surrogate_pair(self):
        text = "a" * 15 + "😀" + "b"
        self.mouse.type_text(text)
        downs = [p["units"] for p in self.frameworks.posted if p["down"]]
        self.assertEqual(downs[0], [ord("a")] * 15)
        self.assertEqual(len(downs[1]), 3)  # surrogate pair + "b"

    def test_press_backspace_posts_delete_key_pairs_and_releases_both_events(self):
        self.mouse.press_backspace(3)
        posted = self.frameworks.posted
        self.assertEqual([(p["keycode"], p["down"]) for p in posted], [(51, True), (51, False)] * 3)
        self.assertTrue(all(p["flags"] == 0 and "units" not in p for p in posted))
        self.assertEqual(sorted(self.frameworks.released), sorted(self.frameworks.events))
        self.assertEqual(len(self.frameworks.events), 2)

    def test_press_backspace_zero_posts_nothing_and_bad_counts_are_rejected(self):
        self.mouse.press_backspace(0)
        for bad in (-1, True, 2.0, "3", 2001):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.mouse.press_backspace(bad)
        self.assertEqual(self.frameworks.posted, [])
        self.frameworks.authorized = False
        with self.assertRaisesRegex(PermissionError, "辅助功能"):
            self.mouse.press_backspace(1)

    def test_press_backspace_allocation_failure_deletes_nothing(self):
        self.frameworks.fail_creation_number = 2  # 抬起事件创建失败
        with self.assertRaises(RuntimeError):
            self.mouse.press_backspace(4)
        self.assertEqual(self.frameworks.posted, [])
        self.assertEqual(sorted(self.frameworks.released), sorted(self.frameworks.events))

    def test_type_text_rejects_non_strings(self):
        with self.assertRaises(ValueError):
            self.mouse.type_text(b"bytes")
        self.assertEqual(self.frameworks.posted, [])

    def test_double_click_pairs_states_and_releases_all_events(self):
        self.mouse.click(400, 300, button="right", count=2)
        events = self.frameworks.posted
        self.assertEqual([event["kind"] for event in events], [3, 4, 3, 4])
        self.assertEqual([event["click_state"] for event in events], [1, 1, 2, 2])
        self.assertEqual([event["button"] for event in events], [1, 1, 1, 1])
        self.assertEqual(set(self.frameworks.events), set(self.frameworks.released))

    def test_up_allocation_failure_never_posts_down(self):
        self.frameworks.fail_creation_number = 2
        with self.assertRaisesRegex(RuntimeError, "无法创建"):
            self.mouse.click(100, 200)
        self.assertEqual(self.frameworks.posted, [])
        self.assertEqual(set(self.frameworks.events), set(self.frameworks.released))

    def test_down_exception_still_posts_up_and_releases(self):
        self.frameworks.fail_post_type = 1
        with self.assertRaisesRegex(RuntimeError, "simulated post failure"):
            self.mouse.click(100, 200)
        self.assertEqual([e["kind"] for e in self.frameworks.posted], [1, 2])
        self.assertEqual(set(self.frameworks.events), set(self.frameworks.released))

    def test_failed_up_is_retained_for_close_retry(self):
        self.frameworks.fail_post_type = 2
        with self.assertRaisesRegex(RuntimeError, "simulated post failure"):
            self.mouse.click(100, 200)
        self.assertEqual(len(self.frameworks.released), 1)
        self.mouse.close()
        self.mouse.close()
        self.assertEqual([e["kind"] for e in self.frameworks.posted], [1, 2, 2])
        self.assertEqual(set(self.frameworks.events), set(self.frameworks.released))

    def test_scroll_sign_units_and_fixed_variadic_arguments(self):
        self.mouse.scroll(-3)
        self.assertEqual(
            self.frameworks.posted,
            [{"kind": "scroll", "unit": 1, "wheel_count": 1, "lines": -3}],
        )
        self.assertEqual(
            self.frameworks.cg.CGEventCreateScrollWheelEvent.argtypes,
            [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32],
        )
        self.assertEqual(set(self.frameworks.events), set(self.frameworks.released))

    def test_invalid_coordinates_and_closed_adapter_are_rejected(self):
        with self.assertRaises(ValueError):
            self.mouse.move(float("nan"), 0)
        self.assertEqual(self.frameworks.posted, [])
        self.mouse.close()
        with self.assertRaisesRegex(RuntimeError, "已关闭"):
            self.mouse.move(0, 0)

    def test_non_mac_instantiation_has_clear_error(self):
        with patch("facepilot.macos.sys.platform", "linux"):
            with self.assertRaisesRegex(RuntimeError, "只支持 macOS"):
                MacMouse()

    def test_drag_region_supports_menubar_popovers_and_skips_system_shells(self):
        display = (0.0, 0.0, 1470.0, 956.0)
        own_pid = 9999

        def win(layer, pid, number, x, y, w, h, *, owner="App", alpha=1.0):
            return {
                "kCGWindowLayer": layer,
                "kCGWindowAlpha": alpha,
                "kCGWindowOwnerPID": pid,
                "kCGWindowOwnerName": owner,
                "kCGWindowNumber": number,
                "kCGWindowBounds": {"X": x, "Y": y, "Width": w, "Height": h},
            }

        windows = [
            # FacePilot's own click-through overlay at NSScreenSaverWindowLevel.
            win(1000, own_pid, 1, 0, 0, 1470, 956, owner="Python"),
            # Menu bar popup (e.g., third-party popover or submenu).
            win(101, 600, 61, 800, 36, 260, 120, owner="1Password"),
            # Control Center Sound volume popover at status window level.
            win(25, 50409, 51, 1050, 36, 320, 140, owner="控制中心"),
            # System Menubar strip and full-screen Notification Center / Dock shells.
            win(24, 601, 21, 0, 0, 1470, 33, owner="Window Server"),
            win(23, 50440, 22, 0, 0, 1470, 956, owner="通知中心"),
            win(20, 50433, 23, 0, 0, 1470, 956, owner="程序坞"),
            # Floating utility / PiP panel.
            win(3, 700, 71, 60, 60, 300, 200, owner="PiP"),
            # FacePilot's own main status window (layer 0) occluding Chrome behind it.
            win(0, own_pid, 91, 1000, 100, 420, 400, owner="Python"),
            # Normal application window behind FacePilot and the volume popover.
            win(0, 90194, 81, 200, 140, 1100, 650, owner="Google Chrome"),
        ]

        # Volume slider popover over empty top-right desktop (Y < 100) is matched.
        self.assertEqual(
            _drag_region_from_windows(windows, (1187, 70), display_bounds=display, own_pid=own_pid),
            (50409, 51),
        )
        # Volume slider popover in front of FacePilot's own main window still wins.
        self.assertEqual(
            _drag_region_from_windows(windows, (1187, 130), display_bounds=display, own_pid=own_pid),
            (50409, 51),
        )
        # Popup menu popover (layer 101) and floating panel (layer 3) are matched.
        self.assertEqual(
            _drag_region_from_windows(windows, (900, 80), display_bounds=display, own_pid=own_pid),
            (600, 61),
        )
        self.assertEqual(
            _drag_region_from_windows(windows, (120, 120), display_bounds=display, own_pid=own_pid),
            (700, 71),
        )
        # Normal window underneath full-screen Dock/Notification Center shells is matched.
        self.assertEqual(
            _drag_region_from_windows(windows, (500, 400), display_bounds=display, own_pid=own_pid),
            (90194, 81),
        )
        # FacePilot's own normal window blocks drags into Chrome behind it.
        self.assertIsNone(
            _drag_region_from_windows(windows, (1150, 300), display_bounds=display, own_pid=own_pid)
        )
        # Menubar strip and empty desktop outside all app/popover windows return None.
        self.assertIsNone(
            _drag_region_from_windows(windows, (1187, 16), display_bounds=display, own_pid=own_pid)
        )
        self.assertIsNone(
            _drag_region_from_windows(windows, (20, 900), display_bounds=display, own_pid=own_pid)
        )
        # Full-screen normal app window (layer 0) is still draggable.
        fullscreen_app = [win(0, 90194, 82, 0, 0, 1470, 956, owner="Google Chrome")]
        self.assertEqual(
            _drag_region_from_windows(fullscreen_app, (700, 500), display_bounds=display, own_pid=own_pid),
            (90194, 82),
        )


if __name__ == "__main__":
    unittest.main()
