"""Regression coverage for motion hidden by screen-edge output saturation.

Synthetic landmark positions exercise the real mapper and intent gate. These
tests do not access a webcam or inject native mouse events.
"""

import unittest

from facepilot.interaction import GateConfig, IntentGate
from facepilot.vision import HeadMapper


class ScreenEdgeMappingTests(unittest.TestCase):
    BOUNDS = (0, 0, 1440, 900)
    RIGHT_EDGE = (1439, 450.0)

    def mapper(self):
        # Isolate the saturation regression from EMA settling and calibration.
        mapper = HeadMapper(self.BOUNDS, smoothing_s=0)
        mapper.neutral = (0.5, 0.5)
        return mapper

    def test_continuing_outward_motion_does_not_become_stable_at_screen_edge(self):
        for mode in ("dual", "dwell"):
            with self.subTest(mode=mode):
                mapper = self.mapper()
                gate = IntentGate(GateConfig(mode=mode), paused=False)
                states, events, visible_positions = [], [], []
                raw_positions = []
                # Every point is beyond the right edge; movement continues for
                # longer than dwell_s. Output alone looks completely stationary.
                for index in range(32):
                    now = round(index * 0.05, 9)
                    raw = mapper.map((0.61 + index * 0.005, 0.5), now)
                    result = gate.update(now, raw, mouth=0.05)
                    raw_positions.append(raw)
                    visible_positions.append(mapper.clamp_output(result.point, self.BOUNDS))
                    states.append(result.state)
                    events.extend(result.events)

                self.assertEqual(set(visible_positions), {self.RIGHT_EDGE})
                self.assertGreater(raw_positions[-1][0], raw_positions[0][0])
                self.assertNotIn("ARMED", states)
                self.assertNotIn("click", events)
                self.assertFalse(gate.paused)

    def test_real_edge_stability_can_arm_but_new_outward_motion_cancels_confirmation(self):
        mapper = self.mapper()
        gate = IntentGate(GateConfig(), paused=False)
        # An actually stationary head may legitimately select an edge target.
        for index in range(23):
            now = round(index * 0.05, 9)
            raw = mapper.map((0.61, 0.5), now)
            result = gate.update(now, raw, mouth=0.05)

        self.assertEqual(result.state, "ARMED")
        frozen_raw = result.point
        self.assertGreater(frozen_raw[0], self.BOUNDS[2] - 1)
        self.assertEqual(mapper.clamp_output(result.point, self.BOUNDS), self.RIGHT_EDGE)

        # Start a sufficiently long short-mouth confirmation while stationary.
        for now in (1.15, 1.20, 1.25):
            raw = mapper.map((0.61, 0.5), now)
            result = gate.update(now, raw, mouth=0.8)
            self.assertEqual(result.state, "MOUTH_OPEN")
            self.assertEqual(result.point, frozen_raw)

        # Moving further out is invisible after clipping, but must still cancel
        # the pending action. Releasing at 1.40 would otherwise make a click.
        raw = mapper.map((0.64, 0.5), 1.30)
        self.assertGreater(raw[0] - frozen_raw[0], gate.config.cancel_radius)
        self.assertEqual(mapper.clamp_output(raw, self.BOUNDS), self.RIGHT_EDGE)
        cancelled = gate.update(1.30, raw, mouth=0.8)
        self.assertEqual(cancelled.reason, "moved_outside_confirmation")
        released = gate.update(1.40, mapper.map((0.64, 0.5), 1.40), mouth=0.05)
        self.assertNotIn("click", released.events)
        self.assertEqual(released.reason, "moved_outside_confirmation")
        self.assertFalse(gate.paused)


if __name__ == "__main__":
    unittest.main()


class DynamicGainTests(unittest.TestCase):
    BOUNDS = (0, 0, 1470, 956)
    DT = 1 / 30

    def run_path(self, path, precision_gain=0.35):
        mapper = HeadMapper(self.BOUNDS, precision_gain=precision_gain)
        mapper.neutral = (0.5, 0.5)
        points = [mapper.map(head, index * self.DT) for index, head in enumerate(path)]
        return mapper, points

    @staticmethod
    def swing(start, end, frames, hold):
        return [(start + (end - start) * min(1, i / frames), 0.5) for i in range(frames + hold)]

    def test_precision_gain_one_is_plain_absolute_mapping(self):
        mapper, points = self.run_path(self.swing(0.5, 0.56, 10, 20), precision_gain=1)
        self.assertEqual(points[-1], mapper.filtered)
        self.assertEqual(mapper.offset, (0.0, 0.0))

    def test_slow_fine_movement_is_scaled_down(self):
        path = self.swing(0.5, 0.6, 12, 30)
        start = len(path) - 1
        path += [(0.6 + 0.006 * min(1, i / 30), 0.5) for i in range(40)]
        mapper, points = self.run_path(path)
        absolute_move = 0.006 / 0.18 * self.BOUNDS[2]
        pointer_move = points[-1][0] - points[start][0]
        self.assertGreater(pointer_move, 0)
        self.assertLess(pointer_move, 0.5 * absolute_move)

    def test_fast_swing_keeps_pointer_near_head_position(self):
        mapper, points = self.run_path(self.swing(0.5, 0.6, 12, 30))
        self.assertLess(abs(points[-1][0] - mapper.filtered[0]), 0.03 * self.BOUNDS[2])

    def test_fine_adjustment_holds_while_still(self):
        path = self.swing(0.5, 0.6, 12, 30) + [(0.6 + 0.004 * min(1, i / 30), 0.5) for i in range(90)]
        _, points = self.run_path(path)
        self.assertLess(abs(points[-1][0] - points[-60][0]), 1.0)

    def test_reset_clears_offset(self):
        mapper, _ = self.run_path(self.swing(0.5, 0.6, 12, 30))
        mapper.reset()
        self.assertEqual(mapper.offset, (0.0, 0.0))
        self.assertEqual(mapper.speed, 0.0)

    def test_invalid_precision_gain_rejected(self):
        with self.assertRaises(ValueError):
            HeadMapper(self.BOUNDS, precision_gain=0)
