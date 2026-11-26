"""Per-person jawOpen threshold derivation and gesture collection."""

import unittest

from facepilot.interaction import GateConfig
from facepilot.mouth_calibration import MouthCalibrator, percentile, thresholds_from


def feed(cal, samples, start=0.0, dt=1 / 30):
    """Feed (value, frames) runs at 30 fps; return (result, end_time)."""
    now, result = start, None
    for value, frames in samples:
        for _ in range(frames):
            out = cal.update(now, value)
            result = out or result
            now += dt
    return result, now


def opening(peak, frames=9):
    rise = [(peak * 0.5, 2), (peak, frames - 4), (peak * 0.5, 2)]
    return rise + [(0.02, 8)]


class ThresholdTests(unittest.TestCase):
    def test_measured_mac_user_gets_reachable_thresholds(self):
        # From the 2026-11-19 probe: closed P95 0.032, opening peaks 0.32-0.47.
        result, reason = thresholds_from(0.032, [0.43, 0.47, 0.46, 0.43, 0.37, 0.32])
        self.assertEqual(reason, "")
        self.assertAlmostEqual(result.mouth_open, 0.205, places=3)
        self.assertAlmostEqual(result.mouth_close, 0.104, places=3)
        self.assertLess(result.mouth_open, min(result.peaks))
        self.assertGreater(result.mouth_close, result.closed_p95)
        GateConfig(mouth_open=result.mouth_open, mouth_close=result.mouth_close)

    def test_indistinct_openings_are_refused(self):
        self.assertEqual(thresholds_from(0.05, [0.14, 0.30, 0.31]), (None, "openings_too_small"))

    def test_lower_clamp_must_not_exceed_a_weak_peak(self):
        # gap 0.13 would give 0.078, clamped to 0.15, too close to the 0.13 peak.
        self.assertEqual(thresholds_from(0.0, [0.13, 0.5, 0.5]), (None, "openings_too_small"))

    def test_upper_clamp(self):
        result, _ = thresholds_from(0.30, [1.0, 1.0, 1.0])
        self.assertEqual(result.mouth_open, 0.70)
        self.assertLess(result.mouth_close, result.mouth_open)

    def test_invalid_inputs(self):
        self.assertEqual(thresholds_from(0.0, []), (None, "no_openings"))
        self.assertEqual(thresholds_from(float("nan"), [0.5]), (None, "invalid_scores"))
        self.assertEqual(thresholds_from(0.0, [1.4]), (None, "invalid_scores"))

    def test_percentile_nearest_rank(self):
        self.assertEqual(percentile([0.01] * 19 + [0.9], 95), 0.01)
        self.assertEqual(percentile([0.1, 0.2, 0.3], 100), 0.3)
        with self.assertRaises(ValueError):
            percentile([], 50)


class CalibratorTests(unittest.TestCase):
    def calibrator(self):
        cal = MouthCalibrator(gestures=3)
        cal.begin([0.01, 0.02, 0.03, 0.02, 0.01] * 10)
        return cal

    def test_three_openings_produce_thresholds(self):
        cal = self.calibrator()
        result, _ = feed(cal, [(0.02, 10)] + opening(0.40) + opening(0.45) + opening(0.35))
        self.assertIsNotNone(result)
        self.assertEqual(result.peaks, (0.4, 0.45, 0.35))
        self.assertEqual(cal.progress, 1.0)

    def test_spike_shorter_than_minimum_is_ignored(self):
        cal = self.calibrator()
        feed(cal, [(0.02, 10), (0.5, 1), (0.02, 10)])
        self.assertEqual(cal.peaks, [])

    def test_mouth_already_open_at_start_is_not_counted(self):
        cal = self.calibrator()
        feed(cal, [(0.5, 10), (0.02, 10)])
        self.assertEqual(cal.peaks, [])
        feed(cal, opening(0.4), start=1.0)
        self.assertEqual(cal.peaks, [0.4])

    def test_small_openings_set_error_and_retry(self):
        cal = self.calibrator()
        result, now = feed(cal, [(0.02, 10)] + opening(0.15) * 3)
        self.assertIsNone(result)
        self.assertEqual(cal.error, "openings_too_small")
        self.assertEqual(cal.peaks, [])
        result, _ = feed(cal, opening(0.40) * 3, start=now)
        self.assertIsNotNone(result)
        self.assertEqual(cal.error, "")

    def test_restart_keeps_baseline_and_drops_openings(self):
        cal = self.calibrator()
        feed(cal, [(0.02, 10)] + opening(0.4))
        baseline = cal.closed_p95
        cal.restart()
        self.assertEqual((cal.peaks, cal.closed_p95), ([], baseline))

    def test_requires_baseline(self):
        with self.assertRaises(RuntimeError):
            MouthCalibrator().update(0.0, 0.1)
        with self.assertRaises(ValueError):
            MouthCalibrator().begin([])


if __name__ == "__main__":
    unittest.main()
