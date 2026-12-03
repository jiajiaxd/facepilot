"""Check the experiment's measured denominators and incomplete-log semantics."""

import json
import unittest

from facepilot.experiment import Practice
from scripts.summarize_logs import summarize_lines


class PracticeTests(unittest.TestCase):
    def test_active_time_excludes_pauses_and_misses_do_not_reset_trial(self):
        task = Practice(trials=2)
        task.advance(0.7, active=True)
        task.advance(12.0, active=False)
        miss = task.click((-1000, -1000))
        self.assertFalse(miss["hit"])
        task.advance(0.3, active=True)
        old_target = task.target
        first = task.click(old_target)
        self.assertTrue(first["hit"])
        self.assertAlmostEqual(first["trial_active_s"], 1.0)
        self.assertNotEqual(task.target, old_target)
        task.advance(1.4, active=True)
        task.click(task.target)
        summary = task.summary()
        self.assertTrue(summary["completed"])
        self.assertEqual((summary["hits"], summary["clicks"], summary["misses"]), (2, 3, 1))
        self.assertAlmostEqual(summary["active_seconds"], 2.4)
        self.assertAlmostEqual(summary["median_trial_active_s"], 1.2)
        self.assertAlmostEqual(summary["hit_rate_per_click"], 2 / 3)
        self.assertIsNone(summary["unintended_clicks_per_active_minute"])

    def test_completed_target_task_stops_counting_time_and_clicks(self):
        task = Practice(trials=1)
        task.advance(2.0, active=True)
        task.click(task.target)
        before = task.summary()
        task.advance(100.0, active=True)
        self.assertIsNone(task.click(task.target))
        self.assertEqual(task.summary(), before)

    def test_idle_false_click_rate_uses_active_time_not_wall_time(self):
        task = Practice(task="idle", duration=60)
        task.advance(20, active=True)
        task.advance(100, active=False)
        task.click((100, 100))
        task.click((200, 200))
        summary = task.summary()
        self.assertFalse(summary["completed"])
        self.assertEqual(summary["unintended_clicks_per_active_minute"], 6)
        self.assertEqual((summary["hits"], summary["misses"]), (0, 2))
        self.assertIsNone(summary["hit_rate_per_click"])
        self.assertIsNone(summary["median_trial_active_s"])
        task.advance(40, active=True)
        self.assertTrue(task.done)
        self.assertEqual(task.summary()["unintended_clicks_per_active_minute"], 2)

    def test_empty_or_zero_exposure_does_not_report_a_numeric_rate(self):
        task = Practice(task="idle")
        task.advance(-1, active=True)
        task.click((100, 100))
        self.assertEqual(task.elapsed, 0)
        self.assertIsNone(task.summary()["unintended_clicks_per_active_minute"])
        empty = Practice().summary()
        self.assertIsNone(empty["hit_rate_per_click"])
        self.assertIsNone(empty["median_trial_active_s"])


class SummarySemanticsTests(unittest.TestCase):
    def rows(self, records):
        return summarize_lines([json.dumps(record) for record in records], "sample.jsonl")

    def test_missing_summary_keeps_measurements_blank_and_marks_simulation(self):
        row = self.rows([
            {"event": "session_start", "mode": "dual", "task": "targets", "simulated": True},
            {"event": "practice_click", "task": "targets", "hit": False},
            {"event": "tracking_lost", "reason": "no_face"},
        ])[0]
        self.assertEqual(row["session_status"], "incomplete")
        self.assertEqual(row["summary_present"], "false")
        self.assertEqual(row["simulated"], "true")
        self.assertEqual(row["observed_target_misses"], 1)
        self.assertEqual(row["tracking_loss_count"], 1)
        self.assertEqual(row["error_kind"], "target_selection_error")
        for key in ("completed", "hits", "clicks", "misses", "active_seconds", "wall_seconds"):
            self.assertEqual(row[key], "")

    def test_idle_metric_is_distinct_and_clean_early_stop_remains_incomplete(self):
        row = self.rows([
            {"event": "session_start", "mode": "mouth", "task": "idle", "simulated": False},
            {"event": "practice_click", "task": "idle", "hit": False},
            {"event": "session_summary", "task": "idle", "completed": False,
             "hits": 0, "clicks": 1, "misses": 1, "active_seconds": 30,
             "wall_seconds": 90, "unintended_clicks_per_active_minute": 2},
        ])[0]
        self.assertEqual(row["session_status"], "incomplete")
        self.assertEqual(row["incomplete_reason"], "unfinished_task")
        self.assertEqual(row["summary_present"], "true")
        self.assertEqual(row["error_kind"], "unintended_click")
        self.assertEqual(row["observed_idle_clicks"], 1)
        self.assertEqual(row["unintended_clicks_per_active_minute"], 2)
        self.assertEqual(row["hit_rate_per_click"], "")
        self.assertEqual(row["median_trial_active_s"], "")
        self.assertEqual(row["simulated"], "false")

    def test_concatenated_sessions_are_not_pooled_and_unknown_simulation_stays_blank(self):
        rows = self.rows([
            {"event": "session_start", "mode": "dual", "task": "targets"},
            {"event": "session_summary", "task": "targets", "completed": True,
             "clicks": 1, "hits": 1, "misses": 0},
            {"event": "session_start", "mode": "dwell", "task": "idle", "simulated": True},
            {"event": "tracking_lost", "reason": "no_face"},
        ])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["session_status"], "completed")
        self.assertEqual(rows[0]["simulated"], "")
        self.assertEqual(rows[0]["tracking_loss_count"], 0)
        self.assertEqual(rows[1]["session_status"], "incomplete")
        self.assertEqual(rows[1]["tracking_loss_count"], 1)
        self.assertEqual(rows[1]["clicks"], "")

    def test_calibrated_mouth_thresholds_replace_start_config(self):
        start = {"event": "session_start", "task": "targets", "mouth_threshold_source": "calibration",
                 "config": {"mouth_open": 0.55, "mouth_close": 0.30}}
        calibrated = {"event": "mouth_calibration_complete", "mouth_open": 0.205, "mouth_close": 0.104}
        row = summarize_lines([json.dumps(start), json.dumps(calibrated)])[0]
        self.assertEqual((row["mouth_threshold_source"], row["mouth_open"], row["mouth_close"]),
                         ("calibration", 0.205, 0.104))
        # Calibration never finished: the placeholder defaults are not reported.
        row = summarize_lines([json.dumps(start)])[0]
        self.assertEqual((row["mouth_open"], row["mouth_close"]), ("", ""))
        start["mouth_threshold_source"] = "profile"
        row = summarize_lines([json.dumps(start)])[0]
        self.assertEqual(row["mouth_open"], 0.55)

    def test_gate_diagnostics_are_summarized_and_blank_for_old_logs(self):
        start = {"event": "session_start", "task": "targets", "control": True, "gate_diagnostics": 1}
        records = [start,
                   {"event": "dwell", "outcome": "armed", "total_s": 3.0, "travel_s": 2.0,
                    "settle_s": 1.0, "settle_resets": 2, "window_rms_px": 4.0, "mouth_interruptions": 1},
                   {"event": "dwell", "outcome": "armed", "total_s": 1.0, "travel_s": 0.2,
                    "settle_s": 0.8, "settle_resets": 0, "window_rms_px": 2.0, "mouth_interruptions": 0},
                   {"event": "mouth_gesture", "outcome": "too_short_retry", "held_s": 0.07, "peak": 0.3},
                   {"event": "mouth_gesture", "outcome": "click", "held_s": 0.4, "peak": 0.45},
                   {"event": "mouth_gesture", "outcome": "not_armed", "held_s": 0.5, "peak": 0.4},
                   {"event": "armed_end", "outcome": "click"},
                   {"event": "armed_end", "outcome": "confirmation_expired"}]
        row = summarize_lines([json.dumps(r) for r in records])[0]
        self.assertEqual(row["diagnostics_present"], "true")
        self.assertEqual(row["dwell_count"], 2)
        self.assertEqual(row["dwell_median_total_s"], 2.0)
        self.assertEqual(row["dwell_median_settle_s"], 0.9)
        self.assertEqual(row["dwell_mean_settle_resets"], 1.0)
        self.assertEqual(row["dwell_mouth_interruptions"], 1)
        self.assertEqual((row["mouth_gestures"], row["mouth_click"], row["mouth_too_short_retry"],
                          row["mouth_not_armed"], row["mouth_too_short"]), (3, 1, 1, 1, 0))
        self.assertEqual(row["mouth_median_click_held_s"], 0.4)
        self.assertEqual((row["armed_count"], row["armed_click"], row["armed_expired"]), (2, 1, 1))
        self.assertEqual(row["armed_click_rate"], 0.5)
        # Older logs have no instrumentation: blanks, never fabricated zeros.
        old = summarize_lines([json.dumps({"event": "session_start", "task": "targets"})])[0]
        self.assertEqual(old["diagnostics_present"], "false")
        self.assertEqual((old["dwell_count"], old["mouth_gestures"], old["armed_click_rate"]), ("", "", ""))

    def test_control_session_summary_and_glitch_counts(self):
        records = [
            {"event": "session_start", "mode": "dual", "task": "control", "control": True,
             "simulated": False, "gate_diagnostics": 1},
            {"event": "tracking_glitch_recovered", "reason": "Multiple faces", "duration_s": 0.12},
            {"event": "os_event_posted", "action": "left", "point": [100, 100]},
            {"event": "os_event_posted", "action": "left", "point": [200, 200]},
            {"event": "session_summary", "task": "control", "completed": True,
             "active_seconds": 42.5, "wall_seconds": 60.0, "clicks": 2},
        ]
        row = self.rows(records)[0]
        self.assertEqual(row["task"], "control")
        self.assertEqual(row["session_status"], "completed")
        self.assertEqual(row["error_kind"], "")
        self.assertEqual(row["active_seconds"], 42.5)
        self.assertEqual(row["clicks"], 2)
        self.assertEqual(row["observed_os_clicks"], 2)
        self.assertEqual(row["tracking_glitch_recovered"], 1)


if __name__ == "__main__":
    unittest.main()
