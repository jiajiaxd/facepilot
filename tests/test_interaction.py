"""Behavioral regression tests for unintended input and fail-closed recovery."""

import math
import unittest
from dataclasses import replace

from facepilot.interaction import GateConfig, IntentGate


class Stream:
    """Produce observed 20 Hz frames without sleeping or accessing a camera."""

    def __init__(self, gate):
        self.gate = gate
        self.now = 0.0
        self.events = []
        self.all_records = []
        self.result = None

    def frame(self, point=(100.0, 100.0), mouth=0.0, valid=True, dt=0.05):
        self.now = round(self.now + dt, 9)
        self.result = self.gate.update(self.now, point, mouth, valid)
        self.events.extend(self.result.events)
        self.all_records.extend(self.result.records)
        return self.result

    def hold(self, seconds, point=(100.0, 100.0), mouth=0.0, valid=True):
        for _ in range(round(seconds / 0.05)):
            self.frame(point, mouth, valid)
        return self.result

    def arm(self):
        for _ in range(30):
            if self.frame().state == "ARMED":
                return self.result
        raise AssertionError(f"Expected ARMED, got {self.result}")

    def short_mouth(self, point=(100.0, 100.0), seconds=0.30):
        self.hold(seconds, point, mouth=0.8)
        return self.frame(point, mouth=0.0)


class IntentGateTests(unittest.TestCase):
    def active(self, mode="dual", **overrides):
        gate = IntentGate(replace(GateConfig(mode=mode), **overrides), paused=False)
        return gate, Stream(gate)

    def test_dual_commits_once_on_release_at_frozen_point(self):
        gate, s = self.active()
        armed = s.arm()
        s.hold(0.30, point=(112, 106), mouth=0.8)
        self.assertNotIn("click", s.events)
        release = s.frame(point=(115, 108), mouth=0)
        self.assertEqual(release.events, ("click",))
        self.assertEqual(release.point, armed.point)
        s.hold(3.0)
        self.assertEqual(s.events.count("click"), 1)
        self.assertFalse(gate.paused)

    def test_pointer_follows_head_during_cooldown_without_new_click(self):
        _, s = self.active()
        s.arm()
        s.short_mouth()
        self.assertEqual(s.events, ["click"])
        moved = s.frame(point=(160, 130))
        self.assertEqual(moved.state, "COOLDOWN")
        self.assertEqual(moved.point, (160.0, 130.0))
        s.hold(0.40, point=(160, 130), mouth=0.8)
        s.frame(point=(160, 130))
        self.assertEqual(s.events, ["click"])

    def test_early_mouth_does_not_arm_or_click(self):
        _, s = self.active()
        s.hold(0.40)
        s.short_mouth()
        self.assertNotIn("click", s.events)
        self.assertNotEqual(s.result.state, "ARMED")
        s.hold(0.30)
        self.assertNotEqual(s.result.state, "ARMED")
        s.hold(0.60)
        self.assertEqual(s.result.state, "ARMED")
        self.assertNotIn("click", s.events)

    def test_early_mouth_pauses_dwell_progress_instead_of_resetting(self):
        _, s = self.active()
        s.hold(0.40)                      # dwell anchored after closed rearm
        before = s.result.progress
        self.assertGreater(before, 0.2)
        opened = s.frame(mouth=0.8)
        self.assertEqual(opened.reason, "hold_long_for_pause")
        s.hold(0.60, mouth=0.8)           # mouth-open time is not dwell time
        s.frame(mouth=0)
        s.hold(0.10)                      # closed rearm (0.10 s)
        resumed = s.frame()
        self.assertEqual(resumed.state, "DWELLING")
        # Kept, not reset (a reset would read ~0); only closed frames add to it.
        self.assertGreater(resumed.progress, before)
        self.assertLess(resumed.progress, before + 0.2)
        s.hold(0.55)
        self.assertEqual(s.result.state, "ARMED")
        self.assertNotIn("click", s.events)

    def test_early_mouth_with_movement_restarts_the_dwell(self):
        _, s = self.active()
        s.hold(0.40)
        s.hold(0.30, point=(160, 100), mouth=0.8)
        s.frame(point=(160, 100))
        s.hold(0.10, point=(160, 100))
        moved = s.frame(point=(160, 100))
        self.assertEqual(moved.state, "DWELLING")
        self.assertLess(moved.progress, 0.1)

    def test_no_initial_closed_observation_means_no_click(self):
        _, s = self.active("mouth")
        s.short_mouth()
        self.assertNotIn("click", s.events)

    def test_short_spike_is_not_a_click_but_keeps_the_lock(self):
        _, s = self.active()
        armed = s.arm()
        r = s.short_mouth(seconds=0.05)
        self.assertNotIn("click", s.events)
        self.assertEqual(r.state, "ARMED")
        self.assertEqual(r.reason, "mouth_too_short_retry")
        self.assertEqual(r.point, armed.point)
        gesture = [x for x in r.records if x["event"] == "mouth_gesture"]
        self.assertEqual(gesture[0]["outcome"], "too_short_retry")
        s.hold(0.20)                      # rearm, still locked
        self.assertEqual(s.result.state, "ARMED")
        r = s.short_mouth()
        self.assertEqual(r.events, ("click",))
        self.assertEqual(r.point, armed.point)

    def test_retry_has_its_own_window_but_still_expires(self):
        _, s = self.active()
        s.arm()
        s.hold(1.60)                      # 0.4 s of the 2.0 s window left
        s.short_mouth(seconds=0.05)
        self.assertEqual(s.result.state, "ARMED")
        s.hold(0.60)                      # a retry guarantees ~1.0 s
        self.assertEqual(s.result.state, "ARMED")
        s.hold(0.60)
        self.assertNotEqual(s.result.state, "ARMED")
        s.short_mouth()
        self.assertNotIn("click", s.events)

    def test_retries_are_capped(self):
        _, s = self.active()
        s.arm()
        for _ in range(IntentGate.MAX_ARMED_RETRIES):
            s.short_mouth(seconds=0.05)
            self.assertEqual(s.result.state, "ARMED")
            s.hold(0.20)
        r = s.short_mouth(seconds=0.05)
        self.assertNotEqual(r.state, "ARMED")
        ended = [x for x in r.records if x["event"] == "armed_end"]
        self.assertEqual(ended[0]["outcome"], "too_short")
        self.assertEqual(ended[0]["retries"], IntentGate.MAX_ARMED_RETRIES)
        self.assertNotIn("click", s.events)

    def test_movement_during_retry_cancels_the_lock(self):
        _, s = self.active()
        s.arm()
        s.short_mouth(seconds=0.05)
        r = s.frame(point=(200, 100))
        self.assertNotEqual(r.state, "ARMED")
        s.hold(0.20, point=(200, 100))
        s.short_mouth(point=(200, 100))
        self.assertNotIn("click", s.events)

    def test_long_mouth_pauses_without_a_preceding_click(self):
        gate, s = self.active()
        s.arm()
        s.hold(2.80, mouth=0.8)
        self.assertEqual(s.events, ["pause"])
        self.assertTrue(gate.paused)
        s.frame(mouth=0)
        self.assertNotIn("click", s.events)

    def test_pause_then_fresh_long_gesture_resumes_once(self):
        gate, s = self.active()
        s.hold(0.30)
        s.hold(2.00, mouth=0.8)
        s.hold(0.30, mouth=0)
        s.hold(3.0, mouth=0.8)
        self.assertEqual(s.events, ["pause", "resume"])
        self.assertFalse(gate.paused)
        s.frame(mouth=0)
        self.assertNotIn("click", s.events)

    def test_pause_boundary_on_release_still_pauses_without_click(self):
        gate, s = self.active()
        s.arm()
        s.frame(mouth=0.8)
        s.hold(1.75, mouth=0.8)
        self.assertEqual(s.events, [])
        s.frame(mouth=0)
        self.assertTrue(gate.paused)
        self.assertEqual(s.events, ["pause"])

    def test_long_open_on_startup_requires_closure_before_resume(self):
        gate = IntentGate()
        s = Stream(gate)
        s.hold(2.50, mouth=0.9)
        self.assertTrue(gate.paused)
        self.assertEqual(s.events, [])
        s.hold(0.30, mouth=0)
        s.hold(2.00, mouth=0.9)
        self.assertEqual(s.events, ["resume"])

    def test_release_between_click_max_and_pause_min_cancels(self):
        gate, s = self.active()
        s.arm()
        s.short_mouth(seconds=1.45)
        self.assertEqual(s.events, [])
        self.assertFalse(gate.paused)

    def test_hold_past_click_window_says_keep_holding_to_pause(self):
        _, s = self.active()
        s.arm()
        r = s.hold(0.50, mouth=0.8)
        self.assertEqual(r.reason, "release_short_for_click_hold_long_for_pause")
        self.assertEqual(r.progress, 1.0)
        r = s.hold(1.00, mouth=0.8)
        self.assertEqual(r.reason, "keep_holding_to_pause")
        self.assertGreater(r.progress, 0.3)
        self.assertLess(r.progress, 1.0)

    def test_ineligible_hold_shows_no_pause_progress(self):
        gate, s = self.active()
        s.hold(0.30)
        s.short_mouth()
        r = s.hold(2.50, mouth=0.8)       # reopened without the closed rearm
        self.assertEqual(r.reason, "close_mouth_to_rearm")
        self.assertEqual(r.progress, 0.0)
        self.assertFalse(gate.paused)
        self.assertEqual(s.events, [])

    def test_paused_eligible_hold_says_keep_holding_to_resume(self):
        gate, s = self.active()
        gate.set_paused(True)
        s.hold(0.30)
        r = s.hold(0.50, mouth=0.8)
        self.assertEqual(r.state, "PAUSED")
        self.assertEqual(r.reason, "keep_holding_to_resume")
        self.assertGreater(r.progress, 0.2)

    def test_mouth_hysteresis_does_not_split_one_gesture(self):
        _, s = self.active()
        s.arm()
        s.frame(mouth=0.8)
        s.hold(0.25, mouth=0.40)
        self.assertNotIn("click", s.events)
        s.frame(mouth=0.29)
        self.assertEqual(s.events, ["click"])

    def test_fast_reopening_requires_closed_rearm_interval(self):
        _, s = self.active("mouth", cooldown_s=0)
        s.hold(0.30)
        s.short_mouth()
        s.short_mouth()
        self.assertEqual(s.events, ["click"])
        s.hold(0.30)
        s.short_mouth()
        self.assertEqual(s.events, ["click", "click"])

    def test_tracking_loss_cancels_an_open_confirmation(self):
        gate, s = self.active()
        s.arm()
        s.hold(0.25, mouth=0.8)
        lost = s.frame(mouth=0.8, valid=False)
        self.assertEqual(lost.reason, "tracking_lost")
        s.hold(2.0, mouth=0.8)
        s.hold(0.30, mouth=0)
        self.assertTrue(gate.paused)
        self.assertEqual(s.events, ["pause"])
        s.hold(2.00, mouth=0.8)
        s.frame(mouth=0)
        self.assertEqual(s.events, ["pause", "resume"])

    def test_timeout_requires_a_new_dwell_and_gesture(self):
        _, s = self.active()
        s.arm()
        s.hold(2.05)
        s.short_mouth()
        self.assertNotIn("click", s.events)

    def test_confirmation_started_before_expiry_can_finish_closing(self):
        _, s = self.active()
        armed = s.arm()
        s.hold(1.85)
        release = s.short_mouth(seconds=0.35)
        self.assertEqual(release.events, ("click",))
        self.assertEqual(release.point, armed.point)

    def test_live_movement_cancels_even_when_output_was_frozen(self):
        _, s = self.active()
        armed = s.arm()
        s.frame(point=(110, 100), mouth=0.8)
        self.assertEqual(s.result.point, armed.point)
        s.hold(0.20, point=(200, 100), mouth=0.8)
        s.frame(point=(100, 100), mouth=0)
        self.assertNotIn("click", s.events)

    def test_movement_while_armed_cancels(self):
        _, s = self.active()
        s.arm()
        r = s.frame(point=(200, 100))
        self.assertEqual(r.state, "READY")
        self.assertEqual(r.reason, "moved_outside_confirmation")
        s.short_mouth(point=(200, 100))
        self.assertNotIn("click", s.events)

    def test_small_jitter_still_arms(self):
        _, s = self.active()
        s.hold(0.30)
        for i in range(20):
            s.frame(point=(100 + (4 if i % 2 else -4), 100))
        self.assertEqual(s.result.state, "ARMED")

    def test_slow_drift_cannot_slide_the_stability_window(self):
        _, s = self.active()
        s.hold(0.25)
        for i in range(1, 61):
            s.frame(point=(100 + i * 3, 100))
            self.assertNotEqual(s.result.state, "ARMED")
        self.assertNotIn("click", s.events)

    def test_dwell_click_needs_exit_not_just_cooldown(self):
        _, s = self.active("dwell")
        s.hold(4.0)
        self.assertEqual(s.events, ["click"])
        self.assertEqual(s.result.state, "WAIT_EXIT")
        s.hold(1.1, point=(150, 100))
        self.assertEqual(s.events, ["click", "click"])

    def test_dwell_long_pause_has_no_early_click(self):
        gate, s = self.active("dwell")
        s.hold(0.40)
        s.hold(2.00, mouth=0.8)
        self.assertEqual(s.events, ["pause"])
        self.assertTrue(gate.paused)

    def test_mouth_mode_works_without_dwell_and_freezes_on_open(self):
        _, s = self.active("mouth")
        s.hold(0.30)
        s.frame(point=(180, 140), mouth=0.8)
        s.hold(0.20, point=(190, 150), mouth=0.8)
        r = s.frame(point=(200, 150), mouth=0)
        self.assertEqual(r.events, ("click",))
        self.assertEqual(r.point, (180.0, 140.0))

    def test_frame_gap_during_confirmation_fails_closed(self):
        gate, s = self.active()
        s.arm()
        s.frame(mouth=0.8)
        r = s.frame(mouth=0, dt=0.50)
        self.assertEqual(r.reason, "frame_gap")
        self.assertTrue(gate.paused)
        self.assertNotIn("click", s.events)

    def test_backward_time_fails_closed(self):
        gate, s = self.active()
        s.arm()
        r = gate.update(s.now - 0.10, (100, 100), 0.0)
        self.assertEqual(r.reason, "time_reversed")
        self.assertTrue(gate.paused)

    def test_nonfinite_and_malformed_input_fail_closed(self):
        for now, point, mouth in ((math.nan, (100, 100), 0),
                                  (1, (math.inf, 100), 0),
                                  (1, (100, 100), math.nan),
                                  (1, (100,), 0), (1, (100, 100), 2)):
            with self.subTest(now=now, point=point, mouth=mouth):
                gate = IntentGate(paused=False)
                r = gate.update(now, point, mouth)
                self.assertTrue(gate.paused)
                self.assertNotIn("click", r.events)
                self.assertTrue(all(math.isfinite(x) for x in r.point))

    def test_keyboard_pause_and_reset_clear_pending_actions(self):
        gate, s = self.active()
        s.arm()
        s.hold(0.25, mouth=0.8)
        gate.set_paused(True)
        s.frame(mouth=0)
        gate.set_paused(False)
        s.short_mouth()
        self.assertNotIn("click", s.events)
        gate.reset()
        self.assertFalse(gate.paused)

    def records(self, s, kind):
        return [r for r in s.all_records if r["event"] == kind]

    def test_dwell_record_splits_travel_and_settle(self):
        _, s = self.active()
        s.hold(0.20, point=(100, 100))
        for i in range(10):                # fast approach: 400 px in 0.5 s
            s.frame(point=(100 + 40 * (i + 1), 100))
        s.hold(1.20, point=(500, 100))
        self.assertEqual(s.result.state, "ARMED")
        [dwell] = self.records(s, "dwell")
        self.assertEqual(dwell["outcome"], "armed")
        self.assertGreater(dwell["travel_s"], 0.3)
        self.assertGreaterEqual(dwell["settle_s"], 0.55)
        self.assertAlmostEqual(dwell["total_s"], dwell["travel_s"] + dwell["settle_s"], places=2)
        self.assertGreater(dwell["anchor_resets"], 5)
        self.assertEqual(dwell["mouth_interruptions"], 0)

    def test_dwell_record_counts_jitter_resets_while_settled(self):
        _, s = self.active()
        s.hold(0.30)
        for i in range(1, 41):             # slow 50 px/s drift: resets while "settled"
            s.frame(point=(100 + i * 2.5, 100))
            self.assertNotEqual(s.result.state, "ARMED")
        s.hold(1.0, point=(200, 100))
        [dwell] = self.records(s, "dwell")
        self.assertGreaterEqual(dwell["settle_resets"], 2)
        self.assertEqual(dwell["settle_resets"], dwell["anchor_resets"])

    def test_click_records_gesture_and_armed_end(self):
        _, s = self.active()
        s.arm()
        s.short_mouth()
        [gesture] = self.records(s, "mouth_gesture")
        self.assertEqual(gesture["outcome"], "click")
        self.assertEqual(gesture["from_state"], "ARMED")
        self.assertAlmostEqual(gesture["held_s"], 0.30, places=2)
        self.assertEqual(gesture["peak"], 0.8)
        [ended] = self.records(s, "armed_end")
        self.assertEqual(ended["outcome"], "click")
        self.assertEqual(ended["mouth_attempts"], 1)

    def test_expired_and_paused_outcomes_are_recorded(self):
        gate, s = self.active()
        s.arm()
        s.hold(2.10)
        self.assertEqual(self.records(s, "armed_end")[0]["outcome"], "confirmation_expired")
        s.hold(2.0, mouth=0.8)
        s.frame()
        self.assertTrue(gate.paused)
        self.assertEqual(self.records(s, "mouth_gesture")[-1]["outcome"], "pause")

    def test_external_reset_records_interrupted_lock(self):
        gate, s = self.active()
        s.arm()
        s.hold(0.20, mouth=0.8)
        gate.reset()
        s.frame()
        outcomes = {r["event"]: r["outcome"] for r in s.all_records}
        self.assertEqual(outcomes["mouth_gesture"], "interrupted")
        self.assertEqual(outcomes["armed_end"], "interrupted")

    # ---- instant zone (post-dictation undo button) -----------------------

    def test_instant_zone_clicks_on_short_mouth_without_dwell(self):
        gate, s = self.active()
        gate.set_instant_zone((300.0, 300.0), 40.0)
        s.hold(0.20)                     # rearm (closed mouth) away from the zone
        entered = s.frame(point=(310.0, 295.0))
        self.assertEqual((entered.state, entered.reason), ("ARMED", "instant_zone"))
        release = s.short_mouth(point=(310.0, 295.0))
        self.assertEqual(release.events, ("click",))
        self.assertEqual(release.point, (310.0, 295.0))
        self.assertEqual(s.events, ["click"])

    def test_instant_zone_keeps_rearm_long_hold_and_survives_reset(self):
        gate, s = self.active()
        gate.set_instant_zone((300.0, 300.0), 40.0)
        gate.reset()                     # e.g. require_exit after dictation
        # Mouth already open when the pointer arrives: not rearmed, no click.
        s.hold(0.30, point=(300.0, 300.0), mouth=0.8)
        s.frame(point=(300.0, 300.0))
        self.assertEqual(s.events, [])
        # A long hold in the zone still pauses instead of clicking.
        s.hold(0.30, point=(300.0, 300.0))
        s.hold(2.00, point=(300.0, 300.0), mouth=0.8)
        s.frame(point=(300.0, 300.0))
        self.assertEqual(s.events, ["pause"])
        self.assertTrue(gate.paused)

    # ---- robustness & comfort refinements --------------------------------

    def test_rearm_tolerates_brief_deadband_glitch_but_not_sustained(self):
        gate, s = self.active("mouth", cooldown_s=0)
        s.frame(mouth=0.0, dt=0.05)       # start closed
        s.frame(mouth=0.0, dt=0.05)       # banked 0.05 s
        s.frame(mouth=0.35, dt=0.05)      # 1-frame noise in deadband (<= 0.06 s)
        s.frame(mouth=0.0, dt=0.05)       # resume closed
        s.frame(mouth=0.0, dt=0.05)       # banked 0.10 s -> rearmed
        self.assertTrue(gate.rearmed)
        # Sustained deadband (> REARM_GLITCH_GRACE_S) wipes banked closed time.
        gate.reset()
        s.frame(mouth=0.0, dt=0.05)
        s.frame(mouth=0.0, dt=0.05)
        s.frame(mouth=0.35, dt=0.05)
        s.frame(mouth=0.35, dt=0.05)
        s.frame(mouth=0.35, dt=0.05)
        s.frame(mouth=0.0, dt=0.05)
        self.assertFalse(gate.rearmed)

    def test_not_rearmed_long_hold_sets_close_alert(self):
        gate = IntentGate()
        s = Stream(gate)
        s.hold(0.40, mouth=0.8)
        self.assertFalse(gate.close_alert)
        s.hold(0.60, mouth=0.8)
        self.assertTrue(gate.close_alert)
        s.frame(mouth=0.0)
        self.assertFalse(gate.close_alert)

    def test_dwell_tolerates_brief_micro_excursion_without_resetting(self):
        _, s = self.active()
        s.hold(0.50)                      # rearmed + ~0.40 s banked
        before = s.result.progress
        self.assertGreater(before, 0.4)
        # 1-frame slight excursion (25 px > 22 px, within 1.35 * 22 = 29.7 px)
        out = s.frame(point=(125.0, 100.0))
        self.assertEqual(out.state, "DWELLING")
        self.assertAlmostEqual(out.progress, before, places=3)
        back = s.frame(point=(100.0, 100.0))
        self.assertEqual(back.state, "DWELLING")
        self.assertGreaterEqual(back.progress, before)
        # Remaining ~0.25 s finishes arming without resetting from zero.
        s.hold(0.30)
        self.assertEqual(s.result.state, "ARMED")

    def test_idle_armed_expiry_waits_quietly_until_move_or_mouth(self):
        _, s = self.active()
        s.arm()
        s.hold(2.10)                      # expires with 0 mouth attempts
        self.assertEqual((s.result.state, s.result.reason), ("WAIT_EXIT", "idle_after_expire"))
        s.hold(2.00)                      # stays quiet, never cycles back to ARMED
        self.assertEqual((s.result.state, s.result.reason), ("WAIT_EXIT", "idle_after_expire"))
        # Moving outside stable_radius unlocks dwell immediately.
        s.frame(point=(140.0, 100.0))
        self.assertEqual(s.result.state, "DWELLING")
        # Expiring again and waking with a mouth gesture also unlocks without clicking.
        s.hold(0.80, point=(140.0, 100.0))
        self.assertEqual(s.result.state, "ARMED")
        s.hold(2.10, point=(140.0, 100.0))
        self.assertEqual((s.result.state, s.result.reason), ("WAIT_EXIT", "idle_after_expire"))
        s.short_mouth(point=(140.0, 100.0))
        self.assertEqual(s.events, [])
        s.hold(0.80, point=(140.0, 100.0))
        self.assertEqual(s.result.state, "ARMED")

    def test_outside_or_cleared_zone_needs_dwell_again(self):
        gate, s = self.active()
        gate.set_instant_zone((300.0, 300.0), 40.0)
        s.hold(0.20)
        s.short_mouth(point=(100.0, 100.0))   # outside: early mouth, no click
        self.assertEqual(s.events, [])
        gate.set_instant_zone(None)
        s.hold(0.20, point=(300.0, 300.0))
        self.assertEqual(s.result.state, "DWELLING")
        s.short_mouth(point=(300.0, 300.0))
        self.assertEqual(s.events, [])

    def test_instant_zone_is_ignored_in_dwell_only_mode(self):
        gate, s = self.active(mode="dwell")
        gate.set_instant_zone((300.0, 300.0), 40.0)
        self.assertEqual(s.hold(0.30, point=(300.0, 300.0)).state, "DWELLING")
        with self.assertRaises(ValueError):
            gate.set_instant_zone((300.0, 300.0), 0.0)

    def test_invalid_configuration_is_rejected(self):
        for values in ({"mode": "unknown"}, {"dwell_s": 0},
                       {"stable_radius": math.nan}, {"mouth_close": 0.8},
                       {"mouth_max_s": 2}, {"cancel_radius": 2},
                       {"cooldown_s": -1}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                GateConfig(**values)


if __name__ == "__main__":
    unittest.main()
