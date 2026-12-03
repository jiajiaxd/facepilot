"""Camera-independent intent gate for a hands-free pointer.

``point`` is the *live desired pointer position*, never the already frozen output.
Scores are MediaPipe-style mouth-open scores in [0, 1]. Times are monotonic
seconds. This module emits intent only; it never sends an OS input event.

All modes share loss-of-tracking protection, mouth hysteresis, and a global
long-mouth pause/resume gesture. A short-mouth action is committed on release,
so an intended long pause cannot produce a click on its way to the threshold.

Recovery from near misses (dual mode):

- A too-short mouth gesture while ARMED keeps the lock (up to
  ``MAX_ARMED_RETRIES`` times, with at least ``RETRY_WINDOW_S`` left), so the
  user simply opens again instead of re-dwelling.
- Opening the mouth before the dwell completes pauses the dwell timer instead
  of discarding it. Mouth-open time never counts toward the dwell, and the
  pointer must still be inside the original anchor radius to continue.

Instant zone (dual mode): ``set_instant_zone(center, radius)`` marks a circle
that needs no dwell. While the live pointer is inside it the gate reports
ARMED (reason ``instant_zone``) and an eligible short mouth gesture clicks at
once; rearm, cooldown, pause, the long-hold toggle and the cancel radius all
still apply. The engine uses it for the post-dictation undo button. The zone
survives ``reset()``; only ``set_instant_zone(None)`` clears it.

``GateResult.records`` carries diagnostic records (``dwell``, ``mouth_gesture``,
``armed_end``) for the event log. They describe behavior and never change it.
"""

from dataclasses import dataclass
from math import exp, hypot, isfinite, sqrt
from typing import Optional, Tuple


Point = Tuple[float, float]
_EPS = 1e-9


@dataclass(frozen=True)
class GateConfig:
    mode: str = "dual"
    dwell_s: float = 0.65
    stable_radius: float = 22.0
    cancel_radius: float = 75.0
    confirm_window_s: float = 2.0
    mouth_open: float = 0.55
    mouth_close: float = 0.30
    mouth_min_s: float = 0.10
    mouth_max_s: float = 1.25
    pause_hold_s: float = 1.8
    cooldown_s: float = 0.8
    closed_rearm_s: float = 0.10
    max_frame_gap_s: float = 0.35

    def __post_init__(self) -> None:
        if self.mode not in ("dual", "dwell", "mouth"):
            raise ValueError("mode must be dual, dwell, or mouth")
        for name, value in vars(self).items():
            if name != "mode" and (not isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("dwell_s", "stable_radius", "cancel_radius",
                     "confirm_window_s", "mouth_min_s", "pause_hold_s",
                     "max_frame_gap_s"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0 <= self.mouth_close < self.mouth_open <= 1:
            raise ValueError("mouth thresholds must satisfy 0 <= close < open <= 1")
        if not self.mouth_min_s <= self.mouth_max_s < self.pause_hold_s:
            raise ValueError("require mouth_min_s <= mouth_max_s < pause_hold_s")
        if self.cancel_radius < self.stable_radius:
            raise ValueError("cancel_radius must be >= stable_radius")


@dataclass(frozen=True)
class GateResult:
    state: str
    point: Point
    progress: float = 0.0
    events: Tuple[str, ...] = ()
    reason: str = ""
    records: Tuple[dict, ...] = ()


def _r(value: float, digits: int = 3) -> float:
    return round(float(value), digits)


class IntentGate:
    """A deterministic, fail-closed input state machine.

    ``events`` contains ``click``, ``pause``, or ``resume``. A click's location
    is ``GateResult.point``. ``paused`` is authoritative for OS movement.
    ``reset()`` clears pending actions and timing while retaining pause state.
    ``set_paused()`` additionally sets that state. Both require a newly
    observed closed mouth before another mouth gesture can be accepted.
    """

    MAX_ARMED_RETRIES = 2      # too-short gestures that keep one lock alive
    RETRY_WINDOW_S = 1.0       # confirmation time guaranteed after such a retry
    SETTLE_SPEED = 150.0       # px/s; below this the pointer counts as settling
    SPEED_SMOOTHING_S = 0.05
    REARM_GLITCH_GRACE_S = 0.06  # 1-2 frames hovering above mouth_close won't wipe closed rearm
    DWELL_JITTER_GRACE_S = 0.08  # brief micro-excursion pauses dwell instead of resetting it
    DWELL_JITTER_MARGIN = 1.35   # max radius multiplier eligible for micro-excursion grace
    NOT_REARMED_ALERT_S = 0.8    # holding an ineligible open mouth this long flags UI alert

    def __init__(self, config: Optional[GateConfig] = None, paused: bool = True):
        self.config = config or GateConfig()
        self._paused = bool(paused)
        self._last_point: Point = (0.0, 0.0)
        self._last_state = "PAUSED"
        self._records: list = []
        self._instant_zone: Optional[Tuple[Point, float]] = None
        self.reset()

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def rearmed(self) -> bool:
        return self._rearmed

    @property
    def close_alert(self) -> bool:
        """True when holding an ineligible open mouth long enough to look stuck."""
        if (not self._mouth_is_open or self._mouth_since is None or self._last_now is None):
            return False
        if not (self._long_consumed or not self._mouth_eligible):
            return False
        return self._last_now - self._mouth_since + _EPS >= self.NOT_REARMED_ALERT_S

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)
        self.reset()

    def reset(self) -> None:
        if getattr(self, "_mouth_is_open", False):
            held = (self._last_now or 0.0) - (self._mouth_since or 0.0)
            self._record_gesture(held, "interrupted")
        self._clear_pending("interrupted")
        self._last_now: Optional[float] = None
        self._mouth_is_open = False
        self._mouth_since: Optional[float] = None
        self._mouth_eligible = False
        self._long_consumed = False
        self._closed_since: Optional[float] = None
        self._closed_banked = 0.0
        self._closed_glitch_since: Optional[float] = None
        self._rearmed = False
        self._cooldown_until = float("-inf")
        self._exit_point: Optional[Point] = None
        self._exit_reason = ""
        self._prev_point: Optional[Point] = None
        self._speed = 0.0
        self._gesture_from = ""
        self._gesture_peak = 0.0
        self._gesture_outcome: Optional[str] = None
        self._gesture_in_cooldown = False
        self._end_attempt()

    def set_instant_zone(self, center: Optional[Point], radius: float = 0.0) -> None:
        """Mark (or with ``None`` clear) a circle where no dwell is needed."""
        if center is None:
            self._instant_zone = None
            return
        x, y, r = float(center[0]), float(center[1]), float(radius)
        if not (isfinite(x) and isfinite(y) and isfinite(r)) or r <= 0:
            raise ValueError("instant zone needs a finite center and a positive radius")
        self._instant_zone = ((x, y), r)

    def _in_instant_zone(self, point: Point) -> bool:
        if self._instant_zone is None or self.config.mode != "dual":
            return False
        (x, y), r = self._instant_zone
        return hypot(point[0] - x, point[1] - y) <= r

    def require_exit(self, point: Point) -> None:
        """Clear intent and block selection until the pointer leaves ``point``.

        Used after dictation: staying on the text field must not dwell-click it
        again (which would refocus it and start another dictation).
        """
        self.reset()
        self._exit_point = (float(point[0]), float(point[1]))
        self._exit_reason = "move_outside_previous_dwell_region"

    # ---- pending intent -------------------------------------------------

    def _clear_pending(self, outcome: str = "cleared", keep_dwell: bool = False) -> None:
        if getattr(self, "_armed_started", None) is not None:
            now = self._last_now if self._last_now is not None else self._armed_started
            self._records.append({
                "event": "armed_end", "outcome": outcome,
                "armed_s": _r(now - self._armed_started),
                "mouth_attempts": self._armed_attempts, "retries": self._armed_retries})
        if not keep_dwell:
            self._candidate: Optional[Point] = None
            self._candidate_since: Optional[float] = None
            self._dwell_banked = 0.0
            self._dwell_elapsed = 0.0
            self._dwell_out_since: Optional[float] = None
            self._dwell_out_banked = 0.0
            self._win_n, self._win_sum2, self._win_max = 0, 0.0, 0.0
        self._armed_point: Optional[Point] = None
        self._armed_since: Optional[float] = None
        self._armed_started: Optional[float] = None
        self._armed_attempts = 0
        self._armed_retries = 0
        self._confirmation_point: Optional[Point] = None
        self._confirming = False
        self._cancel_reason = ""

    def _end_attempt(self) -> None:
        self._attempt_since: Optional[float] = None
        self._attempt_last_fast: Optional[float] = None
        self._attempt_resets = 0
        self._attempt_settle_resets = 0
        self._attempt_interruptions = 0

    def _result(self, state: str, point: Optional[Point] = None,
                progress: float = 0.0, events: Tuple[str, ...] = (),
                reason: str = "") -> GateResult:
        self._last_state = state
        records, self._records = tuple(self._records), []
        return GateResult(state, self._last_point if point is None else point,
                          min(1.0, max(0.0, progress)), events, reason, records)

    def _fail_closed(self, now: object, reason: str) -> GateResult:
        was_paused = self._paused
        self._paused = True
        self.reset()
        try:
            if isfinite(now):
                self._last_now = float(now)
        except (TypeError, ValueError):
            pass
        return self._result("PAUSED", events=() if was_paused else ("pause",),
                            reason=reason)

    def _cancel_confirmation(self, reason: str) -> None:
        self._clear_pending(reason)
        self._cancel_reason = reason

    def _check_confirmation(self, now: float, point: Point) -> None:
        # Once the user has already started opening their mouth to confirm, do
        # not let confirm_window_s cut the click off mid-release; mouth_max_s
        # and cancel_radius still bound the confirmation.
        if self._armed_since is not None and not self._confirming:
            if now - self._armed_since + _EPS >= self.config.confirm_window_s:
                idle_point = self._armed_point if self._armed_attempts == 0 else None
                self._cancel_confirmation("confirmation_expired")
                if idle_point is not None:
                    self._exit_point = idle_point
                    self._exit_reason = "idle_after_expire"
                    self._cancel_reason = ""
                return
        frozen = self._confirmation_point or self._armed_point
        if frozen is not None and hypot(point[0] - frozen[0], point[1] - frozen[1]) > self.config.cancel_radius:
            self._cancel_confirmation("moved_outside_confirmation")

    def _click(self, now: float, point: Point) -> GateResult:
        self._clear_pending("click")
        self._end_attempt()
        self._cooldown_until = now + self.config.cooldown_s
        if self.config.mode == "dwell":
            self._exit_point = point
            self._exit_reason = "move_outside_previous_dwell_region"
        return self._result("COOLDOWN", point, events=("click",), reason="click")

    def _toggle_pause_from_mouth(self) -> str:
        self._paused = not self._paused
        self._long_consumed = True
        self._clear_pending("pause" if self._paused else "resume")
        self._end_attempt()
        self._cooldown_until = float("-inf")
        self._exit_point = None
        self._exit_reason = ""
        event = "pause" if self._paused else "resume"
        self._gesture_outcome = event
        return event

    # ---- diagnostics ----------------------------------------------------

    def _record_gesture(self, held: float, outcome: str) -> None:
        self._records.append({
            "event": "mouth_gesture", "from_state": self._gesture_from,
            "held_s": _r(max(0.0, held)), "peak": _r(self._gesture_peak, 4),
            "eligible": bool(self._mouth_eligible), "outcome": outcome})

    def _record_dwell(self, now: float, outcome: str) -> None:
        since = self._attempt_since if self._attempt_since is not None else now
        settled_from = self._attempt_last_fast if self._attempt_last_fast is not None else since
        n = self._win_n
        self._records.append({
            "event": "dwell", "outcome": outcome,
            "total_s": _r(now - since), "travel_s": _r(settled_from - since),
            "settle_s": _r(now - settled_from),
            "anchor_resets": self._attempt_resets,
            "settle_resets": self._attempt_settle_resets,
            "mouth_interruptions": self._attempt_interruptions,
            "window_rms_px": _r(sqrt(self._win_sum2 / n), 2) if n else 0.0,
            "window_max_px": _r(self._win_max, 2),
            "settle_speed_px_s": self.SETTLE_SPEED})

    def _track_speed(self, now: float, point: Point) -> None:
        if self._prev_point is not None and self._last_now is not None and now > self._last_now:
            dt = now - self._last_now
            instant = hypot(point[0] - self._prev_point[0], point[1] - self._prev_point[1]) / dt
            beta = 1 - exp(-dt / self.SPEED_SMOOTHING_S)
            self._speed += beta * (instant - self._speed)
        self._prev_point = point

    # ---- main update ----------------------------------------------------

    def update(self, now: float, point: Point, mouth: float,
               valid: bool = True) -> GateResult:
        """Consume one observation and return at most one action event.

        Tracking loss, malformed/nonfinite input, backward time, or an excessive
        inter-frame gap immediately pauses and clears intent. Recovery requires
        a closed-mouth rearm followed by a fresh long-mouth resume gesture.
        """
        if not valid:
            return self._fail_closed(now, "tracking_lost")
        try:
            x, y = point
            if not all(isfinite(value) for value in (now, x, y, mouth)):
                return self._fail_closed(now, "non_finite_input")
            now, mouth = float(now), float(mouth)
            point = (float(x), float(y))
        except (TypeError, ValueError, OverflowError):
            return self._fail_closed(now, "invalid_input")
        if not 0 <= mouth <= 1:
            return self._fail_closed(now, "mouth_score_out_of_range")
        if self._last_now is not None:
            if now < self._last_now:
                return self._fail_closed(now, "time_reversed")
            if now - self._last_now > self.config.max_frame_gap_s + _EPS:
                return self._fail_closed(now, "frame_gap")
        self._track_speed(now, point)
        self._last_now, self._last_point = now, point
        c = self.config

        # This check always uses the live input, including while output is frozen.
        self._check_confirmation(now, point)

        # Hysteresis: once open, only the lower threshold counts as a release.
        if not self._mouth_is_open and mouth >= c.mouth_open:
            self._mouth_is_open = True
            self._mouth_since = now
            self._mouth_eligible = self._rearmed
            self._rearmed = False
            self._closed_since = None
            self._closed_banked = 0.0
            self._closed_glitch_since = None
            self._long_consumed = False
            self._gesture_from = self._last_state
            self._gesture_peak = mouth
            self._gesture_outcome = None
            self._gesture_in_cooldown = now + _EPS < self._cooldown_until
            if self._armed_point is not None:
                self._armed_attempts += 1
            can_start = self._mouth_eligible and not self._paused and now + _EPS >= self._cooldown_until
            if can_start and c.mode == "dual" and self._armed_point is not None:
                self._confirmation_point = self._armed_point
                self._confirming = True
            elif can_start and (c.mode == "mouth" or self._in_instant_zone(point)):
                self._confirmation_point = point
                self._confirming = True
            elif (c.mode == "dual" and not self._paused
                    and (self._armed_point is not None or self._candidate is not None)):
                # An ineligible gesture leaves an existing lock alone (it can
                # never confirm it), and an early gesture only pauses the dwell
                # timer: mouth-open time does not count toward the dwell.
                if self._armed_point is None and self._candidate_since is not None:
                    self._dwell_banked = (self._dwell_out_banked if self._dwell_out_since is not None
                                          else max(0.0, now - self._candidate_since))
                    self._candidate_since = None
                    self._dwell_out_since = None
                    self._dwell_out_banked = 0.0
                    self._attempt_interruptions += 1
            else:
                # Opening before dwell finishes must not create a latent click.
                self._clear_pending("mouth_not_accepted")

        if self._mouth_is_open:
            self._gesture_peak = max(self._gesture_peak, mouth)
            held = now - self._mouth_since
            if mouth <= c.mouth_close:
                return self._release(now, held)

            if (self._mouth_eligible and not self._long_consumed
                    and held + _EPS >= c.pause_hold_s):
                event = self._toggle_pause_from_mouth()
                return self._result("PAUSED" if self._paused else "MOUTH_OPEN",
                                    progress=1.0, events=(event,), reason="close_mouth_to_rearm")
            if self._confirming and held > c.mouth_max_s + _EPS:
                self._cancel_confirmation("mouth_held_too_long")
            frozen = self._confirmation_point or self._armed_point
            progress = held / c.pause_hold_s
            if self._long_consumed or not self._mouth_eligible:
                # This gesture can neither click nor toggle: never show progress.
                reason, progress = "close_mouth_to_rearm", 0.0
            elif self._paused:
                reason = "keep_holding_to_resume"
            elif held > c.mouth_max_s + _EPS:
                reason = "keep_holding_to_pause"
                progress = (held - c.mouth_max_s) / max(c.pause_hold_s - c.mouth_max_s, _EPS)
            elif self._confirming:
                # Keep the confirmation ring steady/full rather than climbing
                # toward pause_hold_s, so users close promptly instead of waiting.
                reason, progress = "release_short_for_click_hold_long_for_pause", 1.0
            elif self._cancel_reason:
                reason = self._cancel_reason
            else:
                reason = "hold_long_for_pause"
            return self._result("PAUSED" if self._paused else "MOUTH_OPEN", frozen,
                                progress, reason=reason)

        # A closed interval is observed before accepting any new mouth gesture.
        # A brief 1-2 frame hover in the deadband pauses accumulation rather
        # than wiping it out immediately.
        if mouth <= c.mouth_close:
            if self._closed_since is None:
                self._closed_since = now
            else:
                self._closed_banked += max(0.0, now - self._closed_since)
                self._closed_since = now
            self._closed_glitch_since = None
            if self._closed_banked + _EPS >= c.closed_rearm_s:
                self._rearmed = True
        else:
            self._closed_since = None
            if self._closed_glitch_since is None:
                self._closed_glitch_since = now
            if now - self._closed_glitch_since > self.REARM_GLITCH_GRACE_S + _EPS:
                self._closed_banked = 0.0

        if self._paused:
            return self._result("PAUSED", reason="hold_mouth_to_resume" if self._rearmed else "close_mouth_to_rearm")

        # Dwell-only comparison, post-dictation, and post-idle-expiry wait for exit.
        if self._exit_point is not None:
            if hypot(point[0] - self._exit_point[0], point[1] - self._exit_point[1]) > c.stable_radius:
                self._exit_point = None
                self._exit_reason = ""
        # Cooldown blocks new actions only; the pointer keeps following the
        # head so the next target can be approached without a visible stall.
        if now + _EPS < self._cooldown_until:
            remaining = self._cooldown_until - now
            return self._result("COOLDOWN", progress=1.0 - remaining / max(c.cooldown_s, _EPS),
                                reason="cooldown")
        if self._exit_point is not None:
            return self._result("WAIT_EXIT", reason=self._exit_reason or "move_outside_previous_dwell_region")
        if not self._rearmed:
            if self._armed_point is not None:
                return self._result("ARMED", self._armed_point, 1.0, reason="mouth_too_short_retry")
            return self._result("READY", reason="close_mouth_to_rearm")
        if self._cancel_reason:
            reason = self._cancel_reason
            self._cancel_reason = ""
            return self._result("READY", reason=reason)
        if c.mode == "mouth":
            return self._result("READY", reason="open_then_close_to_click")
        if self._armed_point is None and self._in_instant_zone(point):
            # No dwell here: drop any half-finished dwell so leaving the zone
            # cannot arm a stale anchor at its edge.
            self._candidate = self._candidate_since = None
            self._dwell_banked = 0.0
            return self._result("ARMED", point, 1.0, reason="instant_zone")
        if self._armed_point is not None:
            return self._result("ARMED", self._armed_point, 1.0, reason="open_then_close_to_click")
        return self._dwell(now, point)

    def _release(self, now: float, held: float) -> GateResult:
        c = self.config
        # The release frame can be the first sampled frame at the long-hold
        # boundary. It must still toggle, never click.
        long_event = None
        if (self._mouth_eligible and not self._long_consumed
                and held + _EPS >= c.pause_hold_s):
            long_event = self._toggle_pause_from_mouth()
        clicked_point = self._confirmation_point
        accepted = (self._confirming and self._mouth_eligible
                    and not self._paused and not self._long_consumed
                    and c.mouth_min_s - _EPS <= held <= c.mouth_max_s + _EPS)
        retry = (not accepted and long_event is None and not self._long_consumed
                 and not self._paused and c.mode == "dual" and self._armed_point is not None
                 and self._armed_retries < self.MAX_ARMED_RETRIES)
        cancel_reason = self._cancel_reason

        if self._gesture_outcome is not None:
            outcome = self._gesture_outcome
        elif accepted and clicked_point is not None:
            outcome = "click"
        elif retry:
            outcome = "too_short_retry" if self._mouth_eligible else "not_rearmed_retry"
        elif not self._mouth_eligible:
            outcome = "not_rearmed"
        elif self._paused:
            outcome = "paused"
        elif self._gesture_in_cooldown:
            outcome = "cooldown"
        elif cancel_reason:
            outcome = cancel_reason
        elif self._confirming:
            outcome = "too_short"
        else:
            outcome = "not_armed"
        self._record_gesture(held, outcome)

        self._mouth_is_open = False
        self._mouth_since = None
        self._mouth_eligible = False
        self._long_consumed = False
        self._closed_since = now
        self._closed_banked = 0.0
        self._closed_glitch_since = None
        self._rearmed = c.closed_rearm_s == 0
        # If the user was resting after an idle lock expiry and deliberately
        # opened/closed their mouth, let them wake up dwell at the same spot.
        if long_event is None and self._exit_reason == "idle_after_expire":
            self._exit_point = None
            self._exit_reason = ""

        if retry:
            # Keep the lock: the user only needs to open again, not re-dwell.
            self._armed_retries += 1
            self._armed_since = max(self._armed_since,
                                    now + self.RETRY_WINDOW_S - c.confirm_window_s)
            self._confirmation_point = None
            self._confirming = False
            return self._result("ARMED", self._armed_point, 1.0, reason="mouth_too_short_retry")

        if long_event is not None:
            self._clear_pending(long_event)
            return self._result("PAUSED" if self._paused else "READY",
                                progress=1.0, events=(long_event,),
                                reason="close_mouth_to_rearm")
        if accepted and clicked_point is not None:
            return self._click(now, clicked_point)
        # An early gesture keeps the paused dwell anchor; everything else clears.
        keep = (c.mode == "dual" and self._armed_point is None
                and self._candidate is not None and self._candidate_since is None)
        self._clear_pending("too_short" if self._armed_point is not None else "cleared",
                            keep_dwell=keep)
        reason = cancel_reason or "mouth_released_without_click"
        return self._result("PAUSED" if self._paused else "READY", reason=reason)

    def _dwell(self, now: float, point: Point) -> GateResult:
        c = self.config
        if self._attempt_since is None:
            self._attempt_since = now
        if self._speed >= self.SETTLE_SPEED:
            self._attempt_last_fast = now
            self._attempt_settle_resets = 0

        # Resume a dwell paused by an early mouth gesture, if still in place.
        if self._candidate is not None and self._candidate_since is None:
            if hypot(point[0] - self._candidate[0], point[1] - self._candidate[1]) <= c.stable_radius:
                self._candidate_since = now - self._dwell_banked
            else:
                self._candidate = None
            self._dwell_banked = 0.0

        # The anchor stays fixed throughout this dwell interval; slow drift
        # cannot accumulate time by sliding a moving stability window.
        # A brief micro-excursion slightly past stable_radius pauses dwell
        # instead of immediately wiping it out.
        if self._candidate is None:
            self._candidate, self._candidate_since = point, now
            self._dwell_elapsed = 0.0
            self._dwell_out_since = None
            self._dwell_out_banked = 0.0
            self._win_n, self._win_sum2, self._win_max = 0, 0.0, 0.0
        else:
            distance = hypot(point[0] - self._candidate[0], point[1] - self._candidate[1])
            if distance <= c.stable_radius:
                if self._dwell_out_since is not None:
                    self._candidate_since = now - self._dwell_out_banked
                    self._dwell_out_since = None
                    self._dwell_out_banked = 0.0
            elif distance <= c.stable_radius * self.DWELL_JITTER_MARGIN:
                if self._dwell_out_since is None:
                    self._dwell_out_since = now
                    self._dwell_out_banked = self._dwell_elapsed
                if now - self._dwell_out_since <= self.DWELL_JITTER_GRACE_S + _EPS:
                    return self._result("DWELLING", progress=self._dwell_out_banked / c.dwell_s,
                                        reason="keep_pointer_still")
                self._attempt_resets += 1
                if self._speed < self.SETTLE_SPEED:
                    self._attempt_settle_resets += 1
                self._candidate, self._candidate_since = point, now
                self._dwell_elapsed = 0.0
                self._dwell_out_since = None
                self._dwell_out_banked = 0.0
                self._win_n, self._win_sum2, self._win_max = 0, 0.0, 0.0
            else:
                self._attempt_resets += 1
                if self._speed < self.SETTLE_SPEED:
                    self._attempt_settle_resets += 1
                self._candidate, self._candidate_since = point, now
                self._dwell_elapsed = 0.0
                self._dwell_out_since = None
                self._dwell_out_banked = 0.0
                self._win_n, self._win_sum2, self._win_max = 0, 0.0, 0.0
        distance = hypot(point[0] - self._candidate[0], point[1] - self._candidate[1])
        self._win_n += 1
        self._win_sum2 += distance * distance
        self._win_max = max(self._win_max, distance)

        elapsed = now - self._candidate_since
        self._dwell_elapsed = elapsed
        if elapsed + _EPS >= c.dwell_s:
            if c.mode == "dwell":
                self._record_dwell(now, "click")
                return self._click(now, point)
            self._record_dwell(now, "armed")
            self._end_attempt()
            self._armed_point, self._armed_since = point, now
            self._armed_started = now
            self._candidate = self._candidate_since = None
            return self._result("ARMED", point, 1.0, reason="open_then_close_to_click")
        return self._result("DWELLING", progress=elapsed / c.dwell_s, reason="keep_pointer_still")
