"""Bilateral blink detection and calibration shared by both drag modes."""
from dataclasses import asdict, dataclass
import math

from .mouth_calibration import percentile


@dataclass(frozen=True)
class BlinkSettings:
    close_threshold: float = .35
    open_threshold: float = .18
    sequence_s: float = 2.4
    gap_s: float = .8
    min_closed_s: float = .04
    max_closed_s: float = .65

    def as_record(self):
        return asdict(self)


class TripleBlink:
    def __init__(self, settings=None, max_frame_gap=.35):
        self.settings = settings or BlinkSettings()
        self.max_frame_gap = max_frame_gap
        self.last_sequence = None
        self.reset()

    def reset(self):
        self.count = 0
        self.open_since = self.closed_since = self.last_time = None
        self.started = self.last_blink = None
        self.region = self.blink_region = None
        self.peaks = []
        self.peak = 0.0
        self.cooldown_until = 0.0
        self.reset_reason = ""

    def _clear_sequence(self, reason=""):
        self.count = 0
        self.started = self.last_blink = self.region = None
        self.peaks.clear()
        self.reset_reason = reason

    def update(self, now, left, right, region_at_close=lambda: True):
        self.reset_reason = ""
        if not (math.isfinite(now) and 0 <= left <= 1 and 0 <= right <= 1):
            self.reset()
            return False
        if self.last_time is not None and not 0 < now - self.last_time <= self.max_frame_gap:
            self.reset()
            self.reset_reason = "frame_gap"
        self.last_time = now
        if now < self.cooldown_until:
            return False
        c = self.settings
        if self.count and (now - self.started > c.sequence_s
                           or (self.closed_since is None and now - self.last_blink > c.gap_s)):
            self._clear_sequence("blink_timeout")
        opened = max(left, right) <= c.open_threshold
        closed = min(left, right) >= c.close_threshold
        if self.closed_since is None:
            if opened and self.open_since is None:
                self.open_since = now
            if closed:
                if self.open_since is not None and now - self.open_since >= .04:
                    self.closed_since, self.peak = now, min(left, right)
                    self.blink_region = region_at_close()
                self.open_since = None
            return False

        self.peak = max(self.peak, min(left, right))
        duration = now - self.closed_since
        if duration > c.max_closed_s:
            self.closed_since = self.blink_region = None
            self._clear_sequence("eyes_closed_too_long")
            return False
        if not opened:
            return False
        started, self.closed_since = self.closed_since, None
        region, self.blink_region = self.blink_region, None
        self.open_since = now
        if duration < c.min_closed_s:
            return False
        if region is None:
            self._clear_sequence("blink_outside_target")
            return False
        if self.count and self.region != region:
            self._clear_sequence("blink_target_changed")
        if not self.count:
            self.started, self.region = started, region
        self.count += 1
        self.last_blink = now
        self.peaks.append(self.peak)
        if self.count < 3:
            return False
        self.last_sequence = {"seconds": now - self.started, "peaks": list(self.peaks)}
        self._clear_sequence()
        self.cooldown_until = now + .5
        self.open_since = None
        return True


class BlinkCalibrator:
    """Measure an open-eye baseline, then ask for three comfortable triples."""
    def __init__(self, max_frame_gap=.35):
        self.max_frame_gap = max_frame_gap
        self.baseline = []
        self.baseline_start = None
        self.detector = None
        self.rounds = []
        self.now = self.wait_until = 0.0

    def interrupt(self):
        if self.detector is not None:
            self.detector.reset()
        else:
            self.baseline.clear()
            self.baseline_start = None

    @property
    def progress(self):
        return (len(self.rounds) + (self.detector.count / 3 if self.detector else 0)) / 3

    @property
    def message(self):
        if self.detector is None:
            return "眨眼校准：自然睁开双眼约 1 秒。"
        if self.now < self.wait_until:
            return f"第 {len(self.rounds)}/3 轮通过，请自然睁眼休息片刻。"
        return (f"眨眼校准 第 {len(self.rounds) + 1}/3 轮：按平时力度连续眨眼三次，"
                f"每次都重新睁开（{self.detector.count}/3）。")

    def update(self, now, left, right):
        self.now = now
        if not (0 <= left <= 1 and 0 <= right <= 1):
            self.interrupt()
            return None
        if self.detector is None:
            if max(left, right) > .3:
                self.interrupt()
                return None
            self.baseline_start = now if self.baseline_start is None else self.baseline_start
            self.baseline.append(max(left, right))
            if now - self.baseline_start >= .8 and len(self.baseline) >= 10:
                self.base = percentile(self.baseline, 95)
                provisional = BlinkSettings(close_threshold=max(.24, self.base + .16),
                                            open_threshold=self.base + .07)
                self.detector = TripleBlink(provisional, self.max_frame_gap)
            return None
        if now < self.wait_until or not self.detector.update(now, left, right):
            return None
        self.rounds.append(self.detector.last_sequence)
        self.wait_until = now + .7
        if len(self.rounds) < 3:
            return None
        provisional = self.detector.settings
        weakest_peak = min(peak for record in self.rounds for peak in record["peaks"])
        # Keep all thresholds and time windows at least as permissive as the tested ones.
        close = min(provisional.close_threshold, self.base + .6 * (weakest_peak - self.base))
        close = max(provisional.open_threshold + .04, close)
        return BlinkSettings(close_threshold=close, open_threshold=provisional.open_threshold)
