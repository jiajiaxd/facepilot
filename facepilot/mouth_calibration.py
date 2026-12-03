"""Per-person jawOpen thresholds from a closed baseline and a few deliberate opens.

``jawOpen`` is a blendshape score, not a physical measurement, and its range
varies by person, camera, and lighting. A fixed opening threshold can sit above
everything a given person comfortably produces. This module derives both
hysteresis thresholds from that person's own closed-mouth baseline and the
peaks of several selection-like openings, and refuses to guess when the two are
not clearly separable.

Pure Python with no camera or numpy dependency, so it is fully unit-testable.
"""
from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

# Where each threshold sits within the gap between the closed baseline (P95)
# and the smallest calibration peak. Opening at 50% keeps everyday light clicks
# comfortably reachable even if calibration opens wider; releasing at 30% stays
# above closed-mouth noise while making relaxed closure rearm reliably.
OPEN_FRACTION = 0.50
CLOSE_FRACTION = 0.30
MIN_GAP = 0.12            # Below this, closed and open are not reliably distinct.
OPEN_LIMITS = (0.15, 0.70)
PEAK_MARGIN = 0.03        # The opening threshold must stay this far below every peak.

# Gesture detection during calibration, relative to the closed baseline.
DETECT_ON = 0.08
DETECT_OFF = 0.04
MIN_GESTURE_S = 0.06      # Ignore one-frame spikes.


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile; q in [0, 100]."""
    if not values:
        raise ValueError("percentile of an empty sequence")
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return float(ordered[min(rank, len(ordered)) - 1])


@dataclass(frozen=True)
class MouthThresholds:
    mouth_open: float
    mouth_close: float
    closed_p95: float
    peaks: Tuple[float, ...]
    gap: float

    def as_record(self) -> dict:
        return {"mouth_open": self.mouth_open, "mouth_close": self.mouth_close,
                "closed_p95": self.closed_p95, "peaks": list(self.peaks), "gap": self.gap}


def thresholds_from(closed_p95: float, peaks: Sequence[float]) -> Tuple[Optional[MouthThresholds], str]:
    """Return (thresholds, "") or (None, reason) when they cannot be trusted."""
    if not peaks:
        return None, "no_openings"
    values = (closed_p95, *peaks)
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
        return None, "invalid_scores"
    weakest = min(peaks)
    gap = weakest - closed_p95
    if gap < MIN_GAP:
        return None, "openings_too_small"
    mouth_open = closed_p95 + OPEN_FRACTION * gap
    mouth_open = min(OPEN_LIMITS[1], max(OPEN_LIMITS[0], mouth_open))
    if mouth_open > weakest - PEAK_MARGIN:
        return None, "openings_too_small"
    mouth_close = closed_p95 + CLOSE_FRACTION * gap
    if not 0 <= mouth_close < mouth_open <= 1:
        return None, "openings_too_small"
    return MouthThresholds(round(mouth_open, 3), round(mouth_close, 3), round(closed_p95, 4),
                           tuple(round(p, 4) for p in peaks), round(gap, 4)), ""


class MouthCalibrator:
    """Collects a fixed number of opening peaks, then derives thresholds.

    Call ``begin`` with closed-mouth jawOpen samples, then ``update`` once per
    valid frame. ``update`` returns thresholds once enough clean openings are
    seen. On unusable openings it sets ``error`` and starts a fresh round.
    ``restart`` discards openings (e.g. after lost tracking) but keeps the
    closed baseline.
    """

    def __init__(self, gestures: int = 3):
        if gestures < 1:
            raise ValueError("gestures must be positive")
        self.gestures = gestures
        self.closed_p95: Optional[float] = None
        self.error = ""
        self.restart()

    def begin(self, closed_samples: Sequence[float]) -> None:
        samples = [float(v) for v in closed_samples if math.isfinite(v)]
        if not samples:
            raise ValueError("closed-mouth baseline needs at least one sample")
        self.closed_p95 = percentile(samples, 95)
        self.error = ""
        self.restart()

    def restart(self) -> None:
        self.peaks: list = []
        self._open_since: Optional[float] = None
        self._peak = 0.0
        self._seen_closed = False

    @property
    def ready(self) -> bool:
        return self.closed_p95 is not None

    @property
    def progress(self) -> float:
        return len(self.peaks) / self.gestures

    def update(self, now: float, mouth: float) -> Optional[MouthThresholds]:
        if self.closed_p95 is None:
            raise RuntimeError("call begin() with a closed-mouth baseline first")
        if not (math.isfinite(now) and math.isfinite(mouth)):
            self.restart()
            return None
        on, off = self.closed_p95 + DETECT_ON, self.closed_p95 + DETECT_OFF
        if self._open_since is None:
            if mouth <= off:
                self._seen_closed = True
            elif mouth >= on and self._seen_closed:
                self._open_since, self._peak = now, mouth
            return None
        self._peak = max(self._peak, mouth)
        if mouth > off:
            return None
        held = now - self._open_since
        peak, self._open_since, self._peak = self._peak, None, 0.0
        if held + 1e-9 < MIN_GESTURE_S:
            return None
        self.peaks.append(peak)
        if len(self.peaks) < self.gestures:
            return None
        result, reason = thresholds_from(self.closed_p95, self.peaks)
        if result is None:
            self.error = reason
            self.restart()
            self._seen_closed = True
            return None
        self.error = ""
        return result
