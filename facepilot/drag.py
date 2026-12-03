"""Three blinks over one region to grab, a fresh short mouth gesture to drop."""
from dataclasses import replace

from .blink import TripleBlink
from .interaction import GateResult, IntentGate


class BlinkDrag:
    def __init__(self, cfg, settings=None):
        self.blinks = TripleBlink(settings, cfg.max_frame_gap_s)
        self.release = IntentGate(replace(cfg, mode="mouth"), paused=False)
        self.reset()

    def reset(self):
        self.blinks.reset()
        self.release.reset()
        self.dragging = False
        self.last_point = None
        self.reopening_frames = 0
        self.pickup_point = None
        self.pickup_region = None

    def map_pointer(self, mapper, signal, now, fallback):
        c = self.blinks.settings
        score = max(signal.blink_left, signal.blink_right)
        uncertain = score >= c.open_threshold + .25 * (c.close_threshold - c.open_threshold)
        if not (0 <= signal.blink_left <= 1 and 0 <= signal.blink_right <= 1):
            self.reopening_frames = 0
        elif uncertain:
            self.reopening_frames = 2
        elif score <= c.open_threshold and self.reopening_frames:
            self.reopening_frames -= 1
        if self.reopening_frames:
            mapper.last_t = now
            return self.last_point if self.last_point is not None else fallback
        self.last_point = mapper.map(signal.head, now)
        return self.last_point

    def update(self, now, captured, point, signal, gate, region_at, *, virtual):
        if self.dragging:
            base = self.release.update(now, point, signal.mouth)
            if self.release.paused:
                gate.set_paused(True)
                return replace(base, events=(*base.events, "drag_cancel"))
            if "click" in base.events:
                gate.reset()
                return replace(base, state="DRAG_DROPPED", events=("drag_drop",), reason="mouth_release")
            return replace(base, state="DRAGGING", reason="mouth_to_drop")

        base = gate.update(now, point, signal.mouth)
        if gate.paused or "resume" in base.events:
            self.blinks.reset()
            return base

        def blink_region():
            self.pickup_point = self.last_point
            self.pickup_region = region_at(self.pickup_point) if self.pickup_point is not None else None
            return self.pickup_region

        complete = self.blinks.update(captured, signal.blink_left, signal.blink_right, blink_region)
        reason = self.blinks.reset_reason
        if reason:
            base = replace(base, records=(*base.records, {"event": "blink_reset", "reason": reason}))
        if complete:
            gate.reset()
            self.release.config = replace(gate.config, mode="mouth")
            self.release.set_paused(False)
            return GateResult("DRAGGING", self.pickup_point, 1, ("drag_start",), "triple_blink", base.records)

        if virtual or self.blinks.count or self.blinks.blink_region is not None:
            events = tuple(event for event in base.events if event != "click")
            if "click" in base.events:
                gate.reset()
            return replace(base, state="DRAG_READY", progress=self.blinks.count / 3,
                           events=events, reason="triple_blink_to_grab")
        return base
