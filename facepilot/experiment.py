"""Local event and target-task measurements. No images or face landmarks are logged."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import statistics
import time


class EventLog:
    def __init__(self, directory, metadata, enabled=True):
        self.started = time.monotonic()
        self.file = None
        self.path = None
        if enabled:
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self.path = directory / f"session_{stamp}.jsonl"
            self.file = self.path.open("x", encoding="utf-8")
        self.write("session_start", wall_time=datetime.now(timezone.utc).isoformat(), **metadata)

    def write(self, kind, **data):
        if self.file:
            self.file.write(json.dumps({"t": round(time.monotonic() - self.started, 4),
                                        "event": kind, **data}, ensure_ascii=False) + "\n")
            self.file.flush()

    def close(self):
        if self.file:
            self.file.close()
            self.file = None


class Practice:
    AREA = (32, 145, 716, 505)

    def __init__(self, task="targets", trials=15, radius=40, duration=60.0, seed=7):
        self.task, self.trials, self.radius = task, trials, radius
        self.duration, self.rng = duration, random.Random(seed)
        self.clicks = self.hits = self.misses = 0
        self.elapsed = self.trial_elapsed = 0.0
        self.times = []
        self.done = False
        self.target = None
        self.destination = self.drag_point = None
        self.drag_offset = None
        self.pickups = self.drops = self.cancels = 0
        self._next_target()

    def _next_target(self):
        choices = [(x, y) for x in (160, 390, 620) for y in (230, 390, 560)]
        choices = [p for p in choices if p != self.target]
        self.target = self.rng.choice(choices)
        if self.task == "drag":
            self.destination = self.rng.choice([p for p in choices if math.dist(p, self.target) >= 240])
            self.drag_point = self.target

    @property
    def destination_radius(self):
        return self.radius + 24

    def drag_region(self, point):
        if self.task == "drag" and not self.done and math.dist(point, self.target) <= self.radius:
            return self.target
        return None

    def begin_drag(self, point):
        if self.drag_offset is not None or self.drag_region(point) is None:
            return False
        self.drag_offset = tuple(a - b for a, b in zip(self.target, point))
        self.pickups += 1
        return True

    def move_drag(self, point):
        if self.drag_offset is None:
            return
        x, y, w, h = self.AREA
        r = self.radius
        self.drag_point = (min(x + w - r, max(x + r, point[0] + self.drag_offset[0])),
                           min(y + h - r, max(y + r, point[1] + self.drag_offset[1])))

    def cancel_drag(self):
        if self.drag_offset is not None:
            self.drag_offset = None
            self.drag_point = self.target
            self.cancels += 1

    def drop(self, point):
        if self.drag_offset is None:
            return None
        self.move_drag(point)
        self.drag_offset = None
        self.drops += 1
        error = math.dist(self.drag_point, self.destination)
        hit = error <= self.destination_radius - self.radius
        record = {"task": "drag", "point": list(self.drag_point), "target": list(self.target),
                  "destination": list(self.destination), "trial": self.hits + 1, "hit": hit,
                  "target_error": round(error, 2), "trial_active_s": round(self.trial_elapsed, 4)}
        if hit:
            self.hits += 1
            self.times.append(self.trial_elapsed)
            self.trial_elapsed = 0.0
            self.done = self.hits >= self.trials
            if not self.done:
                self._next_target()
        else:
            self.misses += 1
            self.drag_point = self.target
        return record

    def advance(self, seconds, active):
        # Active time excludes intentional pauses and invalid camera periods.
        if active and not self.done:
            self.elapsed += max(0, seconds)
            self.trial_elapsed += max(0, seconds)
            if self.task == "idle" and self.elapsed >= self.duration:
                self.done = True

    def click(self, point):
        if self.done or self.task == "drag":
            return None
        self.clicks += 1
        hit = self.task == "targets" and math.dist(point, self.target) <= self.radius
        data = {"point": [round(v, 2) for v in point], "task": self.task, "hit": hit,
                "active_elapsed_s": round(self.elapsed, 4)}
        if self.task == "targets":
            data.update(target=list(self.target), trial=self.hits + 1,
                        target_error=round(math.dist(point, self.target), 2),
                        trial_active_s=round(self.trial_elapsed, 4))
        if hit:
            self.hits += 1
            self.times.append(self.trial_elapsed)
            self.trial_elapsed = 0.0
            self.done = self.hits >= self.trials
            if not self.done:
                self._next_target()
        else:
            self.misses += 1
        return data

    def summary(self):
        summary = {"task": self.task, "completed": self.done,
                "active_seconds": round(self.elapsed, 3), "clicks": self.clicks,
                "hits": self.hits, "misses": self.misses,
                "hit_rate_per_click": self.hits / self.clicks if self.clicks and self.task == "targets" else None,
                "median_trial_active_s": statistics.median(self.times) if self.times else None,
                "unintended_clicks_per_active_minute": 60 * self.clicks / self.elapsed
                if self.task == "idle" and self.elapsed else None}
        if self.task == "drag":
            summary.update(pickups=self.pickups, drops=self.drops, cancels=self.cancels,
                           success_rate_per_drop=self.hits / self.drops if self.drops else None)
        return summary
