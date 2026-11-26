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
        self._next_target()

    def _next_target(self):
        choices = [(x, y) for x in (160, 390, 620) for y in (230, 390, 560)]
        choices = [p for p in choices if p != self.target]
        self.target = self.rng.choice(choices)

    def advance(self, seconds, active):
        # Active time excludes intentional pauses and invalid camera periods.
        if active and not self.done:
            self.elapsed += max(0, seconds)
            self.trial_elapsed += max(0, seconds)
            if self.task == "idle" and self.elapsed >= self.duration:
                self.done = True

    def click(self, point):
        if self.done:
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
        return {"task": self.task, "completed": self.done,
                "active_seconds": round(self.elapsed, 3), "clicks": self.clicks,
                "hits": self.hits, "misses": self.misses,
                "hit_rate_per_click": self.hits / self.clicks if self.clicks and self.task == "targets" else None,
                "median_trial_active_s": statistics.median(self.times) if self.times else None,
                "unintended_clicks_per_active_minute": 60 * self.clicks / self.elapsed
                if self.task == "idle" and self.elapsed else None}
