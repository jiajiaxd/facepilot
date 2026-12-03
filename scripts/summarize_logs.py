#!/usr/bin/env python3
"""Summarize FacePilot JSONL sessions without inventing missing measurements.

Usage:
    python scripts/summarize_logs.py logs
    python scripts/summarize_logs.py logs/session_a.jsonl logs/session_b.jsonl --output results.csv

Directories are searched recursively for *.jsonl. Summary-derived measurements
remain blank when session_summary is absent; observed_* counts describe only
events actually present in the file. ``targets`` misses are selection errors,
whereas every click in ``idle`` is an unintended click under that task's
instruction. These are different outcomes and must not be pooled as one metric.

Gate diagnostics (``dwell``, ``mouth_gesture``, ``armed_end`` records) fill the
``dwell_*``, ``mouth_*`` and ``armed_*`` columns. They apply to practice and
control sessions alike, and stay blank for logs written before the gate emitted
them (``session_start`` without ``gate_diagnostics``) rather than reading as 0.

``simulated=true`` means a synthetic input demonstration, not a participant
measurement. An interrupted/unfinished session is marked incomplete. Diagnostics
go to stderr, leaving stdout suitable for piping into a CSV analysis tool.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import sys


FIELDS = (
    "source_file", "session_index", "mode", "task", "simulated", "control",
    "mouth_threshold_source", "mouth_open", "mouth_close",
    "session_status", "summary_present", "incomplete_reason", "completed",
    "error_kind", "hits", "clicks", "misses", "hit_rate_per_click",
    "median_trial_active_s", "unintended_clicks_per_active_minute",
    "active_seconds", "wall_seconds", "tracking_loss_count", "tracking_glitch_recovered",
    "observed_practice_clicks", "observed_target_hits", "observed_target_misses",
    "observed_idle_clicks", "observed_os_clicks", "malformed_lines",
    "diagnostics_present",
    "dwell_count", "dwell_median_total_s", "dwell_median_travel_s", "dwell_median_settle_s",
    "dwell_mean_settle_resets", "dwell_median_window_rms_px", "dwell_mouth_interruptions",
    "mouth_gestures", "mouth_click", "mouth_too_short_retry", "mouth_too_short",
    "mouth_not_armed", "mouth_not_rearmed", "mouth_median_peak", "mouth_median_click_held_s",
    "armed_count", "armed_click", "armed_expired", "armed_moved", "armed_too_long",
    "armed_too_short", "armed_click_rate",
)

MOUTH_OUTCOME_COLUMNS = {
    "click": "mouth_click", "too_short_retry": "mouth_too_short_retry",
    "too_short": "mouth_too_short", "not_armed": "mouth_not_armed",
    "not_rearmed": "mouth_not_rearmed",
}
ARMED_OUTCOME_COLUMNS = {
    "click": "armed_click", "confirmation_expired": "armed_expired",
    "moved_outside_confirmation": "armed_moved", "mouth_held_too_long": "armed_too_long",
    "too_short": "armed_too_short",
}


def _boolean(value):
    return "true" if value is True else "false" if value is False else ""


def _median(values):
    values = sorted(v for v in values if _number(v) != "")
    if not values:
        return ""
    middle = len(values) // 2
    return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2


def _number(value):
    # None, strings, booleans, NaN, and negative measurements are not numeric
    # results. A genuine zero is retained rather than mistaken for missing data.
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(value) and value >= 0:
            return value
    return ""


class _Session:
    def __init__(self):
        self.start = None
        self.summary = None
        self.tracking_losses = 0
        self.tracking_glitches = 0
        self.clicks = self.target_hits = self.target_misses = self.idle_clicks = self.os_clicks = 0
        self.observed_tasks = set()
        self.malformed = 0
        self.records = 0
        self.mouth_calibration = None
        self.dwells, self.gestures, self.armed = [], [], []

    def row(self, source, index):
        start, summary = self.start or {}, self.summary or {}
        is_control = start.get("control") is True
        task = "control" if is_control else (start.get("task") or summary.get("task"))
        if not task and len(self.observed_tasks) == 1:
            task = next(iter(self.observed_tasks))
        reasons = []
        if self.start is None:
            reasons.append("missing_start")
        if self.summary is None:
            reasons.append("missing_summary")
        elif summary.get("completed") is not True:
            reasons.append("unfinished_task")
        if self.malformed:
            reasons.append("malformed_lines")
        if (not is_control and start.get("task") and summary.get("task")
                and start["task"] != summary["task"]):
            reasons.append("task_mismatch")
        row = {key: "" for key in FIELDS}
        row.update(
            source_file=str(source), session_index=index,
            mode=start.get("mode", ""), task=task or "",
            simulated=_boolean(start.get("simulated")),
            control=start.get("control", ""),
            session_status="incomplete" if reasons else "completed",
            summary_present=_boolean(self.summary is not None),
            incomplete_reason=";".join(reasons),
            completed=_boolean(summary.get("completed")),
            error_kind={"targets": "target_selection_error",
                        "idle": "unintended_click"}.get(task, ""),
            # Malformed lines might hide a tracking event, so don't assert an
            # exact count in that case. Other observed_* fields explicitly
            # remain counts of successfully decoded observations.
            tracking_loss_count="" if self.malformed else self.tracking_losses,
            tracking_glitch_recovered="" if self.malformed else self.tracking_glitches,
            observed_practice_clicks=self.clicks,
            observed_target_hits=self.target_hits,
            observed_target_misses=self.target_misses,
            observed_idle_clicks=self.idle_clicks,
            observed_os_clicks=self.os_clicks,
            malformed_lines=self.malformed,
        )
        # Calibrated thresholds replace the session-start config values.
        config = start.get("config") if isinstance(start.get("config"), dict) else {}
        thresholds = self.mouth_calibration or config
        row["mouth_threshold_source"] = start.get("mouth_threshold_source", "")
        row["mouth_open"] = _number(thresholds.get("mouth_open"))
        row["mouth_close"] = _number(thresholds.get("mouth_close"))
        if row["mouth_threshold_source"] == "calibration" and self.mouth_calibration is None:
            row["mouth_open"] = row["mouth_close"] = ""
        if self.summary is not None:
            for key in ("hits", "clicks", "misses", "active_seconds", "wall_seconds"):
                row[key] = _number(summary.get(key))
            if task == "targets":
                row["hit_rate_per_click"] = _number(summary.get("hit_rate_per_click"))
                row["median_trial_active_s"] = _number(summary.get("median_trial_active_s"))
            elif task == "idle":
                row["unintended_clicks_per_active_minute"] = _number(
                    summary.get("unintended_clicks_per_active_minute"))
        self._diagnostics(row, start)
        return row

    def _diagnostics(self, row, start):
        present = start.get("gate_diagnostics") is not None
        row["diagnostics_present"] = _boolean(present) if self.start is not None else ""
        if not present:
            return
        complete = [d for d in self.dwells if d.get("outcome") in ("armed", "click")]
        row["dwell_count"] = len(complete)
        row["dwell_median_total_s"] = _median(d.get("total_s") for d in complete)
        row["dwell_median_travel_s"] = _median(d.get("travel_s") for d in complete)
        row["dwell_median_settle_s"] = _median(d.get("settle_s") for d in complete)
        resets = [d.get("settle_resets") for d in complete if _number(d.get("settle_resets")) != ""]
        row["dwell_mean_settle_resets"] = round(sum(resets) / len(resets), 3) if resets else ""
        row["dwell_median_window_rms_px"] = _median(d.get("window_rms_px") for d in complete)
        row["dwell_mouth_interruptions"] = sum(
            d.get("mouth_interruptions", 0) for d in complete
            if _number(d.get("mouth_interruptions")) != "")
        row["mouth_gestures"] = len(self.gestures)
        for column in MOUTH_OUTCOME_COLUMNS.values():
            row[column] = 0
        for g in self.gestures:
            column = MOUTH_OUTCOME_COLUMNS.get(g.get("outcome"))
            if column:
                row[column] += 1
        row["mouth_median_peak"] = _median(g.get("peak") for g in self.gestures)
        row["mouth_median_click_held_s"] = _median(
            g.get("held_s") for g in self.gestures if g.get("outcome") == "click")
        row["armed_count"] = len(self.armed)
        for column in ARMED_OUTCOME_COLUMNS.values():
            row[column] = 0
        for a in self.armed:
            column = ARMED_OUTCOME_COLUMNS.get(a.get("outcome"))
            if column:
                row[column] += 1
        row["armed_click_rate"] = round(row["armed_click"] / len(self.armed), 4) if self.armed else ""


def summarize_lines(lines, source="<stream>"):
    """Return one row per session; usable by tests without running the CLI."""
    sessions = []
    current = _Session()
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if not isinstance(record, dict) or not isinstance(record.get("event"), str):
                raise ValueError("expected an object with an event name")
        except (ValueError, TypeError) as exc:
            current.malformed += 1
            print(f"{source}:{line_number}: skipped malformed event ({exc})", file=sys.stderr)
            continue
        kind = record["event"]
        if kind == "session_start":
            if current.start is not None or current.summary is not None:
                sessions.append(current)
                current = _Session()
            current.start = record
        elif kind == "session_summary":
            current.summary = record
        elif kind == "mouth_calibration_complete":
            current.mouth_calibration = record
        elif kind == "dwell":
            current.dwells.append(record)
        elif kind == "mouth_gesture":
            current.gestures.append(record)
        elif kind == "armed_end":
            current.armed.append(record)
        elif kind == "tracking_lost":
            current.tracking_losses += 1
        elif kind == "tracking_glitch_recovered":
            current.tracking_glitches += 1
        elif kind == "os_event_posted":
            current.os_clicks += 1
        elif kind == "practice_click":
            current.clicks += 1
            task = record.get("task") or (current.start or {}).get("task")
            if isinstance(task, str):
                current.observed_tasks.add(task)
            if task == "targets":
                if record.get("hit") is True:
                    current.target_hits += 1
                elif record.get("hit") is False:
                    current.target_misses += 1
            elif task == "idle":
                current.idle_clicks += 1
        current.records += 1
    # Even an empty selected file receives an incomplete row, never a fabricated
    # successful zero-click session.
    if current.records or current.malformed or not sessions:
        sessions.append(current)
    return [session.row(source, i) for i, session in enumerate(sessions, 1)]


def collect_paths(arguments):
    paths, seen = [], set()
    for argument in arguments:
        path = Path(argument).expanduser()
        if path.is_dir():
            candidates = sorted(path.rglob("*.jsonl"))
        elif path.is_file():
            candidates = [path]
        else:
            raise ValueError(f"Log path does not exist: {path}")
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved not in seen:
                seen.add(resolved)
                paths.append(candidate)
    if not paths:
        raise ValueError("No JSONL logs found in the supplied paths")
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="JSONL log files and/or directories")
    parser.add_argument("--output", type=Path, help="write CSV here instead of stdout")
    args = parser.parse_args(argv)
    try:
        paths = collect_paths(args.paths)
        if args.output and args.output.resolve() in {path.resolve() for path in paths}:
            raise ValueError("CSV output must not overwrite an input JSONL log")
        rows = []
        for path in paths:
            with path.open(encoding="utf-8-sig") as stream:
                rows.extend(summarize_lines(stream, path))
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    else:
        writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
