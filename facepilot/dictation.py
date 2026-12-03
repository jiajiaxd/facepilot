"""Camera-independent dictation timing: auto wait, head-move cancel, silence end.

States: IDLE → WAITING (microphone open, nothing said yet) → LISTENING (speech
heard) → FINISHING (microphone closing, last phrase being recognized) → IDLE.

- WAITING ends with ``no_speech`` after ``wait_s``, or ``head_moved_cancel`` when
  the live head pointer leaves ``move_radius`` around where dictation began.
  Both discard the session: nothing was meant to be typed.
- A move only counts once the pointer has stayed outside the radius for
  ``move_hold_s`` (a one-frame jitter is not a move), and not during the first
  ``move_grace_s`` of a session: the head rebounds right after the mouth gesture
  that clicked the field. A pointer still outside when the grace ends counts.
- A session restarted after an undo (``start(..., also=...)``) is anchored to the
  segment between the undo button and where the previous session began, so
  looking back from the button to the text field is not a move.
- LISTENING ends with ``silence`` once no speech has been detected for
  ``end_silence_s`` (on top of the VAD's own ~0.5 s phrase cut), ``head_moved``,
  or ``max_duration``. Text already spoken is still recognized and typed.

Taking text back (the user has no keyboard):

- A phrase that is only a delete command (``is_delete_command``, e.g. "删掉。")
  is not typed; the engine pops the last typed phrase (``undo_last``) and sends
  ``backspaces_for(phrase)`` backspaces. The pointer is frozen during dictation,
  so the caret still sits right after that phrase.
- After the session ends, ``UndoOffer`` is a virtual button next to the frozen
  pointer. Confirming on it deletes everything the session still has typed;
  any other click, a pause, or its timeout withdraws it.

The engine owns the microphone and the gate; this module only decides when.
"""
from dataclasses import dataclass
from math import hypot, isfinite
from typing import List, Optional, Tuple
import unicodedata

Point = Tuple[float, float]
IDLE, WAITING, LISTENING, FINISHING = "IDLE", "WAITING", "LISTENING", "FINISHING"
# Ends that throw away whatever the recognizer still holds.
DISCARD_REASONS = frozenset({"no_speech", "head_moved_cancel", "paused", "recalibration",
                             "external_pointer_move", "quit", "error"})

# A whole phrase (punctuation and spaces removed, lower-cased) equal to one of
# these deletes the previous phrase instead of being typed. Longer sentences
# that merely contain the words ("请删除这个文件") are typed as usual.
DELETE_COMMANDS = frozenset({
    "删掉", "删除", "删了", "撤销", "撤回", "回退",
    "删掉上一句", "删除上一句", "撤销上一句", "撤回上一句",
    "删掉这句", "删除这句", "删掉这一句", "删除这一句", "这句删掉", "这句不要",
    "delete", "undo",
})
_ZWJ = "\u200d"


def _normalize_command(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", text)
                   if unicodedata.category(ch)[0] not in "PZSC").lower()


def is_delete_command(text: str) -> bool:
    """True when a recognized phrase is only a delete command, e.g. "删掉。"."""
    return _normalize_command(text) in DELETE_COMMANDS


def backspaces_for(text: str) -> int:
    """How many backspaces remove ``text`` from a text field.

    Text fields delete one user-perceived character per backspace. This counts
    code points, skipping combining marks, variation selectors, emoji skin-tone
    modifiers and characters joined by a zero-width joiner. That is exact for
    the Chinese, Latin, digits and punctuation the recognizer produces; rare
    emoji sequences outside these rules may be miscounted.
    """
    count, joined = 0, False
    for ch in text:
        code = ord(ch)
        if ch == _ZWJ:
            joined = True
            continue
        if joined:
            joined = False
            continue
        if (unicodedata.category(ch) in ("Mn", "Me") or 0xFE00 <= code <= 0xFE0F
                or 0x1F3FB <= code <= 0x1F3FF or 0xE0100 <= code <= 0xE01EF):
            continue
        count += 1
    return count


@dataclass(frozen=True)
class DictationConfig:
    wait_s: float = 3.0
    end_silence_s: float = 1.5
    max_s: float = 60.0
    move_radius: float = 130.0
    undo_s: float = 8.0           # how long the post-dictation undo button stays
    undo_radius: float = 48.0     # its hit radius, in pointer coordinates
    undo_offset: float = 120.0    # distance from the frozen pointer to its centre
    move_grace_s: float = 0.6     # head moves are ignored this long after a session starts
    move_hold_s: float = 0.25     # the pointer must stay outside move_radius this long
    # Wider tolerance once speech has started so natural nods or glancing at
    # recognized text do not cut dictation short; None defaults to 1.85 * move_radius.
    listening_move_radius: Optional[float] = None

    # These two may be zero (no grace / react on the first frame outside).
    _MAY_BE_ZERO = ("move_grace_s", "move_hold_s")
    LISTENING_RADIUS_SCALE = 1.85

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if name == "listening_move_radius" and value is None:
                continue
            if not isfinite(value) or value < 0 or (value == 0 and name not in self._MAY_BE_ZERO):
                raise ValueError(f"{name} must be finite and positive")

    @property
    def effective_listening_radius(self) -> float:
        if self.listening_move_radius is not None:
            return self.listening_move_radius
        return round(self.move_radius * self.LISTENING_RADIUS_SCALE, 1)


class DictationController:
    def __init__(self, config: Optional[DictationConfig] = None) -> None:
        self.config = config or DictationConfig()
        self.state = IDLE
        self.end_reason = ""
        # Where the most recent session not started after an undo began; kept
        # across sessions so a chain of undos stays anchored to the text field.
        self.last_anchor: Optional[Point] = None
        self._reset()

    def _reset(self) -> None:
        self._anchor: Optional[Point] = None
        self._also: Optional[Point] = None
        self._outside_since: Optional[float] = None
        self._move_px = 0.0
        self._max_move_px = 0.0
        self._since: Optional[float] = None
        self._speaking = False
        self._last_voice: Optional[float] = None
        self._typed: List[str] = []   # phrases still in the text field, oldest first
        self.chars = 0
        self.phrases = 0
        self.undone = 0

    @property
    def active(self) -> bool:
        return self.state != IDLE

    def start(self, now: float, anchor: Point, also: Optional[Point] = None) -> bool:
        """``also`` widens the still-region to the segment ``anchor``–``also``."""
        if self.state != IDLE:
            return False
        self._reset()
        self.state, self.end_reason = WAITING, ""
        self._anchor = (float(anchor[0]), float(anchor[1]))
        if also is not None:
            self._also = (float(also[0]), float(also[1]))
        self.last_anchor = self._also or self._anchor
        self._since = now
        return True

    @property
    def started_at(self) -> Optional[float]:
        return self._since

    def _distance(self, point: Point) -> float:
        """Distance from ``point`` to the anchor (or the anchor–also segment)."""
        ax, ay = self._anchor
        px, py = point[0] - ax, point[1] - ay
        if self._also is not None:
            sx, sy = self._also[0] - ax, self._also[1] - ay
            length2 = sx * sx + sy * sy
            if length2 > 0:
                k = max(0.0, min(1.0, (px * sx + py * sy) / length2))
                px, py = px - k * sx, py - k * sy
        return hypot(px, py)

    def movement(self, now: float) -> dict:
        """Head-move diagnostics for the log, in pointer coordinates."""
        return {"move_px": round(self._move_px, 1), "max_move_px": round(self._max_move_px, 1),
                "outside_s": (round(now - self._outside_since, 3)
                              if self._outside_since is not None else 0.0)}

    def speech(self, now: float, active: bool) -> None:
        """Feed VAD transitions (speech_start / speech_end)."""
        if self.state not in (WAITING, LISTENING):
            return
        self._speaking = bool(active)
        self._last_voice = now
        if active and self.state == WAITING:
            self.state = LISTENING

    def typed(self, text: str) -> None:
        self._typed.append(text)
        self.chars += len(text)
        self.phrases += 1

    def undo_last(self) -> Optional[str]:
        """Forget and return the most recently typed phrase; None if there is none."""
        if not self._typed:
            return None
        self.undone += 1
        return self._typed.pop()

    @property
    def text(self) -> str:
        """What this session has typed and not taken back."""
        return "".join(self._typed)

    def request_stop(self, reason: str) -> bool:
        """Begin finishing for an outside reason (pause, recalibration, error, …)."""
        if self.state in (IDLE, FINISHING):
            return False
        self.state, self.end_reason = FINISHING, reason
        return True

    @property
    def discarding(self) -> bool:
        return self.end_reason in DISCARD_REASONS

    def update(self, now: float, point: Optional[Point]) -> Optional[str]:
        """Return an end reason the first time the session should stop, else None.

        ``point`` is the live (unfrozen) head pointer, or None while tracking is
        invalid; timeouts still advance without it.
        """
        if self.state not in (WAITING, LISTENING):
            return None
        c = self.config
        radius = c.move_radius if self.state == WAITING else c.effective_listening_radius
        outside = False
        if point is not None and self._anchor is not None:
            self._move_px = self._distance(point)
            self._max_move_px = max(self._max_move_px, self._move_px)
            outside = self._move_px > radius
        if not outside:
            self._outside_since = None
        elif self._outside_since is None:
            self._outside_since = now
        moved = (outside and now - self._outside_since >= c.move_hold_s
                 and now - self._since >= c.move_grace_s)
        reason = None
        if self.state == WAITING:
            if moved:
                reason = "head_moved_cancel"
            elif now - self._since >= c.wait_s:
                reason = "no_speech"
        else:
            if moved:
                reason = "head_moved"
            elif now - self._since >= c.max_s:
                reason = "max_duration"
            elif not self._speaking and now - self._last_voice >= c.end_silence_s:
                reason = "silence"
        if reason is not None:
            self.state, self.end_reason = FINISHING, reason
        return reason

    def wait_progress(self, now: float) -> float:
        """Fraction of the WAITING window left (1 → 0); 0 outside WAITING."""
        if self.state != WAITING:
            return 0.0
        return max(0.0, 1.0 - (now - self._since) / self.config.wait_s)

    def finish(self, now: float) -> dict:
        """The microphone closed. Return a log record and go back to IDLE."""
        record = {"reason": self.end_reason or "stopped", "chars": self.chars, "phrases": self.phrases,
                  "undone": self.undone,
                  "duration_s": round(now - self._since, 3) if self._since is not None else 0.0}
        self.state = IDLE
        self._reset()
        return record


@dataclass(frozen=True)
class UndoOffer:
    """A virtual "撤销输入" button shown after a dictation session typed text.

    The overlay is click-through, so the button is never clicked for real: the
    engine checks whether a confirmed selection lands inside it and, if so,
    sends backspaces instead of a click. ``center`` and ``radius`` use pointer
    coordinates; ``count`` is the number of backspaces that undo the session.
    """
    center: Point
    radius: float
    count: int
    since: float
    until: float

    @classmethod
    def place(cls, now: float, pointer: Point, bounds: Tuple[float, float, float, float],
              text: str, config: DictationConfig) -> Optional["UndoOffer"]:
        """Put the button ``undo_offset`` below the pointer (above it near the
        bottom edge), fully inside ``bounds``. None when there is nothing to undo."""
        count = backspaces_for(text)
        if count <= 0:
            return None
        x0, y0, w, h = bounds
        r, offset = config.undo_radius, config.undo_offset
        x = min(max(pointer[0], x0 + r), x0 + w - r)
        y = pointer[1] + offset
        if y > y0 + h - r:
            y = pointer[1] - offset
        y = min(max(y, y0 + r), y0 + h - r)
        return cls((float(x), float(y)), float(r), count, now, now + config.undo_s)

    def contains(self, point: Point) -> bool:
        return hypot(point[0] - self.center[0], point[1] - self.center[1]) <= self.radius

    def expired(self, now: float) -> bool:
        return now >= self.until

    def left(self, now: float) -> float:
        """Fraction of the offer's time left (1 → 0)."""
        return max(0.0, min(1.0, (self.until - now) / max(self.until - self.since, 1e-9)))
