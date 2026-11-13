"""Persistence-based alert events for one prediction stream (one head)."""

import math
from dataclasses import dataclass

NON_ALERT_LABELS = {None, "Unknown", "Safe driving", "Alert", "On road", "none"}


@dataclass(frozen=True)
class Event:
    kind: str  # "start" | "end"
    label: str
    t: float


class AlertTracker:
    """A label raises an alert only after it persists `persist_seconds`; a gap longer
    than `max_gap_seconds`, a label change, or a low-confidence frame ends it."""

    def __init__(self, persist_seconds=1.0, max_gap_seconds=0.75, min_confidence=0.0):
        if persist_seconds < 0 or max_gap_seconds <= 0 or not 0 <= min_confidence <= 1:
            raise ValueError("Invalid alert settings")
        self.persist = persist_seconds
        self.max_gap = max_gap_seconds
        self.min_confidence = min_confidence
        self.last_t = None
        self.candidate = None
        self.candidate_start = None
        self.active = None

    def _end(self, t):
        if self.active is None:
            return []
        event = Event("end", self.active, t)
        self.active = None
        return [event]

    def update(self, t, label, confidence):
        if not math.isfinite(t) or (self.last_t is not None and t <= self.last_t):
            raise ValueError("Timestamps must be finite and strictly increasing")
        events = []
        if self.last_t is not None and t - self.last_t > self.max_gap:
            events += self._end(self.last_t)
            self.candidate = self.candidate_start = None
        self.last_t = t
        if label in NON_ALERT_LABELS or confidence is None or confidence < self.min_confidence:
            label = None
        if label != self.candidate:
            events += self._end(t)
            self.candidate, self.candidate_start = label, (t if label else None)
        if (
            self.candidate
            and self.active is None
            and t - self.candidate_start >= self.persist - 1e-9
        ):
            self.active = self.candidate
            events.append(Event("start", self.active, t))
        return events

    def close(self, t):
        return self._end(t)
