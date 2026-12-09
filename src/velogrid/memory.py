"""Short-term memory of the agentic loop (point 12: Recall + lesson after each tick)."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


@dataclass
class TickRecord:
    """What the firm decided at one tick and, later, what really happened."""
    tick: int
    decision: str
    expected_profit: float
    total_fleet: float
    guardrail_applied: bool
    actual_profit: float | None = None   # filled one tick later (Reflect)
    lesson: str = ""


def make_lesson(rec: TickRecord, actual: float, tolerance: float = 0.10) -> str:
    """Lesson 'predicted vs actual profit'. Written in Python, never by the LLM."""
    diff = actual - rec.expected_profit
    rel = diff / abs(rec.expected_profit) if rec.expected_profit else math.nan
    head = (f"Tick {rec.tick}: predicted profit {rec.expected_profit:,.0f} EUR, "
            f"actual {actual:,.0f} EUR")
    if math.isnan(rel):
        return head + "."
    if abs(rel) <= tolerance:
        return head + f" ({rel:+.0%}): the prediction was accurate, keep the approach."
    if diff < 0:
        return head + (f" ({rel:+.0%}): profit was LOWER than predicted; the rival or the "
                       "riders reacted. Be more cautious with large fleet increases.")
    return head + (f" ({rel:+.0%}): profit was HIGHER than predicted; the prediction was "
                   "conservative (demand or the rival's reaction was weaker).")


class DecisionMemory:
    """Last N decisions with their lessons."""

    def __init__(self, size: int = 5):
        self.size = size
        self._records: deque[TickRecord] = deque(maxlen=size)

    def __len__(self):
        return len(self._records)

    @property
    def records(self) -> list[TickRecord]:
        return list(self._records)

    def add(self, rec: TickRecord) -> None:
        self._records.append(rec)

    def pending(self, tick: int) -> TickRecord | None:
        """Record of the decision taken at `tick` whose real profit is not known yet."""
        for rec in reversed(self._records):
            if rec.tick == tick and rec.actual_profit is None:
                return rec
        return None

    def render(self) -> str:
        """Text for the agents' prompts (Recall)."""
        if not self._records:
            return "No previous decisions (first tick)."
        lines = []
        for r in self._records:
            line = (f"- tick {r.tick}: {r.decision}, fleet {r.total_fleet:.0f}, "
                    f"predicted profit {r.expected_profit:,.0f}")
            if r.actual_profit is not None:
                line += f", actual {r.actual_profit:,.0f}"
            if r.guardrail_applied:
                line += ", equity guardrail applied"
            lines.append(line)
            if r.lesson:
                lines.append(f"  lesson: {r.lesson}")
        return "\n".join(lines)
