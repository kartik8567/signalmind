"""The baseline: every approach gets the same green, whatever the traffic."""

from __future__ import annotations

from collections.abc import Mapping

from signalmind.config import SignalTiming


class FixedTimeController:
    name = "fixed"

    def __init__(self, timing: SignalTiming | None = None) -> None:
        self.timing = timing or SignalTiming()

    def next_green(self, approach: str, queues_pcu: Mapping[str, float], now_s: float) -> float:
        return self.timing.fixed_green_s
