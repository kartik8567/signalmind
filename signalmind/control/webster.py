"""A well-tuned fixed-time plan: Webster's optimum cycle, split by each approach's peak demand.

This is what a traffic engineer would set without cameras: one plan for the whole day, sized
from the busiest hour each approach sees. It is the fair baseline for the adaptive controller.
"""

from __future__ import annotations

from collections.abc import Mapping

from signalmind.config import APPROACHES, SignalTiming, TrafficMix


class WebsterFixedController:
    name = "webster"

    def __init__(self, greens_s: Mapping[str, float], timing: SignalTiming | None = None) -> None:
        self.timing = timing or SignalTiming()
        self.greens_s = dict(greens_s)

    @classmethod
    def from_demand(cls, demand, timing: SignalTiming | None = None, mix: TrafficMix | None = None) -> "WebsterFixedController":
        t = timing or SignalTiming()
        mean_pcu = (mix or TrafficMix()).mean_pcu()
        # Critical flow ratio of each approach: its busiest hour's PCU flow over saturation flow.
        y = {
            a: max(demand.vehicles_per_second(h * 3600, a) for h in range(24)) * mean_pcu / t.discharge_pcu_s
            for a in APPROACHES
        }
        Y = sum(y.values())
        lost = len(APPROACHES) * (t.clearance_s + t.startup_lost_s)
        if Y >= 0.95:
            cycle = 180.0  # oversaturated even at the optimum: use a long practical cycle
        else:
            cycle = min(180.0, max(40.0, (1.5 * lost + 5) / (1 - Y)))
        effective = cycle - lost
        greens = {a: max(t.min_green_s, effective * y[a] / Y + t.startup_lost_s) for a in APPROACHES}
        return cls(greens, t)

    def next_green(self, approach: str, queues_pcu: Mapping[str, float], now_s: float) -> float:
        return self.greens_s[approach]
