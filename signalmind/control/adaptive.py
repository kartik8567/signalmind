"""Green time from what the camera sees.

At the start of each approach's turn the controller reads the queue on that approach (in PCU,
from YOLOv5 counts or the density CNN) and gives it just enough green to clear that queue plus
the vehicles expected to join it while it is green. Arrival rates are learned online from how
much each queue grew while it was red, so the controller adapts as morning traffic turns into
evening traffic without being told the time of day.
"""

from __future__ import annotations

from collections.abc import Mapping

from signalmind.config import APPROACHES, SignalTiming


class AdaptiveController:
    name = "adaptive"

    def __init__(
        self,
        timing: SignalTiming | None = None,
        *,
        skip_empty: bool = True,
        smoothing: float = 0.3,
        max_utilisation: float = 0.9,
    ) -> None:
        self.timing = timing or SignalTiming()
        self.skip_empty = skip_empty
        self.smoothing = smoothing  # weight of the newest arrival-rate sample
        self.max_utilisation = max_utilisation
        self.rate_pcu_s: dict[str, float] = {a: 0.0 for a in APPROACHES}
        self._left: dict[str, tuple[float, float]] = {}  # approach -> (time its green ended, queue left behind)

    def observe_green_end(self, approach: str, queue_pcu: float, now_s: float) -> None:
        """Called when an approach's green ends, with the queue it left behind."""
        self._left[approach] = (now_s, queue_pcu)

    def _learn_rate(self, approach: str, queue_pcu: float, now_s: float) -> None:
        if approach not in self._left:
            return
        ended_s, left_pcu = self._left[approach]
        red_s = now_s - ended_s
        if red_s <= 0:
            return
        sample = max(0.0, queue_pcu - left_pcu) / red_s
        old = self.rate_pcu_s[approach]
        self.rate_pcu_s[approach] = sample if old == 0 else (1 - self.smoothing) * old + self.smoothing * sample

    def next_green(self, approach: str, queues_pcu: Mapping[str, float], now_s: float) -> float:
        t = self.timing
        queue = max(0.0, queues_pcu.get(approach, 0.0))
        self._learn_rate(approach, queue, now_s)

        if queue < 0.5 and self.skip_empty:
            return 0.0  # nobody waiting: skip the turn, no yellow or all-red spent

        s = t.discharge_pcu_s
        lam = min(self.rate_pcu_s[approach], self.max_utilisation * s)
        # Clear the queue plus arrivals during green: queue + lam*g = s*(g - startup_lost)
        green = (queue + s * t.startup_lost_s) / (s - lam)
        return float(min(t.max_green_s, max(t.min_green_s, green)))
