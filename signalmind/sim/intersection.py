"""A second-by-second model of a four-way junction run by one signal controller.

Vehicles arrive on each approach at random (Poisson) at the rate the demand profile gives for
that hour, with a realistic mix of cars, motorcycles, buses and trucks. The approach with the
green discharges at the saturation flow after a short start-up loss; yellow and all-red are
lost time. Every vehicle's wait from arrival to crossing the stop line is recorded.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from signalmind.config import APPROACHES, PCU, SignalTiming, TrafficMix
from signalmind.sim.demand import DemandProfile, period_of


@dataclass
class SimResult:
    controller: str
    waits_s: list[float] = field(default_factory=list)
    wait_hours: list[int] = field(default_factory=list)  # hour of arrival for each wait
    max_queue: dict[str, int] = field(default_factory=lambda: {a: 0 for a in APPROACHES})
    arrived: int = 0
    served: int = 0
    left_in_queue: int = 0
    greens: int = 0
    green_s: float = 0.0
    idle_green_s: float = 0.0  # green shown to an empty road

    @property
    def mean_wait_s(self) -> float:
        return float(np.mean(self.waits_s)) if self.waits_s else 0.0

    @property
    def p95_wait_s(self) -> float:
        return float(np.percentile(self.waits_s, 95)) if self.waits_s else 0.0

    def mean_wait_by_period(self) -> dict[str, float]:
        out: dict[str, list[float]] = {}
        for w, h in zip(self.waits_s, self.wait_hours):
            out.setdefault(period_of(h), []).append(w)
        return {p: float(np.mean(v)) for p, v in out.items()}

    def mean_wait_by_hour(self) -> list[float]:
        sums = np.zeros(24)
        counts = np.zeros(24)
        for w, h in zip(self.waits_s, self.wait_hours):
            sums[h] += w
            counts[h] += 1
        return [float(s / c) if c else 0.0 for s, c in zip(sums, counts)]


class Intersection:
    def __init__(
        self,
        demand: DemandProfile | None = None,
        timing: SignalTiming | None = None,
        mix: TrafficMix | None = None,
        seed: int = 0,
    ) -> None:
        self.demand = demand or DemandProfile()
        self.timing = timing or SignalTiming()
        self.mix = mix or TrafficMix()
        self.seed = seed

    def run(self, controller, start_s: float = 0.0, end_s: float = 24 * 3600.0) -> SimResult:
        rng = np.random.default_rng(self.seed)
        kinds = list(self.mix.shares)
        probs = np.array([self.mix.shares[k] for k in kinds])
        probs = probs / probs.sum()
        queues: dict[str, deque[tuple[float, float]]] = {a: deque() for a in APPROACHES}
        res = SimResult(controller=getattr(controller, "name", type(controller).__name__))
        t = start_s

        def arrive(now: float) -> None:
            for a in APPROACHES:
                n = rng.poisson(self.demand.vehicles_per_second(now, a))
                for k in rng.choice(len(kinds), size=n, p=probs) if n else ():
                    queues[a].append((now, PCU[kinds[k]]))
                res.arrived += n
                res.max_queue[a] = max(res.max_queue[a], len(queues[a]))

        def pcu(a: str) -> float:
            return sum(p for _, p in queues[a])

        def tick(seconds: float, green_for: str | None = None, lost_s: float = 0.0) -> None:
            nonlocal t
            credit = 0.0
            for i in range(int(round(seconds))):
                arrive(t)
                if green_for is not None:
                    res.green_s += 1
                    if not queues[green_for]:
                        res.idle_green_s += 1
                    if i >= lost_s:
                        credit += self.timing.discharge_pcu_s
                        while queues[green_for] and queues[green_for][0][1] <= credit + 1e-9:
                            arrived_at, p = queues[green_for].popleft()
                            credit -= p
                            res.waits_s.append(t + 1 - arrived_at)
                            res.wait_hours.append(int(arrived_at // 3600) % 24)
                            res.served += 1
                        if not queues[green_for]:
                            credit = 0.0  # unused green can't be saved for later
                t += 1

        turn = 0
        skipped_in_a_row = 0
        while t < end_s:
            a = APPROACHES[turn % len(APPROACHES)]
            turn += 1
            green = controller.next_green(a, {x: pcu(x) for x in APPROACHES}, t)
            if green <= 0:
                skipped_in_a_row += 1
                if skipped_in_a_row >= len(APPROACHES):
                    tick(1)  # junction empty: wait a second for traffic
                    skipped_in_a_row = 0
                continue
            skipped_in_a_row = 0
            res.greens += 1
            tick(green, green_for=a, lost_s=self.timing.startup_lost_s)
            if hasattr(controller, "observe_green_end"):
                controller.observe_green_end(a, pcu(a), t)
            tick(self.timing.clearance_s)

        res.left_in_queue = sum(len(q) for q in queues.values())
        return res
