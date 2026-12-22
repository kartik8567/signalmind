"""Shared settings: the four approaches, vehicle weights and signal timing."""

from __future__ import annotations

from dataclasses import dataclass, field

# The four roads into the junction, in the order the signal serves them.
APPROACHES: tuple[str, ...] = ("north", "east", "south", "west")

# Passenger car units: how much road space and green time each vehicle type uses
# compared with one car (values in line with IRC:106 for mixed Indian traffic).
PCU: dict[str, float] = {
    "car": 1.0,
    "motorcycle": 0.5,
    "bicycle": 0.5,
    "bus": 3.0,
    "truck": 3.0,
}


@dataclass(frozen=True)
class SignalTiming:
    """Timing rules shared by every controller."""

    yellow_s: float = 3.0
    all_red_s: float = 2.0
    startup_lost_s: float = 2.0  # time lost while the first vehicles react and pull away
    min_green_s: float = 10.0
    max_green_s: float = 90.0
    fixed_green_s: float = 60.0  # what a fixed-time signal gives every approach
    lanes_per_approach: int = 2
    saturation_pcu_per_lane_s: float = 0.5  # 1,800 PCU per lane per hour, the standard figure

    @property
    def clearance_s(self) -> float:
        return self.yellow_s + self.all_red_s

    @property
    def discharge_pcu_s(self) -> float:
        """PCU that can cross the stop line per second of effective green."""
        return self.lanes_per_approach * self.saturation_pcu_per_lane_s


@dataclass(frozen=True)
class TrafficMix:
    """Share of each vehicle type in the arriving traffic."""

    shares: dict[str, float] = field(
        default_factory=lambda: {"car": 0.45, "motorcycle": 0.38, "bus": 0.05, "truck": 0.07, "bicycle": 0.05}
    )

    def mean_pcu(self) -> float:
        return sum(PCU[k] * v for k, v in self.shares.items())
