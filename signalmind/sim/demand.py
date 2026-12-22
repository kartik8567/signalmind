"""How much traffic arrives on each approach, hour by hour.

The shape of the day comes from real counts: the mean weekday hourly volume from the UCI
Metro Interstate Traffic Volume dataset (see data/README.md), scaled to the junction's peak
hour. The direction split follows the pattern seen at city junctions: one side jammed in the
morning, the other side in the evening, and roughly even traffic in the afternoon and at night.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from signalmind.config import APPROACHES

DATA_FILE = Path(__file__).resolve().parents[2] / "data" / "hourly_profile.csv"

# Fallback if the CSV is missing: a typical two-peak weekday curve (share of the peak hour).
_FALLBACK = [
    0.12, 0.08, 0.06, 0.07, 0.15, 0.45, 0.80, 0.98, 0.92, 0.75, 0.70, 0.74,
    0.78, 0.79, 0.84, 0.93, 1.00, 0.97, 0.80, 0.62, 0.52, 0.45, 0.35, 0.22,
]

# Share of the junction's traffic on each approach, by period of the day.
SPLITS: dict[str, dict[str, float]] = {
    "morning": {"north": 0.42, "east": 0.24, "south": 0.18, "west": 0.16},
    "afternoon": {"north": 0.25, "east": 0.25, "south": 0.25, "west": 0.25},
    "evening": {"north": 0.17, "east": 0.16, "south": 0.42, "west": 0.25},
    "night": {"north": 0.25, "east": 0.25, "south": 0.25, "west": 0.25},
}


def period_of(hour: int) -> str:
    if 6 <= hour < 11:
        return "morning"
    if 11 <= hour < 16:
        return "afternoon"
    if 16 <= hour < 21:
        return "evening"
    return "night"


def load_hourly_shape(path: Path = DATA_FILE) -> list[float]:
    """24 values, each hour's volume as a share of the busiest hour."""
    if not path.exists():
        return list(_FALLBACK)
    with path.open(newline="") as f:
        rows = {int(r["hour"]): float(r["share_of_peak"]) for r in csv.DictReader(f)}
    if sorted(rows) != list(range(24)):
        raise ValueError(f"{path} must have one row for each hour 0-23")
    return [rows[h] for h in range(24)]


@dataclass
class DemandProfile:
    peak_vehicles_per_hour: float = 1800.0  # whole junction, busiest hour
    shape: list[float] = field(default_factory=load_hourly_shape)
    splits: dict[str, dict[str, float]] = field(default_factory=lambda: SPLITS)

    def vehicles_per_second(self, t_s: float, approach: str) -> float:
        hour = int(t_s // 3600) % 24
        total = self.peak_vehicles_per_hour * self.shape[hour]
        return total * self.splits[period_of(hour)][approach] / 3600.0

    def balanced(self) -> "DemandProfile":
        """The same volumes, split evenly between the four approaches all day."""
        even = {p: {a: 1 / len(APPROACHES) for a in APPROACHES} for p in self.splits}
        return DemandProfile(self.peak_vehicles_per_hour, list(self.shape), even)
