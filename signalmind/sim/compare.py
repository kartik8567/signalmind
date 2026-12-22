"""Run the fixed-time and adaptive signals through the same day and compare them."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from signalmind.config import SignalTiming
from signalmind.control import AdaptiveController, FixedTimeController, WebsterFixedController
from signalmind.sim.demand import DemandProfile
from signalmind.sim.intersection import Intersection, SimResult


@dataclass
class Comparison:
    scenario: str
    fixed: list[SimResult]
    webster: list[SimResult]
    adaptive: list[SimResult]
    webster_plan: dict[str, float]

    def summary(self) -> dict:
        def agg(rs: list[SimResult]) -> dict:
            periods = {}
            for p in ("morning", "afternoon", "evening", "night"):
                periods[p] = float(np.mean([r.mean_wait_by_period().get(p, 0.0) for r in rs]))
            return {
                "mean_wait_s": float(np.mean([r.mean_wait_s for r in rs])),
                "p95_wait_s": float(np.mean([r.p95_wait_s for r in rs])),
                "max_queue": int(max(max(r.max_queue.values()) for r in rs)),
                "served": int(np.mean([r.served for r in rs])),
                "left_in_queue": int(np.mean([r.left_in_queue for r in rs])),
                "idle_green_share": float(np.mean([r.idle_green_s / r.green_s for r in rs])),
                "wait_by_period_s": periods,
                "wait_by_hour_s": [float(x) for x in np.mean([r.mean_wait_by_hour() for r in rs], axis=0)],
            }

        f, w, a = agg(self.fixed), agg(self.webster), agg(self.adaptive)
        return {
            "scenario": self.scenario,
            "seeds": len(self.fixed),
            "fixed": f,
            "webster": {**w, "greens_s": self.webster_plan},
            "adaptive": a,
            "wait_reduction": 1 - a["mean_wait_s"] / f["mean_wait_s"],
            "wait_reduction_vs_webster": 1 - a["mean_wait_s"] / w["mean_wait_s"],
        }


def compare(demand: DemandProfile, seeds: list[int], scenario: str, timing: SignalTiming | None = None) -> Comparison:
    timing = timing or SignalTiming()
    webster = WebsterFixedController.from_demand(demand, timing)
    fixed, tuned, adaptive = [], [], []
    for s in seeds:
        sim = Intersection(demand=demand, timing=timing, seed=s)
        fixed.append(sim.run(FixedTimeController(timing)))
        tuned.append(sim.run(webster))
        adaptive.append(sim.run(AdaptiveController(timing)))
    plan = {a: round(g, 1) for a, g in webster.greens_s.items()}
    return Comparison(scenario, fixed, tuned, adaptive, plan)


def write_report(results: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "simulation.json").write_text(json.dumps(results, indent=2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    main = results[0]
    hours = list(range(24))
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=130)
    ax.plot(hours, main["fixed"]["wait_by_hour_s"], label="Fixed 60 s timer", color="#e4572e", lw=2)
    ax.plot(hours, main["webster"]["wait_by_hour_s"], label="Tuned fixed plan (Webster)", color="#f2a541", lw=2, ls="--")
    ax.plot(hours, main["adaptive"]["wait_by_hour_s"], label="SignalMind adaptive", color="#17bebb", lw=2)
    ax.set_xlabel("Hour of day (vehicle arrival)")
    ax.set_ylabel("Mean wait at the signal (s)")
    ax.set_title("Average wait per vehicle over a weekday, four-way junction")
    ax.set_xticks(hours[::2])
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "wait_by_hour.png")
    plt.close(fig)

    lines = ["# Simulation results", ""]
    periods = ("morning", "afternoon", "evening", "night")
    for r in results:
        cols = [r["fixed"], r["webster"], r["adaptive"]]

        def row(label, fmt):
            return f"| {label} | " + " | ".join(fmt(c) for c in cols) + " |"

        plan = ", ".join(f"{a} {g:.0f} s" for a, g in r["webster"]["greens_s"].items())
        lines += [
            f"## {r['scenario']} ({r['seeds']} simulated days)",
            "",
            "| | Fixed 60 s timer | Tuned fixed plan (Webster) | SignalMind adaptive |",
            "|---|---|---|---|",
            row("Mean wait per vehicle", lambda c: f"{c['mean_wait_s']:.1f} s"),
            row("95th percentile wait", lambda c: f"{c['p95_wait_s']:.1f} s"),
            row("Longest queue on one approach", lambda c: f"{c['max_queue']} vehicles"),
            row("Vehicles through per day", lambda c: f"{c['served']:,}"),
            row("Green shown to an empty road", lambda c: f"{c['idle_green_share']:.0%}"),
            row("Wait: morning / afternoon / evening / night", lambda c: " / ".join(f"{c['wait_by_period_s'][p]:.0f}" for p in periods) + " s"),
            "",
            f"Tuned plan greens: {plan}.",
            "",
            f"Mean wait cut by **{r['wait_reduction']:.0%}** against the fixed 60 s timer and "
            f"**{r['wait_reduction_vs_webster']:.0%}** against the tuned fixed plan.",
            "",
        ]
    (out_dir / "simulation.md").write_text("\n".join(lines))
