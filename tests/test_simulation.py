import pytest

from signalmind.config import APPROACHES
from signalmind.control import AdaptiveController, FixedTimeController
from signalmind.sim import DemandProfile, Intersection
from signalmind.sim.compare import compare
from signalmind.sim.demand import SPLITS, load_hourly_shape, period_of


def test_demand_shape_and_splits_are_well_formed():
    shape = load_hourly_shape()
    assert len(shape) == 24 and max(shape) == pytest.approx(1.0) and min(shape) > 0
    for split in SPLITS.values():
        assert sum(split.values()) == pytest.approx(1.0)
        assert set(split) == set(APPROACHES)


def test_morning_and_evening_peaks_are_on_opposite_sides():
    d = DemandProfile()
    morning, evening = 8 * 3600, 18 * 3600
    assert d.vehicles_per_second(morning, "north") > d.vehicles_per_second(morning, "south")
    assert d.vehicles_per_second(evening, "south") > d.vehicles_per_second(evening, "north")
    assert period_of(13) == "afternoon"


def test_every_vehicle_is_accounted_for():
    sim = Intersection(seed=3)
    r = sim.run(AdaptiveController(), start_s=7 * 3600, end_s=8 * 3600)
    assert r.arrived > 0
    assert r.arrived == r.served + r.left_in_queue
    assert all(w >= 1 for w in r.waits_s)


def test_same_seed_same_result():
    a = Intersection(seed=11).run(FixedTimeController(), 0, 1800)
    b = Intersection(seed=11).run(FixedTimeController(), 0, 1800)
    assert a.waits_s == b.waits_s


def test_adaptive_beats_fixed_in_the_morning_rush():
    window = (7 * 3600, 9 * 3600)
    fixed = Intersection(seed=1).run(FixedTimeController(), *window)
    smart = Intersection(seed=1).run(AdaptiveController(), *window)
    assert smart.mean_wait_s < fixed.mean_wait_s * 0.8
    assert max(smart.max_queue.values()) < max(fixed.max_queue.values())


def test_adaptive_is_no_worse_when_traffic_is_even():
    d = DemandProfile().balanced()
    window = (13 * 3600, 14 * 3600)
    fixed = Intersection(demand=d, seed=2).run(FixedTimeController(), *window)
    smart = Intersection(demand=d, seed=2).run(AdaptiveController(), *window)
    assert smart.mean_wait_s <= fixed.mean_wait_s


def test_compare_summary_reports_a_reduction():
    s = compare(DemandProfile(), seeds=[0], scenario="test").summary()
    assert 0 < s["wait_reduction"] < 1
    assert len(s["fixed"]["wait_by_hour_s"]) == 24
