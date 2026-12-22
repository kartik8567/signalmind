from signalmind.config import SignalTiming
from signalmind.control import AdaptiveController, FixedTimeController

T = SignalTiming()
EMPTY = {"north": 0.0, "east": 0.0, "south": 0.0, "west": 0.0}


def test_fixed_always_gives_the_same_green():
    c = FixedTimeController(T)
    assert c.next_green("north", {**EMPTY, "north": 40}, 0) == T.fixed_green_s
    assert c.next_green("east", EMPTY, 10) == T.fixed_green_s


def test_adaptive_skips_an_empty_road():
    assert AdaptiveController(T).next_green("north", EMPTY, 0) == 0.0


def test_adaptive_green_grows_with_the_queue_and_stays_within_limits():
    c = AdaptiveController(T)
    small = c.next_green("north", {**EMPTY, "north": 3}, 0)
    big = c.next_green("north", {**EMPTY, "north": 30}, 0)
    huge = c.next_green("north", {**EMPTY, "north": 500}, 0)
    assert T.min_green_s <= small < big <= T.max_green_s
    assert huge == T.max_green_s


def test_adaptive_clears_the_queue_it_sees():
    c = AdaptiveController(T)
    q = 30.0
    g = c.next_green("north", {**EMPTY, "north": q}, 0)
    # with no learned arrivals, green covers start-up loss plus the queue at saturation flow
    assert g == T.startup_lost_s + q / T.discharge_pcu_s


def test_adaptive_learns_arrival_rate_and_adds_green_for_it():
    c = AdaptiveController(T)
    c.observe_green_end("north", 0.0, now_s=100.0)
    # 60 s of red later the queue is 12 PCU: 0.2 PCU/s arriving
    g = c.next_green("north", {**EMPTY, "north": 12.0}, now_s=160.0)
    assert abs(c.rate_pcu_s["north"] - 0.2) < 1e-9
    no_rate = T.startup_lost_s + 12.0 / T.discharge_pcu_s
    assert g > no_rate


def test_webster_plan_gives_more_green_to_busier_approaches():
    from signalmind.control import WebsterFixedController
    from signalmind.sim import DemandProfile

    c = WebsterFixedController.from_demand(DemandProfile(), T)
    g = c.greens_s
    assert g["north"] > g["east"] and g["south"] > g["west"]
    assert all(T.min_green_s <= v <= 180 for v in g.values())
    assert c.next_green("north", EMPTY, 0) == g["north"]
