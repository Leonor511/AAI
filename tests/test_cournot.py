"""Point 9: Cournot reproduces the class values."""
import pytest

from velogrid.market import apply_fleet_cap, best_response, cournot_with_rules, cournot_zone
from velogrid.tools import cournot_network

from conftest import A, B, C1, C2


def test_class_equilibrium():
    q1, q2 = cournot_zone(A, A, B, C1, C2)
    assert q1 == pytest.approx(766.67, abs=0.01)
    assert q2 == pytest.approx(566.67, abs=0.01)


def test_shock_equilibrium():
    # Shock: subsidy to MetroMove, c2 goes from 45 to 22.
    q1, q2 = cournot_zone(A, A, B, C1, 22.0)
    assert q1 == pytest.approx(613.33, abs=0.01)
    assert q2 == pytest.approx(873.33, abs=0.01)


def test_ten_zones_add_up_to_class_case():
    # 10 equal zones with b = 0.5 add up to the class market.
    q1, q2 = cournot_zone(A, A, 0.5, C1, C2)
    assert 10 * q1 == pytest.approx(766.67, abs=0.01)
    assert 10 * q2 == pytest.approx(566.67, abs=0.01)


def test_equilibrium_is_mutual_best_response():
    # Definition of equilibrium: no firm wants to change on its own.
    q1, q2 = cournot_zone(A, A, B, C1, C2)
    assert best_response(A, C1, B, q2) == pytest.approx(q1)
    assert best_response(A, C2, B, q1) == pytest.approx(q2)


def test_firm_exits_when_too_costly():
    q1, q2 = cournot_zone(A, A, B, C1, 130.0)
    assert q2 == 0.0 and q1 == pytest.approx((A - C1) / (2 * B))


def test_discount_cliff_class_case():
    # 766.67 > 750: VeloGrid pays the 15% discount and would earn more with 750.
    r = cournot_with_rules(A, B, C1, C2)
    assert not r["cap_binding"]
    assert r["discount_on_1"] and not r["discount_on_2"]
    assert r["effective_price_1"] == pytest.approx(r["price_1"] * 0.85)
    assert r["profit_1_at_threshold"] > r["profit_1"]


def test_fleet_cap_in_shock():
    r = cournot_with_rules(A, B, C1, 22.0, fleet_cap=1150)
    assert r["cap_binding"]
    assert r["total_fleet"] == pytest.approx(1150)
    # Proportional reduction: keeps the equilibrium q1/q2 ratio.
    assert r["q1"] / r["q2"] == pytest.approx(613.33 / 873.33, rel=1e-3)


def test_apply_fleet_cap_same_as_simulation():
    out, binding = apply_fleet_cap({"VeloGrid": {"A": 900.0}, "MetroMove": {"A": 600.0}}, 1200)
    assert binding
    assert out["VeloGrid"]["A"] + out["MetroMove"]["A"] == pytest.approx(1200)


def test_network_solver_ten_equal_hubs():
    r = cournot_network({f"Z{i}": 140.0 for i in range(10)}, b=0.5, c1=C1, c2=C2)
    assert r["total_fleet"]["VeloGrid"] == pytest.approx(766.67, abs=0.05)
    assert r["total_fleet"]["MetroMove"] == pytest.approx(566.67, abs=0.05)
    assert r["discount_on"] == {"VeloGrid": True, "MetroMove": False}
    assert not r["fleet_cap_binding"]
