"""Regulator tools: predatory pricing and equity ratio (SDG)."""
import pytest

from velogrid.audit import equity_ratio, predatory_pricing_check

COST = {"VeloGrid": 35.0, "MetroMove": 45.0}


def zone(name, position, q_vg, q_mm, p_vg, p_mm):
    return {"zone": name, "network_position": position,
            "fleet": {"VeloGrid": q_vg, "MetroMove": q_mm},
            "effective_price": {"VeloGrid": p_vg, "MetroMove": p_mm}}


def test_no_predation_at_normal_prices():
    r = predatory_pricing_check([zone("Trindade", "central", 70, 70, 100, 100)], COST)
    assert not r["predatory"] and r["central_hubs_checked"] == ["Trindade"]


def test_dominant_firm_below_cost_is_flagged():
    # VeloGrid floods Trindade: price 30 < cost 35 and it holds 80% of the fleet.
    r = predatory_pricing_check([zone("Trindade", "central", 200, 50, 30, 30)], COST)
    assert r["predatory"]
    assert [(f["zone"], f["firm"]) for f in r["flags"]] == [("Trindade", "VeloGrid")]
    # MetroMove also sells below cost, but it is the victim (20% of the fleet).


def test_peripheral_hubs_are_ignored():
    r = predatory_pricing_check([zone("Cerco", "peripheral", 200, 50, 30, 30)], COST)
    assert not r["predatory"] and r["central_hubs_checked"] == []


def test_equity_ratio_equal_service_is_one():
    r = equity_ratio({"A": 100, "B": 50}, {"A": 160, "B": 80}, {"A": "central", "B": "peripheral"})
    assert r["equity_ratio"] == pytest.approx(1.0)
    assert not r["guardrail_triggered"] and r["vehicles_to_move_to_periphery"] == 0


def test_equity_guardrail_and_vehicles_to_move():
    fleet = {"A": 100.0, "B": 20.0}
    demand = {"A": 150.0, "B": 120.0}
    pos = {"A": "central", "B": "peripheral"}
    r = equity_ratio(fleet, demand, pos)
    assert r["equity_ratio"] == pytest.approx(0.25)
    assert r["guardrail_triggered"]
    # After moving x vehicles the ratio is exactly at the 0.6 threshold.
    x = r["vehicles_to_move_to_periphery"]
    after = equity_ratio({"A": 100 - x, "B": 20 + x}, demand, pos)
    assert after["equity_ratio"] == pytest.approx(0.6)
    assert sum(fleet.values()) == pytest.approx(100 - x + 20 + x)  # same total fleet


def test_equity_needs_both_groups():
    with pytest.raises(ValueError):
        equity_ratio({"A": 1}, {"A": 1}, {"A": "central"})
