"""The CrewAI @tools give the same as the pure functions and are deterministic."""
import pytest
from crewai.tools import BaseTool

from velogrid import tools


def test_all_tools_are_crewai_tools_with_docstring():
    for t in tools.ALL_TOOLS:
        assert isinstance(t, BaseTool)
        assert len(t.description) > 50  # the LLM needs the description


def test_cournot_tool_class_case():
    r = tools.cournot_hub_solver.run(a_v=140, b=0.05, c1=35, c2=45)
    assert r["nash_fleet"] == {"VeloGrid": 766.67, "MetroMove": 566.67}
    assert r["discount_on"]["VeloGrid"] is True
    assert r["profit_if_fleet_at_discount_threshold"]["VeloGrid"] > r["profit"]["VeloGrid"]


def test_cournot_tool_shock_case():
    r = tools.cournot_hub_solver.run(a_v=140, b=0.05, c1=35, c2=22, fleet_cap=1150)
    assert r["nash_fleet"] == {"VeloGrid": 613.33, "MetroMove": 873.33}
    assert r["fleet_cap_binding"] and r["total_fleet"] == pytest.approx(1150)


def test_other_tools_run():
    assert tools.hhi_by_hub.run(fleets={"Trindade": [50, 50]})["hubs"]["Trindade"]["hhi"] == 5000
    r = tools.sdg_equity_ratio.run(fleet={"A": 100, "B": 20}, demand={"A": 150, "B": 120},
                                   position={"A": "central", "B": "peripheral"})
    assert r["guardrail_triggered"] is True
    z = [{"zone": "Trindade", "network_position": "central",
          "fleet": {"VeloGrid": 200, "MetroMove": 50},
          "effective_price": {"VeloGrid": 30, "MetroMove": 30}}]
    assert tools.predatory_pricing_detector.run(zones=z)["predatory"] is True


def test_tools_are_deterministic():
    a_by_hub = {"Trindade": 175.96, "Cerco": 118.0, "Foz": 140.0}
    first = tools.cournot_network(a_by_hub)
    assert all(tools.cournot_network(a_by_hub) == first for _ in range(5))
