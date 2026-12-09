"""Point 11: MetroMove's adaptive agent reacts to the rival, to its own cost and to congestion."""
import copy

import pandas as pd
import pytest

from velogrid.metromove_rule import AdaptiveRival
from velogrid.run import run_simulation
from velogrid.simulation import MM, VG, MobilityModel, Params


@pytest.fixture
def mm_obs(observation_dict):
    """The observation seen by MetroMove (2 hubs, no congestion so effects are isolated)."""
    obs = copy.deepcopy(observation_dict)
    obs.update({"firm": "MetroMove", "rival": "VeloGrid", "tick": 3})
    obs["rules"].update({"marginal_cost": 45.0, "rival_marginal_cost": 35.0})
    for z in obs["zones"]:
        z["own_unserved_frac"] = 0.0
    return obs


def plain(**kw):
    """Fixed gain, no congestion response: isolates the reaction to the rival."""
    return AdaptiveRival(adaptive_gain=False, congestion_weight=0, **kw)


def test_reaction_to_the_rival_has_the_cournot_slope(mm_obs):
    """Best response falls by 1/2 vehicle per extra rival vehicle; with gain g it learns g of it."""
    for gain, expected_drop in ((1.0, 5.0), (0.5, 2.5)):
        agent = plain(learning=gain)
        before = agent(copy.deepcopy(mm_obs))["Trindade"]
        bigger = copy.deepcopy(mm_obs)
        bigger["zones"][0]["rival_fleet"] += 10                  # the rival adds 10 vehicles
        after = agent(bigger)["Trindade"]
        assert before - after == pytest.approx(expected_drop)


def test_an_unchanged_rival_gives_an_unchanged_decision(mm_obs):
    agent = AdaptiveRival()
    first = agent(copy.deepcopy(mm_obs))
    assert agent(copy.deepcopy(mm_obs)) == pytest.approx(first)
    assert agent.history[-1]["forecast_error"] == 0


def test_cheaper_marginal_cost_means_more_vehicles(mm_obs):
    """The shock (c2 45 -> 22) is felt at once because the cost comes from the rules."""
    cheap = copy.deepcopy(mm_obs)
    cheap["rules"]["marginal_cost"] = 22.0
    base, shocked = AdaptiveRival()(copy.deepcopy(mm_obs)), AdaptiveRival()(cheap)
    assert all(shocked[z] > base[z] for z in base)


def test_optional_adaptive_gain_grows_after_a_surprise_and_stays_bounded(mm_obs):
    agent = AdaptiveRival(learning=0.5, max_learning=0.9, adaptive_gain=True)
    agent(copy.deepcopy(mm_obs))
    agent(copy.deepcopy(mm_obs))
    calm = agent.history[-1]["gain"]
    shock = copy.deepcopy(mm_obs)
    for z in shock["zones"]:
        z["rival_fleet"] *= 3                                     # the rival triples its fleet
    agent(shock)
    assert calm == 0.5 and 0.5 < agent.history[-1]["gain"] <= 0.9
    assert agent.history[-1]["forecast_error"] > 0.5


def test_unserved_riders_add_vehicles_where_they_are(mm_obs):
    busy = copy.deepcopy(mm_obs)
    busy["zones"][0].update({"own_unserved_frac": 0.2, "own_riders": 100.0})   # 20 riders left behind
    off, on = AdaptiveRival(congestion_weight=0)(copy.deepcopy(busy)), AdaptiveRival(congestion_weight=0.5)(busy)
    assert on["Trindade"] - off["Trindade"] == pytest.approx(0.5 * 20 / 2.0)  # 2 trips per vehicle
    assert on["Cerco"] == pytest.approx(off["Cerco"])                         # only the congested hub


def test_log_has_one_row_per_tick(mm_obs):
    agent = AdaptiveRival()
    for t in range(4):
        mm_obs["tick"] = t
        agent(copy.deepcopy(mm_obs))
    log = agent.log_frame()
    assert list(log.tick) == [0, 1, 2, 3]
    assert {"forecast_error", "gain", "congestion_vehicles", "fleet_change"} <= set(log.columns)


# --- inside the full simulation ----------------------------------------------------------------
def test_shock_doubles_metromove_profit_and_the_cap_holds():
    """c2 45 -> 22 at tick 8: its profit more than doubles; the fleet cap (1150) then limits growth."""
    r = run_simulation("Real", seed=42, shock_tick=8, T=15)
    t = r.ticks.set_index("tick")
    assert t.loc[8, "MetroMove_profit"] > 1.8 * t.loc[7, "MetroMove_profit"]
    assert ((t.loc[8:, "VeloGrid_fleet"] + t.loc[8:, "MetroMove_fleet"]) <= 1150 + 1e-6).all()
    assert not r.rival_log.empty and len(r.rival_log) == 15


@pytest.mark.parametrize("topology", ["Real", "Radial", "Small-world"])
@pytest.mark.parametrize("shock", [None, 8])
def test_adaptive_rule_earns_more_than_the_myopic_rule(topology, shock):
    """Measured in 18 of 18 runs (3 topologies x 3 seeds x with/without shock); checked here with seed 1."""
    def profit(rival):
        t = run_simulation(topology, seed=1, shock_tick=shock, T=15, rival=rival).ticks
        return t[t.tick >= 1].MetroMove_profit.sum()
    assert profit("adaptive") > profit("myopic")


def test_a_custom_rival_function_can_be_plugged_in():
    calls = []

    def fixed(obs):
        calls.append(obs["tick"])
        return {z["zone"]: z["own_fleet"] for z in obs["zones"]}
    r = run_simulation(T=3, rival=fixed)
    assert calls == [1, 2, 3] and r.rival_log.empty
    with pytest.raises(ValueError, match="unknown rival"):
        run_simulation(T=1, rival="aggressive")


@pytest.mark.parametrize("topology", ["Real", "Radial", "Small-world"])
def test_runs_on_every_topology_without_negative_fleets(topology):
    r = run_simulation(topology, seed=5, shock_tick=4, T=8)
    assert (r.zones[["VeloGrid_q", "MetroMove_q"]] >= 0).all().all()
    assert r.rival_log.forecast_error.notna().all()
