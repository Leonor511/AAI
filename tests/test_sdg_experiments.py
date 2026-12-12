"""Part E (points 13-16): regulation and SDG experiments (sdg_experiments.py), no LLM."""
import pandas as pd
import pytest

from velogrid import audit
from velogrid.run import PERIPHERY_SCALE
from velogrid.metromove_rule import AdaptiveRival
from velogrid.sdg_experiments import (CentralFlooder, Guarded, GuardedBestResponse,
                                      assumption_sensitivity, demand_weight, enforce_threshold,
                                      equity_by_tick, equity_of, guardrail_effect, guardrail_sweep,
                                      regulator_view, run_rules, run_threshold, scope_sweep,
                                      stress_test, threshold_sweep)
from velogrid.simulation import VG, MobilityModel, Params
from velogrid.whatif import enforce_guardrail, equity, simulate


@pytest.fixture
def breach_obs():
    """VeloGrid's observation with the peripheral fleet cut as in run.py --breach."""
    m = MobilityModel("Real", Params(seed=42))
    for z in m.zones:
        if m.G.nodes[z]["network_position"] == "peripheral":
            m.q[VG][z] *= PERIPHERY_SCALE
    m.last_market = m.clear()
    return m.observation(VG)


def own(obs):
    return {z["zone"]: z["own_fleet"] for z in obs["zones"]}


def test_enforce_threshold_at_06_matches_the_project_guardrail(breach_obs):
    mine = enforce_threshold(breach_obs, own(breach_obs), 0.6)
    project = enforce_guardrail(breach_obs, own(breach_obs))
    assert mine == pytest.approx(project)


def test_enforce_threshold_reaches_06_in_one_tick(breach_obs):
    before = equity(breach_obs, simulate(breach_obs, own(breach_obs))["fleet"])["equity_ratio"]
    moved = enforce_threshold(breach_obs, own(breach_obs), 0.6)
    assert before < 0.6 <= equity(breach_obs, simulate(breach_obs, moved)["fleet"])["equity_ratio"]


@pytest.mark.parametrize("threshold", [0.7, 0.8])
def test_change_limit_caps_what_one_tick_can_repair(breach_obs, threshold):
    """Fleets can change at most 20% (+5) per hub per tick, so a strict threshold cannot be
    reached at once from a breach: the ratio improves but stays below the threshold."""
    before = equity(breach_obs, simulate(breach_obs, own(breach_obs))["fleet"])["equity_ratio"]
    moved = enforce_threshold(breach_obs, own(breach_obs), threshold)
    after = equity(breach_obs, simulate(breach_obs, moved)["fleet"])["equity_ratio"]
    assert before < 0.6 < after < threshold


def test_threshold_zero_switches_the_guardrail_off(breach_obs):
    alloc = own(breach_obs)
    assert enforce_threshold(breach_obs, alloc, 0.0) is alloc


def zones_table(rows):
    base = {"tick": 1, "VeloGrid_eff_price": 80.0, "MetroMove_eff_price": 80.0,
            "low_income_share": 0.2}
    return pd.DataFrame([{**base, **r} for r in rows])


def ticks_table(c_mm=45.0):
    return pd.DataFrame([{"tick": 1, "VeloGrid_cost": 35.0, "MetroMove_cost": c_mm}])


def test_regulator_view_flags_dominance_and_predation_in_central_hubs_only():
    zones = zones_table([
        # central hub: VeloGrid holds 80% and sells below its cost of 35 -> both alerts
        {"zone": "A", "network_position": "central", "a_v": 160, "VeloGrid_q": 80, "MetroMove_q": 20,
         "VeloGrid_eff_price": 30.0},
        # peripheral hub with the same numbers: dominance alert, but no predation check
        {"zone": "B", "network_position": "peripheral", "a_v": 120, "VeloGrid_q": 80, "MetroMove_q": 20,
         "VeloGrid_eff_price": 30.0},
        {"zone": "C", "network_position": "central", "a_v": 160, "VeloGrid_q": 50, "MetroMove_q": 50},
    ])
    row = regulator_view(ticks_table(), zones).iloc[0]
    assert row.dominance_alerts == 2 and set(row.alert_hubs.split(",")) == {"A", "B"}
    assert row.predatory_flags == 1 and row.predatory_firms == "VeloGrid"


def test_regulator_view_uses_the_shocked_cost():
    zones = zones_table([
        {"zone": "A", "network_position": "central", "a_v": 160, "VeloGrid_q": 20, "MetroMove_q": 80,
         "MetroMove_eff_price": 30.0},
        {"zone": "B", "network_position": "peripheral", "a_v": 120, "VeloGrid_q": 50, "MetroMove_q": 50},
    ])
    assert regulator_view(ticks_table(c_mm=45.0), zones).iloc[0].predatory_flags == 1
    assert regulator_view(ticks_table(c_mm=22.0), zones).iloc[0].predatory_flags == 0


def test_equity_by_tick_firm_and_city():
    zones = zones_table([
        {"zone": "A", "network_position": "central", "a_v": 100, "VeloGrid_q": 100, "MetroMove_q": 50},
        {"zone": "B", "network_position": "peripheral", "a_v": 100, "VeloGrid_q": 100, "MetroMove_q": 10},
    ])
    row = equity_by_tick(zones).iloc[0]
    assert row.equity_VeloGrid == pytest.approx(1.0)
    assert row.equity_MetroMove == pytest.approx(0.2) and row.breach_MetroMove
    assert row.equity_city == pytest.approx(110 / 150) and not row.breach_city


def test_equity_by_tick_matches_the_audit_on_a_real_run():
    m = MobilityModel("Real", Params(seed=42))
    m.run(2)
    _, zones = m.results()
    last = zones[zones.tick == 2]
    expected = audit.equity_ratio(dict(zip(last.zone, last.VeloGrid_q)), dict(zip(last.zone, last.a_v)),
                                  dict(zip(last.zone, last.network_position)))["equity_ratio"]
    assert equity_by_tick(zones).set_index("tick").loc[2, "equity_VeloGrid"] == pytest.approx(expected)


def test_guardrail_sweep_protects_the_periphery_in_a_breach():
    sweep = guardrail_sweep(topologies=("Real",), shocks=(8,), breaches=(True,), T=3)
    on, off = sweep[sweep.guardrail].iloc[0], sweep[~sweep.guardrail].iloc[0]
    assert on.equity_velogrid_min >= 0.6 > off.equity_velogrid_min
    assert on.guardrail_ticks >= 1 and on.guardrail_cost > 0
    assert off.guardrail_ticks == 0 and off.guardrail_cost == 0
    assert len(guardrail_effect(sweep)) == 1


def test_guarded_best_response_logs_cost_only_when_applied():
    _, firm = run_threshold("Real", 0.6, breach=True, T=3)
    log = pd.DataFrame(firm.log)
    assert log.guardrail_applied.iloc[0] and log.guardrail_cost.iloc[0] > 0
    assert (log.loc[~log.guardrail_applied, "guardrail_cost"] == 0).all()
    assert (log.loc[log.guardrail_applied, "equity_after"] >= 0.6 - 1e-9).all()


def test_threshold_sweep_reference_and_monotone_equity():
    df = threshold_sweep(topologies=("Real",), thresholds=(0.0, 0.6, 1.0), breaches=(True,), T=4)
    by = df.set_index("threshold")
    assert by.loc[0.0, "profit_change_pct"] == 0 and by.loc[0.0, "guardrail_ticks"] == 0
    assert by.loc[1.0, "equity_velogrid_mean"] > by.loc[0.0, "equity_velogrid_mean"]
    assert by.loc[1.0, "guardrail_ticks"] >= by.loc[0.6, "guardrail_ticks"]


def test_runs_are_reproducible():
    a = threshold_sweep(topologies=("Radial",), thresholds=(0.8,), breaches=(True,), T=3)
    b = threshold_sweep(topologies=("Radial",), thresholds=(0.8,), breaches=(True,), T=3)
    pd.testing.assert_frame_equal(a, b)


def test_guarded_best_response_is_a_valid_decision_function(breach_obs):
    alloc = GuardedBestResponse(0.6)(breach_obs)
    assert set(alloc) == {z["zone"] for z in breach_obs["zones"]} and min(alloc.values()) >= 0


# --- improvements: demand measures, stress test, assumptions, guardrail for both firms ---------
def test_demand_weights():
    assert demand_weight(100, 0.3, "a_v") == 100
    assert demand_weight(100, 0.3, "low_income") == pytest.approx(30)
    assert demand_weight(100, 0.3, "blend") == pytest.approx(130)
    with pytest.raises(ValueError):
        demand_weight(100, 0.3, "population")


def test_low_income_demand_lowers_the_ratio_when_the_periphery_is_poorer():
    zones = zones_table([
        {"zone": "A", "network_position": "central", "a_v": 100, "low_income_share": 0.1,
         "VeloGrid_q": 100, "MetroMove_q": 50},
        {"zone": "B", "network_position": "peripheral", "a_v": 100, "low_income_share": 0.4,
         "VeloGrid_q": 100, "MetroMove_q": 50},
    ])
    assert equity_by_tick(zones, demand="a_v").iloc[0].equity_VeloGrid == pytest.approx(1.0)
    assert equity_by_tick(zones, demand="low_income").iloc[0].equity_VeloGrid == pytest.approx(0.25)


def test_enforce_threshold_with_low_income_demand(breach_obs):
    moved = enforce_threshold(breach_obs, own(breach_obs), 0.3, "low_income")
    before = equity_of(breach_obs, simulate(breach_obs, own(breach_obs))["fleet"], "low_income")
    after = equity_of(breach_obs, simulate(breach_obs, moved)["fleet"], "low_income")
    assert after > before


def test_guardrail_works_for_metromove():
    m = MobilityModel("Real", Params(seed=42))
    m.run(2)
    obs = m.observation("MetroMove")
    rival = Guarded(AdaptiveRival(), 1.0)
    rival(obs)
    row = rival.log[-1]
    assert row["firm"] == "MetroMove" and row["guardrail_applied"]
    assert row["equity_after"] > row["equity_before"]


def test_central_flooder_targets_the_most_central_hubs(breach_obs):
    plan = CentralFlooder(k=1)(breach_obs)
    top = max(breach_obs["zones"], key=lambda z: z["betweenness"])
    assert plan[top["zone"]] == pytest.approx(top["own_fleet"] * 1.25 + 10)


def test_regulator_catches_flooding_but_not_the_best_response():
    flood = run_rules("Real", CentralFlooder(k=2), shock_tick=None, T=6)
    calm = run_rules("Real", GuardedBestResponse(0.0), shock_tick=None, T=6)
    reg_flood = regulator_view(*flood.results())
    reg_calm = regulator_view(*calm.results())
    assert reg_flood.dominance_alerts.max() >= 1
    assert reg_calm.dominance_alerts.sum() == 0 and reg_calm.predatory_flags.sum() == 0


def test_stress_test_reference_row():
    df = stress_test(topologies=("Real",), ks=(0, 2), shocks=(None,), thresholds=(0.0,), T=6)
    ref = df[df.k == 0].iloc[0]
    assert ref.profit_change_pct == 0 and ref.ticks_with_dominance == 0
    assert df[df.k == 2].iloc[0].ticks_with_dominance > 0


def test_stricter_assumptions_flag_less():
    df = assumption_sensitivity(topologies=("Real",), ks=(2,), T=8)
    dom = df[df.assumption == "dominance_share"].set_index("value").alerts
    assert dom.loc[0.6] >= dom.loc[0.7] >= dom.loc[0.8]
    pred = df[df.assumption == "predatory_share"].set_index("value").alerts
    assert pred.loc[0.4] >= pred.loc[0.5] >= pred.loc[0.6]


def test_scope_sweep_reference_and_metromove_guardrail():
    df = scope_sweep(topologies=("Real",), demands=("low_income",), T=4)
    by = df.set_index("scope")
    assert by.loc["none", "profit_change_pct"] == 0
    assert by.loc["none", "guardrail_ticks_velogrid"] == 0 == by.loc["none", "guardrail_ticks_metromove"]
    assert by.loc["VeloGrid", "guardrail_ticks_metromove"] == 0
    assert by.loc["both", "guardrail_ticks_metromove"] > 0
