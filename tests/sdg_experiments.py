"""Part E (points 13-16): regulation and SDG experiments, without any LLM.

The Regulator's functions (audit.py), the SDG metric and the guardrail (whatif.py, team.py)
already exist. This module does NOT change them; it uses them to answer the questions the
report and the presentation need:

  1. What does the Regulator see over a whole run?             regulator_view()
     HHI per hub, dominance alerts (> 70% of a hub) and predatory pricing in central hubs,
     for BOTH firms and every tick (the team only audits VeloGrid's plan, one tick at a time).
  2. How fair is the service, firm by firm and for the city?   equity_by_tick()
     Equity ratio of VeloGrid, of MetroMove and of both fleets, with three demand measures
     (DEMAND_MODES): a_v as in the project, low-income demand, and a blend.
  3. What does the guardrail change, and at what cost?         guardrail_sweep()
     Guardrail on/off x normal start/breach x topologies x shock, with the baseline team
     (the same pipeline as the LLM team, so the same Python guardrail).
  4. How strict should the threshold be?                       threshold_sweep()
  5. Does the Regulator catch an aggressive firm?              stress_test(), assumption_sensitivity()
     CentralFlooder floods the most central hubs; the 70% and 50% assumptions are varied.
  6. Should the rule apply to both firms?                      scope_sweep()
     Guardrail for nobody / VeloGrid only / both firms, with each demand measure.

Everything is deterministic for a given seed and runs in seconds or minutes.

    from velogrid.sdg_experiments import guardrail_sweep, threshold_sweep, stress_test
    table = guardrail_sweep()
"""
from __future__ import annotations

import itertools
from dataclasses import replace

import pandas as pd

from . import audit, whatif
from .baseline_team import best_response_allocation
from .metromove_rule import AdaptiveRival
from .run import PERIPHERY_SCALE, run_simulation
from .schemas import MarketObservation
from .simulation import FIRMS, MM, VG, MobilityModel, Params

TOPOLOGIES = ("Real", "Radial", "Small-world")
THRESHOLDS = (0.0, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)
# Demand used in the equity ratio:
#   a_v         potential demand of the hub (the project's metric, audit.py)
#   low_income  a_v x low_income_share: demand of low-income riders (SDG 10.2)
#   blend       a_v x (1 + low_income_share): every rider counts, low-income ones twice
DEMAND_MODES = ("a_v", "low_income", "blend")


def demand_weight(a_v: float, low_income_share: float, mode: str = "a_v") -> float:
    if mode == "a_v":
        return a_v
    if mode == "low_income":
        return a_v * low_income_share
    if mode == "blend":
        return a_v * (1 + low_income_share)
    raise ValueError(f"unknown demand mode {mode!r}: use one of {DEMAND_MODES}")


def obs_demand(obs: dict, mode: str = "a_v") -> dict[str, float]:
    """Demand per hub from an observation dict."""
    return {z["zone"]: demand_weight(z["a_v"], z["low_income_share"], mode) for z in obs["zones"]}


# ---------------------------------------------------------------------------
# 1. The Regulator's view of a whole run (both firms, every tick)
# ---------------------------------------------------------------------------
def regulator_view(ticks: pd.DataFrame, zones: pd.DataFrame,
                   dominance_share: float = audit.DOMINANCE_SHARE,
                   predatory_share: float = 0.5) -> pd.DataFrame:
    """One row per tick with what the Municipal Regulator would report for the MARKET.

    Uses audit.hhi_by_hub and audit.predatory_pricing_check unchanged, on the simulation's
    own results (model.results()). Marginal costs come from the tick table, so the shock
    (MetroMove 45 -> 22) is taken into account.
    """
    rows = []
    for tick, zt in zones.groupby("tick", sort=True):
        tick_row = ticks.loc[ticks.tick == tick].iloc[0]
        cost = {f: float(tick_row[f"{f}_cost"]) for f in FIRMS}
        hhi = audit.hhi_by_hub({r.zone: [r.VeloGrid_q, r.MetroMove_q] for r in zt.itertuples()},
                               dominance_share)
        pred = audit.predatory_pricing_check(
            [{"zone": r.zone, "network_position": r.network_position,
              "fleet": {VG: r.VeloGrid_q, MM: r.MetroMove_q},
              "effective_price": {VG: r.VeloGrid_eff_price, MM: r.MetroMove_eff_price}}
             for r in zt.itertuples()], cost, predatory_share)
        rows.append({
            "tick": tick,
            "mean_hhi": hhi["mean_hhi"],
            "max_hhi": max(h["hhi"] for h in hhi["hubs"].values() if h["hhi"] is not None),
            "dominance_alerts": len(hhi["alert_hubs"]),
            "alert_hubs": ",".join(hhi["alert_hubs"]),
            "predatory_flags": len(pred["flags"]),
            "predatory_firms": ",".join(sorted({f["firm"] for f in pred["flags"]})),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. SDG metric for each firm and for the city
# ---------------------------------------------------------------------------
def equity_by_tick(zones: pd.DataFrame, threshold: float = audit.EQUITY_THRESHOLD,
                   demand: str = "a_v") -> pd.DataFrame:
    """Peripheral access equity ratio per tick (point 15).

    VeloGrid's ratio is the one the guardrail protects. MetroMove's and the city's (both
    fleets together) show whether the periphery is served by the MARKET, which is what a
    municipal regulator really cares about. `demand` is one of DEMAND_MODES ("a_v" is the
    project's metric, as in audit.py).
    """
    rows = []
    for tick, zt in zones.groupby("tick", sort=True):
        weights = {r.zone: demand_weight(r.a_v, r.low_income_share, demand) for r in zt.itertuples()}
        position = dict(zip(zt.zone, zt.network_position))
        fleets = {VG: dict(zip(zt.zone, zt.VeloGrid_q)), MM: dict(zip(zt.zone, zt.MetroMove_q))}
        fleets["city"] = {z: fleets[VG][z] + fleets[MM][z] for z in weights}
        row = {"tick": tick}
        for name, fleet in fleets.items():
            eq = audit.equity_ratio(fleet, weights, position, threshold)
            row[f"equity_{name}"] = eq["equity_ratio"]
            row[f"breach_{name}"] = eq["guardrail_triggered"]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Guardrail on / off with the real agentic pipeline (baseline team)
# ---------------------------------------------------------------------------
def summarise(ticks: pd.DataFrame, zones: pd.DataFrame, agent_log: pd.DataFrame | None = None,
              threshold: float = audit.EQUITY_THRESHOLD, demand: str = "a_v") -> dict:
    """One row of indicators for a whole run (tick 0, the starting state, is left out)."""
    t = ticks[ticks.tick > 0]
    eq = equity_by_tick(zones[zones.tick > 0], threshold, demand)
    reg = regulator_view(t, zones[zones.tick > 0])
    out = {
        "velogrid_profit": t.VeloGrid_profit.sum(),
        "metromove_profit": t.MetroMove_profit.sum(),
        "consumer_surplus": t.consumer_surplus.sum(),
        "velogrid_unserved": t.VeloGrid_unserved_share.mean(),
        "equity_velogrid_mean": eq.equity_VeloGrid.mean(),
        "equity_velogrid_min": eq.equity_VeloGrid.min(),
        "equity_velogrid_final": eq.equity_VeloGrid.iloc[-1],
        "equity_metromove_mean": eq.equity_MetroMove.mean(),
        "equity_city_mean": eq.equity_city.mean(),
        "ticks_velogrid_below": int(eq.breach_VeloGrid.sum()),
        "ticks_city_below": int(eq.breach_city.sum()),
        "dominance_alerts": int(reg.dominance_alerts.sum()),
        "predatory_flags": int(reg.predatory_flags.sum()),
    }
    if agent_log is not None and len(agent_log):
        out.update(guardrail_ticks=int(agent_log.guardrail_applied.sum()),
                   guardrail_cost=float(agent_log.guardrail_profit_cost.sum()))
    return out


def guardrail_sweep(topologies=TOPOLOGIES, seeds=(42,), shocks=(None, 8),
                    breaches=(False, True), guardrails=(True, False), T: int = 15) -> pd.DataFrame:
    """Full factorial of runs with the baseline team (no LLM). One row per run."""
    rows = []
    for topo, seed, shock, breach, guard in itertools.product(topologies, seeds, shocks,
                                                               breaches, guardrails):
        r = run_simulation(topo, seed, shock, guard, "baseline", T, breach=breach)
        rows.append({"topology": topo, "seed": seed, "shock": shock is not None,
                     "breach": breach, "guardrail": guard,
                     **summarise(r.ticks, r.zones, r.agent_log)})
    return pd.DataFrame(rows)


def guardrail_effect(sweep: pd.DataFrame) -> pd.DataFrame:
    """Guardrail ON minus guardrail OFF for each scenario (the price of the SDG protection)."""
    keys = ["topology", "seed", "shock", "breach"]
    on = sweep[sweep.guardrail].set_index(keys)
    off = sweep[~sweep.guardrail].set_index(keys)
    cols = ["velogrid_profit", "metromove_profit", "consumer_surplus", "equity_velogrid_mean",
            "equity_velogrid_min", "equity_city_mean", "ticks_velogrid_below"]
    diff = (on[cols] - off[cols]).add_prefix("delta_")
    diff["profit_change_pct"] = 100 * diff.delta_velogrid_profit / off.velogrid_profit
    return diff.reset_index()


# ---------------------------------------------------------------------------
# 4. A guardrail with any threshold, any demand measure, for any firm
# ---------------------------------------------------------------------------
def enforce_threshold(obs: dict, allocation: dict, threshold: float, demand: str = "a_v") -> dict:
    """Same steps as whatif.enforce_guardrail, with any threshold and demand measure
    (whatif uses 0.6 and a_v, and is left unchanged).

    1. simulate the fleet the simulation would really apply;
    2. if the equity ratio is below `threshold`, take audit's vehicles_to_move_to_periphery
       from the central hubs (proportionally) and give them to the peripheral hubs
       (proportionally to their fleet);
    3. if the change limit blocks the periphery, cut the centre 3% more until the ratio passes.
    The change limit (20% + 5 vehicles per hub per tick) still applies, so from a deep breach
    a strict threshold is reached over several ticks, not at once.
    With threshold = 0.6 and demand = "a_v" it gives the same result as whatif.enforce_guardrail
    (tested). It works for either firm: whatif.simulate reads the observation's own firm.
    """
    if threshold <= 0:
        return allocation
    weights = obs_demand(obs, demand)
    position = {z["zone"]: z["network_position"] for z in obs["zones"]}

    def check(fleet):
        return audit.equity_ratio(fleet, weights, position, threshold)

    fleet = whatif.simulate(obs, allocation)["fleet"]
    result = check(fleet)
    if not result["guardrail_triggered"]:
        return allocation
    x = result["vehicles_to_move_to_periphery"]
    central = sum(fleet[z] for z in result["central_zones"])
    periphery = sum(fleet[z] for z in result["peripheral_zones"])
    n = len(result["peripheral_zones"])
    moved = {z: q * (1 - x / central) if z in result["central_zones"]
             else q + (x * q / periphery if periphery else x / n)
             for z, q in fleet.items()}
    for _ in range(50):
        if not check(whatif.simulate(obs, moved)["fleet"])["guardrail_triggered"]:
            break
        moved = {z: q * 0.97 if z in result["central_zones"] else q for z, q in moved.items()}
    return moved


def equity_of(obs: dict, fleet: dict, demand: str = "a_v") -> float:
    position = {z["zone"]: z["network_position"] for z in obs["zones"]}
    return audit.equity_ratio(fleet, obs_demand(obs, demand), position)["equity_ratio"]


class Guarded:
    """Wraps any decision rule (obs -> {hub: fleet}) with the equity guardrail.

    threshold 0 switches the guardrail off. Logs, per tick, the ratio before/after and the
    expected profit given up, computed with whatif.simulate like the agentic loop does.
    Create ONE instance per run (the wrapped rule may have state, e.g. AdaptiveRival).
    """

    def __init__(self, rule, threshold: float = audit.EQUITY_THRESHOLD, demand: str = "a_v"):
        self.rule, self.threshold, self.demand = rule, threshold, demand
        self.log: list[dict] = []

    def plan(self, obs: dict) -> dict[str, float]:
        return self.rule(obs)

    def __call__(self, obs: dict) -> dict[str, float]:
        plan = self.plan(obs)
        final = enforce_threshold(obs, plan, self.threshold, self.demand)
        before, after = whatif.simulate(obs, plan), whatif.simulate(obs, final)
        applied = final is not plan
        ratio_after = equity_of(obs, after["fleet"], self.demand)
        self.log.append({
            "tick": obs["tick"], "firm": obs["firm"], "threshold": self.threshold,
            "demand": self.demand, "guardrail_applied": applied,
            "equity_before": equity_of(obs, before["fleet"], self.demand),
            "equity_after": ratio_after,
            "threshold_met": ratio_after >= self.threshold - 1e-9,
            "guardrail_cost": max(0.0, before["profit"] - after["profit"]) if applied else 0.0})
        return final

    def log_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.log)


class GuardedBestResponse(Guarded):
    """VeloGrid without LLM: the baseline team's myopic best response + the guardrail."""

    def __init__(self, threshold: float = audit.EQUITY_THRESHOLD, demand: str = "a_v"):
        super().__init__(None, threshold, demand)

    def plan(self, obs: dict) -> dict[str, float]:
        return best_response_allocation(MarketObservation.model_validate(obs))


class CentralFlooder:
    """Stress-test rule for VeloGrid: floods the `k` hubs with the highest betweenness
    (growing `growth` + `step` vehicles per tick, the most the change limit allows) and plays
    the myopic best response everywhere else. It is the behaviour the Regulator exists to
    catch: crowding the rival out of the transfer hubs."""

    def __init__(self, k: int = 2, growth: float = 0.25, step: float = 10.0):
        self.k, self.growth, self.step = k, growth, step

    def __call__(self, obs: dict) -> dict[str, float]:
        best = best_response_allocation(MarketObservation.model_validate(obs))
        targets = {z["zone"] for z in sorted(obs["zones"], key=lambda z: -z["betweenness"])[:self.k]}
        return {z["zone"]: z["own_fleet"] * (1 + self.growth) + self.step if z["zone"] in targets
                else best[z["zone"]] for z in obs["zones"]}


def run_rules(topology: str, vg_rule, mm_rule=None, seed: int = 42, shock_tick: int | None = 8,
              breach: bool = False, T: int = 15) -> MobilityModel:
    """One run with any two decision rules (MetroMove defaults to the AdaptiveRival).
    breach=True starts with VeloGrid's peripheral fleet cut as in run.py (--breach)."""
    p = replace(Params(), seed=seed, shock_tick=shock_tick, T=T)
    mm_rule = mm_rule if mm_rule is not None else AdaptiveRival(p.gamma)
    model = MobilityModel(topology, p, decide={VG: vg_rule, MM: mm_rule})
    if breach:
        for z in model.zones:
            if model.G.nodes[z]["network_position"] == "peripheral":
                model.q[VG][z] *= PERIPHERY_SCALE
        model.last_market = model.clear()
    model.run(T)
    return model


def run_threshold(topology: str = "Real", threshold: float = audit.EQUITY_THRESHOLD,
                  seed: int = 42, shock_tick: int | None = 8, breach: bool = False,
                  T: int = 15, demand: str = "a_v") -> tuple[MobilityModel, GuardedBestResponse]:
    """GuardedBestResponse (VeloGrid) against the AdaptiveRival (MetroMove)."""
    firm = GuardedBestResponse(threshold, demand)
    return run_rules(topology, firm, None, seed, shock_tick, breach, T), firm


# ---------------------------------------------------------------------------
# 5. Experiments
# ---------------------------------------------------------------------------
def _relative(df: pd.DataFrame, keys: list[str], ref_col: str, ref_value, col: str = "velogrid_profit",
              out: str = "profit_change_pct") -> pd.DataFrame:
    """Add `out` = % change of `col` against the row with ref_col == ref_value (same keys)."""
    ref = df[df[ref_col] == ref_value].set_index(keys)[col]
    base = df.set_index(keys).index.map(ref)
    df[out] = 100 * (df[col] - base) / base
    return df


def threshold_sweep(topologies=TOPOLOGIES, thresholds=THRESHOLDS, seeds=(42,),
                    shock_tick: int | None = 8, breaches=(False, True), T: int = 15,
                    demand: str = "a_v") -> pd.DataFrame:
    """Profit and equity for each threshold. threshold 0 = no guardrail (the reference)."""
    rows = []
    for topo, seed, breach, thr in itertools.product(topologies, seeds, breaches, thresholds):
        model, firm = run_threshold(topo, thr, seed, shock_tick, breach, T, demand)
        ticks, zones = model.results()
        log = firm.log_frame()
        rows.append({"topology": topo, "seed": seed, "breach": breach, "threshold": thr,
                     "demand": demand, "guardrail_ticks": int(log.guardrail_applied.sum()),
                     "guardrail_cost": float(log.guardrail_cost.sum()),
                     **summarise(ticks, zones, demand=demand)})
    return _relative(pd.DataFrame(rows), ["topology", "seed", "breach"], "threshold", 0.0)


def stress_test(topologies=TOPOLOGIES, ks=(0, 1, 2, 3), seeds=(42,), shocks=(None, 8),
                thresholds=(0.0, 0.6), T: int = 15) -> pd.DataFrame:
    """VeloGrid floods its k most central hubs (k = 0: plain best response, the reference),
    with and without the equity guardrail. One row per run, with the Regulator's alerts."""
    rows = []
    for topo, k, seed, shock, thr in itertools.product(topologies, ks, seeds, shocks, thresholds):
        rule = GuardedBestResponse(thr) if k == 0 else Guarded(CentralFlooder(k), thr)
        model = run_rules(topo, rule, None, seed, shock)
        ticks, zones = model.results()
        reg = regulator_view(ticks[ticks.tick > 0], zones[zones.tick > 0])
        alerts = reg[reg.dominance_alerts > 0]
        log = rule.log_frame()
        rows.append({"topology": topo, "k": k, "seed": seed, "shock": shock is not None,
                     "threshold": thr, "guardrail_ticks": int(log.guardrail_applied.sum()),
                     "guardrail_cost": float(log.guardrail_cost.sum()),
                     "first_dominance_tick": int(alerts.tick.min()) if len(alerts) else None,
                     "ticks_with_dominance": int((reg.dominance_alerts > 0).sum()),
                     "ticks_with_predation": int((reg.predatory_flags > 0).sum()),
                     "velogrid_hhi_mean": reg.mean_hhi.mean(),
                     **summarise(ticks, zones)})
    df = pd.DataFrame(rows)
    return _relative(df, ["topology", "seed", "shock", "threshold"], "k", 0,
                     "metromove_profit", "metromove_change_pct").pipe(
        _relative, ["topology", "seed", "shock", "threshold"], "k", 0)


def assumption_sensitivity(topologies=TOPOLOGIES, seeds=(42,), ks=(0, 1, 2),
                           dominance_shares=(0.6, 0.7, 0.8), predatory_shares=(0.4, 0.5, 0.6),
                           shock_tick: int | None = 8, T: int = 15) -> pd.DataFrame:
    """How the two group assumptions change what the Regulator reports.
    k = 0 (no flooding) shows false alarms; k > 0 shows detections. One row per run and value."""
    rows = []
    for topo, seed, k in itertools.product(topologies, seeds, ks):
        rule = GuardedBestResponse(0.0) if k == 0 else CentralFlooder(k)
        model = run_rules(topo, rule, None, seed, shock_tick, T=T)
        ticks, zones = model.results()
        ticks, zones = ticks[ticks.tick > 0], zones[zones.tick > 0]
        for d in dominance_shares:
            reg = regulator_view(ticks, zones, dominance_share=d)
            rows.append({"topology": topo, "seed": seed, "k": k, "assumption": "dominance_share",
                         "value": d, "ticks_flagged": int((reg.dominance_alerts > 0).sum()),
                         "alerts": int(reg.dominance_alerts.sum())})
        for m in predatory_shares:
            reg = regulator_view(ticks, zones, predatory_share=m)
            rows.append({"topology": topo, "seed": seed, "k": k, "assumption": "predatory_share",
                         "value": m, "ticks_flagged": int((reg.predatory_flags > 0).sum()),
                         "alerts": int(reg.predatory_flags.sum())})
    return pd.DataFrame(rows)


SCOPES = ("none", "VeloGrid", "both")


def scope_sweep(topologies=TOPOLOGIES, seeds=(42,), demands=DEMAND_MODES, scopes=SCOPES,
                threshold: float = audit.EQUITY_THRESHOLD, shock_tick: int | None = 8,
                T: int = 15) -> pd.DataFrame:
    """Who must respect the guardrail: nobody, VeloGrid only (the project) or both firms
    (a municipal rule). Each demand measure is used both in the guardrail and in the report."""
    rows = []
    for topo, seed, demand, scope in itertools.product(topologies, seeds, demands, scopes):
        thr_vg = threshold if scope in ("VeloGrid", "both") else 0.0
        thr_mm = threshold if scope == "both" else 0.0
        vg, mm = GuardedBestResponse(thr_vg, demand), Guarded(AdaptiveRival(), thr_mm, demand)
        model = run_rules(topo, vg, mm, seed, shock_tick, T=T)
        ticks, zones = model.results()
        lv, lm = vg.log_frame(), mm.log_frame()
        rows.append({"topology": topo, "seed": seed, "demand": demand, "scope": scope,
                     "guardrail_ticks_velogrid": int(lv.guardrail_applied.sum()),
                     "guardrail_ticks_metromove": int(lm.guardrail_applied.sum()),
                     "guardrail_cost_velogrid": float(lv.guardrail_cost.sum()),
                     "guardrail_cost_metromove": float(lm.guardrail_cost.sum()),
                     **summarise(ticks, zones, threshold=threshold, demand=demand)})
    df = pd.DataFrame(rows)
    keys = ["topology", "seed", "demand"]
    df = _relative(df, keys, "scope", "none")
    return _relative(df, keys, "scope", "none", "metromove_profit", "metromove_change_pct")
