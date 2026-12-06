"""CrewAI @tool functions for the agents: the LLM calls them, it never does arithmetic.

Each tool is a thin wrapper around a pure function from market.py or audit.py:
  - the tests check the pure functions (fast, no LLM);
  - the docstring of each @tool is what the LLM reads to decide when and how
    to call it.

Firm names: "VeloGrid" (firm 1, c1 = 35) and "MetroMove" (firm 2, c2 = 45).
"""
from __future__ import annotations

import math

from crewai.tools import tool

from . import audit, market

VG, MM = "VeloGrid", "MetroMove"


def _round(obj, nd: int = 2):
    """Round every number in a result (easier for the LLM to read)."""
    if isinstance(obj, float):
        return obj if math.isinf(obj) or math.isnan(obj) else round(obj, nd)
    if isinstance(obj, dict):
        return {k: _round(v, nd) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v, nd) for v in obj]
    return obj


# --- Functions that do the work (testable without CrewAI) -------------------


def cournot_hub(a_v: float, b: float, c1: float, c2: float,
                fleet_cap: float | None = 1400, discount_threshold: float = 750,
                discount_rate: float = 0.15, discounted_share: float = 1.0,
                a_v_rival: float | None = None,
                total_fleet_velogrid: float | None = None,
                total_fleet_metromove: float | None = None) -> dict:
    r = market.cournot_with_rules(a_v, b, c1, c2, a2=a_v_rival, fleet_cap=fleet_cap,
                                  discount_threshold=discount_threshold,
                                  discount_rate=discount_rate,
                                  discounted_share=discounted_share,
                                  total_fleet_1=total_fleet_velogrid,
                                  total_fleet_2=total_fleet_metromove)
    out = {
        "nash_fleet": {VG: r["q1_nash"], MM: r["q2_nash"]},
        "fleet": {VG: r["q1"], MM: r["q2"]},
        "total_fleet": r["total_fleet"],
        "fleet_cap_binding": r["cap_binding"],
        "price": {VG: r["price_1"], MM: r["price_2"]},
        "discount_on": {VG: r["discount_on_1"], MM: r["discount_on_2"]},
        "effective_price": {VG: r["effective_price_1"], MM: r["effective_price_2"]},
        "profit": {VG: r["profit_1"], MM: r["profit_2"]},
    }
    at_threshold = {}
    if "profit_1_at_threshold" in r:
        at_threshold[VG] = r["profit_1_at_threshold"]
    if "profit_2_at_threshold" in r:
        at_threshold[MM] = r["profit_2_at_threshold"]
    if at_threshold:
        out["profit_if_fleet_at_discount_threshold"] = at_threshold
    return _round(out)


def cournot_network(a_by_hub: dict[str, float], b: float = 0.5, c1: float = 35.0,
                    c2: float = 45.0, fleet_cap: float = 1400,
                    discount_threshold: float = 750, discount_rate: float = 0.15) -> dict:
    # 1) Nash in each hub; 2) city-wide fleet cap (proportional, as in the
    # simulation); 3) discount decided by each firm's TOTAL city fleet.
    q = {VG: {}, MM: {}}
    for z, a in a_by_hub.items():
        q[VG][z], q[MM][z] = market.cournot_zone(a, a, b, c1, c2)
    q, cap_binding = market.apply_fleet_cap(q, fleet_cap)
    totals = {f: sum(q[f].values()) for f in (VG, MM)}
    disc = {f: totals[f] > discount_threshold for f in (VG, MM)}
    cost = {VG: c1, MM: c2}

    hubs, profit = {}, {VG: 0.0, MM: 0.0}
    for z, a in a_by_hub.items():
        price = market.market_price(a, b, q[VG][z] + q[MM][z])
        row = {"price": price, "fleet": {}, "effective_price": {}, "profit": {}}
        for f in (VG, MM):
            eff = market.effective_price(price, disc[f], discount_rate)
            row["fleet"][f] = q[f][z]
            row["effective_price"][f] = eff
            row["profit"][f] = (eff - cost[f]) * q[f][z]
            profit[f] += row["profit"][f]
        hubs[z] = row
    return _round({"hubs": hubs, "total_fleet": totals, "fleet_cap_binding": cap_binding,
                   "discount_on": disc, "total_profit": profit})


def hhi_hubs(fleets: dict[str, list[float]]) -> dict:
    return _round(audit.hhi_by_hub(fleets))


def predatory_check(zones: list[dict], cost_velogrid: float = 35.0,
                    cost_metromove: float = 45.0) -> dict:
    return _round(audit.predatory_pricing_check(zones, {VG: cost_velogrid, MM: cost_metromove}))


def sdg_equity(fleet: dict[str, float], demand: dict[str, float],
               position: dict[str, str], threshold: float = audit.EQUITY_THRESHOLD) -> dict:
    return _round(audit.equity_ratio(fleet, demand, position, threshold), 3)


# --- Tools given to the CrewAI agents (tools=[...]) -------------------------


@tool("cournot_hub_solver")
def cournot_hub_solver(a_v: float, b: float, c1: float, c2: float,
                       fleet_cap: float | None = 1400, discount_threshold: float = 750,
                       discount_rate: float = 0.15, discounted_share: float = 1.0,
                       a_v_rival: float | None = None,
                       total_fleet_velogrid: float | None = None,
                       total_fleet_metromove: float | None = None) -> dict:
    """Cournot-Nash equilibrium for ONE market or hub with inverse demand
    P = a_v - b*(q_VeloGrid + q_MetroMove), applying the municipal rules:
    (1) if total fleet > fleet_cap both fleets are scaled down proportionally
    (fleet_cap=None means no cap); (2) a firm with more than discount_threshold
    vehicles gives discount_rate (15%) off on discounted_share of its trips.
    c1 = VeloGrid marginal cost, c2 = MetroMove marginal cost. a_v_rival lets
    MetroMove have a different demand intercept. For a single hub, pass each
    firm's city-wide fleet in total_fleet_velogrid / total_fleet_metromove,
    because the 750 threshold applies to the whole city.
    Returns Nash fleets, capped fleets, prices, effective prices and profits,
    plus the profit a firm would make by staying exactly at the threshold.
    Class case: a_v=140, b=0.05, c1=35, c2=45 -> 766.67 / 566.67."""
    return cournot_hub(a_v, b, c1, c2, fleet_cap, discount_threshold, discount_rate,
                       discounted_share, a_v_rival, total_fleet_velogrid, total_fleet_metromove)


@tool("cournot_network_solver")
def cournot_network_solver(a_by_hub: dict[str, float], b: float = 0.5, c1: float = 35.0,
                           c2: float = 45.0, fleet_cap: float = 1400,
                           discount_threshold: float = 750,
                           discount_rate: float = 0.15) -> dict:
    """Cournot-Nash fleet for EVERY hub of the Porto network at once.
    a_by_hub maps hub name -> demand intercept a_v (copy it from the
    MarketObservation zones). b is the per-hub slope (0.5 for 10 hubs).
    Solves Nash in each hub, scales all fleets down proportionally if the
    city-wide total exceeds fleet_cap, and applies the 15% discount to a firm
    whose city-wide fleet exceeds discount_threshold. Returns fleet, price,
    effective price and profit per hub and per firm."""
    return cournot_network(a_by_hub, b, c1, c2, fleet_cap, discount_threshold, discount_rate)


@tool("hhi_by_hub")
def hhi_by_hub(fleets: dict[str, list[float]]) -> dict:
    """Herfindahl-Hirschman Index (0-10 000) of each hub.
    fleets maps hub name -> [VeloGrid fleet, MetroMove fleet] in that hub.
    Returns HHI, label (unconcentrated < 1500, moderately <= 2500, highly
    concentrated above), the largest firm's share and an alert flag for hubs
    where one firm holds more than 70% of the hub fleet (HHI above 5800 in a
    duopoly). In a duopoly HHI is always >= 5000."""
    return hhi_hubs(fleets)


@tool("predatory_pricing_detector")
def predatory_pricing_detector(zones: list[dict], cost_velogrid: float = 35.0,
                               cost_metromove: float = 45.0) -> dict:
    """Flags predatory pricing in CENTRAL hubs only.
    zones: list of {"zone": str, "network_position": "central"|"peripheral",
    "fleet": {"VeloGrid": q, "MetroMove": q},
    "effective_price": {"VeloGrid": P, "MetroMove": P}}.
    A firm is flagged in a central hub when its effective price is below its
    own marginal cost AND it holds at least 50% of that hub's fleet
    (it floods the hub and sells below cost). Returns the flags found."""
    return predatory_check(zones, cost_velogrid, cost_metromove)


@tool("sdg_equity_ratio")
def sdg_equity_ratio(fleet: dict[str, float], demand: dict[str, float],
                     position: dict[str, str], threshold: float = 0.6) -> dict:
    """SDG 10/11 Peripheral Access Equity Ratio =
    (fleet/demand in peripheral hubs) / (fleet/demand in central hubs).
    fleet: hub -> vehicles (e.g. VeloGrid's planned allocation);
    demand: hub -> a_v; position: hub -> "central" or "peripheral"
    (network_position in the MarketObservation). 1.0 means equal service.
    If the ratio is below threshold (0.6) the guardrail is triggered and the
    Managing Partner must shift fleet to the periphery; the result says how
    many vehicles must move from central to peripheral hubs to reach it."""
    return sdg_equity(fleet, demand, position, threshold)


ALL_TOOLS = [cournot_hub_solver, cournot_network_solver, hhi_by_hub,
             predatory_pricing_detector, sdg_equity_ratio]
