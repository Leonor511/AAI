"""'What if' with the simulation's own functions (person 4, moved out of team.py).

No crewai import here, so the agentic loop, the baseline team and the tests can
use it without an LLM. No formula is rewritten: it calls clear_market,
limit_change and apply_fleet_cap from the simulation.

All functions work on the observation dict (model.observation("VeloGrid")) and
refer to VeloGrid as the own firm.
"""
from dataclasses import replace

import networkx as nx

from . import audit
from .market import apply_fleet_cap
from .simulation import MM, VG, Params, clear_market, limit_change


def simulate(obs: dict, allocation: dict) -> dict:
    """What happens if VeloGrid asks for this fleet (MetroMove keeps its fleet)."""
    rules = obs["rules"]
    p = replace(Params(), b_zone=rules["b"], discount_threshold=rules["discount_threshold"],
                discount_rate=rules["discount_rate"], max_change=rules["max_change"])
    zones = {z["zone"]: z for z in obs["zones"]}
    own = {z: d["own_fleet"] for z, d in zones.items()}
    wanted = {z: max(0.0, float(allocation.get(z, own[z]))) for z in zones}
    q, _ = apply_fleet_cap({VG: limit_change(own, wanted, p),
                            MM: {z: d["rival_fleet"] for z, d in zones.items()}}, rules["fleet_cap"])

    G = nx.Graph()   # links only matter for unserved riders, not for price or profit
    G.add_nodes_from((z, {"a_v": d["a_v"]}) for z, d in zones.items())
    riders = {VG: {z: d["own_riders"] for z, d in zones.items()}, MM: {z: 0.0 for z in zones}}
    shares = {VG: {z: d["own_rider_share"] for z, d in zones.items()},
              MM: {z: 1 - d["own_rider_share"] for z, d in zones.items()}}
    low = {f: {z: d["low_income_share"] for z, d in zones.items()} for f in (VG, MM)}
    market = clear_market(G, q, riders, low, shares, p,
                          {VG: rules["marginal_cost"], MM: rules["rival_marginal_cost"]})
    return {"fleet": q[VG], "rival": q[MM], "profit": market["firms"][VG]["profit"],
            "price": {z: {f: market["zones"][z][f]["eff_price"] for f in (VG, MM)} for z in zones}}


def discount_cliff(obs: dict, allocation: dict) -> dict:
    """The 15% social discount applies to a firm with more than `discount_threshold` vehicles
    (750 in the brief), so profit has a cliff there. Compares VeloGrid's profit with this fleet
    against the profit with the same fleet scaled down to the threshold (what the brief's
    Risk Critic is expected to catch: 750 instead of 766.67)."""
    thr = obs["rules"]["discount_threshold"]
    now = simulate(obs, allocation)
    total = sum(now["fleet"].values())
    out = {"threshold": thr, "velogrid_fleet": round(total, 2), "over_threshold": total > thr,
           "profit": round(now["profit"], 2)}
    if total <= thr:
        out.update(profit_at_threshold=None, gain_at_threshold=0.0,
                   note=f"Discount cliff: VeloGrid fleet {total:.0f} is within the {thr:.0f}-vehicle "
                        "threshold, so the 15% social discount does not apply.")
        return out
    at = simulate(obs, {z: q * thr / total for z, q in now["fleet"].items()})
    gain = at["profit"] - now["profit"]
    verdict = ("staying at the threshold would earn more" if gain > 0
               else "exceeding the threshold still pays more")
    out.update(profit_at_threshold=round(at["profit"], 2), gain_at_threshold=round(gain, 2),
               note=f"Discount cliff: VeloGrid fleet {total:.0f} exceeds the {thr:.0f}-vehicle "
                    f"threshold (15% discount applies). Profit {now['profit']:,.0f} EUR against "
                    f"{at['profit']:,.0f} EUR at the threshold ({gain:+,.0f} EUR): {verdict}.")
    return out


def equity(obs: dict, fleet: dict) -> dict:
    return audit.equity_ratio(fleet, {z["zone"]: z["a_v"] for z in obs["zones"]},
                              {z["zone"]: z["network_position"] for z in obs["zones"]})


def enforce_guardrail(obs: dict, allocation: dict) -> dict:
    """If the fleet still breaks the 0.6 ratio, move vehicles to the periphery."""
    fleet = simulate(obs, allocation)["fleet"]
    result = equity(obs, fleet)
    if not result["guardrail_triggered"]:
        return allocation
    x = result["vehicles_to_move_to_periphery"]
    central = sum(fleet[z] for z in result["central_zones"])
    periphery = sum(fleet[z] for z in result["peripheral_zones"])
    n = len(result["peripheral_zones"])
    moved = {z: q * (1 - x / central) if z in result["central_zones"]
             else q + (x * q / periphery if periphery else x / n)
             for z, q in fleet.items()}
    # The change limit may block the increase in the periphery: reduce the centre more.
    for _ in range(50):
        if not equity(obs, simulate(obs, moved)["fleet"])["guardrail_triggered"]:
            break
        moved = {z: q * 0.97 if z in result["central_zones"] else q for z, q in moved.items()}
    return moved


def audit_inputs(obs: dict, allocation: dict) -> dict:
    """Arguments of the three audit tools of tools.py, for a given VeloGrid fleet."""
    s = simulate(obs, allocation)
    fleet = {z: round(v, 2) for z, v in s["fleet"].items()}
    position = {z["zone"]: z["network_position"] for z in obs["zones"]}
    return {
        "hhi_by_hub": {"fleets": {z: [fleet[z], round(s["rival"][z], 2)] for z in fleet}},
        "predatory_pricing_detector": {
            "zones": [{"zone": z, "network_position": position[z],
                       "fleet": {VG: fleet[z], MM: round(s["rival"][z], 2)},
                       "effective_price": {f: round(s["price"][z][f], 2) for f in (VG, MM)}}
                      for z in fleet],
            "cost_velogrid": obs["rules"]["marginal_cost"],
            "cost_metromove": obs["rules"]["rival_marginal_cost"]},
        "sdg_equity_ratio": {"fleet": fleet, "position": position,
                             "demand": {z["zone"]: z["a_v"] for z in obs["zones"]}},
        "discount_cliff": discount_cliff(obs, allocation),
    }
