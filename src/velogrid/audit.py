"""Regulatory audit and SDG metric (pure functions, no LLM).

Used by the @tool functions of the Regulator and the Managing Partner.
"""
from __future__ import annotations

import math

from .market import hhi

# HHI thresholds from the U.S. DOJ/FTC Horizontal Merger Guidelines (2010),
# section 5.3: < 1 500 unconcentrated, 1 500-2 500 moderately concentrated,
# > 2 500 highly concentrated. (The 2023 Merger Guidelines use > 1 800.)
# References:
#   U.S. DOJ & FTC (2010). Horizontal Merger Guidelines.
#   U.S. DOJ & FTC (2023). Merger Guidelines.
# Note: in a duopoly the HHI never goes below 5 000, so every hub is "highly
# concentrated". To let the regulator tell hubs apart we add a dominance alert.
HHI_UNCONCENTRATED = 1_500
HHI_HIGHLY_CONCENTRATED = 2_500
# ASSUMPTION (proposed by person 3, to be confirmed by the group):
# dominance alert when one firm holds more than 70% of the hub fleet
# (in a duopoly this is an HHI above 5 800: 70^2 + 30^2).
DOMINANCE_SHARE = 0.70

# SDG guardrail from the work plan (point 16).
EQUITY_THRESHOLD = 0.6


def hhi_label(value: float) -> str:
    if math.isnan(value):
        return "no fleet"
    if value < HHI_UNCONCENTRATED:
        return "unconcentrated"
    if value <= HHI_HIGHLY_CONCENTRATED:
        return "moderately concentrated"
    return "highly concentrated"


def hhi_by_hub(fleets: dict[str, list[float]], dominance_share: float = DOMINANCE_SHARE) -> dict:
    """HHI of each hub from the firms' fleets in that hub.

    fleets: {"Trindade": [VeloGrid fleet, MetroMove fleet], ...}
    A hub gets an alert when the largest firm holds MORE than `dominance_share`
    of the hub fleet (exactly 70% does not trigger it).
    """
    hubs = {}
    for zone, qs in fleets.items():
        value = hhi(qs)
        total = sum(qs)
        hubs[zone] = {
            "hhi": None if math.isnan(value) else value,
            "label": hhi_label(value),
            "max_share": max(qs) / total if total > 0 else None,
            "alert": total > 0 and max(qs) / total > dominance_share + 1e-9,
        }
    valid = [h["hhi"] for h in hubs.values() if h["hhi"] is not None]
    return {
        "hubs": hubs,
        "mean_hhi": sum(valid) / len(valid) if valid else None,
        "alert_hubs": [z for z, h in hubs.items() if h["alert"]],
        "dominance_share": dominance_share,
    }


def predatory_pricing_check(zones: list[dict], firm_cost: dict[str, float],
                            min_share: float = 0.5) -> dict:
    """Predatory pricing detection in CENTRAL hubs.

    ASSUMPTION (the brief gives no threshold; proposed by person 3): based on
    the Areeda-Turner test, which presumes a price below (average variable or
    marginal) cost to be predatory. Reference: Areeda, P., & Turner, D. F.
    (1975). Predatory pricing and related practices under Section 2 of the
    Sherman Act. Harvard Law Review, 88(4), 697-733. In our model marginal cost
    is constant, so it equals average variable cost. A firm is flagged in a
    central hub when:
      1. its effective price is BELOW its own marginal cost
         (it loses money on every vehicle), and
      2. it holds at least `min_share` (50%) of that hub's fleet
         (it is the firm flooding the hub; the rival is the victim).
    In Cournot the price is not chosen directly: it falls when there are too
    many vehicles. So "predatory" = deploying so many vehicles that the price
    falls below one's own cost, to push the rival out.

    zones: list of dicts with "zone", "network_position" ("central" or
           "peripheral"), "fleet" {firm: q} and "effective_price" {firm: P}.
    firm_cost: {firm: marginal cost}.
    Peripheral hubs are skipped (the brief talks about central hubs).
    """
    flags = []
    checked = []
    for z in zones:
        if z["network_position"] != "central":
            continue
        checked.append(z["zone"])
        total = sum(z["fleet"].values())
        for firm, q in z["fleet"].items():
            share = q / total if total > 0 else 0.0
            price = z["effective_price"][firm]
            cost = firm_cost[firm]
            if q > 0 and price < cost and share >= min_share:
                flags.append({"zone": z["zone"], "firm": firm, "effective_price": price,
                              "marginal_cost": cost, "fleet_share": share,
                              "loss_per_vehicle": cost - price})
    return {"predatory": bool(flags), "flags": flags, "central_hubs_checked": checked,
            "rule": "effective price < own marginal cost AND fleet share >= "
                    f"{min_share:.0%} in a central hub (group assumption)"}


def equity_ratio(fleet: dict[str, float], demand: dict[str, float],
                 position: dict[str, str], threshold: float = EQUITY_THRESHOLD) -> dict:
    """SDG metric (points 15-16): peripheral access equity ratio.

        ratio = (fleet / demand in the periphery) / (fleet / demand in the centre)

    - fleet: fleet per zone (e.g. VeloGrid's fleet).
    - demand: demand per zone; we use a_v (demand intercept). ASSUMPTION.
    - position: "central"/"peripheral" for each zone (network_position, Part 1).
    1.0 = periphery served as well as the centre; < 0.6 = guardrail triggered.

    It also computes how many vehicles must move from central to peripheral
    zones to reach the threshold t (so the LLM does no arithmetic):
        x = (t Dp Fc - Fp Dc) / (Dc + t Dp)
    """
    central = [z for z, p in position.items() if p == "central"]
    peripheral = [z for z, p in position.items() if p == "peripheral"]
    if not central or not peripheral:
        raise ValueError("Need at least one central and one peripheral zone")

    Fc = sum(fleet.get(z, 0.0) for z in central)
    Fp = sum(fleet.get(z, 0.0) for z in peripheral)
    Dc = sum(demand[z] for z in central)
    Dp = sum(demand[z] for z in peripheral)
    if Dc <= 0 or Dp <= 0:
        raise ValueError("Demand must be positive in both groups")

    if Fc <= 0:
        ratio = math.inf if Fp > 0 else float("nan")
    else:
        ratio = (Fp / Dp) / (Fc / Dc)

    breach = not math.isnan(ratio) and ratio < threshold
    to_move = max(0.0, (threshold * Dp * Fc - Fp * Dc) / (Dc + threshold * Dp)) if breach else 0.0
    return {
        "equity_ratio": ratio,
        "threshold": threshold,
        "guardrail_triggered": breach,
        "central_fleet_per_demand": Fc / Dc,
        "peripheral_fleet_per_demand": Fp / Dp,
        "vehicles_to_move_to_periphery": to_move,
        "central_zones": central,
        "peripheral_zones": peripheral,
    }
