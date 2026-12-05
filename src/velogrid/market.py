"""Pure economic functions (no LLM, no Mesa).

The first four functions are copied from the Part 2 notebook (Mesa
simulation) so that the simulation, the @tool functions and the tests all use
exactly the same formulas. If a formula changes, change it here and the tests
will catch any inconsistency.

Model (class guide): linear inverse demand P = a - b*(q1 + q2).
Class data: a = 140, b = 0.05, c1 = 35 (VeloGrid), c2 = 45 (MetroMove).
Per zone (10 zones) the notebook uses b = 0.05 * 10 = 0.5.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Copied from the Part 2 notebook (section 18, "Market per zone")
# ---------------------------------------------------------------------------


def cournot_zone(a1: float, a2: float, b: float, c1: float, c2: float) -> tuple[float, float]:
    """Cournot-Nash equilibrium of a linear duopoly.

    q1* = (2(a1 - c1) - (a2 - c2)) / 3b
    q2* = (2(a2 - c2) - (a1 - c1)) / 3b

    If one quantity is negative, that firm stays out (q = 0) and the other
    one produces the monopoly quantity (a - c) / 2b.
    """
    q1 = (2 * (a1 - c1) - (a2 - c2)) / (3 * b)
    q2 = (2 * (a2 - c2) - (a1 - c1)) / (3 * b)
    if q1 < 0:
        return 0.0, max(0.0, (a2 - c2) / (2 * b))
    if q2 < 0:
        return max(0.0, (a1 - c1) / (2 * b)), 0.0
    return q1, q2


def best_response(a_i: float, c_i: float, b: float, q_j: float) -> float:
    """Best response of firm i to the rival fleet: q_i = (a_i - c_i - b q_j) / 2b."""
    return max(0.0, (a_i - c_i - b * q_j) / (2 * b))


def hhi(quantities: list[float]) -> float:
    """Herfindahl-Hirschman Index: 10 000 * sum of squared market shares.

    Ranges from near 0 (many small firms) to 10 000 (monopoly). In a duopoly
    the minimum is 5 000 (50/50). Returns NaN if the total fleet is 0.
    """
    total = sum(quantities)
    if total <= 0:
        return float("nan")
    return 10_000 * sum((x / total) ** 2 for x in quantities)


def apply_fleet_cap(q: dict[str, dict[str, float]], cap: float) -> tuple[dict[str, dict[str, float]], bool]:
    """Municipal fleet cap: if the total fleet exceeds `cap`, every fleet is
    scaled down by the same factor. Returns (fleets, cap_binding)."""
    total = sum(sum(qf.values()) for qf in q.values())
    if total <= cap:
        return q, False
    k = cap / total
    return {f: {z: v * k for z, v in qf.items()} for f, qf in q.items()}, True


# ---------------------------------------------------------------------------
# New (person 3): effective price with discount and Cournot with the rules
# ---------------------------------------------------------------------------


def market_price(a: float, b: float, total_q: float) -> float:
    """Market price P = max(0, a - b Q)."""
    return max(0.0, a - b * total_q)


def effective_price(price: float, discount_on: bool, discount_rate: float = 0.15,
                    discounted_share: float = 1.0) -> float:
    """Price the firm actually receives after the social discount.

    - discount_on: True if the firm has more than 750 vehicles in total.
    - discounted_share: share of trips that get the discount. 1.0 = all trips
      (as in the class guide); in the simulation it is the share of
      low-income riders.
    """
    if not discount_on:
        return price
    return price * (1 - discount_rate * discounted_share)


def cournot_with_rules(a1: float, b: float, c1: float, c2: float,
                       a2: float | None = None,
                       fleet_cap: float | None = 1400,
                       discount_threshold: float = 750,
                       discount_rate: float = 0.15,
                       discounted_share: float = 1.0,
                       total_fleet_1: float | None = None,
                       total_fleet_2: float | None = None) -> dict:
    """Cournot with the two municipal rules, in this order:

    1. Unconstrained Nash equilibrium (cournot_zone).
    2. Fleet cap: if q1 + q2 > fleet_cap, both fleets are scaled down by the
       same factor (same as apply_fleet_cap in the simulation). None = no cap.
    3. 15% discount: applies to a firm whose fleet exceeds 750. By default
       the fleet in this market is used; for a single hub, pass the firm's
       city-wide fleet in total_fleet_1 / total_fleet_2.
    4. Profit = (effective price - cost) * q.

    It also computes each firm's profit if it stayed exactly at the
    threshold (750), to show the discount "cliff" (766.67 vs 750 in class).
    """
    a2 = a1 if a2 is None else a2
    q1_nash, q2_nash = cournot_zone(a1, a2, b, c1, c2)

    q1, q2, cap_binding = q1_nash, q2_nash, False
    if fleet_cap is not None and q1 + q2 > fleet_cap:
        k = fleet_cap / (q1 + q2)
        q1, q2, cap_binding = q1 * k, q2 * k, True

    tot1 = q1 if total_fleet_1 is None else total_fleet_1
    tot2 = q2 if total_fleet_2 is None else total_fleet_2
    disc1, disc2 = tot1 > discount_threshold, tot2 > discount_threshold

    # With equal demand intercepts (a1 = a2) both firms face the same price;
    # if they differ each firm has its own price (as in the simulation).
    p1 = market_price(a1, b, q1 + q2)
    p2 = market_price(a2, b, q1 + q2)
    e1 = effective_price(p1, disc1, discount_rate, discounted_share)
    e2 = effective_price(p2, disc2, discount_rate, discounted_share)

    out = {
        "q1_nash": q1_nash, "q2_nash": q2_nash,
        "q1": q1, "q2": q2, "total_fleet": q1 + q2,
        "cap_binding": cap_binding,
        "price_1": p1, "price_2": p2,
        "discount_on_1": disc1, "discount_on_2": disc2,
        "effective_price_1": e1, "effective_price_2": e2,
        "profit_1": (e1 - c1) * q1, "profit_2": (e2 - c2) * q2,
    }

    # Alternative: stay at the threshold (no discount), rival fleet unchanged.
    # Only meaningful when this market's fleet is the one that counts.
    if total_fleet_1 is None and disc1:
        q1t = float(discount_threshold)
        out["profit_1_at_threshold"] = (market_price(a1, b, q1t + q2) - c1) * q1t
    if total_fleet_2 is None and disc2:
        q2t = float(discount_threshold)
        out["profit_2_at_threshold"] = (market_price(a2, b, q1 + q2t) - c2) * q2t
    return out
