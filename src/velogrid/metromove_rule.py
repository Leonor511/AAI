"""MetroMove agent (point 11): an adaptive rule that reacts to the rival and to local congestion.

The plan accepts "an LLM agent or an adaptive rule, to save costs". A rule is the right choice
here: VeloGrid's three LLM agents already cost ~40 minutes per tick on a local model, and a
second LLM agent would double it. The rule is still an agent, with the same loop as VeloGrid:

  Observe  the observation of MetroMove (rival fleet per hub, own riders, unserved riders, rules)
  Reflect  how wrong was the forecast of the rival's fleet made one tick ago?
  Recall   expectation of the rival's fleet per hub (adaptive expectations):
               E_t = E_{t-1} + g (observed - E_{t-1})
           g = 0.5 by default, so the agent remembers the past instead of copying the rival.
           Optional (adaptive_gain=True): g grows with the forecast error, up to max_learning.
  Plan     best response to the EXPECTED rival fleet in each hub (market.best_response),
           with MetroMove's own marginal cost from the rules (so the 45 -> 22 shock is felt at once)
  Act      add vehicles where riders were left without a vehicle (local congestion)
  Update   keep the expectation and one row of log per tick (decision stability, point 18)

Special cases: gain = 1 and no congestion response give exactly the simulation's default rule
(myopic Cournot, `simulation.rule_myopic_cournot`). It has state: create ONE instance per run.

Why these defaults (ablation over 3 topologies x 3 seeds x with/without shock = 18 runs, T = 15,
MetroMove's cumulative profit against the myopic rule): the memory alone adds ~+0.6%, memory +
congestion response ~+1.5% (better in 18/18 runs). The error-driven gain adds nothing measurable
(same profit and same volatility), so it is off by default.
"""
from __future__ import annotations

import pandas as pd

from .market import best_response


class AdaptiveRival:
    def __init__(self, gamma: float = 0.2, learning: float = 0.5, adaptive_gain: bool = False,
                 max_learning: float = 0.9, sensitivity: float = 1.0,
                 congestion_weight: float = 0.5, trips_per_vehicle: float = 2.0):
        """learning: gain g. adaptive_gain: raise it after forecast errors (up to max_learning).
        congestion_weight: share of the vehicles that unserved riders would need that are added
        (0 switches the congestion response off). gamma: same as Params.gamma."""
        self.gamma, self.learning = gamma, learning
        self.adaptive_gain, self.max_learning, self.sensitivity = adaptive_gain, max_learning, sensitivity
        self.congestion_weight, self.trips_per_vehicle = congestion_weight, trips_per_vehicle
        self.expected: dict[str, float] = {}     # Recall: expected rival fleet per hub
        self.history: list[dict] = []            # Update: one row per tick

    # -- the loop -----------------------------------------------------------
    def __call__(self, obs: dict) -> dict[str, float]:
        rules, zones = obs["rules"], obs["zones"]
        seen = {z["zone"]: z["rival_fleet"] for z in zones}                      # Observe

        error = self._forecast_error(seen)                                       # Reflect
        gain = self._gain(error)

        for z, fleet in seen.items():                                            # Recall
            prev = self.expected.get(z, fleet)
            self.expected[z] = prev + gain * (fleet - prev)

        plan, congestion = {}, 0.0
        for z in zones:                                                          # Plan
            a_f = z["a_v"] * (1 + self.gamma * (z["own_rider_share"] - 0.5))
            q = best_response(a_f, rules["marginal_cost"], rules["b"], self.expected[z["zone"]])
            unserved = z["own_unserved_frac"] * z["own_riders"]                  # Act
            extra = self.congestion_weight * unserved / self.trips_per_vehicle
            plan[z["zone"]] = q + extra
            congestion += extra

        self.history.append({                                                    # Update
            "tick": obs["tick"], "own_total_fleet": obs["own_total_fleet"],
            "rival_total_seen": sum(seen.values()), "rival_total_expected": sum(self.expected.values()),
            "forecast_error": error, "gain": gain, "congestion_vehicles": congestion,
            "proposed_total": sum(plan.values()), "last_total_profit": obs["last_total_profit"]})
        return plan

    def _forecast_error(self, seen: dict[str, float]) -> float:
        """Relative error of last tick's expectation of the rival fleet (0 on the first tick)."""
        if not self.expected:
            return 0.0
        total = sum(seen.values())
        return sum(abs(seen[z] - self.expected.get(z, seen[z])) for z in seen) / total if total else 0.0

    def _gain(self, error: float) -> float:
        if not self.adaptive_gain:
            return self.learning
        return min(max(self.learning, self.max_learning), self.learning + self.sensitivity * error)

    # -- results for the report (point 18: stability of decisions) -------------
    def log_frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.history)
        if not df.empty:
            df["fleet_change"] = (df.proposed_total - df.own_total_fleet) / df.own_total_fleet
        return df
