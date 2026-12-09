"""Shared helpers of the agentic loop. All numbers come from whatif.py (the simulation's own
functions), so predicted and real profit are comparable. No LLM, no arithmetic by the LLM.

Functions take the typed MarketObservation and a VeloGrid allocation {hub: vehicles}.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

from . import whatif
from .schemas import ExecutiveBrief, FleetAllocation, MarketObservation, RegulatoryAudit
from .simulation import limit_change

MIN_STEP = 5.0   # same default as Params.min_step (not part of the observation)


@dataclass
class TeamOutput:
    """The three typed outputs of one tick: Quant -> Regulator -> Managing Partner."""
    quant: FleetAllocation
    audit: RegulatoryAudit
    brief: ExecutiveBrief


def project_allocation(alloc: dict[str, float], obs: MarketObservation,
                       min_step: float = MIN_STEP) -> dict[str, float]:
    """Clip an allocation to the change the simulation accepts per hub per tick."""
    p = SimpleNamespace(max_change=obs.rules.max_change, min_step=min_step)
    own = {z.zone: z.own_fleet for z in obs.zones}
    clean = {z.zone: max(0.0, float(alloc.get(z.zone, z.own_fleet))) for z in obs.zones}
    return limit_change(own, clean, p)


def expected_profit(alloc: dict[str, float], obs: MarketObservation) -> float:
    """Profit the simulation's market would give for this fleet (rival fleet as observed)."""
    return whatif.simulate(obs.model_dump(), alloc)["profit"]


def equity_of(alloc: dict[str, float], obs: MarketObservation) -> dict:
    """Equity ratio of the fleet that would really be applied (after change limit and cap)."""
    od = obs.model_dump()
    return whatif.equity(od, whatif.simulate(od, alloc)["fleet"])


def enforce(alloc: dict[str, float], obs: MarketObservation) -> tuple[dict[str, float], bool]:
    """Equity guardrail. Returns (allocation, changed)."""
    new = whatif.enforce_guardrail(obs.model_dump(), alloc)
    return new, new is not alloc
